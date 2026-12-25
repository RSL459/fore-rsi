# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Role agents (`CoordinatorAgent`, `ExplorerAgent`, `ExperimenterAgent`) and step-gated MCP tools."""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
    ExperimentMetricResult,
    ExperimentReportSubmission,
    MetricTarget,
)
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationSubmission,
    is_genuine_external_reference,
    is_multi_parent_synthesis,
    summarize_synthesis_cadence,
    validate_and_select_parent_anchors,
)
from forersi.workflow_runtimes.shared_docs import probe_network_reachability
from forersi.workflow_runtimes.task_pool_workflow import (
    BaseCoordinatorAgent,
    SubmissionFileInput,
    TaskSubmissionInput,
    commit_coordinator_task_submission,
    record_operator_intent,
    resolve_coordinator_task_submission,
    resume_pool_workflow,
    stop_pool_workflow,
)
from forersi.workflow_runtimes.task_state import (
    ReferenceLandmark,
    read_no_external_benchmarks_confirmed,
    read_reference_landmarks,
    write_discovered_landmarks,
)
from forersi.workflow_runtimes.types import RequiredText
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspace_provisioning import compute_workspace_fingerprint
from forersi.workflow_runtimes.workspace_reclamation import (
    WorkspaceReplacement,
    provision_workspace_from_parent,
    resolve_parent_checkout_source,
)
from forersi.workflows.sidecar.checker.checker import KnowledgeNoteProposal

from .checkpoint import EvaluationMode, NextAction, TargetProfileStudyMode
from .lease_teardown import (
    InterruptedLeaseDisposition,
    find_units_requiring_cleanup_command,
    teardown_experiment_lease,
    verify_and_release_interrupted_lease,
)
from .reference_adoption import (
    ReferenceAdoptionSubmission,
    ReferenceNodeSelection,
    commit_reference_adoption,
    format_adoption_plan_for_review,
    plan_reference_adoption,
)
from .state_machine import ExperimenterStep, ExplorerSlot, ExplorerStep, PendingConclusionSubmission

if TYPE_CHECKING:
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "CoordinatorAgent",
    "DiscoveredReferenceLandmark",
    "ExperimenterAgent",
    "ExplorerAgent",
    "ReferenceLandmarkKind",
    "WorkingModeReflectionInput",
    "append_working_mode_reflection_block",
    "persist_discovered_reference_landmarks",
]

DOMAIN_TOOL_ERRORS = (ValidationError, ValueError, OSError, RuntimeError)
REFLECTION_SECTION_HEADING = "### Reference-Frame & Working-Mode Reflection"

type MetricDirection = Literal["higher", "lower"]
type ReferenceLandmarkKind = Literal[
    "oss_floor",
    "official_reference",
    "leaderboard_target",
    "theoretical_bound",
]

type WorkingModeReflectionInput = Annotated[
    str,
    Field(
        description=(
            "Concise reflection on non-baseline `SELECT_DIRECTION`, `IMPLEMENT_AND_PROBE`, "
            "`CONCLUDE_EXPLORATION`, and post-compaction steps summarizing unmet user targets "
            "from `shared/operator_intent.md`, verified full-module and raw `artifacts/` findings "
            "versus remaining technical bottlenecks, and official idioms/principles applied "
            "(keep concise without reciting session dollar spend or re-pasting your visible reply)."
        ),
    ),
]


class DiscoveredReferenceLandmark(BaseModel):
    """Calibrated external reference anchor persisted to `<session>/shared/reference_landmarks.json`."""

    model_config = ConfigDict(extra="forbid")

    condition: str = Field(
        default="default",
        description="Evaluation condition matching `#0` (`ExperimentMetricResult.condition`).",
    )
    metric: RequiredText = Field(
        description="Metric name matching `#0` (`ExperimentMetricResult.metric`).",
    )
    label: RequiredText = Field(
        description="Display label for the external open-source floor, official reference, target, or bound.",
    )
    value: FiniteFloat = Field(
        description="External reference value converted to the exact unit and protocol of `#0`.",
    )
    unit: str = Field(default="", description="Metric unit matching `#0`.")
    direction: MetricDirection | None = Field(
        default=None,
        description="Optimization direction (`'higher'` or `'lower'`) matching `#0`.",
    )
    kind: ReferenceLandmarkKind = Field(
        default="leaderboard_target",
        description="Anchor role: `'oss_floor'`, `'official_reference'`, `'leaderboard_target'`, or `'theoretical_bound'`.",
    )
    source_ref: str = Field(
        default="",
        description="Primary source path or identifier (for example `cache/repos/<repo>` or paper/spec ref).",
    )
    reproducible_in_env: bool | None = Field(
        default=None,
        description="Whether this anchor is directly reproducible under the current task protocol and hardware.",
    )


class CoordinatorAgent(BaseCoordinatorAgent):
    """Task-requirements author and zero-blocking read-only `GlobalSituationSnapshot` interface."""

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: TaskDefaultWorkflow,
    ) -> None:
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            coordinator_tools=(
                self.submit_task,
                self.request_exploration_direction,
                self.relay_experiment_result,
                self.resume_workflow,
                self.stop_workflow,
            ),
        )

    async def submit_task(
        self,
        task_submission: TaskSubmissionInput = None,
        submission_file: SubmissionFileInput = None,
        *,
        workflow: TaskDefaultWorkflow,
    ) -> dict[str, object]:
        """Publish or revise the task declaration via `task_submission` or `submission_file`, persisting `shared/operator_intent.md`."""
        resolved_submission = resolve_coordinator_task_submission(
            task_submission,
            submission_file,
            session_directory=workflow.session_directory,
        )
        roles = resolved_submission.agent_team.roles
        if CoordinatorAgent.role_name in roles:
            raise ToolError(
                "Omit `Coordinator` from `agent_team.roles` (Coordinator uses the entry `--harness`/`--model`)."
            )
        allowed = {*workflow.agent_roles, *workflow.companion_role_names} - {
            CoordinatorAgent.role_name
        }
        unknown = sorted(set(roles) - allowed)
        if unknown:
            raise ToolError(f"Unknown role(s) {unknown}; allowed roles: {sorted(allowed)}.")
        effective_roles = workflow.effective_team_roles(roles)
        for req_role in workflow.required_team_role_names:
            if not any(a.quota != 0 for a in effective_roles.get(req_role, ())):
                raise ToolError(f"`agent_team.roles.{req_role}` must allocate quota >= 1.")

        previous, revision = await commit_coordinator_task_submission(
            workflow,
            resolved_submission,
            effective_roles,
        )
        await workflow.activate_from_coordinator()
        if previous is not None:
            await workflow.on_coordinator_task_revised(previous, revision)
        return {
            "revision_number": revision.revision_number,
            "operator_intent_path": str(
                (workflow.session_directory / "shared" / "operator_intent.md").resolve()
            ),
        }

    async def request_exploration_direction(
        self,
        direction: str,
        suggested_parallel_explorers: int | None = None,
        *,
        workflow: TaskDefaultWorkflow,
    ) -> dict[str, object]:
        """Queue an explicit user/Coordinator strategic direction for autonomous Explorer pickup."""
        cleaned = direction.strip()
        if not cleaned:
            raise ToolError("`direction` must be non-empty.")
        already_claimed = any(
            s.active_item_id is None and s.suggested_direction == cleaned
            for s in workflow.explorers.slots
        )
        if not already_claimed and cleaned not in workflow.checkpoint.requested_directions:
            workflow.checkpoint.requested_directions.append(cleaned)
        if suggested_parallel_explorers is not None and suggested_parallel_explorers >= 1:
            workflow.checkpoint.suggested_orthogonal_tracks = int(suggested_parallel_explorers)
        record_operator_intent(
            workflow.session_directory,
            source="User direction request (`Coordinator`)",
            note=cleaned,
        )
        intent_path = (workflow.session_directory / "shared" / "operator_intent.md").resolve()
        relayed = workflow.notify_operator_direction_queued(
            f"New direction recorded in `{intent_path}`: {cleaned}",
            sender=self.get_full_name(),
        )
        return {
            "queued_direction": cleaned,
            "pending_count": len(workflow.checkpoint.requested_directions),
            "relayed_to": relayed,
        }

    async def relay_experiment_result(
        self,
        exploration_id: str,
        report_submission: ExperimentReportSubmission,
        report_markdown: str | None = None,
        *,
        workflow: TaskDefaultWorkflow,
    ) -> dict[str, object]:
        """Relay an externally executed `ExperimentReportSubmission` when `Experimenter` is omitted."""
        item = workflow.exploration_pool.get(exploration_id.strip())
        eid = item.exploration_id or exploration_id.strip()
        item_dir = workflow.exploration_pool.item_directory(eid, item.name)
        if report_markdown and report_markdown.strip():
            write_private_text(
                item_dir / EXPERIMENT_REPORT_MARKDOWN_FILENAME,
                report_markdown.strip() + "\n",
            )
        write_private_text(
            item_dir / EXPERIMENT_REPORT_FILENAME,
            report_submission.model_dump_json(indent=2) + "\n",
        )
        try:
            await workflow.experiments.publish_report_from_disk_async(
                eid,
                experimenter_name="coordinator",
                experimenter_model=self.agent_runtime.agent_config.model,
            )
        except DOMAIN_TOOL_ERRORS as error:
            raise ToolError(str(error)) from error
        return {"settled_experiment_id": eid}

    async def resume_workflow(self, *, workflow: TaskDefaultWorkflow) -> dict[str, int]:
        """Resume a paused `TaskDefaultWorkflow` session."""
        rev = await resume_pool_workflow(workflow)
        await workflow.activate_from_coordinator()
        workflow.explorers.wake_all()
        workflow.experiments.notify_queue()
        return {"resumed_revision_number": rev.revision_number}

    async def stop_workflow(
        self,
        reason: str,
        *,
        finish_task: bool = False,
        workflow: TaskDefaultWorkflow,
    ) -> dict[str, object]:
        """Pause (`finish_task=False`) or conclude (`finish_task=True`) the active session."""
        return stop_pool_workflow(workflow, reason, finish_task=finish_task)


class ExplorerAgent(BaseAgent):
    """Stateful research and engineering worker driven by `EXPLORER_STATE_GRAPH`."""

    role_name = "Explorer"

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: TaskDefaultWorkflow,
    ) -> None:
        self.workflow = workflow
        self.bound_slot: ExplorerSlot | None = None
        self.record_draft_path: Path | None = None
        self.spec_draft_path: Path | None = None
        self.step_next_state: ExplorerStep | None = None

        tools = [
            register_agent_tool(self.complete_primary_study),
            register_agent_tool(self.submit_reference_adoption),
            register_agent_tool(self.submit_exploration_item),
            register_agent_tool(self.request_primary_study),
            register_agent_tool(self.report_no_viable_direction),
            register_agent_tool(self.submit_exploration_update),
            register_agent_tool(self.switch_primary_parent),
            register_agent_tool(self.submit_next_action),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.refresh_system_prompt()

    # ------------------------------------------------------------------
    # Read-only state queries
    # ------------------------------------------------------------------

    def handoff_state_lines(self) -> tuple[str, ...]:
        """Surface active slot step, node checkout, record, and artifacts on Turn-1 boundary rotation cards."""
        slot = self.bound_slot
        if slot is None:
            return ()
        lines = [
            f"- Slot #{slot.slot_index}: next_step=`{slot.state}`, active_item=`{slot.active_item_id or 'none'}`"
        ]
        if slot.active_item_id:
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(slot.active_item_id)
                item_dir = self.workflow.exploration_pool.item_directory(
                    slot.active_item_id, item.name
                )
                lines.append(
                    f"- Active node `#{slot.active_item_id}` (`{item.name}`, status=`{item.status}`, "
                    f"parents={list(item.parent_exploration_ids)}): workspace=`{item.code_workspace_path}`, "
                    f"record=`{item_dir / item.exploration_record_path}`, artifacts=`{item_dir / 'artifacts'}`"
                )
        if slot.latest_working_mode_reflection:
            lines.append(
                f"- Latest reference-frame reflection: {slot.latest_working_mode_reflection}"
            )
        if slot.feedback:
            lines.append(f"- Pending step feedback: {slot.feedback}")
        return tuple(lines)

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Expose the active node ID bound to this Explorer for `agent_states.json`, usage, and `InFlightPulseMonitor`."""
        if self.bound_slot is not None and self.bound_slot.active_item_id:
            return (self.bound_slot.active_item_id,)
        return ()

    def has_inflight_external_wait(self) -> bool:
        """Return `True` while waiting at zero tokens on `Experimenter` or blind `Checker`."""
        return self.bound_slot is not None and self.bound_slot.is_waiting_externally_at(
            self.step_next_state
        )

    def read_draft_text(self, draft_path: Path | None) -> str:
        """Read and strip text written to a temporary step draft path if present."""
        if draft_path is None or not draft_path.is_file():
            return ""
        with suppress(OSError):
            return draft_path.read_text(encoding="utf-8").strip()
        return ""

    # ------------------------------------------------------------------
    # Prompt refresh and step-gated MCP tool mutations
    # ------------------------------------------------------------------

    def refresh_system_prompt(self, *, exploration_id: str | None = None) -> None:
        """Render `common/system.j2` + `explorer/system.j2` across active/node-pinned overlays."""
        prompt = merge_prompts(
            [
                self.workflow.render_role_prompt(
                    "common/system.j2",
                    {"role_name": self.role_name},
                    exploration_id=exploration_id,
                ),
                self.workflow.render_role_prompt(
                    "explorer/system.j2",
                    {
                        "role_name": self.role_name,
                        "member_specialty": self.specialty,
                        "mounted_skills": self.mounted_skills(),
                        **self.seat_prompt_knowledge_context(self.workflow.knowledge_base),
                    },
                    exploration_id=exploration_id,
                ),
            ]
        )
        self.update_system_prompt(prompt)

    async def complete_primary_study(
        self,
        study_mode: TargetProfileStudyMode = "cold_start",
        orthogonal_parallel_tracks: int | None = None,
        summary: str = "",
        discovered_landmarks: list[DiscoveredReferenceLandmark] | None = None,
        superseded_landmark_labels: list[str] | None = None,
        *,
        no_external_benchmarks: bool = False,
        continue_study: bool = False,
    ) -> dict[str, object]:
        """Advance or complete `STUDY_PRIMARY` while persisting `research_corpus.md`, `target_profile.md`, and `reference_landmarks.json`."""
        self.require_tool_submission("complete_primary_study")
        if not continue_study and not self.workflow.target_profile_path.is_file():
            raise ToolError(
                f"Write `{self.workflow.target_profile_path}` on disk before finishing `complete_primary_study(continue_study=False)`."
            )
        if discovered_landmarks and no_external_benchmarks:
            raise ToolError(
                "Pass either `discovered_landmarks=[...]` or `no_external_benchmarks=True`, not both."
            )
        cleaned_summary = summary.strip()
        if study_mode == "refresh_reference_ceiling":
            if continue_study and not cleaned_summary:
                raise ToolError(
                    "Record fresh external ceiling-gap findings in `summary` so `research_corpus.md` is updated."
                )
            if not continue_study:
                has_refresh_corpus = bool(cleaned_summary) or (
                    self.workflow.research_corpus_path.is_file()
                    and "(refresh_reference_ceiling)"
                    in self.workflow.research_corpus_path.read_text(
                        encoding="utf-8", errors="replace"
                    )
                )
                if not has_refresh_corpus:
                    raise ToolError(
                        "Run fresh external ceiling-gap research and record findings in `research_corpus.md` (`summary`) before settling `refresh_reference_ceiling`."
                    )
                inherited_sha = self.workflow.checkpoint.inherited_target_profile_sha256
                if inherited_sha:
                    current_sha = hashlib.sha256(
                        self.workflow.target_profile_path.read_bytes()
                    ).hexdigest()
                    if current_sha == inherited_sha:
                        raise ToolError(
                            f"Update `{self.workflow.target_profile_path}` on disk with fresh ceiling-gap mechanisms and discriminating probes rather than rubber-stamping the inherited `--reference` profile."
                        )
        if not continue_study:
            prospective_landmarks = list(read_reference_landmarks(self.workflow.session_directory))
            if superseded_landmark_labels:
                superseded_clean = {
                    lbl.strip() for lbl in superseded_landmark_labels if str(lbl).strip()
                }
                prospective_landmarks = [
                    lm
                    for lm in prospective_landmarks
                    if lm.label not in superseded_clean
                    and f"{lm.condition}/{lm.label}" not in superseded_clean
                ]
            has_landmarks_after = bool(discovered_landmarks) or bool(prospective_landmarks)
            has_open_problem_confirm = no_external_benchmarks or (
                not discovered_landmarks
                and read_no_external_benchmarks_confirmed(self.workflow.session_directory)
            )
            if not has_landmarks_after and not has_open_problem_confirm:
                raise ToolError(
                    "Calibrate structured external floors and targets via `discovered_landmarks=[...]` "
                    f"before finishing `complete_primary_study(continue_study=False)` so `{self.workflow.reference_landmarks_path}` "
                    "is persisted on disk (or pass `no_external_benchmarks=True` only on a genuinely open problem "
                    "with zero external open-source baselines, official references, or leaderboard benchmarks)."
                )
        if not self.workflow.checkpoint.network_reachability:
            self.workflow.checkpoint.network_reachability = await asyncio.to_thread(
                probe_network_reachability
            )
        landmarks_count: int | None = None
        if (
            discovered_landmarks is not None
            or superseded_landmark_labels
            or no_external_benchmarks
            or (not continue_study and not self.workflow.reference_landmarks_path.is_file())
        ):
            seed_landmarks = (
                discovered_landmarks
                if discovered_landmarks is not None
                else list(read_reference_landmarks(self.workflow.session_directory))
            )
            _, landmarks_count = persist_discovered_reference_landmarks(
                self.workflow.session_directory,
                seed_landmarks,
                superseded_landmark_labels,
                no_external_benchmarks=no_external_benchmarks,
            )
            self.workflow.request_report_refresh()
        next_round = self.workflow.checkpoint.study_rounds + 1
        self.workflow.checkpoint.study_rounds = next_round
        if cleaned_summary:
            existing_corpus = (
                self.workflow.research_corpus_path.read_text(
                    encoding="utf-8", errors="replace"
                ).strip()
                if self.workflow.research_corpus_path.is_file()
                else "# Shared Cross-Disciplinary Research Corpus"
            )
            block = f"\n\n## Study Round {next_round} ({study_mode})\n\n{cleaned_summary}\n"
            write_private_text(self.workflow.research_corpus_path, existing_corpus + block)

        if continue_study:
            if orthogonal_parallel_tracks is not None and orthogonal_parallel_tracks >= 1:
                self.workflow.checkpoint.suggested_orthogonal_tracks = int(
                    orthogonal_parallel_tracks
                )
            self.step_next_state = ExplorerStep.STUDY_PRIMARY
            self.workflow.save_checkpoint()
            out: dict[str, object] = {
                "completed_study_mode": study_mode,
                "continue_study": True,
                "study_rounds": next_round,
                "next_step": str(ExplorerStep.STUDY_PRIMARY),
                "summary": cleaned_summary,
            }
            if landmarks_count is not None:
                out["reference_landmarks_path"] = str(self.workflow.reference_landmarks_path)
                out["landmarks_recorded"] = landmarks_count
            return out

        if study_mode == "calibrate_baseline":
            self.workflow.checkpoint.target_profile_baseline_calibrated = True
        elif study_mode == "refresh_reference_ceiling":
            self.workflow.reference_profile_needs_refresh = False
            self.workflow.checkpoint.reference_profile_needs_refresh = False
            self.workflow.checkpoint.inherited_target_profile_sha256 = ""
            self.workflow.checkpoint.target_profile_baseline_calibrated = True
        elif study_mode == "restudy_impasse":
            self.workflow.checkpoint.impasse_restudy_pending = False
        self.workflow.refresh_baseline_profile_calibration()
        if orthogonal_parallel_tracks is not None and orthogonal_parallel_tracks >= 1:
            self.workflow.checkpoint.suggested_orthogonal_tracks = int(orthogonal_parallel_tracks)

        has_baseline = self.workflow.has_baseline_item()
        slot_index = self.bound_slot.slot_index if self.bound_slot is not None else None
        baseline_claimed_by_peer = self.workflow.explorers.baseline_claim_owner_slot not in (
            None,
            slot_index,
        )
        if not has_baseline and not baseline_claimed_by_peer and self.workflow.reference_sessions:
            self.step_next_state = ExplorerStep.ADOPT_REFERENCE
            if slot_index is not None:
                self.workflow.explorers.baseline_claim_owner_slot = slot_index
        elif not has_baseline and not baseline_claimed_by_peer:
            self.step_next_state = ExplorerStep.PREPARE_BASELINE
            if slot_index is not None:
                self.workflow.explorers.baseline_claim_owner_slot = slot_index
        else:
            self.step_next_state = ExplorerStep.SELECT_DIRECTION
            self.workflow.explorers.wake_all()
        self.workflow.save_checkpoint()
        settled_out: dict[str, object] = {
            "completed_study_mode": study_mode,
            "continue_study": False,
            "study_rounds": next_round,
            "next_step": str(self.step_next_state),
            "summary": cleaned_summary,
        }
        if landmarks_count is not None:
            settled_out["reference_landmarks_path"] = str(self.workflow.reference_landmarks_path)
            settled_out["landmarks_recorded"] = landmarks_count
        return settled_out

    async def request_primary_study(self, knowledge_gap: str) -> dict[str, object]:
        """Claim single-writer `STUDY_PRIMARY` from `SELECT_DIRECTION` when another slot does not hold it."""
        self.require_tool_submission("request_primary_study")
        cleaned = knowledge_gap.strip()
        if not cleaned:
            raise ToolError("`knowledge_gap` must describe what primary paper or repo to study.")
        owner = self.workflow.explorers.primary_study_owner_slot
        if self.bound_slot is not None and owner not in (None, self.bound_slot.slot_index):
            self.step_next_state = ExplorerStep.SELECT_DIRECTION
            return {
                "acquired": False,
                "owner_slot": owner,
                "next_step": str(ExplorerStep.SELECT_DIRECTION),
                "knowledge_gap": cleaned,
                "message": "Another slot already holds single-writer STUDY_PRIMARY; choose an orthogonal mechanism instead.",
            }
        if self.bound_slot is not None:
            self.workflow.explorers.primary_study_owner_slot = self.bound_slot.slot_index
            self.bound_slot.study_mode = "self_requested"
            self.bound_slot.feedback = cleaned
        self.step_next_state = ExplorerStep.STUDY_PRIMARY
        return {
            "acquired": True,
            "next_step": str(ExplorerStep.STUDY_PRIMARY),
            "knowledge_gap": cleaned,
        }

    async def report_no_viable_direction(self, reason: str) -> dict[str, object]:
        """Park this Explorer slot at 0 tokens after waking Watchdog, or route to `STUDY_PRIMARY` on deadlock."""
        self.require_tool_submission("report_no_viable_direction")
        cleaned_reason = reason.strip()
        if self.bound_slot is not None:
            # Consume a declined requested direction so queued follow-ups are not blocked behind it.
            self.bound_slot.suggested_direction = None
            next_step = self.workflow.explorers.resolve_all_parked_impasse(
                self.bound_slot,
                reason=cleaned_reason,
                member_name=self.get_full_name(),
            )
            self.step_next_state = next_step
            return {
                "parked": self.bound_slot.no_viable_direction_parked,
                "next_step": str(next_step),
                "reason": cleaned_reason,
            }
        summary_reason = " ".join(cleaned_reason.split())[:180]
        self.workflow.request_watchdog_review(
            f"explorer_reported_no_viable_direction("
            f"member={self.get_full_name()},reason={summary_reason or 'unspecified'})"
        )
        self.step_next_state = ExplorerStep.SELECT_DIRECTION
        return {
            "parked": True,
            "next_step": str(ExplorerStep.SELECT_DIRECTION),
            "reason": cleaned_reason,
        }

    async def submit_reference_adoption(
        self,
        nodes: list[ReferenceNodeSelection],
        rationale: str,
        knowledge_sessions: list[str] | None = None,
    ) -> dict[str, object]:
        """Adopt verified `--reference` frontier nodes after blind `Checker` verification."""
        self.require_tool_submission("submit_reference_adoption")
        if self.workflow.has_baseline_item():
            raise ToolError(
                "Baseline `#0` already exists; `--reference` adoption runs only on an empty pool."
            )
        try:
            submission = ReferenceAdoptionSubmission(
                nodes=nodes,
                knowledge_sessions=knowledge_sessions or [],
                rationale=rationale,
            )
            plan = await asyncio.to_thread(
                plan_reference_adoption,
                submission,
                workflow=self.workflow,
            )
        except DOMAIN_TOOL_ERRORS as error:
            raise ToolError(str(error)) from error

        plan_text = format_adoption_plan_for_review(plan)
        (
            approved,
            checker_reason,
            checker_name,
            checker_model,
        ) = await self.workflow.checker_sidecar.review_reference_adoption(self, plan_text)
        if not approved:
            raise ToolError(f"Blind Checker rejected `--reference` adoption: {checker_reason}")

        committed_ids = await asyncio.to_thread(
            commit_reference_adoption,
            plan,
            workflow=self.workflow,
            workgroup_name=self.workgroup.workgroup_name,
            explorer_name=self.agent_name,
            checker_name=checker_name,
            checker_reason=checker_reason,
            checker_model=checker_model,
        )
        self.workflow.experiments.reference_adoption_resolved = True
        if self.workflow.runbook_path.is_file():
            self.workflow.experiments.runbook_ready = True
        self.workflow.experiments.notify_queue()
        if committed_ids:
            self.workflow.checkpoint.baseline_settled = True
            if self.workflow.reference_profile_needs_refresh:
                self.workflow.checkpoint.reference_profile_needs_refresh = True
                self.workflow.checkpoint.target_profile_baseline_calibrated = False
                if self.workflow.target_profile_path.is_file():
                    self.workflow.checkpoint.inherited_target_profile_sha256 = hashlib.sha256(
                        self.workflow.target_profile_path.read_bytes()
                    ).hexdigest()
                if self.bound_slot is not None:
                    self.bound_slot.study_mode = "refresh_reference_ceiling"
                    self.workflow.explorers.primary_study_owner_slot = self.bound_slot.slot_index
                self.step_next_state = ExplorerStep.STUDY_PRIMARY
            else:
                if self.workflow.target_profile_path.is_file():
                    self.workflow.checkpoint.target_profile_baseline_calibrated = True
                self.step_next_state = ExplorerStep.SELECT_DIRECTION
            self.workflow.explorers.wake_all()
        else:
            self.step_next_state = ExplorerStep.PREPARE_BASELINE
        return {"adopted_ids": committed_ids, "checker": checker_name}

    async def submit_exploration_item(
        self,
        name: str,
        description: str,
        parent_exploration_ids: list[str] | None = None,
        code_workspace_path: str | None = None,
        required_units: int = 1,
        target_metrics: list[MetricTarget] | None = None,
        primary_parent_id: str | None = None,
        orthogonal_parallel_tracks: int | None = None,
        mechanism_family: str = "",
        external_refs: list[str] | None = None,
        supersede_queued_ids: list[str] | None = None,
        working_mode_reflection: WorkingModeReflectionInput = "",
    ) -> dict[str, object]:
        """Register `#0` baseline (`PREPARE_BASELINE`) or a new candidate `#k` (`SELECT_DIRECTION`)."""
        self.require_tool_submission("submit_exploration_item")
        slot = self.bound_slot
        assert slot is not None
        is_baseline = not self.workflow.has_baseline_item()
        chosen_parent = BASELINE_ID
        cleaned_reflection = " ".join(working_mode_reflection.split())
        if cleaned_reflection:
            slot.latest_working_mode_reflection = cleaned_reflection
        try:
            if is_baseline:
                parents: list[str] = []
            else:
                parents, chosen_parent = validate_and_select_parent_anchors(
                    self.workflow.exploration_pool,
                    parent_exploration_ids or [BASELINE_ID],
                    primary_parent_id=primary_parent_id,
                )

            base_record = self.read_draft_text(self.record_draft_path) or description.strip()
            record_md = append_working_mode_reflection_block(base_record, cleaned_reflection)
            spec_md = self.read_draft_text(self.spec_draft_path) or None
            clean_family = " ".join(mechanism_family.split())[:120]
            clean_refs = [" ".join(r.split()) for r in (external_refs or []) if str(r).strip()]
            if not is_baseline and clean_refs:
                invalid_refs = [r for r in clean_refs if not is_genuine_external_reference(r)]
                if invalid_refs:
                    raise ValueError(
                        f"`external_refs` entries {invalid_refs} look like local workspace, "
                        "session, or container paths rather than external primary sources. Pass "
                        "external URLs (`https://...`), paper IDs (`arxiv:...`, `doi:...`, "
                        "`openreview:...`), external repositories (`<org>/<repo>`, `github.com/...`), "
                        "or `SharedCache` paths under `cache/repos/...` and `cache/literature/...` "
                        "(leave `external_refs=[]` when no external source applies)."
                    )
            normalized_units = self._validate_requested_experiment_units(
                required_units,
                is_baseline=is_baseline,
                enforce_inventory_bound=(not is_baseline),
            )
            sub = ExplorationSubmission(
                name=name.strip(),
                description=description.strip(),
                parent_exploration_ids=parents,
                code_workspace_path=code_workspace_path,
                required_units=normalized_units,
                target_metrics=target_metrics or [],
                mechanism_family=clean_family,
                external_refs=clean_refs,
            )
            if not is_baseline:
                self.workflow.validate_direction_submission(sub, record_md)
        except DOMAIN_TOOL_ERRORS as error:
            raise ToolError(str(error)) from error

        validated_supersede_ids: tuple[str, ...] = ()
        if not is_baseline:
            pool_items_now = self.workflow.exploration_pool.list()
            items_by_id = {
                item_id: existing_item
                for existing_item in pool_items_now
                if (item_id := (existing_item.exploration_id or "").strip())
            }
            if supersede_queued_ids:
                validated_supersede_ids = self._validate_direction_supersede_ids(
                    supersede_queued_ids,
                    candidate_parents=parents,
                    items_by_id=items_by_id,
                )
            if is_multi_parent_synthesis(parents, items_by_id):
                self._enforce_synthesis_cadence_guard(
                    parents,
                    pool_items=pool_items_now,
                    items_by_id=items_by_id,
                    superseded_queued_ids=validated_supersede_ids,
                )

        rev = self.workflow.task.current_task
        rev_num = rev.revision_number if rev is not None else 1

        if is_baseline:
            if not code_workspace_path or not Path(code_workspace_path).expanduser().is_dir():
                raise ToolError(
                    f"Create `#0` workspace under `{self.workflow.workspaces_directory}/0-<name>` "
                    "and pass its path in `code_workspace_path`."
                )
            ws_path = Path(code_workspace_path).expanduser().resolve()
            fp = await asyncio.to_thread(compute_workspace_fingerprint, ws_path)
            has_eval = spec_md is not None or bool(sub.target_metrics)
            queues_experiment = has_eval and self.workflow.has_team_experimenter()
            initial_status = "queued_for_experiment" if queues_experiment else "exploring"
            baseline_candidate = ExplorationItem(
                exploration_id=BASELINE_ID,
                name=sub.name,
                description=sub.description,
                parent_exploration_ids=[],
                code_workspace_path=str(ws_path),
                experiment_spec=spec_md,
                required_units=sub.required_units,
                target_metrics=sub.target_metrics,
                mechanism_family=sub.mechanism_family,
                external_refs=sub.external_refs,
                status=initial_status,
                workgroup_name=self.workgroup.workgroup_name,
                explorer_name=self.agent_name,
                explorer_model=self.agent_runtime.agent_config.model,
                workflow_source=self.workflow.active_workflow_source(),
                submitted_workspace_fingerprint=fp,
            )
            try:
                self.workflow.validate_exploration_submission(
                    baseline_candidate,
                    record_markdown=record_md,
                    experiment_spec=spec_md if queues_experiment else None,
                    evaluation_mode="full" if queues_experiment else None,
                )
            except DOMAIN_TOOL_ERRORS as error:
                raise ToolError(str(error)) from error
            eid = self.workflow.exploration_pool.add(
                baseline_candidate,
                task_revision_number=rev_num,
                record_entry=record_md,
            )
            self.workflow.pin_node_workflow(eid)
            slot.active_item_id = eid
            slot.prose_fix_used = False
            slot.live_focus = None
            self.workflow.experiments.reference_adoption_resolved = True
            if queues_experiment:
                self.workflow.experiments.enqueue_experiment(eid, evaluation_mode="full")
                self.step_next_state = ExplorerStep.AWAIT_EXPERIMENT
            else:
                self.workflow.experiments.notify_queue()
                self.step_next_state = ExplorerStep.CONCLUDE_EXPLORATION
            self.workflow.explorers.wake_all()
            return {"exploration_id": eid, "status": initial_status}

        has_parent_source = (
            await asyncio.to_thread(
                resolve_parent_checkout_source,
                self.workflow.exploration_pool,
                chosen_parent,
            )
            is not None
        )
        eid = self.workflow.exploration_pool.add(
            ExplorationItem(
                name=sub.name,
                description=sub.description,
                parent_exploration_ids=parents,
                provisioned_from_parent_id=chosen_parent,
                required_units=sub.required_units,
                target_metrics=sub.target_metrics,
                mechanism_family=sub.mechanism_family,
                external_refs=sub.external_refs,
                status="exploring",
                workgroup_name=self.workgroup.workgroup_name,
                explorer_name=self.agent_name,
                explorer_model=self.agent_runtime.agent_config.model,
                workflow_source=self.workflow.active_workflow_source(),
            ),
            task_revision_number=rev_num,
            record_entry=record_md,
        )
        self._retire_superseded_queued_items(validated_supersede_ids, superseded_by_id=eid)
        target_ws = (
            Path(code_workspace_path).expanduser().resolve()
            if (code_workspace_path and Path(code_workspace_path).expanduser().is_dir())
            else (
                self.workflow.workspaces_directory / f"{eid}-{slugify_workspace_label(sub.name)}"
            ).resolve()
        )
        if not target_ws.exists() and has_parent_source:
            provisioned_ok = await asyncio.to_thread(
                provision_workspace_from_parent,
                self.workflow.exploration_pool,
                chosen_parent,
                target_ws,
            )
            if not provisioned_ok:
                target_ws.mkdir(mode=0o700, parents=True, exist_ok=True)
        elif not target_ws.exists():
            target_ws.mkdir(mode=0o700, parents=True, exist_ok=True)

        self.workflow.exploration_pool.update(
            eid,
            code_workspace_path=str(target_ws),
        )
        self.workflow.pin_node_workflow(eid)
        if orthogonal_parallel_tracks is not None and orthogonal_parallel_tracks >= 1:
            self.workflow.checkpoint.suggested_orthogonal_tracks = max(
                self.workflow.checkpoint.suggested_orthogonal_tracks,
                int(orthogonal_parallel_tracks),
            )
        slot.active_item_id = eid
        slot.continuation_parent_id = None
        slot.suggested_direction = None
        slot.prose_fix_used = False
        slot.live_focus = None
        slot.feedback = None
        self.step_next_state = ExplorerStep.IMPLEMENT_AND_PROBE
        self.workflow.explorers.wake_all(reconsider_parked=bool(validated_supersede_ids))
        return {
            "exploration_id": eid,
            "provisioned_from_parent_id": chosen_parent,
            "code_workspace_path": str(target_ws),
        }

    async def switch_primary_parent(
        self,
        exploration_id: str,
        primary_parent_id: str,
        reason: str,
        target_metrics: list[MetricTarget] | None = None,
    ) -> dict[str, object]:
        """Re-provision an `exploring` multi-parent checkout onto a different `primary_parent_id`."""
        item = self.workflow.exploration_pool.get(exploration_id.strip())
        try:
            _, chosen_primary = validate_and_select_parent_anchors(
                self.workflow.exploration_pool,
                item.parent_exploration_ids,
                primary_parent_id=primary_parent_id,
            )
        except ValueError as error:
            raise ToolError(str(error)) from error
        if not item.code_workspace_path:
            raise ToolError(f"Candidate `#{exploration_id.strip()}` has no workspace path.")
        ws = Path(item.code_workspace_path)
        replacement = await asyncio.to_thread(
            WorkspaceReplacement.prepare,
            self.workflow.exploration_pool,
            chosen_primary,
            ws,
        )
        if replacement is None:
            raise ToolError(f"Parent `#{chosen_primary}` has no reconstructible checkout.")
        updates: dict[str, Any] = {"provisioned_from_parent_id": chosen_primary}
        if target_metrics is not None:
            updates["target_metrics"] = target_metrics
        try:
            self.workflow.exploration_pool.update(exploration_id.strip(), updates)
        except DOMAIN_TOOL_ERRORS as error:
            await asyncio.to_thread(replacement.restore)
            raise ToolError(f"Failed to switch primary parent checkout: {error}") from error
        await asyncio.to_thread(replacement.discard)
        return {"switched_to": chosen_primary, "reason": reason.strip()}

    async def submit_exploration_update(
        self,
        exploration_id: str,
        *,
        has_experiment: bool = True,
        required_units: int = 1,
        evaluation_mode: EvaluationMode = "full",
        target_metrics: list[MetricTarget] | None = None,
        parent_notes: dict[str, str] | None = None,
        supersede_queued_ids: list[str] | None = None,
        parent_exploration_ids: list[str] | None = None,
        disproof_summary: str | None = None,
        mechanism_family: str | None = None,
        external_refs: list[str] | None = None,
        reusable_contributions: list[str] | None = None,
        working_mode_reflection: WorkingModeReflectionInput = "",
    ) -> dict[str, object]:
        """Complete `IMPLEMENT_AND_PROBE` by queueing for measurement, retiring on local probe disproof, or concluding."""
        self.require_tool_submission("submit_exploration_update")
        eid = exploration_id.strip()
        item = self.workflow.exploration_pool.get(eid)
        cleaned_reflection = " ".join(working_mode_reflection.split())
        if cleaned_reflection and self.bound_slot is not None:
            self.bound_slot.latest_working_mode_reflection = cleaned_reflection
        record_md = append_working_mode_reflection_block(
            self.read_draft_text(self.record_draft_path),
            cleaned_reflection,
        )
        if parent_notes:
            formatted_notes = "\n".join(
                f"- Parent `#{pid.strip().lstrip('#')}`: {note.strip()}"
                for pid, note in parent_notes.items()
                if str(pid).strip() and str(note).strip()
            )
            if formatted_notes:
                record_md = (
                    f"{record_md}\n\n### Parent Comparison Notes\n{formatted_notes}"
                    if record_md
                    else f"### Parent Comparison Notes\n{formatted_notes}"
                )
        spec_md = self.read_draft_text(self.spec_draft_path) or item.experiment_spec

        normalized_units = self._validate_requested_experiment_units(
            required_units,
            is_baseline=(eid == BASELINE_ID),
            enforce_inventory_bound=bool(has_experiment and self.workflow.has_team_experimenter()),
        )
        updates: dict[str, Any] = {"required_units": normalized_units}
        if target_metrics is not None:
            updates["target_metrics"] = target_metrics
        if mechanism_family is not None:
            updates["mechanism_family"] = " ".join(mechanism_family.split())[:120]
        if external_refs is not None:
            cleaned_update_refs = [" ".join(r.split()) for r in external_refs if str(r).strip()]
            if eid != BASELINE_ID and cleaned_update_refs:
                invalid_refs = [
                    r for r in cleaned_update_refs if not is_genuine_external_reference(r)
                ]
                if invalid_refs:
                    raise ToolError(
                        f"`external_refs` entries {invalid_refs} look like local workspace, "
                        "session, or container paths rather than external primary sources. Pass "
                        "external URLs (`https://...`), paper IDs (`arxiv:...`, `doi:...`, "
                        "`openreview:...`), external repositories (`<org>/<repo>`, `github.com/...`), "
                        "or `SharedCache` paths under `cache/repos/...` and `cache/literature/...` "
                        "(leave `external_refs=[]` when no external source applies)."
                    )
            updates["external_refs"] = cleaned_update_refs
        if reusable_contributions is not None:
            updates["reusable_contributions"] = [
                " ".join(entry.split()) for entry in reusable_contributions if str(entry).strip()
            ]
        if parent_exploration_ids is not None and eid != BASELINE_ID:
            try:
                updated_parents, _ = validate_and_select_parent_anchors(
                    self.workflow.exploration_pool,
                    parent_exploration_ids,
                )
            except ValueError as error:
                raise ToolError(str(error)) from error
            pool_items_now = self.workflow.exploration_pool.list()
            items_by_id = {
                item_id: existing_item
                for existing_item in pool_items_now
                if (item_id := (existing_item.exploration_id or "").strip())
            }
            if is_multi_parent_synthesis(updated_parents, items_by_id):
                cleaned_sup_for_update = tuple(
                    dict.fromkeys(
                        clean_id
                        for raw_sup_id in (supersede_queued_ids or ())
                        if (clean_id := str(raw_sup_id).strip().lstrip("#"))
                        and clean_id != eid
                        and clean_id != BASELINE_ID
                    )
                )
                was_already_merge = is_multi_parent_synthesis(
                    item.parent_exploration_ids,
                    items_by_id,
                )
                self._enforce_synthesis_cadence_guard(
                    updated_parents,
                    pool_items=pool_items_now,
                    items_by_id=items_by_id,
                    superseded_queued_ids=cleaned_sup_for_update,
                    exclude_exploration_id=eid,
                    check_cadence_limits=not was_already_merge,
                )
            updates["parent_exploration_ids"] = updated_parents
        if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
            updates["submitted_workspace_fingerprint"] = await asyncio.to_thread(
                compute_workspace_fingerprint,
                Path(item.code_workspace_path),
            )
        if spec_md:
            updates["experiment_spec"] = spec_md

        if not has_experiment and disproof_summary and eid != BASELINE_ID:
            reason_text = disproof_summary.strip()
            self.workflow.exploration_pool.update(
                eid,
                updates,
                record_entry=record_md or None,
            )
            updated_item = self.workflow.exploration_pool.get(eid)
            if self.bound_slot is not None:
                await self.workflow.explorers.settle_retired_candidate(
                    self.bound_slot,
                    updated_item,
                    reason=reason_text,
                )
            else:
                self.workflow.exploration_pool.update(
                    eid,
                    status="retired",
                    branch_stop_reason=reason_text,
                    analysis_summary=reason_text,
                )
                self.workflow.explorers.wake_all()
            self.step_next_state = ExplorerStep.SELECT_DIRECTION
            return {"exploration_id": eid, "status": "retired"}

        item_for_validation = (
            item.model_copy(update={"target_metrics": target_metrics})
            if target_metrics is not None
            else item
        )
        try:
            self.workflow.validate_exploration_submission(
                item_for_validation,
                record_markdown=record_md or item.description,
                experiment_spec=spec_md if has_experiment else None,
                evaluation_mode=evaluation_mode if has_experiment else None,
            )
        except ValueError as error:
            raise ToolError(str(error)) from error

        if supersede_queued_ids:
            cleaned_sup = tuple(
                dict.fromkeys(
                    clean_id
                    for raw_sup_id in supersede_queued_ids
                    if (clean_id := str(raw_sup_id).strip().lstrip("#"))
                    and clean_id != eid
                    and clean_id != BASELINE_ID
                )
            )
            self._retire_superseded_queued_items(cleaned_sup, superseded_by_id=eid)
        if has_experiment and self.workflow.has_team_experimenter():
            updates["status"] = "queued_for_experiment"
            self.workflow.exploration_pool.update(eid, updates, record_entry=record_md or None)
            self.workflow.experiments.enqueue_experiment(eid, evaluation_mode=evaluation_mode)
            self.step_next_state = ExplorerStep.AWAIT_EXPERIMENT
            return {"exploration_id": eid, "status": "queued_for_experiment"}

        self.workflow.exploration_pool.update(eid, updates, record_entry=record_md or None)
        self.step_next_state = ExplorerStep.CONCLUDE_EXPLORATION
        return {"exploration_id": eid, "status": item.status}

    async def submit_next_action(
        self,
        exploration_id: str,
        action: NextAction,
        analysis_summary: str,
        *,
        adopted_conditions: list[str] | None = None,
        publish: bool = False,
        queue_full_directly: bool = False,
        required_units: int | None = None,
        target_metrics: list[MetricTarget] | None = None,
        knowledge_note: KnowledgeNoteProposal | None = None,
        reusable_contributions: list[str] | None = None,
        orthogonal_parallel_tracks: int | None = None,
        working_mode_reflection: WorkingModeReflectionInput = "",
    ) -> dict[str, object]:
        """Complete `CONCLUDE_EXPLORATION` by advancing evaluation tier, requesting blind promotion, or retiring."""
        self.require_tool_submission("submit_next_action")
        slot = self.bound_slot
        assert slot is not None
        eid = exploration_id.strip()
        item = self.workflow.exploration_pool.get(eid)
        clean_adopted = [c.strip() for c in (adopted_conditions or []) if c.strip()]
        clean_reusable = (
            tuple(" ".join(entry.split()) for entry in reusable_contributions if str(entry).strip())
            if reusable_contributions is not None
            else None
        )
        cleaned_reflection = " ".join(working_mode_reflection.split())
        if cleaned_reflection:
            slot.latest_working_mode_reflection = cleaned_reflection
        record_md = append_working_mode_reflection_block(
            self.read_draft_text(self.record_draft_path),
            cleaned_reflection,
        )
        spec_md = self.read_draft_text(self.spec_draft_path) or item.experiment_spec

        if knowledge_note is not None:
            try:
                knowledge_note.validated_markdown()
            except DOMAIN_TOOL_ERRORS as error:
                raise ToolError(f"Invalid `knowledge_note`: {error}") from error

        try:
            self.workflow.validate_conclusion_submission(
                item,
                action=action,
                analysis_summary=analysis_summary.strip(),
                adopted_conditions=clean_adopted,
                publish=bool(publish or action == "finish"),
                conclusion_markdown=record_md or None,
            )
        except ValueError as error:
            raise ToolError(str(error)) from error

        if orthogonal_parallel_tracks is not None and orthogonal_parallel_tracks >= 1:
            self.workflow.checkpoint.suggested_orthogonal_tracks = max(
                self.workflow.checkpoint.suggested_orthogonal_tracks,
                int(orthogonal_parallel_tracks),
            )

        pre_updates: dict[str, Any] = {}
        if clean_reusable is not None:
            pre_updates["reusable_contributions"] = list(clean_reusable)
        continuing = action in ("retry_experiment", "advance_experiment") and not publish
        direct_full_queue = bool(
            continuing
            and action == "advance_experiment"
            and queue_full_directly
            and eid != BASELINE_ID
            and self.workflow.has_team_experimenter()
        )
        if direct_full_queue:
            pre_updates["required_units"] = self._validate_requested_experiment_units(
                required_units
                if required_units is not None and required_units >= 1
                else item.required_units,
                is_baseline=False,
                enforce_inventory_bound=True,
            )
            if target_metrics is not None:
                pre_updates["target_metrics"] = target_metrics
            if spec_md:
                pre_updates["experiment_spec"] = spec_md
            expected_fp = (
                item.verified_workspace_fingerprint or item.submitted_workspace_fingerprint
            )
            fingerprint = (
                await asyncio.to_thread(
                    compute_workspace_fingerprint, Path(item.code_workspace_path)
                )
                if item.code_workspace_path and Path(item.code_workspace_path).is_dir()
                else None
            )
            if not fingerprint or not expected_fp or fingerprint != expected_fp:
                raise ToolError(
                    "Direct full promotion (`queue_full_directly=True`) requires the measured "
                    "checkout to remain unchanged. Omit `queue_full_directly` to re-enter "
                    "`IMPLEMENT_AND_PROBE` and probe workspace changes before resubmitting."
                )
            pre_updates["submitted_workspace_fingerprint"] = fingerprint
            next_item = item.model_copy(update=pre_updates)
            try:
                self.workflow.validate_exploration_submission(
                    next_item,
                    record_markdown=record_md or item.description,
                    experiment_spec=spec_md,
                    evaluation_mode="full",
                )
            except ValueError as error:
                raise ToolError(str(error)) from error
            pre_updates["status"] = "queued_for_experiment"

        reset_mode: Literal["retry", "advance"] | None = (
            ("advance" if action == "advance_experiment" else "retry") if continuing else None
        )
        if pre_updates or record_md or reset_mode is not None:
            try:
                self.workflow.exploration_pool.update(
                    eid,
                    pre_updates or None,
                    reset_experiment=reset_mode,
                    record_entry=record_md or None,
                )
            except DOMAIN_TOOL_ERRORS as error:
                raise ToolError(str(error)) from error

        if direct_full_queue:
            slot.feedback = None
            self.workflow.experiments.enqueue_experiment(eid, evaluation_mode="full")
            self.step_next_state = ExplorerStep.AWAIT_EXPERIMENT
            return {
                "exploration_id": eid,
                "status": "queued_for_experiment",
                "evaluation_mode": "full",
                "next_step": "await_experiment",
            }

        if continuing:
            if (
                eid == BASELINE_ID
                and not self.workflow.checkpoint.target_profile_baseline_calibrated
            ):
                self.workflow.checkpoint.baseline_measured_profile_sha256 = None
            slot.feedback = analysis_summary.strip()
            self.step_next_state = ExplorerStep.IMPLEMENT_AND_PROBE
            return {"exploration_id": eid, "next_step": "implement_and_probe"}

        if publish or action == "finish" or eid == BASELINE_ID:
            if eid == BASELINE_ID:
                self.workflow.refresh_baseline_profile_calibration()
                latest_base = self.workflow.exploration_pool.get(BASELINE_ID)
                can_fast_promote = (
                    action != "finish"
                    and knowledge_note is None
                    and self.workflow.has_team_experimenter()
                    and bool(latest_base.experimenter_name)
                    and any(
                        m.status == "valid" and m.value is not None
                        for m in latest_base.measurements
                    )
                    and await asyncio.to_thread(
                        self.workflow.is_baseline_workspace_unmodified,
                        latest_base,
                    )
                )
                if can_fast_promote:
                    next_step = await self.workflow.explorers.fast_promote_unmodified_baseline(
                        slot,
                        latest_base,
                        analysis_summary=analysis_summary.strip(),
                        reusable_contributions=clean_reusable,
                    )
                    self.step_next_state = next_step
                    return {
                        "exploration_id": eid,
                        "status": "mature",
                        "next_step": str(next_step),
                    }
            self.workflow.exploration_pool.update(eid, status="pending_confirmation")
            slot.pending_conclusion = PendingConclusionSubmission(
                exploration_id=eid,
                action=action,
                analysis_summary=analysis_summary.strip(),
                adopted_conditions=tuple(clean_adopted),
                publish=True,
                knowledge_note=knowledge_note,
                working_mode_reflection=cleaned_reflection or slot.latest_working_mode_reflection,
                reusable_contributions=clean_reusable,
            )
            self.step_next_state = ExplorerStep.BLIND_CHECK
            return {"exploration_id": eid, "next_step": "blind_check"}

        await self.workflow.explorers.settle_retired_candidate(
            slot,
            item,
            reason=analysis_summary.strip(),
            continue_as_parent=(action == "continue_exploration"),
            reusable_contributions=clean_reusable,
        )
        retired_item = self.workflow.exploration_pool.get(eid)
        self.step_next_state = (
            ExplorerStep.STUDY_PRIMARY
            if self.workflow.explorers.should_route_slot_to_impasse_study(
                slot,
                newly_settled_item=retired_item,
            )
            else ExplorerStep.SELECT_DIRECTION
        )
        return {"exploration_id": eid, "status": "retired"}

    def _validate_direction_supersede_ids(
        self,
        raw_supersede_ids: Sequence[str] | None,
        *,
        candidate_parents: Sequence[str],
        items_by_id: Mapping[str, ExplorationItem],
    ) -> tuple[str, ...]:
        """Validate unstarted `queued_for_experiment` drafts retired on `submit_exploration_item`."""
        if not raw_supersede_ids:
            return ()
        cleaned_ids = tuple(
            dict.fromkeys(
                clean_id
                for raw_id in raw_supersede_ids
                if isinstance(raw_id, str) and (clean_id := raw_id.strip().lstrip("#"))
            )
        )
        parent_set = set(candidate_parents)
        is_merge = is_multi_parent_synthesis(candidate_parents, items_by_id)
        for sup_id in cleaned_ids:
            if sup_id == BASELINE_ID:
                raise ToolError("Baseline `#0` cannot be superseded via `supersede_queued_ids`.")
            sup_item = items_by_id.get(sup_id)
            if sup_item is None:
                raise ToolError(
                    f"`supersede_queued_ids` item `#{sup_id}` does not exist in the exploration pool."
                )
            if (
                sup_item.status != "queued_for_experiment"
                or sup_id in self.workflow.experiments.active_leases
            ):
                raise ToolError(
                    f"`supersede_queued_ids` item `#{sup_id}` has status `{sup_item.status}` "
                    "(or an active hardware lease); only unstarted `queued_for_experiment` drafts "
                    "without an active lease can be superseded."
                )
            sup_parents = {
                clean_p
                for raw_p in sup_item.parent_exploration_ids
                if isinstance(raw_p, str) and (clean_p := raw_p.strip().lstrip("#"))
            }
            if is_merge:
                if not sup_parents or not (sup_parents <= parent_set):
                    sup_txt = "+".join(f"#{p}" for p in sup_item.parent_exploration_ids) or "none"
                    cand_txt = "+".join(f"#{p}" for p in candidate_parents)
                    raise ToolError(
                        f"Multi-parent synthesis ({cand_txt}) cannot supersede queued `#{sup_id}` "
                        f"({sup_txt}) because `#{sup_id}`'s parent set is not covered by ({cand_txt})."
                    )
            elif sup_item.explorer_name != self.agent_name and sup_parents != parent_set:
                raise ToolError(
                    f"Single-parent submission cannot supersede peer queued item `#{sup_id}` "
                    f"owned by `{sup_item.explorer_name}`."
                )
        return cleaned_ids

    def _enforce_synthesis_cadence_guard(
        self,
        parents: Sequence[str],
        *,
        pool_items: Sequence[ExplorationItem],
        items_by_id: Mapping[str, ExplorationItem],
        superseded_queued_ids: Sequence[str] = (),
        exclude_exploration_id: str | None = None,
        check_cadence_limits: bool = True,
    ) -> None:
        """Enforce multi-parent subset-coverage, `<=2` concurrent merge, and `>2` non-merge spacing invariants."""
        excluded_ids = set(superseded_queued_ids)
        if exclude_exploration_id:
            excluded_ids.add(exclude_exploration_id.strip().lstrip("#"))
        filtered_items = [
            item for item in pool_items if (item.exploration_id or "").strip() not in excluded_ids
        ]
        candidate_parent_set = set(parents)
        cand_txt = "+".join(f"#{p}" for p in parents)
        for existing in filtered_items:
            existing_id = (existing.exploration_id or "").strip()
            if (
                not existing_id
                or existing_id == BASELINE_ID
                or existing.status not in (*ACTIVE_EXPLORATION_STATUSES, "mature")
            ):
                continue
            existing_parents = tuple(
                dict.fromkeys(
                    clean_p
                    for raw_p in existing.parent_exploration_ids
                    if isinstance(raw_p, str) and (clean_p := raw_p.strip().lstrip("#"))
                )
            )
            if not is_multi_parent_synthesis(existing_parents, items_by_id):
                continue
            if candidate_parent_set <= set(existing_parents):
                existing_txt = "+".join(f"#{p}" for p in existing_parents)
                raise ToolError(
                    f"Multi-parent synthesis ({cand_txt}) is already covered by `#{existing_id}` "
                    f"({existing_txt}, status=`{existing.status}`). Anchor on a single clean "
                    "`mature` trunk (or `#0`) and submit a fresh-mechanism exploration in this "
                    "same turn instead."
                )

        if not check_cadence_limits:
            return
        policy = self.workflow.effective_exploration_policy()
        max_merges = policy.max_inflight_syntheses
        min_spacing = policy.min_non_merge_nodes_between_syntheses
        cadence = summarize_synthesis_cadence(
            filtered_items,
            max_inflight_merges=max_merges,
            min_non_merge_spacing=min_spacing,
        )
        if max_merges == 0:
            raise ToolError(
                "Multi-parent synthesis is currently paused for this session "
                "(`max_inflight_syntheses=0`). Anchor on a single clean `mature` trunk (or `#0`) "
                "and submit a fresh-mechanism exploration in this same turn instead."
            )
        if cadence.active_merge_count >= max_merges:
            active_tags = ", ".join(
                f"`#{mid}` ({'+'.join('#' + p for p in mparents)}, `{mstatus}`)"
                for mid, mparents, mstatus in cadence.active_merges
            )
            raise ToolError(
                f"Search-tree synthesis cap reached: {cadence.active_merge_count}/"
                f"{max_merges} multi-parent merges are already in flight "
                f"({active_tags}). Anchor on the latest single `mature` trunk (or `#0`) and "
                "submit a fresh-mechanism exploration in this same turn instead."
            )
        if (
            min_spacing > 0
            and cadence.last_merge_id is not None
            and cadence.non_merge_nodes_since_last_merge < min_spacing
        ):
            active_clause = (
                "; active merges: "
                + ", ".join(
                    f"`#{mid}` ({'+'.join('#' + p for p in mparents)}, `{mstatus}`)"
                    for mid, mparents, mstatus in cadence.active_merges
                )
                if cadence.active_merges
                else ""
            )
            raise ToolError(
                f"Search-tree synthesis spacing requires at least {min_spacing} "
                f"non-merge exploration node(s) between consecutive multi-parent merges, but only "
                f"{cadence.non_merge_nodes_since_last_merge} non-merge node(s) have opened since "
                f"merge `#{cadence.last_merge_id}`{active_clause}. Anchor on the latest single "
                "`mature` trunk (or `#0`) and submit a fresh-mechanism exploration in this same "
                "turn instead."
            )

    def _validate_requested_experiment_units(
        self,
        requested_units: int,
        *,
        is_baseline: bool,
        enforce_inventory_bound: bool,
    ) -> int:
        """Normalize `required_units >= 1` and reject requests exceeding total logical evaluation units."""
        normalized = max(1, int(requested_units))
        if not self.workflow.has_team_experimenter():
            return normalized
        unit_inventory = dict(self.workflow.experiments.resource_units)
        total_units = len(unit_inventory)
        rev = self.workflow.task.current_task
        has_explicit_revision_units = bool(
            rev is not None and rev.task_submission.constraints.resources.experiment_resources.units
        )
        inventory_settled = (
            self.workflow.experiments.runbook_ready
            or has_explicit_revision_units
            or list(unit_inventory) != ["default"]
        )
        if (
            (enforce_inventory_bound or inventory_settled)
            and (not is_baseline or inventory_settled)
            and total_units >= 1
            and normalized > total_units
        ):
            raise ToolError(
                f"`required_units={normalized}` exceeds this session's total logical evaluation "
                f"units (`total_units={total_units}`, configured `experiment_resources.units`: "
                f"{unit_inventory}). Each logical unit represents an assignable evaluation slot "
                "(which may already bundle multiple accelerators or hosts); pass `required_units` "
                f"between 1 and {total_units}."
            )
        return normalized

    def _retire_superseded_queued_items(
        self,
        supersede_ids: Sequence[str],
        *,
        superseded_by_id: str,
    ) -> None:
        """Retire unstarted, unleased `queued_for_experiment` items superseded by `#superseded_by_id`."""
        for sup_id in supersede_ids:
            if not sup_id or sup_id in (superseded_by_id, BASELINE_ID):
                continue
            with suppress(FileNotFoundError):
                sup_item = self.workflow.exploration_pool.get(sup_id)
                if (
                    sup_item.status == "queued_for_experiment"
                    and sup_id not in self.workflow.experiments.active_leases
                ):
                    self.workflow.experiments.return_queued_item(
                        sup_id,
                        reason=f"Superseded by #{superseded_by_id}",
                        retire=True,
                    )


class ExperimenterAgent(BaseAgent):
    """Execution-host environment and isolated benchmark measurement owner."""

    role_name = "Experimenter"
    activity_kind = "measuring"

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: TaskDefaultWorkflow,
    ) -> None:
        self.workflow = workflow
        self.claimed_in_turn: set[str] = set()
        self.settled_in_turn: set[str] = set()
        self.tracked_in_turn: set[str] = set()
        self.completed_infra_ready: bool | None = None
        self.run_turn_started_monotonic: float | None = None

        tools = [
            register_agent_tool(self.complete_environment_study),
            register_agent_tool(self.list_experiments),
            register_agent_tool(self.claim_experiment),
            register_agent_tool(self.release_experiment_units),
            register_agent_tool(self.set_experiment_capacity),
            register_agent_tool(self.track_experiment),
            register_agent_tool(self.release_interrupted_lease),
            register_agent_tool(self.return_queued_experiment),
            register_agent_tool(self.submit_experiment_report),
            register_agent_tool(self.record_baseline_reference_measurements),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.refresh_system_prompt()

    # ------------------------------------------------------------------
    # Read-only queries
    # ------------------------------------------------------------------

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Expose leased node IDs owned by this Experimenter for `agent_states.json` and usage attribution."""
        return tuple(
            eid
            for eid, lease in self.workflow.experiments.active_leases.items()
            if lease.owner == self.agent_name
        )

    def has_inflight_external_wait(self) -> bool:
        """Return `True` while holding active hardware leases or waiting on busy capacity for queued runs."""
        table = self.workflow.experiments
        if any(lease.owner == self.agent_name for lease in table.active_leases.values()):
            return True
        return bool(table.fifo_queue and table.active_leases)

    def handoff_state_lines(self) -> tuple[str, ...]:
        """Surface active persisted hardware leases, live PIDs, free units, and queued items across rotations."""
        table = self.workflow.experiments
        owned = [
            (eid, lease)
            for eid, lease in table.active_leases.items()
            if lease.owner == self.agent_name
        ]
        lines = [
            f"- Experimenter `{self.agent_name}`: owned_leases={len(owned)}, "
            f"free_units={table.free_units()}, queued_items={list(table.fifo_queue)}"
        ]
        for eid, lease in owned:
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(eid)
                item_dir = self.workflow.exploration_pool.item_directory(eid, item.name)
                extra_flags = ""
                if lease.interrupted:
                    extra_flags += ", interrupted=True"
                if lease.cleanup_command:
                    extra_flags += f", cleanup_command={lease.cleanup_command!r}"
                if lease.last_cleanup_status:
                    extra_flags += f", last_cleanup_status={lease.last_cleanup_status!r}"
                lines.append(
                    f"- Active lease `#{eid}` (`{item.name}`): units={list(lease.units)}, "
                    f"mode=`{lease.evaluation_mode}`, pid={lease.pid}{extra_flags}, "
                    f"estimated_seconds={lease.estimated_seconds}, note={lease.note!r}, "
                    f"artifacts=`{item_dir / 'artifacts'}`, report_json=`{item_dir / EXPERIMENT_REPORT_FILENAME}`"
                )
        return tuple(lines)

    def on_inbox_message(self, *, sender: BaseAgent | None) -> None:
        """Wake `ExperimentLeaseTable` and re-arm idle infra iteration when an inbox or steer notice arrives."""
        _ = sender
        self.workflow.experiments.mark_proactive_infra_dirty()

    async def list_experiments(self) -> dict[str, object]:
        """List free hardware units, queued candidate items, and active runs owned by this Experimenter."""
        return self.workflow.experiments.snapshot_status_for_agent(self.agent_name)

    # ------------------------------------------------------------------
    # Prompt refresh and MCP tool mutations
    # ------------------------------------------------------------------

    def refresh_system_prompt(self) -> None:
        """Render `common/system.j2` + `experimenter/system.j2`."""
        role_context = {"role_name": self.role_name}
        prompt = merge_prompts(
            [
                self.workflow.render_role_prompt("common/system.j2", role_context),
                self.workflow.render_role_prompt(
                    "experimenter/system.j2",
                    {
                        **role_context,
                        "member_specialty": self.specialty,
                        "mounted_skills": self.mounted_skills(),
                        **self.seat_prompt_knowledge_context(self.workflow.knowledge_base),
                    },
                ),
            ]
        )
        self.update_system_prompt(prompt)

    async def complete_environment_study(
        self,
        resource_units: dict[str, str] | None = None,
        summary: str = "",
        *,
        infra_ready: bool | None = None,
    ) -> dict[str, object]:
        """Complete `STUDY_ENVIRONMENT` after writing `shared/experiment_runbook.md`.

        Pass `infra_ready=False` during idle `proactive_frontier_infra` turns whenever any
        applicable evaluation-acceleration or diagnostic item (`#0` fast-screen reference
        baselines, mounted diagnostic outputs such as `shared/findings.json`, resident warm-reuse
        or live-reload harnesses, or fast component/stage replay fixtures) remains unverified on
        disk; pass `infra_ready=True` only once every applicable checklist artifact exists on disk
        for the current frontier.
        """
        self.require_tool_submission("complete_environment_study")
        if not self.workflow.runbook_path.is_file():
            raise ToolError(
                f"Write `{self.workflow.runbook_path}` on disk before calling `complete_environment_study`."
            )
        if resource_units is not None:
            try:
                self.workflow.experiments.update_resource_units(resource_units)
            except ValueError as error:
                raise ToolError(str(error)) from error
        self.completed_infra_ready = None if infra_ready is None else bool(infra_ready)
        self.workflow.experiments.runbook_ready = True
        self.workflow.explorers.wake_all()
        self.workflow.save_checkpoint()
        return {
            "runbook_ready": True,
            "infra_ready": bool(self.completed_infra_ready),
            "units": list(self.workflow.experiments.resource_units),
            "summary": summary.strip(),
        }

    async def set_experiment_capacity(
        self,
        resource_units: dict[str, str],
        reason: str = "",
    ) -> dict[str, object]:
        """Update live assignable `experiment_resources.units` discovered on execution hosts."""
        try:
            self.workflow.experiments.update_resource_units(resource_units)
        except ValueError as error:
            raise ToolError(str(error)) from error
        if self.workflow.runbook_path.is_file():
            self.workflow.experiments.runbook_ready = True
        return {"units": list(self.workflow.experiments.resource_units), "reason": reason.strip()}

    async def claim_experiment(
        self,
        exploration_id: str | None = None,
        exploration_ids: list[str] | None = None,
        resource_ids: list[str] | None = None,
        reason: str = "",
    ) -> dict[str, object]:
        """Claim one or a batch (`exploration_ids=[...]`) of queued nodes onto free or co-leased hardware units without ending the turn."""
        calls = self.active_step_calls
        if calls is None or calls.expected.step not in (
            ExperimenterStep.RUN_EXPERIMENT,
            ExperimenterStep.CHECK_EXPERIMENTS,
        ):
            raise ToolError(
                "`claim_experiment` is only available during active experiment measurement turns; "
                "finish this environment or maintenance turn first and claim queued runs on the "
                "next measurement turn."
            )
        targets: list[str] = []
        if exploration_id and exploration_id.strip():
            clean_single = exploration_id.strip().lstrip("#")
            if clean_single:
                targets.append(clean_single)
        for raw_id in exploration_ids or ():
            clean_id = str(raw_id).strip().lstrip("#")
            if clean_id and clean_id not in targets:
                targets.append(clean_id)
        if not targets:
            raise ToolError(
                "Pass `exploration_id` or non-empty `exploration_ids=[...]` to `claim_experiment`."
            )

        experiments = self.workflow.experiments
        first_needed = 1
        with suppress(FileNotFoundError):
            first_item = self.workflow.exploration_pool.get(targets[0])
            first_needed = max(
                1,
                min(int(first_item.required_units or 1), max(1, len(experiments.resource_units))),
            )
        fair_allowance, ready_peer_groups, _ = experiments.recommended_batch_claim_limit(
            owner=self.agent_name,
            first_item_units=first_needed,
        )

        leases = []
        already_claimed_by_peer: list[str] = []
        deferred_for_idle_peers: list[str] = []
        hard_errors: list[str] = []
        newly_claimed_count = 0

        for target_eid in targets:
            existing_lease = experiments.active_leases.get(target_eid)
            if existing_lease is not None and existing_lease.owner == self.agent_name:
                if not resource_ids:
                    self.claimed_in_turn.add(existing_lease.item_id)
                    leases.append(existing_lease)
                    continue
            elif existing_lease is not None and existing_lease.owner:
                already_claimed_by_peer.append(target_eid)
                continue

            if (
                resource_ids is None
                and ready_peer_groups > 0
                and newly_claimed_count >= fair_allowance
            ):
                deferred_for_idle_peers.append(target_eid)
                continue

            try:
                lease = experiments.claim_units(
                    target_eid,
                    owner=self.agent_name,
                    resource_ids=resource_ids,
                    note=reason.strip(),
                    experimenter_model=self.agent_runtime.agent_config.model,
                )
            except ValueError as error:
                err_msg = str(error)
                if "already leased by" in err_msg or "not `queued_for_experiment`" in err_msg:
                    already_claimed_by_peer.append(target_eid)
                    continue
                hard_errors.append(err_msg)
                break
            self.claimed_in_turn.add(lease.item_id)
            leases.append(lease)
            newly_claimed_count += 1

        if leases:
            self.workflow.save_checkpoint()
            payload: dict[str, object] = {
                "claimed": leases[0].item_id,
                "claimed_ids": [lease.item_id for lease in leases],
                "leased_units": list(leases[0].units),
                "leases": {lease.item_id: list(lease.units) for lease in leases},
            }
            if already_claimed_by_peer:
                payload["already_claimed_by_peer"] = already_claimed_by_peer
            if deferred_for_idle_peers:
                payload["deferred_for_idle_peers"] = deferred_for_idle_peers
            return payload

        owned_now = [
            eid
            for eid, active_lease in experiments.active_leases.items()
            if active_lease.owner == self.agent_name
        ]
        if deferred_for_idle_peers and owned_now:
            return {
                "claimed": None,
                "claimed_ids": [],
                "leases": {},
                "deferred_for_idle_peers": deferred_for_idle_peers,
                "active_owned_leases": owned_now,
            }
        if already_claimed_by_peer and not hard_errors:
            remaining_queued = [
                qid
                for qid in experiments._ordered_queued_ids(exclude_deferred=True)
                if qid not in already_claimed_by_peer
            ]
            if not remaining_queued and not owned_now:
                return {
                    "claimed": None,
                    "claimed_ids": [],
                    "leases": {},
                    "already_claimed_by_peer": already_claimed_by_peer,
                    "queue_drained_by_peer": True,
                }
            if owned_now and not remaining_queued:
                return {
                    "claimed": None,
                    "claimed_ids": [],
                    "leases": {},
                    "already_claimed_by_peer": already_claimed_by_peer,
                    "active_owned_leases": owned_now,
                }
            raise ToolError(
                f"Candidate(s) {already_claimed_by_peer} were just claimed by a peer Experimenter; "
                f"remaining queued candidate(s) available to claim now: {remaining_queued}."
            )
        raise ToolError(
            hard_errors[0] if hard_errors else "No eligible queued candidate could be claimed."
        )

    async def release_experiment_units(
        self,
        exploration_id: str,
    ) -> dict[str, object]:
        """Free `exploration_id`'s leased hardware units mid-turn when batching multiple runs before final report submission."""
        try:
            freed = self.workflow.experiments.finish_hardware_run_and_release_units(
                exploration_id,
                owner=self.agent_name,
            )
        except ValueError as error:
            raise ToolError(str(error)) from error
        self.workflow.save_checkpoint()
        return {
            "exploration_id": exploration_id.strip(),
            "released_units": freed,
        }

    async def track_experiment(
        self,
        exploration_id: str,
        state: Literal["running", "waiting_for_capacity"] = "running",
        experiment_commands: list[str] | None = None,
        estimated_seconds: int | None = None,
        note: str = "",
        pid: int | None = None,
        cleanup_command: str = "",
        required_units: int | None = None,
        check_after_seconds: float | None = None,
    ) -> dict[str, object]:
        """Track a detached background run (with optional remote/cloud `cleanup_command`) or defer awaiting capacity."""
        self.require_tool_submission("track_experiment", allow_multiple=True)
        eid = exploration_id.strip()
        if state == "waiting_for_capacity":
            if required_units is not None and required_units >= 1:
                self.workflow.exploration_pool.update(eid, required_units=int(required_units))
            if eid in self.workflow.experiments.active_leases:
                cleaned_ok, cleanup_detail = await teardown_experiment_lease(
                    self.workflow.experiments,
                    eid,
                    reason=f"Deferred waiting_for_capacity ({self.agent_name})",
                    requeue=True,
                    deferred=True,
                )
                if not cleaned_ok:
                    raise ToolError(
                        f"Could not free active lease on `#{eid}` ({cleanup_detail}); "
                        "verify process termination and call `release_interrupted_lease`."
                    )
            else:
                self.workflow.experiments.release_item_lease(eid, requeue=True, deferred=True)
            self.tracked_in_turn.add(eid)
            self.workflow.save_checkpoint()
            return {"exploration_id": eid, "state": "waiting_for_capacity"}

        item = self.workflow.exploration_pool.get(eid)
        if item.status not in ("queued_for_experiment", "experimenting"):
            raise ToolError(
                f"Item `#{eid}` is `{item.status}`, not active; verify host cleanup and call "
                "`release_interrupted_lease` to free its leased units."
            )

        lease = self.workflow.experiments.active_leases.get(eid)
        prospective_units = (
            list(lease.units)
            if lease is not None
            else self.workflow.experiments.free_units()[: max(1, item.required_units)]
        )
        effective_commands = (
            tuple(experiment_commands)
            if experiment_commands
            else (lease.experiment_commands if lease is not None else ())
        )
        effective_cleanup = cleanup_command.strip() or (
            lease.cleanup_command if lease is not None else ""
        )
        remote_units = find_units_requiring_cleanup_command(
            prospective_units,
            lease.unit_descriptions
            if lease is not None
            else self.workflow.experiments.resource_units,
            experiment_commands=effective_commands,
        )
        if remote_units and not effective_cleanup:
            raise ToolError(
                f"Remote or unidentified unit(s) {remote_units} require a non-empty "
                "`cleanup_command` in `track_experiment` (for example `colab-pool -a <acct> "
                "stop -s <job>` or `ssh <host> 'kill -TERM -<pgid>'`) so interrupted, "
                "invalidated, or paused runs tear down remote compute cleanly."
            )

        live_pool_updates: dict[str, object] = {}
        if item.status == "queued_for_experiment" and lease is not None:
            live_pool_updates.update(
                status="experimenting",
                experimenter_name=self.agent_name,
                experimenter_model=self.agent_runtime.agent_config.model,
            )
        if lease is None:
            try:
                lease = self.workflow.experiments.claim_units(
                    eid,
                    owner=self.agent_name,
                    resource_ids=None,
                    note=note.strip(),
                    experimenter_model=self.agent_runtime.agent_config.model,
                )
            except ValueError as error:
                raise ToolError(str(error)) from error
        lease.owner = self.agent_name
        lease.pid = pid
        lease.note = note.strip()
        if cleanup_command.strip():
            lease.cleanup_command = cleanup_command.strip()
        lease.interrupted = False
        lease.last_cleanup_status = ""
        if experiment_commands:
            cleaned_cmds = [cmd.strip() for cmd in experiment_commands if str(cmd).strip()]
            if cleaned_cmds:
                lease.experiment_commands = tuple(cleaned_cmds)
                live_pool_updates["experiment_commands"] = cleaned_cmds
        if estimated_seconds is not None:
            lease.estimated_seconds = int(estimated_seconds)
            live_pool_updates["estimated_seconds"] = int(estimated_seconds)
        if live_pool_updates:
            self.workflow.exploration_pool.update(eid, live_pool_updates)
        lease.check_after_seconds = max(1.0, float(check_after_seconds or 10.0))
        lease.due_at_monotonic = time.monotonic() + lease.check_after_seconds
        self.tracked_in_turn.add(eid)
        self.workflow.save_checkpoint()
        return {
            "exploration_id": eid,
            "state": "running",
            "leased_units": list(lease.units),
            "cleanup_command": lease.cleanup_command,
        }

    async def release_interrupted_lease(
        self,
        exploration_id: str,
        verification_note: str,
        *,
        disposition: InterruptedLeaseDisposition = "requeue",
        run_cleanup_command: bool = True,
    ) -> dict[str, object]:
        """Verify local/remote process termination and release an interrupted hardware lease directly."""
        self.require_tool_submission("release_interrupted_lease", allow_multiple=True)
        eid = exploration_id.strip()
        try:
            result = await verify_and_release_interrupted_lease(
                self.workflow.experiments,
                eid,
                experimenter_name=self.agent_name,
                verification_note=verification_note,
                disposition=disposition,
                run_cleanup_command=run_cleanup_command,
            )
        except ValueError as error:
            raise ToolError(str(error)) from error
        self.settled_in_turn.add(eid)
        return result

    async def return_queued_experiment(
        self,
        exploration_id: str,
        reason: str,
        *,
        disposition: Literal["bounce", "retire", "supersede", "defer"] = "bounce",
        retire: bool = False,
        resources_released: bool = True,
    ) -> dict[str, object]:
        """Bounce a pre-launch build fault back to `Explorer`, or retire/defer a redundant queued item."""
        self.require_tool_submission("return_queued_experiment", allow_multiple=True)
        if not resources_released:
            raise ToolError(
                "Terminate item processes and set `resources_released=True` before returning an experiment."
            )
        eid = exploration_id.strip()
        if eid == BASELINE_ID and (retire or disposition in ("retire", "supersede")):
            raise ToolError("Baseline `#0` cannot be retired by `return_queued_experiment`.")
        should_retire = retire or disposition in ("retire", "supersede")
        cleaned_reason = reason.strip()
        if eid in self.workflow.experiments.active_leases:
            if disposition == "defer":
                cleaned_ok, cleanup_detail = await teardown_experiment_lease(
                    self.workflow.experiments,
                    eid,
                    reason=f"Deferred by {self.agent_name}: {cleaned_reason}",
                    requeue=True,
                    deferred=True,
                    owner_confirmed_released=resources_released,
                )
            else:
                cleaned_ok, cleanup_detail = await teardown_experiment_lease(
                    self.workflow.experiments,
                    eid,
                    reason=cleaned_reason,
                    retire_reason=cleaned_reason if should_retire else None,
                    bounce_reason=(
                        None if should_retire else f"Bounced before measurement: {cleaned_reason}"
                    ),
                    owner_confirmed_released=resources_released,
                )
            self.settled_in_turn.add(eid)
            self.workflow.save_checkpoint()
            self.workflow.explorers.wake_all()
            if not cleaned_ok:
                return {
                    "exploration_id": eid,
                    "disposition": disposition,
                    "lease_cleanup_pending": cleanup_detail,
                }
            return {"exploration_id": eid, "disposition": disposition}

        if disposition == "defer":
            self.workflow.experiments.release_item_lease(eid, requeue=True, deferred=True)
        else:
            self.workflow.experiments.return_queued_item(
                eid,
                reason=cleaned_reason,
                retire=should_retire,
            )
        self.settled_in_turn.add(eid)
        self.workflow.save_checkpoint()
        self.workflow.explorers.wake_all()
        return {"exploration_id": eid, "disposition": disposition}

    async def submit_experiment_report(self, exploration_id: str) -> dict[str, object]:
        """Validate `experiment_report.json` (plus optional `experiment_report.md`), persist metrics, and free units."""
        self.require_tool_submission("submit_experiment_report", allow_multiple=True)
        eid = exploration_id.strip()
        try:
            report = await self.workflow.experiments.publish_report_from_disk_async(
                eid,
                experimenter_name=self.agent_name,
                experimenter_model=self.agent_runtime.agent_config.model,
                fallback_started_monotonic=self.run_turn_started_monotonic,
            )
        except DOMAIN_TOOL_ERRORS as error:
            raise ToolError(str(error)) from error
        self.settled_in_turn.add(eid)
        self.workflow.save_checkpoint()
        self.workflow.explorers.wake_all()
        return {
            "exploration_id": eid,
            "measurements_recorded": len(report.measurements),
        }

    async def record_baseline_reference_measurements(
        self,
        measurements: list[ExperimentMetricResult],
        summary: str = "",
        experiment_commands: list[str] | None = None,
    ) -> dict[str, object]:
        """Incrementally record or update `status='reference'` fast-screen baselines on `#0` without altering `#0.status` or `valid` metrics."""
        try:
            recorded_count, conditions = await asyncio.to_thread(
                self.workflow.experiments.record_baseline_reference_measurements,
                measurements,
                summary=summary,
                experiment_commands=experiment_commands or (),
                experimenter_name=self.agent_name,
                experimenter_model=self.agent_runtime.agent_config.model,
            )
        except DOMAIN_TOOL_ERRORS as error:
            raise ToolError(str(error)) from error
        self.workflow.explorers.wake_all()
        return {
            "exploration_id": BASELINE_ID,
            "reference_measurements_recorded": recorded_count,
            "conditions": conditions,
        }


# ------------------------------------------------------------------
# Shared team-messaging and filesystem slug helpers
# ------------------------------------------------------------------


def append_working_mode_reflection_block(record_markdown: str, reflection: str) -> str:
    """Append a structured reference-frame and working-mode reflection block to `record_markdown`."""
    cleaned = reflection.strip()
    base = record_markdown.strip()
    if not cleaned:
        return base
    if REFLECTION_SECTION_HEADING in base or cleaned in base:
        return base
    block = f"{REFLECTION_SECTION_HEADING}\n{cleaned}"
    return f"{base}\n\n{block}" if base else block


def persist_discovered_reference_landmarks(
    session_directory: Path,
    landmarks: Sequence[DiscoveredReferenceLandmark | ReferenceLandmark] | None,
    superseded_labels: Sequence[str] | None = None,
    *,
    no_external_benchmarks: bool | None = None,
) -> tuple[Path, int]:
    """Atomically merge and persist `STUDY_PRIMARY` landmarks via single-owner `write_discovered_landmarks`."""
    normalized: list[ReferenceLandmark | dict[str, object]] = [
        item if isinstance(item, ReferenceLandmark) else item.model_dump(mode="json")
        for item in (landmarks or ())
    ]
    target_path = write_discovered_landmarks(
        session_directory,
        normalized,
        tuple(superseded_labels or ()),
        no_external_benchmarks=no_external_benchmarks,
    )
    return target_path, len(read_reference_landmarks(session_directory))


def slugify_workspace_label(name: str) -> str:
    """Convert an exploration `name` into a clean filesystem directory suffix."""
    chars = [ch if ch.isalnum() else "-" for ch in name.strip()]
    collapsed = "-".join(part for part in "".join(chars).split("-") if part)
    return (collapsed[:48] or "node").strip("-")

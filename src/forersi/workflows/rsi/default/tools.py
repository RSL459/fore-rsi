# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Role agents, schemas, and step-gated MCP tools for Workflow-layer `RsiDefaultWorkflow`."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import subprocess
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig, WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.sessions.manager import find_terminal_session, stop_workflow_and_terminal
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import merge_prompts
from forersi.utils.text import contains_cjk
from forersi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from forersi.workflow_runtimes.experiment_report import ExperimentMetricResult, MetricTarget
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
    ExplorationSubmission,
    validate_and_select_parent_anchors,
)
from forersi.workflow_runtimes.hygiene import check_workflow_hygiene
from forersi.workflow_runtimes.lead_checker_workflow import (
    steer_lead_member_tool,
    submit_lead_checker_task,
)
from forersi.workflow_runtimes.loader import (
    copy_workflow_tree,
    discover_builtin_workflows,
    load_workflow_class,
    load_workflow_class_from_directory,
)
from forersi.workflow_runtimes.oversight_spend import write_parent_outer_session_pointer
from forersi.workflow_runtimes.session_monitor import (
    derive_session_checkin_horizon_seconds,
    filter_non_report_primary_paths,
    resolve_monitored_session_target,
)
from forersi.workflow_runtimes.task import (
    AgentAllocation,
    AgentTeam,
    Task,
    write_discovered_landmarks,
)
from forersi.workflow_runtimes.task_pool_workflow import (
    BaseCoordinatorAgent,
    SubmissionFileInput,
    TaskSubmissionInput,
    resolve_coordinator_task_submission,
    resume_pool_workflow,
    stop_pool_workflow,
)
from forersi.workflow_runtimes.telemetry_header import (
    collect_session_telemetry_metrics,
    summarize_full_evaluation_durations,
)
from forersi.workflow_runtimes.types import RequiredText
from forersi.workflow_runtimes.workflow_check import verify_workflow_contracts
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflows.principles import PRINCIPLES_DIR, resolve_principle_paths
from forersi.workflows.sidecar.watchdog.watchdog_loop import WATCHDOG_CAUSAL_RESET_FILENAME
from forersi.workflows.task.default.workflow import find_hot_switch_incompatible_overrides

from .checkpoint import DEFAULT_OUTER_WAKE_EVENTS, MIN_OUTER_WAKE_EVENTS, FirstLapHypothesis

if TYPE_CHECKING:
    from .workflow import RsiDefaultWorkflow

type SupervisionAction = Literal["observe", "retire_candidate", "promote_candidate", "finish"]
type WorkflowDeploymentMode = Literal[
    "hot_switch",
    "resume_reload",
    "clean_relaunch",
    "ready_for_promotion",
    "retire_falsified",
]
type RsiRejectionKind = Literal["none", "premise_or_bloat", "local_defect"]

__all__ = [
    "CheckerAgent",
    "CoordinatorAgent",
    "EvidenceAndDynamicsReview",
    "RsiRejectionKind",
    "SupervisionAction",
    "SupervisionTurnDecision",
    "SupervisorAgent",
    "UpstreamHostGap",
    "WorkflowCheckDecision",
    "WorkflowCodeAndCraftAudit",
    "WorkflowDeploymentMode",
    "derive_inner_verification_horizon_seconds",
    "read_inner_full_evaluation_summary",
    "scaffold_overlay_workflow_directory",
    "stop_accidental_recursive_session",
    "supervisor_principle_file_paths",
    "validate_candidate_workflow_directory",
    "validate_non_recursive_inner_session",
]

RUNTIME_METADATA_ONLY_FILENAMES: frozenset[str] = frozenset(
    {
        "active_workflow.json",
        "agent_states.json",
        "checkpoint.json",
        "subworkflows.json",
        "usage.json",
        "workflow.json",
    }
)


# ------------------------------------------------------------------
# Structured supervision and 2-pass blind-review Pydantic schemas
# ------------------------------------------------------------------


class UpstreamHostGap(BaseModel):
    """Verified host read-only layer limitation recorded into `shared/upstream_graduation.md`."""

    model_config = ConfigDict(extra="forbid")

    host_file_line: RequiredText
    evidence_path: RequiredText
    summary: RequiredText


class EvidenceAndDynamicsReview(BaseModel):
    """Step-1 primary evidence inspection, 1-step wave observation, or single-mechanism evolution scope."""

    model_config = ConfigDict(extra="forbid")

    inspected_files: list[str] = Field(default_factory=list)
    reanchored_principles_and_raw_evidence: str = ""
    corruption_self_and_inner_audit: RequiredText = Field(
        description=(
            "Honest self-and-inner check: whether you read complete inner business modules, "
            "`shared/` primary files, and raw `artifacts/` directly, whether any active "
            "`.workflow-switch` candidate genuinely reduced external-floor/target gaps in budget, "
            "and how inner workers, `Watchdog`, and `Checker` performed."
        ),
    )
    evaluation_complete_and_accurate: bool = True
    inaccurate_node_ids: list[str] = Field(default_factory=list)
    prior_workflow_effect: RequiredText
    dynamics_and_imbalance_diagnosis: RequiredText = "Healthy inner dynamics."
    discovered_issues: list[str] = Field(default_factory=list)
    upstream_host_gaps: list[UpstreamHostGap] = Field(default_factory=list)
    requires_workflow_change: bool
    ready_to_settle_candidate_or_finish: bool = False
    is_structural_change: bool = False
    target_bottleneck_summary: str | None = None
    superseded_rules_or_shims_to_delete: list[str] = Field(default_factory=list)
    next_check_after_seconds: int = Field(default=1800, ge=10)
    wake_after_inner_events: int = Field(
        default=DEFAULT_OUTER_WAKE_EVENTS,
        ge=MIN_OUTER_WAKE_EVENTS,
    )


class SupervisionTurnDecision(BaseModel):
    """Step-2 workflow evolution staging, live `.workflow-switch`, or turn settlement decision."""

    model_config = ConfigDict(extra="forbid")

    action: SupervisionAction
    report_path: str | None = None
    deployment_mode: WorkflowDeploymentMode | None = None
    deployed_inner_session: str | None = None
    changed_files: list[str] = Field(default_factory=list)
    verification_commands: list[str] = Field(default_factory=list)
    inspected_candidate_modules: list[str] = Field(default_factory=list)
    next_check_after_seconds: int = Field(default=1800, ge=10)
    wake_after_inner_events: int = Field(
        default=DEFAULT_OUTER_WAKE_EVENTS,
        ge=MIN_OUTER_WAKE_EVENTS,
    )
    first_lap_hypothesis: FirstLapHypothesis | None = None
    active_inner_session: str | None = None
    observing_candidate_id: str | None = None
    candidate_id: str | None = None
    analysis_summary: str | None = Field(
        default=None,
        description=(
            "Concise summary of unmet user targets from `shared/operator_intent.md`, verified "
            "inner/workflow findings versus open gaps, applied principles, and anti-corruption check."
        ),
    )
    experiment_summary: str | None = None
    measurements: list[ExperimentMetricResult] = Field(default_factory=list)
    confirmed_stop_condition: str | None = None
    finalize_session: bool = False
    continue_immediately: bool = False


class WorkflowCodeAndCraftAudit(BaseModel):
    """Pass-1 blind check of candidate workflow diff ledger, delta-only layout, and task-agnostic craft."""

    model_config = ConfigDict(extra="forbid")

    inspected_candidate_files: list[str] = Field(min_length=1)
    verification_commands_run: list[str] = Field(min_length=1)
    blank_slate_and_three_way_split_clean: bool
    optimization_task_agnostic_and_craft_clean: bool
    code_and_prompt_findings: RequiredText
    code_and_prompt_defects: list[str] = Field(default_factory=list)


class WorkflowCheckDecision(BaseModel):
    """Pass-2 inner-evidence check and final blind `Checker` verdict."""

    model_config = ConfigDict(extra="forbid")

    inspected_inner_records: list[str] = Field(default_factory=list)
    evaluation_workload_parity_verified: bool = True
    substantive_velocity_and_synthesis_verified: bool = True
    evidence_and_dynamics_defects: list[str] = Field(default_factory=list)
    approved: bool
    rejection_kind: RsiRejectionKind | None = None
    reason: RequiredText
    followup_notes: list[str] = Field(default_factory=list)
    confirmed_stop_condition: str | None = None


# ------------------------------------------------------------------
# Role agents (`CoordinatorAgent`, `SupervisorAgent`, `CheckerAgent`)
# ------------------------------------------------------------------


class CoordinatorAgent(BaseCoordinatorAgent):
    """Entry `Coordinator` for `RsiDefaultWorkflow`."""

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: RsiDefaultWorkflow,
    ) -> None:
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            coordinator_tools=(
                self.submit_task,
                self.steer_supervisor,
                self.resume_workflow,
                self.stop_workflow,
            ),
        )

    async def submit_task(
        self,
        task_submission: TaskSubmissionInput = None,
        submission_file: SubmissionFileInput = None,
        *,
        workflow: RsiDefaultWorkflow,
    ) -> dict[str, int]:
        """Submit or revise the outer Workflow-layer evolution task (`constraints.cost_budget`/`token_budget`/`time_budget` govern the combined outer + managed inner total)."""
        result = await submit_lead_checker_task(
            task_submission,
            submission_file,
            workflow=workflow,
            role_guidance="Allocate `Supervisor` and cross-family `Checker` quotas >= 1.",
        )
        workflow.sync_outer_operator_intent_to_inner()
        return result

    async def steer_supervisor(
        self,
        note: RequiredText,
        interpreted_intent: str | None = None,
        expanded_checks: list[str] | None = None,
        *,
        workflow: RsiDefaultWorkflow,
    ) -> dict[str, str]:
        """Deliver an operator directive and expanded intent checks to `Supervisor`."""
        return await steer_lead_member_tool(
            note,
            interpreted_intent=interpreted_intent,
            expanded_checks=expanded_checks,
            workflow=workflow,
        )

    async def resume_workflow(self, *, workflow: RsiDefaultWorkflow) -> dict[str, int]:
        """Resume a paused `rsi-default` session."""
        rev = await resume_pool_workflow(workflow)
        await workflow.activate_from_coordinator()
        return {"resumed_revision_number": rev.revision_number}

    async def stop_workflow(
        self,
        reason: str,
        *,
        finish_task: bool = False,
        workflow: RsiDefaultWorkflow,
    ) -> dict[str, object]:
        """Pause or conclude `rsi-default`."""
        return stop_pool_workflow(workflow, reason, finish_task=finish_task)


class SupervisorAgent(BaseAgent):
    """Workflow-layer `Supervisor` diagnosing inner runs and staging live `.workflow-switch` overlays."""

    role_name = "Supervisor"
    activity_kind = "supervising"

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: RsiDefaultWorkflow,
    ) -> None:
        self.workflow = workflow
        self.current_review: EvidenceAndDynamicsReview | None = None
        self.pending_turn_decision: SupervisionTurnDecision | None = None
        self.active_candidate_id: str | None = None
        self.awaiting_blind_check: bool = False

        tools = [
            register_agent_tool(self.prepare_managed_inner_session),
            register_agent_tool(self.attach_inner_session),
            register_agent_tool(self.submit_evidence_and_dynamics_review),
            register_agent_tool(self.create_workflow_candidate),
            register_agent_tool(self.switch_inner_workflow),
            register_agent_tool(self.replace_inner_watchdog),
            register_agent_tool(self.submit_supervision_turn),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2", {"role_name": self.role_name}),
                workflow.render_role_prompt(
                    "supervisor/system.j2",
                    {
                        "role_name": self.role_name,
                        "principle_paths": supervisor_principle_file_paths(),
                    },
                ),
            ]
        )

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Expose the active candidate workflow ID for `agent_states.json` and per-node usage."""
        return (self.active_candidate_id,) if self.active_candidate_id else ()

    def has_inflight_external_wait(self) -> bool:
        """Return `True` while waiting at zero tokens on a live running inner session or blind review."""
        return (
            self.awaiting_blind_check
            or bool(self.workflow.checkpoint.pending_closeout_due)
            or self.workflow.has_live_running_inner_session()
        )

    async def prepare_managed_inner_session(
        self,
        target_inner_session: str,
        *,
        candidate_id: str | None = None,
        inner_task_file: str | None = None,
        inner_task_submission: TaskSubmissionInput = None,
        submission_file: SubmissionFileInput = None,
    ) -> dict[str, object]:
        """Pre-stage a managed inner Task-layer session (`parent_outer_session.json`, optional `revision_1.json`, `operator_intent.md`).

        Writes a relocatable `parent_outer_session` pointer without duplicating static budget
        constants into inner `TaskConstraints`, keeping the outer `TaskRevision` as the single
        budget source of truth. When `inner_task_submission` or `submission_file` is supplied,
        publishes that complete inner `TaskSubmission` into `revision_1.json` so the inner
        `Coordinator` skips `PARSE_TASK` at zero LLM tokens. When a distinct inner `--task`
        Markdown file is used (`inner_task_file` or declared in the outer task requirements) without
        `inner_task_submission`, links `parent_outer_session.json` without pre-seeding
        `revision_1.json` so `forersi run --detach --task <inner_task.md>` parses its own task
        requirements cleanly instead of being shadowed by outer meta-supervision defaults.
        """
        outer_rev = self.workflow.task.current_task
        if outer_rev is None:
            raise ToolError("No active outer `TaskRevision` exists yet.")
        inner_dir, _ = await validate_non_recursive_inner_session(
            self.workflow,
            target_inner_session,
            require_existing_record=False,
        )
        if inner_dir.resolve() in self.workflow.reference_session_directories():
            raise ToolError(
                f"`{target_inner_session}` is a read-only `--reference` session; choose a fresh managed inner session name."
            )
        record_file = (
            WorkflowRunner.runtime_directory(inner_dir) / WorkflowConfig.SESSION_RECORD_NAME
        )
        if record_file.is_file():
            raise ToolError(
                f"Inner session `{inner_dir.name}` already has `runtime/workflow.json`; use `attach_inner_session` for an already-launched session or choose a new session name."
            )

        explicit_inner_file: Path | None = None
        if inner_task_file and inner_task_file.strip():
            raw_inner_task = Path(inner_task_file.strip()).expanduser()
            resolved_inner_task = (
                raw_inner_task.resolve()
                if raw_inner_task.is_absolute()
                else (self.workflow.session_directory / raw_inner_task).resolve()
            )
            if not resolved_inner_task.is_file():
                alt_cwd = (Path.cwd() / raw_inner_task).resolve()
                if alt_cwd.is_file():
                    resolved_inner_task = alt_cwd
                else:
                    raise ToolError(
                        f"`inner_task_file` does not exist on disk: {resolved_inner_task}"
                    )
            explicit_inner_file = resolved_inner_task

        has_explicit_submission = inner_task_submission is not None or bool(
            submission_file and submission_file.strip()
        )
        detected_inner_file = (
            explicit_inner_file
            if explicit_inner_file is not None
            else (
                None if has_explicit_submission else _detect_distinct_inner_task_file(self.workflow)
            )
        )

        inner_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        pointer_path = write_parent_outer_session_pointer(
            inner_dir,
            self.workflow.session_directory,
        )
        if self.workflow.session_skills:
            from forersi.workflow_runtimes.skills import (
                resolve_skill_specs,
                snapshot_session_skills,
            )

            with suppress(OSError, ValueError):
                outer_skill_dirs = [s.directory for s in self.workflow.session_skills]
                resolved_outer_skills = resolve_skill_specs(outer_skill_dirs)
                if resolved_outer_skills:
                    snapshot_session_skills(inner_dir, resolved_outer_skills, additive=True)
        extra_outer_kbs = [
            kb
            for kb in self.workflow.session_knowledge_bases
            if kb.slug != "rsi-default" and kb.name != "rsi-default"
        ]
        if extra_outer_kbs:
            from forersi.workflow_runtimes.knowledge import (
                resolve_knowledge_base_specs,
                snapshot_session_knowledge_bases,
            )

            with suppress(OSError, ValueError):
                resolved_outer_kbs = resolve_knowledge_base_specs(
                    [kb.directory for kb in extra_outer_kbs]
                )
                if resolved_outer_kbs:
                    snapshot_session_knowledge_bases(inner_dir, resolved_outer_kbs, additive=True)

        inner_rev_path: str | None = None
        if has_explicit_submission:
            base_sub = resolve_coordinator_task_submission(
                inner_task_submission,
                submission_file,
                session_directory=self.workflow.session_directory,
            )
            delegated_constraints = base_sub.constraints.model_copy(
                update={
                    "cost_budget": None,
                    "token_budget": None,
                    "time_budget": None,
                    "harness_budgets": {},
                }
            )
            prepared_sub = base_sub.model_copy(update={"constraints": delegated_constraints})
            inner_task = Task(inner_dir, auto_start_clock=False)
            inner_rev = inner_task.publish_task(prepared_sub)
            inner_rev_path = str(inner_rev.revision_file_path)
            if prepared_sub.reference_benchmarks:
                with suppress(OSError):
                    write_discovered_landmarks(inner_dir, prepared_sub.reference_benchmarks)
        elif detected_inner_file is None:
            outer_sub = outer_rev.task_submission
            outer_roles = outer_sub.agent_team.roles
            fallback_alloc = next(
                (list(allocs) for allocs in outer_roles.values() if allocs),
                [
                    AgentAllocation(
                        harness=canonical_harness_name(self.agent_runtime.agent_config.harness),
                        model=self.agent_runtime.agent_config.model or "gpt-5.4",
                        effort=self.agent_runtime.agent_config.effort or "medium",
                        quota=1,
                    )
                ],
            )
            inner_roles: dict[str, list[AgentAllocation]] = {
                role_name: list(outer_roles[role_name])
                for role_name in ("Explorer", "Experimenter", "Checker", "Watchdog")
                if outer_roles.get(role_name)
            }
            if "Explorer" not in inner_roles:
                inner_roles["Explorer"] = [alloc.model_copy() for alloc in fallback_alloc]
            if "Checker" not in inner_roles:
                inner_roles["Checker"] = [
                    alloc.model_copy(update={"quota": 1}) for alloc in fallback_alloc[:1]
                ]
            if (
                "Experimenter" not in inner_roles
                and outer_sub.constraints.resources.experiment_resources.units
            ):
                unit_n = max(1, len(outer_sub.constraints.resources.experiment_resources.units))
                inner_roles["Experimenter"] = [
                    alloc.model_copy(update={"quota": unit_n}) for alloc in fallback_alloc[:1]
                ]
            if "Watchdog" not in inner_roles:
                inner_roles["Watchdog"] = [
                    alloc.model_copy(update={"quota": 1}) for alloc in fallback_alloc[:1]
                ]
            base_sub = outer_sub.model_copy(
                update={
                    "agent_team": AgentTeam(
                        roles=inner_roles,
                        team_comments=list(outer_sub.agent_team.team_comments),
                        auto_compact_tokens=outer_sub.agent_team.auto_compact_tokens,
                        elastic_slots=outer_sub.agent_team.elastic_slots,
                    ),
                }
            )
            delegated_constraints = base_sub.constraints.model_copy(
                update={
                    "cost_budget": None,
                    "token_budget": None,
                    "time_budget": None,
                    "harness_budgets": {},
                }
            )
            prepared_sub = base_sub.model_copy(update={"constraints": delegated_constraints})
            inner_task = Task(inner_dir, auto_start_clock=False)
            inner_rev = inner_task.publish_task(prepared_sub)
            inner_rev_path = str(inner_rev.revision_file_path)
            if prepared_sub.reference_benchmarks:
                with suppress(OSError):
                    write_discovered_landmarks(inner_dir, prepared_sub.reference_benchmarks)

        cleaned_ref = target_inner_session.strip()
        self.workflow.register_managed_inner_session(cleaned_ref, make_active=True)
        effective_cid = (candidate_id or self.active_candidate_id or "").strip().lstrip("#")
        if effective_cid:
            self.workflow.record_candidate_inner_session(
                effective_cid,
                cleaned_ref,
                register_managed=True,
            )
        self.workflow.sync_outer_operator_intent_to_inner(inner_dir)
        self.workflow.save_checkpoint()
        return {
            "prepared_inner_session": inner_dir.name,
            "session_directory": str(inner_dir),
            "parent_outer_session_file": str(pointer_path),
            "task_intake_mode": (
                "preseeded_revision" if inner_rev_path is not None else "inner_parse_task"
            ),
            "inner_task_file": str(detected_inner_file)
            if detected_inner_file is not None
            else None,
            "revision_file": inner_rev_path,
            "operator_intent_file": str(inner_dir / "shared" / "operator_intent.md"),
            "budget_owner": str(self.workflow.session_directory),
        }

    async def attach_inner_session(
        self,
        target_inner_session: str,
        *,
        candidate_id: str | None = None,
        managed: bool = True,
    ) -> dict[str, object]:
        """Validate and bind an inner Task-layer session, stopping and rejecting recursive `rsi-default` launches."""
        inner_dir, inner_workflow_name = await validate_non_recursive_inner_session(
            self.workflow,
            target_inner_session,
            require_existing_record=True,
        )
        cleaned_ref = target_inner_session.strip()
        if managed:
            self.workflow.register_managed_inner_session(cleaned_ref, make_active=True)
        else:
            self.workflow.bind_active_inner_session(cleaned_ref)
        effective_cid = (candidate_id or self.active_candidate_id or "").strip().lstrip("#")
        if effective_cid:
            self.workflow.record_candidate_inner_session(
                effective_cid,
                cleaned_ref,
                register_managed=managed,
            )
        self.workflow.save_checkpoint()
        return {
            "attached_inner_session": inner_dir.name,
            "session_directory": str(inner_dir),
            "workflow_name": inner_workflow_name,
            "managed": managed,
        }

    async def submit_evidence_and_dynamics_review(
        self,
        prior_workflow_effect: str,
        corruption_self_and_inner_audit: str,
        *,
        requires_workflow_change: bool,
        inspected_files: list[str] | None = None,
        reanchored_principles_and_raw_evidence: str = "",
        evaluation_complete_and_accurate: bool = True,
        inaccurate_node_ids: list[str] | None = None,
        dynamics_and_imbalance_diagnosis: str = "Healthy inner dynamics.",
        discovered_issues: list[str] | None = None,
        upstream_host_gaps: list[UpstreamHostGap] | None = None,
        ready_to_settle_candidate_or_finish: bool = False,
        is_structural_change: bool = False,
        target_bottleneck_summary: str | None = None,
        superseded_rules_or_shims_to_delete: list[str] | None = None,
        next_check_after_seconds: int | None = None,
        wake_after_inner_events: int | None = None,
    ) -> dict[str, object]:
        """Submit Step-1 primary inner-evidence diagnosis (settles pure wave observation in 1 step when `requires_workflow_change=False`)."""
        self.require_tool_submission("submit_evidence_and_dynamics_review")
        effective_next_check = (
            1800 if next_check_after_seconds is None else next_check_after_seconds
        )
        effective_wake_events = (
            self.workflow.default_outer_wave_events()
            if wake_after_inner_events is None
            else wake_after_inner_events
        )
        try:
            review = EvidenceAndDynamicsReview(
                inspected_files=inspected_files or [],
                reanchored_principles_and_raw_evidence=reanchored_principles_and_raw_evidence.strip(),
                corruption_self_and_inner_audit=corruption_self_and_inner_audit,
                evaluation_complete_and_accurate=evaluation_complete_and_accurate,
                inaccurate_node_ids=inaccurate_node_ids or [],
                prior_workflow_effect=prior_workflow_effect,
                dynamics_and_imbalance_diagnosis=dynamics_and_imbalance_diagnosis,
                discovered_issues=discovered_issues or [],
                upstream_host_gaps=upstream_host_gaps or [],
                requires_workflow_change=requires_workflow_change,
                ready_to_settle_candidate_or_finish=ready_to_settle_candidate_or_finish,
                is_structural_change=is_structural_change,
                target_bottleneck_summary=target_bottleneck_summary,
                superseded_rules_or_shims_to_delete=superseded_rules_or_shims_to_delete or [],
                next_check_after_seconds=effective_next_check,
                wake_after_inner_events=effective_wake_events,
            )
        except ValidationError as error:
            raise ToolError(str(error)) from error

        verified: list[str] = []
        for raw in review.inspected_files:
            p = Path(raw.strip()).expanduser()
            if not p.exists():
                raise ToolError(f"`inspected_files` path `{raw}` does not exist on disk.")
            verified.append(str(p.resolve()))
        primary_evidence = [
            path
            for path in filter_non_report_primary_paths(verified)
            if Path(path).name not in RUNTIME_METADATA_ONLY_FILENAMES
        ]
        if verified and not primary_evidence:
            raise ToolError(
                "`inspected_files` cannot contain only derived summary Markdown (`record.md`, "
                "`watchdog/*.md`) or runtime metadata (`checkpoint.json`, `workflow.json`); "
                "inspect primary inner `shared/{research_corpus.md,target_profile.md,reference_landmarks.json}`, "
                "candidate business source files under `workspaces/`, raw `artifacts/`, `lineage.sqlite3`, or transcripts."
            )
        if review.requires_workflow_change and not (
            review.target_bottleneck_summary and review.target_bottleneck_summary.strip()
        ):
            raise ToolError(
                "Provide `target_bottleneck_summary` when `requires_workflow_change=True`."
            )
        if review.upstream_host_gaps:
            self.workflow.record_upstream_host_gaps(
                [g.model_dump(mode="json") for g in review.upstream_host_gaps],
                flush_handoff=False,
            )
            await asyncio.to_thread(self.workflow.write_upstream_graduation_handoff)
        self.current_review = review.model_copy(update={"inspected_files": verified})
        await asyncio.to_thread(write_latest_rsi_review_ledger, self.workflow, self.current_review)
        return {
            "recorded": True,
            "requires_workflow_change": review.requires_workflow_change,
            "next_check_after_seconds": review.next_check_after_seconds,
            "wake_after_inner_events": review.wake_after_inner_events,
        }

    async def create_workflow_candidate(
        self,
        name: str,
        description: str,
        source_workflow: str | None = None,
        parent_exploration_ids: list[str] | None = None,
        primary_parent_id: str | None = None,
        target_inner_session: str | None = None,
        target_metrics: list[MetricTarget] | None = None,
        measurements: list[ExperimentMetricResult] | None = None,
    ) -> dict[str, object]:
        """Allocate `#0` baseline or a delta-only candidate workflow overlay under `workspaces/<id>-<slug>/`."""
        rev = self.workflow.task.current_task
        if rev is None:
            raise ToolError("No active TaskRevision.")
        clean_source = (
            source_workflow.strip() if source_workflow and source_workflow.strip() else None
        )
        is_empty = self.workflow.exploration_pool.is_empty()
        builtins = await asyncio.to_thread(discover_builtin_workflows)
        chosen_parent: str | None = None

        try:
            if is_empty:
                parent_ids: list[str] = []
            else:
                parent_ids, chosen_parent = validate_and_select_parent_anchors(
                    self.workflow.exploration_pool,
                    parent_exploration_ids or [BASELINE_ID],
                    primary_parent_id=primary_parent_id,
                )
            sub = ExplorationSubmission(
                name=name.strip(),
                description=description.strip(),
                parent_exploration_ids=parent_ids,
                target_metrics=target_metrics or [],
            )
        except (ValidationError, ValueError) as error:
            raise ToolError(str(error)) from error

        model_name = self.agent_runtime.agent_config.model
        is_seeded_base = is_empty and clean_source is not None
        if is_seeded_base:
            is_zh = contains_cjk(rev.task_submission.goal)
            item = ExplorationItem(
                **sub.model_dump(),
                status="mature",
                experiment_result="succeeded",
                experiment_summary=(
                    f"基线工作流快照（{clean_source}）。"
                    if is_zh
                    else f"Baseline workflow snapshot ({clean_source})."
                ),
                analysis_summary=(
                    "已登记初始工作流基线 #0。"
                    if is_zh
                    else "Registered starting workflow baseline #0."
                ),
                measurements=list(measurements or ()),
                workgroup_name=self.workgroup.workgroup_name,
                explorer_name=self.agent_name,
                explorer_model=model_name,
                checker_name=self.agent_name,
                checker_model=model_name,
                workflow_source=clean_source,
            )
        else:
            item = ExplorationItem(
                **sub.model_dump(),
                provisioned_from_parent_id=chosen_parent,
                status="exploring",
                workgroup_name=self.workgroup.workgroup_name,
                explorer_name=self.agent_name,
                explorer_model=model_name,
                workflow_source=self.workflow.active_workflow_source(),
            )

        self.workflow.workspaces_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        cid = self.workflow.exploration_pool.add(
            item,
            task_revision_number=rev.revision_number,
            record_entry=f"# Candidate: {sub.name}\n\n{sub.description}\n",
            workspace_root=self.workflow.workspaces_directory,
        )
        created = self.workflow.exploration_pool.get(cid)
        assert created.code_workspace_path is not None
        ws_dir = Path(created.code_workspace_path).resolve()

        if is_empty and clean_source is not None:
            if clean_source in builtins:
                decl = builtins[clean_source]
                await asyncio.to_thread(
                    scaffold_overlay_workflow_directory,
                    ws_dir,
                    builtin_name=clean_source,
                    builtin_target=decl.target,
                )
            else:
                src_path = Path(clean_source).expanduser().resolve()
                if not src_path.is_dir():
                    raise ToolError(f"`source_workflow` directory not found: {src_path}")
                await asyncio.to_thread(copy_workflow_tree, src_path, ws_dir)
        elif chosen_parent is not None:
            parent_item = self.workflow.exploration_pool.get(chosen_parent)
            if parent_item.code_workspace_path and Path(parent_item.code_workspace_path).is_dir():
                await asyncio.to_thread(
                    copy_workflow_tree,
                    Path(parent_item.code_workspace_path).resolve(),
                    ws_dir,
                )
            else:
                ws_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        else:
            ws_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

        if target_inner_session and target_inner_session.strip():
            await validate_non_recursive_inner_session(
                self.workflow,
                target_inner_session.strip(),
                require_existing_record=False,
            )
            self.workflow.register_managed_inner_session(
                target_inner_session.strip(), make_active=True
            )
            self.workflow.record_candidate_inner_session(
                cid, target_inner_session.strip(), register_managed=True
            )
        if cid == BASELINE_ID:
            self.workflow.checkpoint.cold_start_baseline = not is_seeded_base
        self.active_candidate_id = cid
        self.workflow.save_checkpoint()
        rec_path = (
            self.workflow.exploration_pool.item_directory(cid, created.name)
            / created.exploration_record_path
        )
        return {
            "candidate_id": cid,
            "status": created.status,
            "workspace_path": str(ws_dir),
            "record_path": str(rec_path),
        }

    async def switch_inner_workflow(
        self,
        candidate_id: str,
        target_inner_session: str | None = None,
        target_mechanism: str = "",
        expected_observable_delta: str = "",
        falsification_signal: str = "",
        verification_horizon_sec: int | None = None,
    ) -> dict[str, object]:
        """Verify candidate workflow hygiene/loadability, write `.workflow-switch`, and record a `FirstLapHypothesis`."""
        cid = candidate_id.strip().lstrip("#")
        item = self.workflow.exploration_pool.get(cid)
        if not item.code_workspace_path or not Path(item.code_workspace_path).is_dir():
            raise ToolError(f"Candidate `#{cid}` has no workflow directory on disk.")
        cand_dir = Path(item.code_workspace_path).resolve()
        await asyncio.to_thread(
            validate_candidate_workflow_directory,
            cand_dir,
            label=f"Candidate `#{cid}`",
            require_hot_switch_compatible=True,
        )

        inner_ref = (
            target_inner_session or self.workflow.checkpoint.active_inner_session or ""
        ).strip()
        if not inner_ref:
            raise ToolError("Specify `target_inner_session` or bind `active_inner_session` first.")
        inner_dir, _ = await validate_non_recursive_inner_session(
            self.workflow,
            inner_ref,
            require_existing_record=False,
        )
        switch_file = inner_dir / WorkflowConfig.RUNTIME_DIR_NAME / ".workflow-switch"
        switch_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(switch_file, str(cand_dir) + "\n")
        self.workflow.register_managed_inner_session(inner_ref, make_active=True)
        self.workflow.record_candidate_inner_session(cid, inner_ref, register_managed=True)
        self.workflow.checkpoint.observing_candidate_id = cid

        telemetry = await asyncio.to_thread(collect_session_telemetry_metrics, inner_dir)
        raw_elapsed = telemetry.get("elapsed_seconds")
        elapsed_at_switch = float(raw_elapsed) if isinstance(raw_elapsed, (int, float)) else 0.0
        resolved_horizon = (
            max(1, int(verification_horizon_sec))
            if verification_horizon_sec is not None
            else derive_inner_verification_horizon_seconds(
                self.workflow,
                inner_dir,
                fallback_elapsed_seconds=elapsed_at_switch,
            )
        )
        hyp = FirstLapHypothesis(
            switched_workflow_dir=str(cand_dir),
            target_mechanism=target_mechanism.strip() or item.name,
            expected_observable_delta=expected_observable_delta.strip()
            or (item.description or "")[:240],
            falsification_signal=falsification_signal.strip()
            or "No new slot adopts the deployed workflow or expected mechanism stalls past horizon.",
            verification_horizon_sec=resolved_horizon,
            switched_at_elapsed=elapsed_at_switch,
        )
        self.workflow.checkpoint.first_lap_hypothesis = hyp
        if resolved_horizon is not None:
            self.workflow.checkpoint.next_check_after_seconds = min(
                self.workflow.checkpoint.next_check_after_seconds,
                resolved_horizon,
            )
        self.workflow.save_checkpoint()
        return {
            "switched_inner_session": inner_dir.name,
            "candidate_dir": str(cand_dir),
            "switch_file": str(switch_file),
            "switch_status": "staged_async_for_next_inner_checkpoint",
            "first_lap_hypothesis": hyp.model_dump(mode="json"),
        }

    async def replace_inner_watchdog(
        self,
        evidence_summary: str,
        target_inner_session: str | None = None,
    ) -> dict[str, object]:
        """Trigger a causal clean-slate reset of an inner `Watchdog` caught rubber-stamping or micromanaging."""
        inner_ref = (
            target_inner_session or self.workflow.checkpoint.active_inner_session or ""
        ).strip()
        if not inner_ref:
            raise ToolError("No active inner session bound.")
        _, _, inner_dir = resolve_monitored_session_target(
            self.workflow.session_directory.parent.resolve(), inner_ref
        )
        marker = inner_dir / WorkflowConfig.RUNTIME_DIR_NAME / WATCHDOG_CAUSAL_RESET_FILENAME
        marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(marker, evidence_summary.strip() + "\n")
        return {"watchdog_reset_scheduled": inner_dir.name}

    async def submit_supervision_turn(
        self,
        action: SupervisionAction,
        *,
        candidate_id: str | None = None,
        deployment_mode: WorkflowDeploymentMode | None = None,
        active_inner_session: str | None = None,
        observing_candidate_id: str | None = None,
        changed_files: list[str] | None = None,
        inspected_candidate_modules: list[str] | None = None,
        verification_commands: list[str] | None = None,
        analysis_summary: str | None = None,
        experiment_summary: str | None = None,
        measurements: list[ExperimentMetricResult] | None = None,
        confirmed_stop_condition: str | None = None,
        finalize_session: bool = False,
        continue_immediately: bool = False,
        next_check_after_seconds: int = 1800,
        wake_after_inner_events: int = DEFAULT_OUTER_WAKE_EVENTS,
        first_lap_hypothesis: FirstLapHypothesis | None = None,
    ) -> dict[str, object]:
        """Submit Step-2 workflow supervision decision."""
        self.require_tool_submission("submit_supervision_turn")
        if self.workflow.exploration_pool.is_empty():
            raise ToolError("Register `#0` via `create_workflow_candidate` before submitting.")
        try:
            decision = SupervisionTurnDecision(
                action=action,
                candidate_id=candidate_id,
                deployment_mode=deployment_mode,
                active_inner_session=active_inner_session,
                observing_candidate_id=observing_candidate_id,
                changed_files=changed_files or [],
                inspected_candidate_modules=inspected_candidate_modules or [],
                verification_commands=verification_commands or [],
                analysis_summary=analysis_summary,
                experiment_summary=experiment_summary,
                measurements=measurements or [],
                confirmed_stop_condition=confirmed_stop_condition,
                finalize_session=finalize_session,
                continue_immediately=continue_immediately,
                next_check_after_seconds=next_check_after_seconds,
                wake_after_inner_events=wake_after_inner_events,
                first_lap_hypothesis=first_lap_hypothesis,
            )
        except ValidationError as error:
            raise ToolError(str(error)) from error

        if decision.active_inner_session:
            await validate_non_recursive_inner_session(
                self.workflow,
                decision.active_inner_session,
                require_existing_record=False,
            )
            self.workflow.register_managed_inner_session(
                decision.active_inner_session, make_active=True
            )
        if decision.action == "promote_candidate":
            cid = (decision.candidate_id or self.active_candidate_id or "").strip().lstrip("#")
            if not cid:
                raise ToolError("`action='promote_candidate'` requires `candidate_id`.")
            cand_item = self.workflow.exploration_pool.get(cid)
            if cand_item.code_workspace_path and Path(cand_item.code_workspace_path).is_dir():
                cand_dir = Path(cand_item.code_workspace_path).resolve()
                await asyncio.to_thread(
                    validate_candidate_workflow_directory,
                    cand_dir,
                    label=f"Candidate `#{cid}`",
                    require_hot_switch_compatible=(decision.deployment_mode == "hot_switch"),
                )
                if cid != BASELINE_ID and self.workflow.checkpoint.active_inner_session:
                    _, _, inner_dir = resolve_monitored_session_target(
                        self.workflow.session_directory.parent.resolve(),
                        self.workflow.checkpoint.active_inner_session,
                    )
                    runtime_dir = inner_dir / WorkflowConfig.RUNTIME_DIR_NAME
                    pending_switch = runtime_dir / ".workflow-switch"
                    if pending_switch.is_file():
                        staged_target = pending_switch.read_text(
                            encoding="utf-8", errors="replace"
                        ).strip()
                        if staged_target == str(cand_dir):
                            raise ToolError(
                                f"Candidate `#{cid}` is still staged in `{pending_switch}` awaiting "
                                f"inner turn-boundary adoption; submit `action='observe'` first and "
                                "verify post-switch inner execution before `promote_candidate`."
                            )
                    if (
                        decision.deployment_mode not in ("resume_reload", "clean_relaunch")
                        and (runtime_dir / WorkflowConfig.SESSION_RECORD_NAME).is_file()
                    ):
                        active_wf_path = runtime_dir / "active_workflow.json"
                        adopted_dir = ""
                        if active_wf_path.is_file():
                            try:
                                active_payload = json.loads(
                                    active_wf_path.read_text(encoding="utf-8")
                                )
                            except (OSError, json.JSONDecodeError):
                                active_payload = {}
                            if (
                                isinstance(active_payload, dict)
                                and active_payload.get("status") == "active"
                            ):
                                adopted_dir = str(active_payload.get("workflow_dir") or "").strip()
                        if adopted_dir != str(cand_dir):
                            raise ToolError(
                                f"Candidate `#{cid}` has not been adopted as active in `{active_wf_path}` "
                                "yet (or was rolled back on fault); deploy via `switch_inner_workflow` "
                                "and `action='observe'` so post-switch inner nodes execute cleanly before "
                                "`promote_candidate` (or set `deployment_mode='resume_reload'` / "
                                "`'clean_relaunch'` only when relaunching offline)."
                            )
            decision = decision.model_copy(update={"candidate_id": cid})

        self.pending_turn_decision = decision
        return {"recorded": True, "action": decision.action}


class CheckerAgent(BaseAgent):
    """Fresh-context 2-pass blind `Checker` verifying evolved workflow packages and inner evidence."""

    role_name = "Checker"
    mounts_session_skills = False
    mounts_session_knowledge_bases = False
    allows_team_messaging = False
    activity_kind = "reviewing"
    pass1_tools = ExpectedToolCalls(
        step="rsi_checker_pass1",
        tools=frozenset({"submit_workflow_code_and_craft_audit"}),
    )
    pass2_tools = ExpectedToolCalls(
        step="rsi_checker_pass2",
        tools=frozenset({"submit_workflow_check"}),
    )

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: RsiDefaultWorkflow,
    ) -> None:
        self.workflow = workflow
        self.pending_pass1: WorkflowCodeAndCraftAudit | None = None
        self.pending_pass2: WorkflowCheckDecision | None = None
        self.audit_candidate_dir: Path | None = None

        tools = [
            register_agent_tool(self.submit_workflow_code_and_craft_audit),
            register_agent_tool(self.submit_workflow_check),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2", {"role_name": self.role_name}),
                workflow.render_role_prompt(
                    "checker/system.j2",
                    {"role_name": self.role_name},
                ),
            ]
        )

    async def submit_workflow_code_and_craft_audit(
        self,
        inspected_candidate_files: list[str],
        verification_commands_run: list[str],
        *,
        blank_slate_and_three_way_split_clean: bool,
        optimization_task_agnostic_and_craft_clean: bool,
        code_and_prompt_findings: str,
        code_and_prompt_defects: list[str] | None = None,
    ) -> dict[str, object]:
        """Submit Pass-1 blind audit of candidate workflow diff ledger and mechanical hygiene."""
        self.require_tool_submission("submit_workflow_code_and_craft_audit")
        try:
            audit = WorkflowCodeAndCraftAudit(
                inspected_candidate_files=inspected_candidate_files,
                verification_commands_run=verification_commands_run,
                blank_slate_and_three_way_split_clean=blank_slate_and_three_way_split_clean,
                optimization_task_agnostic_and_craft_clean=optimization_task_agnostic_and_craft_clean,
                code_and_prompt_findings=code_and_prompt_findings,
                code_and_prompt_defects=code_and_prompt_defects or [],
            )
        except ValidationError as error:
            raise ToolError(str(error)) from error

        for raw in audit.inspected_candidate_files:
            if not Path(raw.strip()).expanduser().exists():
                raise ToolError(f"`inspected_candidate_files` entry `{raw}` does not exist.")
        if (
            self.audit_candidate_dir is not None
            and self.audit_candidate_dir.is_dir()
            and not audit.code_and_prompt_defects
        ):
            await asyncio.to_thread(
                validate_candidate_workflow_directory,
                self.audit_candidate_dir,
                label="Audited workflow candidate",
            )
        self.pending_pass1 = audit
        return {"recorded": True}

    async def submit_workflow_check(
        self,
        *,
        approved: bool,
        reason: str,
        inspected_inner_records: list[str] | None = None,
        evaluation_workload_parity_verified: bool = True,
        substantive_velocity_and_synthesis_verified: bool = True,
        evidence_and_dynamics_defects: list[str] | None = None,
        rejection_kind: RsiRejectionKind | None = None,
        followup_notes: list[str] | None = None,
        confirmed_stop_condition: str | None = None,
    ) -> dict[str, object]:
        """Submit Pass-2 inner primary-evidence verification and final verdict."""
        self.require_tool_submission("submit_workflow_check")
        try:
            decision = WorkflowCheckDecision(
                inspected_inner_records=inspected_inner_records or [],
                evaluation_workload_parity_verified=evaluation_workload_parity_verified,
                substantive_velocity_and_synthesis_verified=substantive_velocity_and_synthesis_verified,
                evidence_and_dynamics_defects=evidence_and_dynamics_defects or [],
                approved=approved,
                rejection_kind=rejection_kind,
                reason=reason,
                followup_notes=followup_notes or [],
                confirmed_stop_condition=confirmed_stop_condition,
            )
        except ValidationError as error:
            raise ToolError(str(error)) from error

        for raw in decision.inspected_inner_records:
            if not Path(raw.strip()).expanduser().exists():
                raise ToolError(f"`inspected_inner_records` entry `{raw}` does not exist.")
        if (
            decision.approved
            and self.pending_pass1 is not None
            and (
                not self.pending_pass1.blank_slate_and_three_way_split_clean
                or not self.pending_pass1.optimization_task_agnostic_and_craft_clean
                or self.pending_pass1.code_and_prompt_defects
                or decision.evidence_and_dynamics_defects
            )
        ):
            raise ToolError("Cannot set `approved=True` while Pass-1 or Pass-2 defects remain.")
        if decision.confirmed_stop_condition:
            rev = self.workflow.task.current_task
            allowed = list(rev.task_submission.constraints.stop_conditions) if rev else []
            if allowed and decision.confirmed_stop_condition not in allowed:
                raise ToolError(f"`confirmed_stop_condition` must be in {allowed!r}.")
        self.pending_pass2 = decision
        return {"recorded": True, "approved": decision.approved}


# ------------------------------------------------------------------
# Principle resolution, review ledger, anti-recursion guard, and overlay skeleton
# ------------------------------------------------------------------


_INNER_TASK_FLAG_RE = re.compile(
    r"--task(?:\s+|=)[\"'`]?([^\s\"'`,;\\)]+)",
)


def _detect_distinct_inner_task_file(workflow: RsiDefaultWorkflow) -> Path | None:
    """Return a distinct `--task <path>` declared inside the outer RSI task requirements, if any."""
    outer_task = workflow.config.task.resolve() if workflow.config.task is not None else None
    texts: list[str] = []
    if outer_task is not None and outer_task.is_file():
        with suppress(OSError):
            texts.append(outer_task.read_text(encoding="utf-8", errors="replace"))
    intent_file = workflow.session_directory / "shared" / "operator_intent.md"
    if intent_file.is_file():
        with suppress(OSError):
            texts.append(intent_file.read_text(encoding="utf-8", errors="replace"))
    outer_rev = workflow.task.current_task
    if outer_rev is not None:
        texts.append(outer_rev.task_submission.goal)
        texts.extend(outer_rev.task_submission.task_comments)

    for text in texts:
        for match in _INNER_TASK_FLAG_RE.finditer(text):
            token = match.group(1).strip().strip("\"'`")
            if not token or token.startswith("$"):
                continue
            raw_cand = Path(token).expanduser()
            if raw_cand.is_absolute():
                search_candidates: list[Path] = [raw_cand.resolve()]
            else:
                search_candidates = [
                    (workflow.session_directory / raw_cand).resolve(),
                    (Path.cwd() / raw_cand).resolve(),
                ]
                if outer_task is not None:
                    search_candidates.extend(
                        (ancestor / raw_cand).resolve() for ancestor in outer_task.parents
                    )
            for resolved_cand in search_candidates:
                if resolved_cand.is_file() and resolved_cand != outer_task:
                    return resolved_cand
    return None


def read_inner_full_evaluation_summary(inner_dir: Path | None) -> tuple[float | None, str]:
    """Read `(median_full_node_seconds, prose_summary)` for settled valid full evaluations in `inner_dir`."""
    if (
        inner_dir is None
        or not (inner_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file()
    ):
        return None, "no settled full evaluations yet"
    with suppress(OSError, sqlite3.Error, ValueError):
        inner_items = ExplorationPool(inner_dir, read_only=True).list()
        return summarize_full_evaluation_durations(inner_items)
    return None, "no settled full evaluations yet"


def derive_inner_verification_horizon_seconds(
    workflow: RsiDefaultWorkflow,
    inner_dir: Path | None,
    *,
    fallback_elapsed_seconds: float = 0.0,
) -> int | None:
    """Derive a zero-magic re-check horizon from measured inner full evaluations or active leases."""
    if inner_dir is None or not inner_dir.is_dir():
        return None
    full_eval_p50, _ = read_inner_full_evaluation_summary(inner_dir)
    if full_eval_p50 is not None and full_eval_p50 > 0:
        return max(1, round(full_eval_p50))
    snap = workflow.inner_monitor.snapshot(str(inner_dir))
    return derive_session_checkin_horizon_seconds(
        snap,
        fallback_elapsed_seconds=fallback_elapsed_seconds,
    )


def supervisor_principle_file_paths() -> tuple[Path, ...]:
    """Return deduplicated on-disk `workflows/principles/` files (using repo `docs/code-style.md` when available)."""
    repo_root = next(
        (
            cand.resolve()
            for cand in (PRINCIPLES_DIR.parents[3], Path.cwd())
            if (cand / "docs" / "code-style.md").is_file()
        ),
        None,
    )
    return resolve_principle_paths(
        ("oversight", "eval", "code_style", "code_review", "ui_copy"),
        repository_root=repo_root,
    )


def write_latest_rsi_review_ledger(
    workflow: RsiDefaultWorkflow,
    review: EvidenceAndDynamicsReview,
) -> Path:
    """Persist `shared/latest_rsi_review.md` recording explicitly stated principles and raw evidence."""
    review_file = (workflow.shared_directory / "latest_rsi_review.md").resolve()
    review_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lines = [
        "# Latest Outer Supervisor Primary-Evidence & Principle Review",
        "",
        f"- Active inner session: `{workflow.checkpoint.active_inner_session or 'none'}`",
        f"- Requires workflow change: `{review.requires_workflow_change}`",
        f"- Ready to settle candidate or finish: `{review.ready_to_settle_candidate_or_finish}`",
        f"- Next wave schedule: `next_check_after_seconds={review.next_check_after_seconds}`, `wake_after_inner_events={review.wake_after_inner_events}`",
        "",
        "## Re-Read Governing Principles & Verified Raw Evidence",
        review.reanchored_principles_and_raw_evidence
        or "See `dynamics_and_imbalance_diagnosis` and `inspected_files` below.",
        "",
        "## Self & Inner-Oversight Anti-Corruption Audit",
        review.corruption_self_and_inner_audit,
        "",
        "## Dynamics, Convergence & Oversight Diagnosis",
        review.dynamics_and_imbalance_diagnosis,
        "",
        "## Prior Workflow Effect",
        review.prior_workflow_effect,
        "",
        "## Inspected First-Hand Files",
        *([f"- `{path}`" for path in review.inspected_files] or ["- None listed."]),
    ]
    if review.target_bottleneck_summary:
        lines.extend(["", "## Target Workflow Bottleneck", review.target_bottleneck_summary])
    write_private_text(review_file, "\n".join(lines).rstrip() + "\n")
    return review_file


async def stop_accidental_recursive_session(inner_dir: Path) -> None:
    """Stop a mistakenly spawned recursive `rsi-default` inner session immediately without stdout noise."""
    terminal_session: dict[str, object] | None = None
    with suppress(OSError, subprocess.SubprocessError, ValueError, RuntimeError):
        terminal_session = await find_terminal_session(inner_dir.name)
    with suppress(OSError, subprocess.SubprocessError, ValueError, RuntimeError):
        await stop_workflow_and_terminal(
            inner_dir.name,
            inner_dir.parent,
            terminal_session,
            best_effort=True,
            allow_relocated_record=True,
        )


async def validate_non_recursive_inner_session(
    workflow: RsiDefaultWorkflow,
    inner_ref: str,
    *,
    require_existing_record: bool = False,
) -> tuple[Path, str]:
    """Verify `inner_ref` is neither the outer session itself nor a recursive `rsi-default` session.

    Stops any mistakenly launched recursive `rsi-default` inner session before raising `ToolError`.
    """
    cleaned = inner_ref.strip()
    if not cleaned:
        raise ToolError("`target_inner_session` cannot be empty.")
    output_root = workflow.session_directory.parent.resolve()
    try:
        _, _, inner_dir = resolve_monitored_session_target(output_root, cleaned)
    except ValueError as error:
        raise ToolError(str(error)) from error
    resolved_inner = inner_dir.resolve()
    if resolved_inner == workflow.session_directory.resolve():
        raise ToolError(
            "Inner target session cannot be the outer `rsi-default` session itself; "
            "launch a distinct inner task session with an explicit Task-layer `--workflow` "
            "(such as the `#0` snapshot directory, `task-default`, or `task-inference`)."
        )

    record_file = (
        WorkflowRunner.runtime_directory(resolved_inner) / WorkflowConfig.SESSION_RECORD_NAME
    )
    checkpoint_file = (
        WorkflowRunner.runtime_directory(resolved_inner)
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / "checkpoint.json"
    )
    raw_record: dict[str, object] | None = None
    if record_file.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            parsed = json.loads(record_file.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                raw_record = parsed
    elif require_existing_record and not checkpoint_file.is_file():
        raise ToolError(
            f"Inner target session {cleaned!r} has no `runtime/{WorkflowConfig.SESSION_RECORD_NAME}` "
            f"at `{resolved_inner}`; launch it first with an explicit Task-layer `--workflow`."
        )

    has_saved_identity = raw_record is not None or checkpoint_file.is_file()
    inferred_name = (
        WorkflowRunner.infer_saved_workflow_name(resolved_inner, raw_record)
        if has_saved_identity
        else ""
    )
    raw_spec = str((raw_record or {}).get("workflow_spec") or "").strip()
    is_recursive_rsi = inferred_name == workflow.workflow_name or raw_spec == workflow.workflow_name
    if not is_recursive_rsi and raw_spec:
        with suppress(Exception):
            loaded_cls = await asyncio.to_thread(load_workflow_class, raw_spec)
            is_recursive_rsi = loaded_cls.workflow_name == workflow.workflow_name

    if is_recursive_rsi:
        if record_file.is_file():
            await stop_accidental_recursive_session(resolved_inner)
        raise ToolError(
            f"Inner target session {resolved_inner.name!r} uses `workflow_name == 'rsi-default'` "
            "(recursive launch stopped). Launch the inner task session with an explicit Task-layer "
            "`--workflow` (such as the `#0` snapshot directory, `task-default`, or `task-inference`)."
        )
    return resolved_inner, (inferred_name or WorkflowConfig.LEGACY_SAVED_WORKFLOW_FALLBACK)


def validate_candidate_workflow_directory(
    cand_dir: Path,
    *,
    label: str,
    require_hot_switch_compatible: bool = False,
) -> None:
    """Verify mechanical hygiene, zero-token `workflow_check` contracts, and hot-switch safety."""
    hygiene = check_workflow_hygiene(cand_dir, knowledge_source="builtin")
    if hygiene.violations:
        raise ToolError(f"{label} failed mechanical hygiene: {list(hygiene.violations)}")
    try:
        loaded_cls = load_workflow_class_from_directory(cand_dir)
        contract_bundle = verify_workflow_contracts(cand_dir)
    except Exception as error:
        raise ToolError(f"{label} failed workflow contract verification: {error}") from error
    if contract_bundle.violations:
        raise ToolError(
            f"{label} failed workflow contract verification: {list(contract_bundle.violations)}"
        )
    if require_hot_switch_compatible and (
        incompatible := find_hot_switch_incompatible_overrides(loaded_cls)
    ):
        raise ToolError(
            f"{label} overrides {incompatible} incompatible with live `.workflow-switch`."
        )


def scaffold_overlay_workflow_directory(
    target_dir: Path,
    *,
    builtin_name: str,
    builtin_target: str,
) -> None:
    """Create a minimal delta-only overlay skeleton subclassing `builtin_target`."""
    module_path, _, cls_name = builtin_target.partition(":")
    derived_name = f"Evolved{cls_name}"
    target_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(
        target_dir / "README.md",
        f"# `{derived_name}`\n\nDelta-only workflow overlay derived from `{builtin_name}`.\n",
    )
    write_private_text(
        target_dir / "workflow.py",
        "# SPDX-License-Identifier: Apache-2.0\n"
        "# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project\n\n"
        f'"""Delta-only workflow overlay derived from `{builtin_name}`."""\n\n'
        "from pathlib import Path\n"
        "from typing import ClassVar\n\n"
        f"from {module_path} import {cls_name}\n\n"
        f'__all__ = ["{derived_name}"]\n\n'
        "WORKFLOW_DIR = Path(__file__).resolve().parent\n\n\n"
        f"class {derived_name}({cls_name}):\n"
        f'    """Delta-only `{builtin_name}` overlay."""\n\n'
        f'    workflow_name = "{builtin_name}"\n'
        "    prompts_dirs: ClassVar[tuple[Path, ...]] = (\n"
        '        WORKFLOW_DIR / "prompts",\n'
        f"        *{cls_name}.prompts_dirs,\n"
        "    )\n",
    )

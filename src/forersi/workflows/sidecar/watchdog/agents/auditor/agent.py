# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Continuous warm `AuditorAgent` running a 2–3 step oversight loop with isolated staging."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.knowledge_base import (
    KNOWLEDGE_KIND,
    META_KNOWLEDGE_KIND,
    knowledge_template_path,
)
from forersi.workflow_runtimes.session_monitor import (
    SessionSnapshot,
    build_monitored_session_context,
)
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.task_pool_workflow import (
    operator_intent_digest,
    operator_intent_file_path,
)
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflows.principles import resolve_principle_paths

from .staging import (
    StagedDiffSummary,
    WatchdogStagingArea,
    collect_staged_changes,
    prepare_watchdog_staging,
)
from .tools import (
    WatchdogAuditDecision,
    WatchdogDeepIssueExcavation,
    WatchdogInspectionAudit,
    commit_watchdog_audit,
    is_urgent_watchdog_incident,
    validate_watchdog_deep_issue_excavation,
    validate_watchdog_inspection,
)

if TYPE_CHECKING:
    from ...workflow import SidecarWatchdogWorkflow

__all__ = ["AuditorAgent"]


class AuditorAgent(BaseAgent):
    """Stateful 2–3 step session overseer coordinating teammate nudges and staged repairs.

    `Auditor` maintains one continuous auto-compacted conversation across the session's lifetime
    and executes a lean checkpointed state machine on each wakeup:

        Step 1 `auditor/inspect_and_diagnose.j2`
            --> `ask(WatchdogInspectionAudit)` (primary transcripts, contracts/parity, role health,
                                                portfolio, resources, and on-demand SOTA/ceiling)
            +-- ANY defect / anomaly / `feedback` AND not `urgent_incident_mode`:
                  --> Step 2 `auditor/excavate_deeper_issues.j2`
                      --> `ask(WatchdogDeepIssueExcavation)` (sweep untouched roles & earlier records)
        Step 3 `auditor/review.j2`
            --> prepare `<sidecar>/runtime/workflow/staging/review-<N>/{shared,knowledge_base}/`
            --> stage repairs strictly inside staging + write `<draft_report_path>`
            --> `ask(WatchdogAuditDecision)` (`observe` for nudges/directions, or blind-checked `intervene`)
    """

    role_name = "Auditor"
    step_models = (
        WatchdogInspectionAudit,
        WatchdogDeepIssueExcavation,
        WatchdogAuditDecision,
    )

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: SidecarWatchdogWorkflow,
    ) -> None:
        """Initialize 2–3 step `Auditor` submission models without global filesystem escape."""
        self.workflow = workflow
        self.review_number = workflow.checkpoint.review_number
        self.current_draft_report_path: Path | None = None
        self.current_staging: WatchdogStagingArea | None = None
        self.current_inspection: WatchdogInspectionAudit | None = None
        self.current_excavation: WatchdogDeepIssueExcavation | None = None
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow)
        self.refresh_system_prompt()

    def refresh_system_prompt(self) -> None:
        """Render or refresh `Auditor` system instructions against active prompt directories."""
        self.update_system_prompt(
            merge_prompts(
                [
                    self.workflow.render_role_prompt("common/system.j2"),
                    self.workflow.render_role_prompt(
                        "auditor/system.j2",
                        {
                            "role_name": self.role_name,
                            "domain_template_path": knowledge_template_path(
                                KNOWLEDGE_KIND, language="en"
                            ),
                            "meta_template_path": knowledge_template_path(
                                META_KNOWLEDGE_KIND, language="en"
                            ),
                        },
                    ),
                ]
            )
        )

    async def run_audit_turn(
        self,
        revision: TaskRevision,
        *,
        target_session_dir: Path,
        wake_reasons: tuple[str, ...],
        target_snapshot: SessionSnapshot | None,
        feedback: str | None = None,
    ) -> tuple[
        WatchdogAuditDecision,
        Path,
        dict[str, object],
        WatchdogStagingArea,
        StagedDiffSummary,
    ]:
        """Execute one checkpointed 2–3 step `Auditor` turn with isolated staging for file edits."""
        sidecar_intent = operator_intent_file_path(self.workflow.session_directory)
        target_intent = operator_intent_file_path(target_session_dir)
        intent_digest = operator_intent_digest(sidecar_intent, target_intent)
        started_steering_revision = int(self.workflow.checkpoint.steering_revision)
        target_signature: list[object] | None = (
            [
                target_snapshot.session_name,
                target_snapshot.state,
                target_snapshot.settled_items,
                target_snapshot.mature_items,
                target_snapshot.failed_attempts,
            ]
            if target_snapshot is not None
            else None
        )
        target_identity = (
            "attached"
            if self.workflow.attached_parent is not None
            else target_session_dir.resolve().name
        )
        cycle_signature: list[object] = [
            int(revision.revision_number),
            target_identity,
            feedback or "",
            intent_digest,
            started_steering_revision,
            target_signature,
        ]
        cycle = self.workflow.start_resumable_cycle(
            self,
            revision_number=int(revision.revision_number),
            cycle_signature=cycle_signature,
            next_review_number=self.workflow.checkpoint.review_number + 1,
            path_key="draft_report_path",
        )
        self.review_number = cycle.review_number
        draft_report_path = cycle.review_path
        self.current_draft_report_path = draft_report_path
        self.current_staging = None
        self.current_inspection = None
        self.current_excavation = None

        target_context = (
            build_monitored_session_context(
                target_session_dir.parent,
                str(target_session_dir),
            )
            or {}
        )
        has_target_records = bool(
            target_context.get("all_transcript_paths")
            or target_context.get("nodes_summary")
            or (target_session_dir / "explorations" / "lineage.sqlite3").is_file()
        )
        parent = self.workflow.attached_parent
        target_task_file = self.workflow.resolve_target_task_file(target_session_dir, revision)
        live_queues: dict[str, object] = {}
        if parent is not None:
            experiment_subflow = getattr(parent, "experiments", None)
            if experiment_subflow is not None and hasattr(experiment_subflow, "entries"):
                live_queues["experiment_entries"] = [
                    {
                        "item_id": item_id,
                        "phase": entry.phase,
                        "leased_units": list(entry.leased_units),
                    }
                    for item_id, entry in experiment_subflow.entries.items()
                ]
            exploration_subflow = getattr(parent, "exploration", None)
            if exploration_subflow is not None:
                live_queues["settled_candidates_total"] = getattr(
                    exploration_subflow, "settled_candidates_total", 0
                )
                live_queues["unpromoted_settled_streak"] = getattr(
                    exploration_subflow, "unpromoted_settled_streak", 0
                )
                live_queues["ready_to_conclude"] = list(
                    getattr(exploration_subflow, "ready_to_conclude", ())
                )

        urgent_incident_mode = is_urgent_watchdog_incident(wake_reasons)
        principle_paths = [
            str(path) for path in resolve_principle_paths(("oversight", "eval", "ui_copy"))
        ]
        shared_step_context: dict[str, object] = {
            "revision": revision.revision_number,
            "task_file": target_task_file,
            "review_number": self.review_number,
            "draft_report_path": draft_report_path.resolve(),
            "target_session_dir": target_session_dir.resolve(),
            "is_attached": parent is not None,
            "urgent_incident_mode": urgent_incident_mode,
            "wake_reasons": wake_reasons,
            "principle_paths": principle_paths,
            "state_card_path": str(cycle.state_card_path),
            "feedback": feedback,
            "tool": WatchdogAuditDecision.tool_name,
        }
        try:
            self.workflow.checkpoint.current_stage = "inspection"
            inspection = await cycle.run_step(
                "inspection",
                WatchdogInspectionAudit,
                template="auditor/inspect_and_diagnose.j2",
                context={
                    **shared_step_context,
                    "target_snapshot": target_snapshot.to_dict() if target_snapshot else None,
                    "target_context": target_context,
                    "live_queues": live_queues,
                    "step_tool": WatchdogInspectionAudit.tool_name,
                },
                step=f"watchdog_inspection_{self.review_number}",
                validate=lambda item: validate_watchdog_inspection(
                    self,
                    item,
                    target_dir=target_session_dir,
                    has_target_records=has_target_records,
                ),
                retry_prompt=(
                    f"Read raw target transcripts, artifacts, and evaluation harnesses and submit `{WatchdogInspectionAudit.tool_name}`."
                ),
            )
            self.current_inspection = inspection
            cycle.write_state_card(
                [
                    f"# Watchdog Cycle #{self.review_number} State Card",
                    f"- Target: `{target_session_dir.resolve()}` (`attached={parent is not None}`, `urgent={urgent_incident_mode}`)",
                    f"- Wake reasons: {', '.join(wake_reasons)}",
                    f"- Parity ok: {inspection.evaluation_complete_and_accurate} | inaccurate={inspection.inaccurate_node_ids} | tainted_mature={inspection.tainted_mature_node_ids}",
                    f"- Flags: unstaffed={inspection.unstaffed_or_neglected_objectives}, unmerged={inspection.unmerged_leader_ids}, shallow={inspection.stagnating_in_shallow_tweaks}",
                    f"- Summary: {inspection.summary[:320]}",
                ]
            )

            any_issue_discovered = bool(
                inspection.discovered_issues
                or not inspection.evaluation_complete_and_accurate
                or inspection.inaccurate_node_ids
                or inspection.tainted_mature_node_ids
                or inspection.abandoned_fixable_failure_ids
                or inspection.unstaffed_or_neglected_objectives
                or inspection.unmerged_leader_ids
                or inspection.stagnating_in_shallow_tweaks
                or (feedback and feedback.strip())
                or "operator_steering" in wake_reasons
            )
            if any_issue_discovered and not urgent_incident_mode:
                self.workflow.checkpoint.current_stage = "deep_issue_excavation"
                self.current_excavation = await cycle.run_step(
                    "excavation",
                    WatchdogDeepIssueExcavation,
                    template="auditor/excavate_deeper_issues.j2",
                    context={
                        **shared_step_context,
                        "inspection_issues": inspection.discovered_issues,
                        "step_tool": WatchdogDeepIssueExcavation.tool_name,
                    },
                    step=f"watchdog_excavation_{self.review_number}",
                    validate=lambda item: validate_watchdog_deep_issue_excavation(
                        self,
                        item,
                        target_dir=target_session_dir,
                        has_target_records=has_target_records,
                    ),
                    retry_prompt=(
                        f"Inspect untouched sibling roles and earlier node records for deeper missed issues and submit `{WatchdogDeepIssueExcavation.tool_name}`."
                    ),
                )

            staging = prepare_watchdog_staging(
                self.workflow.session_directory,
                target_session_dir,
                review_number=self.review_number,
            )
            self.current_staging = staging
            self.workflow.checkpoint.current_stage = "action_settlement"
            decision = await cycle.run_step(
                None,
                WatchdogAuditDecision,
                template="auditor/review.j2",
                context={
                    **shared_step_context,
                    "live_queues": live_queues,
                    "staging_root": staging.staging_root,
                    "staged_shared_dir": staging.shared_dir,
                    "staged_knowledge_base_dir": staging.knowledge_base_dir,
                    "inaccurate_node_ids": inspection.inaccurate_node_ids,
                    "tainted_mature_node_ids": inspection.tainted_mature_node_ids,
                    "unstaffed_or_neglected_objectives": inspection.unstaffed_or_neglected_objectives,
                    "unmerged_leader_ids": inspection.unmerged_leader_ids,
                    "stagnating_in_shallow_tweaks": inspection.stagnating_in_shallow_tweaks,
                    "planned_actions": (
                        self.current_excavation.planned_actions
                        if self.current_excavation is not None
                        else []
                    ),
                },
                step=f"watchdog_review_{self.review_number}",
                validate=lambda item: commit_watchdog_audit(self, item),
                retry_prompt=(
                    f"Write your review to `{draft_report_path}` (staging any `shared/` or `knowledge_base/` edits under `{staging.staging_root}`) and submit `{WatchdogAuditDecision.tool_name}`."
                ),
            )
            staged_diff = collect_staged_changes(staging)
            return decision, draft_report_path, target_context, staging, staged_diff
        finally:
            self.current_inspection = None
            self.current_excavation = None
            self.current_staging = None

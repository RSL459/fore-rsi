# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""`SupervisorAgent` driving unified workflow authoring, live inner-session oversight, and promotion."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.session_monitor import (
    SessionSnapshot,
    build_monitored_session_context,
)
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.task_pool_workflow import (
    coordinator_transcript_paths,
    decision_ledger_file_path,
    operator_intent_digest,
    operator_intent_file_path,
)
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflows.principles import resolve_principle_paths

from .tools import (
    DeepIssueExcavation,
    EvidenceAndDynamicsReview,
    SupervisionTurnDecision,
    WorkflowChangeExecution,
    WorkflowDesignPlan,
    commit_supervision_turn,
    create_workflow_candidate,
    validate_deep_issue_excavation,
    validate_evidence_and_dynamics_review,
    validate_workflow_change_execution,
    validate_workflow_design_plan,
)

if TYPE_CHECKING:
    from ...workflow import RsiDefaultWorkflow

__all__ = ["SupervisorAgent"]

type PreEditDesignChallengeRunner = Callable[[WorkflowDesignPlan, Path], Awaitable[str | None]]


class SupervisorAgent(BaseAgent):
    """Unified workflow architect and live inner-session lead in `RsiDefaultWorkflow`.

    `Supervisor` keeps one continuous auto-compacted conversation across supervision cycles,
    direct workflow editing under `workspaces/<id>-<slug>/`, and Bash-native inner-session
    operations while relying on an independent blind `Checker` for `mature` promotion and `finish`:

        [ExplorationPool empty: initial bootstrap]
            --> `supervisor/supervise.j2` (`create_workflow_candidate` `#0` + launch inner run)
                --> `ask(SupervisionTurnDecision)`

        [ExplorationPool non-empty: streamlined 2-to-5 step state machine]
            --> Step 1 `supervisor/inspect_and_diagnose.j2`
                --> `ask(EvidenceAndDynamicsReview)` (raw transcripts, parity, dynamics, bottleneck)
                +-- ANY issue / anomaly / correction / `requires_workflow_change=True` discovered:
                |     --> Step 2 `supervisor/excavate_deeper_issues.j2`
                |         --> `ask(DeepIssueExcavation)` (sweep untouched sibling roles; may confirm or revoke edit)
                +-- `should_evolve=True`:
                |     --> Step 3 `supervisor/plan_workflow_design.j2`
                |         --> `ask(WorkflowDesignPlan)` (+ pre-edit `Checker` challenge when `is_structural_change=True`)
                |     --> Step 4 `supervisor/evolve_workflow.j2`
                |         --> `ask(WorkflowChangeExecution)` (edit candidate, verify in Bash, deploy)
                |     --> Step 5 `supervisor/decide_turn.j2` (post-edit subtraction self-check + turn settlement)
                +-- `should_evolve=False`:
                      --> `supervisor/decide_turn.j2` --> `ask(SupervisionTurnDecision)`
    """

    role_name = "Supervisor"
    step_models = (
        EvidenceAndDynamicsReview,
        DeepIssueExcavation,
        WorkflowDesignPlan,
        WorkflowChangeExecution,
        SupervisionTurnDecision,
    )

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: RsiDefaultWorkflow,
    ) -> None:
        """Bind candidate allocation and typed multi-step submission tools."""
        self.workflow = workflow
        self.reports = WatchdogReports(workflow.session_directory)
        self.review_number = workflow.checkpoint.supervisor_review_number
        self.review_path: Path | None = None
        self.active_candidate_id: str | None = None
        self.current_review: EvidenceAndDynamicsReview | None = None
        self.current_excavation: DeepIssueExcavation | None = None
        self.current_design_plan: WorkflowDesignPlan | None = None
        self.current_evolution: WorkflowChangeExecution | None = None
        tools = [
            register_agent_tool(create_workflow_candidate, supervisor=self),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2"),
                workflow.render_role_prompt(
                    "supervisor/system.j2",
                    {"role_name": self.role_name},
                ),
            ]
        )

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute supervision and authoring token spend to the active or observed candidate."""
        candidate_id = self.active_candidate_id or self.workflow.checkpoint.observing_candidate_id
        return (candidate_id,) if candidate_id else ()

    async def run_supervision_turn(
        self,
        revision: TaskRevision,
        *,
        wake_reasons: tuple[str, ...],
        inner_snapshot: SessionSnapshot | None,
        feedback: str | None = None,
        pre_edit_challenge: PreEditDesignChallengeRunner | None = None,
    ) -> SupervisionTurnDecision:
        """Execute bootstrap or the streamlined inspection, excavation, design, repair, and settlement flow."""
        outer_intent_path = operator_intent_file_path(self.workflow.session_directory)
        intent_digest = operator_intent_digest(outer_intent_path)
        inner_signature: list[object] | None = (
            [
                inner_snapshot.session_name,
                inner_snapshot.state,
                inner_snapshot.active_workflow_status or "",
                inner_snapshot.settled_items,
                inner_snapshot.mature_items,
                inner_snapshot.failed_attempts,
                inner_snapshot.watchdog_interventions_count,
            ]
            if inner_snapshot is not None
            else None
        )
        started_steering_revision = int(self.workflow.checkpoint.steering_revision)
        cycle_signature: list[object] = [
            int(revision.revision_number),
            feedback or "",
            intent_digest,
            started_steering_revision,
            inner_signature,
        ]
        cycle = self.workflow.start_resumable_cycle(
            self,
            revision_number=int(revision.revision_number),
            cycle_signature=cycle_signature,
            next_review_number=len(self.reports.published_names()) + 1,
        )
        review_path = cycle.review_path
        self.review_number = cycle.review_number
        self.review_path = review_path
        self.active_candidate_id = self.workflow.checkpoint.observing_candidate_id
        self.current_review = None
        self.current_excavation = None
        self.current_design_plan = None
        self.current_evolution = None

        await self.workflow.ensure_fresh_report()
        pool_items: list[ExplorationItem] = self.workflow.exploration_pool.list()
        # Break import cycle with `subflows.supervision_subflow`.
        from ...subflows.supervision_subflow import evaluate_rsi_stage_machine

        inner_context = build_monitored_session_context(
            self.workflow.session_directory.parent,
            self.workflow.checkpoint.active_inner_session,
        )
        pre_deadline_woken = "approaching_outer_time_budget" in wake_reasons
        rsi_stage = evaluate_rsi_stage_machine(
            self.workflow,
            inner_snapshot,
            inner_context,
            pre_deadline_woken=pre_deadline_woken,
        )
        self.workflow.checkpoint.current_stage = str(rsi_stage["stage"])
        decision_ledger_path = decision_ledger_file_path(self.workflow.session_directory)
        principle_paths = [
            str(path)
            for path in resolve_principle_paths(("oversight", "eval", "code_style", "ui_copy"))
        ]
        compact_context: dict[str, object] = {
            "revision": revision.revision_number,
            "task_file": revision.revision_file_path.resolve(),
            "operator_intent_path": outer_intent_path,
            "operator_intent_exists": outer_intent_path.is_file(),
            "decision_ledger_path": (
                str(decision_ledger_path) if decision_ledger_path.is_file() else None
            ),
            "principle_paths": principle_paths,
            "state_card_path": str(cycle.state_card_path),
            "coordinator_transcript_paths": coordinator_transcript_paths(
                self.workflow.session_directory
            ),
            "wake_reasons": wake_reasons,
            "rsi_stage": rsi_stage,
            "active_inner_session": self.workflow.checkpoint.active_inner_session,
            "managed_inner_sessions": tuple(self.workflow.checkpoint.managed_inner_sessions),
            "observing_candidate_id": self.workflow.checkpoint.observing_candidate_id,
            "auto_resume_on_quota_reset": self.workflow.config.auto_resume_on_quota_reset,
            "feedback": feedback,
            "baseline_path": self.workflow.baseline_workspace_path(),
            "pool_items": pool_items,
            "review_path": review_path,
            "workspaces_directory": self.workflow.workspaces_directory,
            "output_directory": self.workflow.session_directory.parent.resolve(),
            "reference_sessions": self.workflow.reference_sessions,
            "stop_conditions": tuple(revision.task_submission.constraints.stop_conditions),
            "budget_status": self.workflow.task.budget_status(),
            "spend_telemetry": self.workflow.combined_spend_telemetry(),
            "create_tool": create_workflow_candidate.__name__,
            "tool": SupervisionTurnDecision.tool_name,
        }
        full_step1_context: dict[str, object] = {
            **compact_context,
            "inner_snapshot": inner_snapshot.to_dict() if inner_snapshot is not None else None,
            "inner_context": inner_context,
        }

        if not pool_items:
            decision = await cycle.run_step(
                None,
                SupervisionTurnDecision,
                template="supervisor/supervise.j2",
                context=full_step1_context,
                step="bootstrap_workflow",
                validate=lambda item: commit_supervision_turn(self, item),
                retry_prompt=(
                    f"Initialize `#0` and submit via `{SupervisionTurnDecision.tool_name}`."
                ),
            )
            self.workflow.checkpoint.pending_cycle_state.clear()
            return decision

        has_inner_records = bool(
            isinstance(inner_context, dict)
            and (inner_context.get("all_transcript_paths") or inner_context.get("nodes_summary"))
        )

        def sync_restored_evolution(item: WorkflowChangeExecution) -> None:
            self.active_candidate_id = item.candidate_id

        try:
            review = await cycle.run_step(
                "review",
                EvidenceAndDynamicsReview,
                template="supervisor/inspect_and_diagnose.j2",
                context={**full_step1_context, "step_tool": EvidenceAndDynamicsReview.tool_name},
                step="inspect_and_diagnose_inner",
                validate=lambda item: validate_evidence_and_dynamics_review(
                    self,
                    item,
                    has_inner_records=has_inner_records,
                ),
                retry_prompt=(
                    f"Read raw inner transcripts/artifacts, diagnose research dynamics, and submit `{EvidenceAndDynamicsReview.tool_name}`."
                ),
            )
            self.current_review = review
            cycle.write_state_card(
                [
                    f"# RSI Cycle #{self.review_number} State Card",
                    f"- Inner: `{self.workflow.checkpoint.active_inner_session}` | observing=`#{self.workflow.checkpoint.observing_candidate_id or 'none'}` | stage=`{rsi_stage['stage']}`",
                    f"- Parity ok={review.evaluation_complete_and_accurate}, inaccurate={review.inaccurate_node_ids}, requires_change={review.requires_workflow_change}, issues={len(review.discovered_issues)}",
                    f"- Prior workflow effect: {review.prior_workflow_effect[:320]}",
                ]
            )

            any_issue_discovered = bool(
                review.discovered_issues
                or review.requires_workflow_change
                or not review.evaluation_complete_and_accurate
                or review.inaccurate_node_ids
                or rsi_stage.get("anomalies")
                or (feedback and feedback.strip())
                or "operator_steering" in wake_reasons
            )
            if any_issue_discovered and (review.requires_workflow_change or not pre_deadline_woken):
                self.current_excavation = await cycle.run_step(
                    "excavation",
                    DeepIssueExcavation,
                    template="supervisor/excavate_deeper_issues.j2",
                    context={
                        **compact_context,
                        "inner_context": (
                            {"session_directory": inner_context.get("session_directory")}
                            if isinstance(inner_context, dict)
                            and inner_context.get("session_directory")
                            else None
                        ),
                        "pool_items": self.workflow.exploration_pool.list(),
                        "review": {
                            "discovered_issues": review.discovered_issues,
                            "target_bottleneck_summary": review.target_bottleneck_summary,
                            "requires_workflow_change": review.requires_workflow_change,
                        },
                        "step_tool": DeepIssueExcavation.tool_name,
                    },
                    step="excavate_earlier_and_deeper_issues",
                    validate=lambda item: validate_deep_issue_excavation(
                        self,
                        item,
                        has_inner_records=has_inner_records,
                    ),
                    retry_prompt=(
                        f"Audit untouched collaborating roles and earlier records for missed issues and submit `{DeepIssueExcavation.tool_name}`."
                    ),
                )

            should_evolve = (
                self.current_excavation.requires_workflow_change
                if self.current_excavation is not None
                else review.requires_workflow_change
            )

            if should_evolve:
                design_plan = await cycle.run_step(
                    "design_plan",
                    WorkflowDesignPlan,
                    template="supervisor/plan_workflow_design.j2",
                    context={
                        **compact_context,
                        "pool_items": self.workflow.exploration_pool.list(),
                        "review": {
                            "target_bottleneck_summary": review.target_bottleneck_summary,
                        },
                        "excavation": (
                            {
                                "unified_fix_surfaces": self.current_excavation.unified_fix_surfaces,
                                "deeper_root_cause": self.current_excavation.deeper_root_cause,
                            }
                            if self.current_excavation is not None
                            else None
                        ),
                        "step_tool": WorkflowDesignPlan.tool_name,
                    },
                    step="plan_workflow_design",
                    validate=lambda item: validate_workflow_design_plan(self, item),
                    retry_prompt=(
                        f"Design the complete principle-guided blank-slate upgrade and submit `{WorkflowDesignPlan.tool_name}`."
                    ),
                )
                self.current_design_plan = design_plan
                plan_artifact_path = (
                    self.workflow.session_directory
                    / self.workflow.config.RUNTIME_DIR_NAME
                    / self.workflow.config.WORKFLOW_RUNTIME_DIR_NAME
                    / f"design_plan_cycle_{self.review_number}.json"
                )
                plan_artifact_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                write_private_text(
                    plan_artifact_path,
                    json.dumps(design_plan.model_dump(mode="json"), indent=2, ensure_ascii=False)
                    + "\n",
                )
                cycle.write_state_card(
                    [
                        f"# RSI Cycle #{self.review_number} State Card",
                        f"- Bottleneck: {(review.target_bottleneck_summary or 'none')[:260]}",
                        f"- Design plan file: `{plan_artifact_path}` (structural={design_plan.is_structural_change})",
                        f"- Deletions planned: {design_plan.superseded_rules_or_shims_to_delete[:5]}",
                    ]
                )

                challenge_note: str | None = None
                if pre_edit_challenge is not None and design_plan.is_structural_change:
                    cached_challenge = cycle.saved_cycle.get("pre_edit_challenge")
                    if isinstance(cached_challenge, str):
                        challenge_note = cached_challenge or None
                    else:
                        challenge_note = await pre_edit_challenge(design_plan, plan_artifact_path)
                        cycle.saved_cycle["pre_edit_challenge"] = challenge_note or ""
                        self.workflow.persist_cycle_step(
                            cycle.saved_cycle,
                            expected_steering_revision=started_steering_revision,
                        )

                self.current_evolution = await cycle.run_step(
                    "evolution",
                    WorkflowChangeExecution,
                    template="supervisor/evolve_workflow.j2",
                    context={
                        **compact_context,
                        "pool_items": self.workflow.exploration_pool.list(),
                        "design_plan_path": str(plan_artifact_path),
                        "pre_edit_challenge": challenge_note,
                        "excavation": (
                            {
                                "unified_fix_surfaces": self.current_excavation.unified_fix_surfaces,
                                "deeper_root_cause": self.current_excavation.deeper_root_cause,
                            }
                            if self.current_excavation is not None
                            else None
                        ),
                        "design_plan": {
                            "superseded_rules_or_shims_to_delete": design_plan.superseded_rules_or_shims_to_delete,
                            "forward_simulation_and_verification_plan": design_plan.forward_simulation_and_verification_plan,
                        },
                        "step_tool": WorkflowChangeExecution.tool_name,
                    },
                    step="evolve_and_verify_workflow",
                    validate=lambda item: validate_workflow_change_execution(self, item),
                    on_restored=sync_restored_evolution,
                    retry_prompt=(
                        f"Author/refine the candidate workflow per your design plan, verify it in Bash, and submit `{WorkflowChangeExecution.tool_name}`."
                    ),
                )

            decision = await cycle.run_step(
                None,
                SupervisionTurnDecision,
                template="supervisor/decide_turn.j2",
                context={
                    **compact_context,
                    "pool_items": self.workflow.exploration_pool.list(),
                    "review": {
                        "evaluation_complete_and_accurate": review.evaluation_complete_and_accurate,
                        "inaccurate_node_ids": review.inaccurate_node_ids,
                        "requires_workflow_change": should_evolve,
                        "target_bottleneck_summary": review.target_bottleneck_summary,
                    },
                    "evolution": (
                        {
                            "candidate_id": self.current_evolution.candidate_id,
                            "changed_files": self.current_evolution.changed_files,
                            "deployment_mode": self.current_evolution.deployment_mode,
                        }
                        if self.current_evolution is not None
                        else None
                    ),
                    "tool": SupervisionTurnDecision.tool_name,
                },
                step="commit_supervision_decision",
                validate=lambda item: commit_supervision_turn(self, item),
                retry_prompt=(
                    f"Submit your final turn settlement via `{SupervisionTurnDecision.tool_name}`."
                ),
            )
            self.workflow.checkpoint.pending_cycle_state.clear()
            return decision
        finally:
            self.workflow.sync_inner_session_candidate_bindings()
            self.current_review = None
            self.current_excavation = None
            self.current_design_plan = None
            self.current_evolution = None

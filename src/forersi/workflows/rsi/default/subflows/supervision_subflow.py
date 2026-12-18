# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Reactive zero-idle-token `Supervisor` + lazy `Checker` subflow for `RsiDefaultWorkflow`."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from forersi.workflow_runtimes.base_agent import (
    AgentQuotaExhaustedError,
    AgentTransientTurnError,
)
from forersi.workflow_runtimes.checker_challenge import format_challenge_injection
from forersi.workflow_runtimes.session_monitor import SessionSnapshot
from forersi.workflow_runtimes.task_pool_workflow import append_decision_ledger_entry
from forersi.workflow_runtimes.workspace_patches import (
    archive_retired_workspace,
    reclaim_retired_workspaces,
)

from ..agents.checker import CheckerAgent
from ..agents.checker.tools import WorkflowCheckDecision
from ..agents.supervisor import SupervisionTurnDecision, SupervisorAgent
from ..agents.supervisor.tools import WorkflowDesignPlan, resolve_parent_workspace_path

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task import TaskRevision

    from ..workflow import RsiDefaultWorkflow

__all__ = [
    "evaluate_rsi_stage_machine",
    "execute_supervision_decision",
    "resolve_rsi_finish_candidate_id",
    "resolve_supervision_wait_bounds",
    "run_resilient_checker_audit",
    "run_supervision_subflow",
    "settlement_reserve_seconds",
]


async def run_supervision_subflow(workflow: RsiDefaultWorkflow, workspace_id: str) -> bool:
    """Drive reactive `Supervisor` turns, lazy independent `Checker` audits, and inner monitoring.

    Returns `True` when the outer RSI session concluded naturally or stopped via task limits,
    and `False` when pausing temporarily on a rolling provider/model quota window (so running
    detached inner sessions remain alive on their own quotas).

    Supervision loop:
        `ensure_supervisor_member` + snapshot inner session + drain queued wake reasons
            --> `supervisor.run_supervision_turn`:
                  bootstrap `supervise.j2`, then streamlined state machine:
                  `inspect_and_diagnose.j2` -> [any issue -> `excavate_deeper_issues.j2`]
                  -> [change required -> `plan_workflow_design.j2` -> `evolve_workflow.j2`]
                  -> `decide_turn.j2`
            --> `execute_supervision_decision`:
                  +-- `observe`           --> sleep at 0 tokens on `SessionMonitor`
                  +-- `retire_candidate`  --> archive snapshot + mark `retired` + reclaim workspace
                  +-- `promote_candidate` --> independent 2-pass `Checker`:
                  |                             +-- `approved=True`  --> settle `mature` (+ optional `finalize_session`)
                  |                             +-- `approved=False` --> immediate `Supervisor` rework
                  +-- `finish`            --> independent 2-pass `Checker`:
                                                +-- `approved=True`  --> `COMPLETED`
                                                +-- `approved=False` --> immediate `Supervisor` rework
    """
    wake_reasons: tuple[str, ...] = (
        ("session_resumed",) if workflow.resume else ("initial_bootstrap",)
    )
    transient_failures = 0
    pre_deadline_woken = False
    while not workflow.shutting_down and not workflow.task.should_stop:
        revision = workflow.task.current_task
        if revision is None:
            break

        time_budget = revision.task_submission.constraints.time_budget
        if (
            not pre_deadline_woken
            and time_budget is not None
            and time_budget > 0
            and (float(time_budget) - workflow.task.elapsed_seconds)
            <= settlement_reserve_seconds(float(time_budget)) * 1.05
        ):
            pre_deadline_woken = True
            if "initial_bootstrap" not in wake_reasons:
                wake_reasons = tuple(
                    dict.fromkeys((*wake_reasons, "approaching_outer_time_budget"))
                )

        supervisor = await workflow.ensure_supervisor_member(workspace_id)
        workflow.sync_inner_session_candidate_bindings()
        inner_snapshot = workflow.inner_monitor.snapshot(workflow.checkpoint.active_inner_session)
        queued_reasons = tuple(workflow.checkpoint.pending_wake_reasons)
        if queued_reasons:
            wake_reasons = tuple(dict.fromkeys((*wake_reasons, *queued_reasons)))
            workflow.checkpoint.pending_wake_reasons.clear()
        feedback = workflow.checkpoint.pending_feedback
        workflow.checkpoint.pending_feedback = None
        workflow.operator_interrupt.clear()
        cycle_completed = False

        async def run_pre_edit_design_challenge(
            design_plan: WorkflowDesignPlan,
            plan_artifact_path: Path,
            *,
            current_supervisor=supervisor,
            current_revision=revision,
        ) -> str | None:
            _ = design_plan
            transcripts = tuple(current_supervisor.agent_runtime.conversation_files())
            active_checker, challenge = await workflow.run_resilient_checker_turn(
                workspace_id,
                lambda checker_agent: checker_agent.challenge_design(
                    current_revision,
                    target_member=current_supervisor.get_full_name(),
                    trigger_reason="Pre-edit RSI workflow design check before modifying candidate files",
                    transcript_paths=transcripts,
                    artifact_paths=(plan_artifact_path,),
                ),
                retry_delay_seconds=20.0,
            )
            return format_challenge_injection(
                challenge,
                challenger_label=active_checker.agent_name,
            )

        try:
            decision = await supervisor.run_supervision_turn(
                revision,
                wake_reasons=wake_reasons,
                inner_snapshot=inner_snapshot,
                feedback=feedback,
                pre_edit_challenge=run_pre_edit_design_challenge,
            )
            transient_failures = 0
            workflow.checkpoint.supervisor_review_number = supervisor.review_number
            workflow.checkpoint.next_check_after_seconds = decision.next_check_after_seconds
            workflow.checkpoint.wake_after_inner_events = decision.wake_after_inner_events
            if decision.active_inner_session:
                workflow.register_managed_inner_session(
                    decision.active_inner_session, make_active=True
                )
            workflow.sync_inner_session_candidate_bindings()
            workflow.save_checkpoint()
            workflow.request_report_refresh()

            latest_revision = workflow.task.current_task or revision
            finished, immediate_reasons = await execute_supervision_decision(
                workflow,
                latest_revision,
                decision,
                workspace_id=workspace_id,
                supervisor=supervisor,
            )
            cycle_completed = True
        except AgentTransientTurnError as transient_error:
            transient_failures += 1
            if transient_failures >= workflow.config.max_attempts:
                raise
            logger.warning(
                "Supervisor turn interrupted by transient error (recovery {}/{}); retrying in 30s on existing session: {}",
                transient_failures,
                workflow.config.max_attempts,
                transient_error,
            )
            await asyncio.sleep(30.0)
            continue
        except AgentQuotaExhaustedError as quota_error:
            exhausted_role = (
                CheckerAgent if isinstance(quota_error.agent, CheckerAgent) else SupervisorAgent
            )
            if await workflow.failover_exhausted_agent(
                quota_error, required_roles=(exhausted_role,)
            ):
                wake_reasons = ("quota_failover_retry",)
                continue
            workflow.stop_reason = str(quota_error)
            workflow.operator_pause_reason = workflow.stop_reason
            workflow.report_outcome = workflow.stop_reason
            return False
        finally:
            if not cycle_completed and feedback:
                workflow.checkpoint.pending_feedback = (
                    "\n\n".join(
                        part for part in (feedback, workflow.checkpoint.pending_feedback) if part
                    )
                    or None
                )
                workflow.save_checkpoint()

        workflow.save_checkpoint()
        workflow.request_report_refresh()
        if finished or workflow.shutting_down or workflow.task.should_stop:
            return True
        if immediate_reasons:
            wake_reasons = immediate_reasons
            continue
        if workflow.operator_interrupt.is_set() or workflow.checkpoint.pending_wake_reasons:
            wake_reasons = tuple(workflow.checkpoint.pending_wake_reasons) or ("operator_steering",)
            workflow.checkpoint.pending_wake_reasons.clear()
            continue

        timeout_seconds, min_routine_seconds = resolve_supervision_wait_bounds(
            workflow,
            latest_revision,
            requested_seconds=decision.next_check_after_seconds,
            pre_deadline_woken=pre_deadline_woken,
        )
        _, next_reasons = await workflow.inner_monitor.wait_for_wakeup(
            workflow.checkpoint.active_inner_session,
            extra_session_refs=tuple(workflow.checkpoint.managed_inner_sessions),
            timeout_seconds=timeout_seconds,
            wake_after_events=decision.wake_after_inner_events,
            min_routine_interval_seconds=min_routine_seconds,
            interrupt_event=workflow.operator_interrupt,
            on_poll=workflow.refresh_combined_budget_usage,
        )
        extra_reasons = tuple(workflow.checkpoint.pending_wake_reasons)
        workflow.checkpoint.pending_wake_reasons.clear()
        wake_reasons = tuple(dict.fromkeys((*extra_reasons, *next_reasons))) or (
            "scheduled_check_window",
        )
    return True


async def execute_supervision_decision(
    workflow: RsiDefaultWorkflow,
    revision: TaskRevision,
    decision: SupervisionTurnDecision,
    *,
    workspace_id: str = "rsi-workspace",
    supervisor: SupervisorAgent | None = None,
    checker: CheckerAgent | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Execute `Supervisor` retirements and independent `Checker`-gated promotions / completion.

    Settlement flow:
        `decision.action`:
          +-- `observe` -------------> return `(False, ())` (sleep on `SessionMonitor`)
          +-- `retire_candidate` ----> archive diff & reclaim directory -> mark `retired`
          +-- `promote_candidate` ---> `pending_confirmation` -> 2-pass `Checker` -> `mature` (+ optional finalize) or rework
          +-- `finish` --------------> 2-pass `Checker` on settled workflow -> record stop or rework
    """
    if decision.action == "observe":
        return False, ()

    supervisor_name = supervisor.agent_name if supervisor is not None else "supervisor"
    supervisor_model = (
        supervisor.agent_runtime.agent_config.model if supervisor is not None else None
    )

    if decision.action == "retire_candidate":
        assert decision.candidate_id is not None
        candidate = workflow.exploration_pool.get(decision.candidate_id)
        settled_measurements = (
            list(decision.measurements) if decision.measurements else list(candidate.measurements)
        )
        workflow.exploration_pool.update(
            decision.candidate_id,
            status="retired",
            checker_name=supervisor_name,
            checker_model=supervisor_model,
            experiment_result="failed",
            experiment_summary=decision.experiment_summary or "Retired workflow candidate.",
            analysis_summary=decision.analysis_summary,
            measurements=settled_measurements,
            record_entry=f"\n## Retired by Supervisor\n\n{decision.analysis_summary}\n",
        )
        append_decision_ledger_entry(
            workflow.session_directory,
            candidate_id=decision.candidate_id,
            title=candidate.name,
            outcome="retired",
            rationale=decision.analysis_summary or "Retired falsified workflow candidate.",
        )
        if workflow.checkpoint.observing_candidate_id == decision.candidate_id:
            workflow.checkpoint.observing_candidate_id = None
        reclaim_retired_workspaces(
            workflow.exploration_pool,
            workflow.workspaces_directory,
            shared_cache=workflow.shared_cache,
        )
        if decision.continue_immediately:
            return False, ("candidate_retired_continue",)
        return False, ()

    if decision.action == "promote_candidate":
        assert decision.candidate_id is not None
        candidate = workflow.exploration_pool.get(decision.candidate_id)
        prior_status = candidate.status
        if candidate.code_workspace_path and Path(candidate.code_workspace_path).is_dir():
            candidate_directory = workflow.exploration_pool.item_directory(
                decision.candidate_id,
                candidate.name,
            )
            archive_retired_workspace(
                Path(candidate.code_workspace_path),
                candidate_directory / "workspace.patch",
                base_checkout=resolve_parent_workspace_path(workflow, candidate),
            )
        workflow.exploration_pool.update(
            decision.candidate_id,
            status="pending_confirmation",
        )
        try:
            active_checker, verdict = await run_resilient_checker_audit(
                workflow,
                revision,
                decision=decision,
                candidate_id=decision.candidate_id,
                workspace_id=workspace_id,
                checker=checker,
            )
        except BaseException:
            restored = (
                "experimenting"
                if workflow.checkpoint.observing_candidate_id == decision.candidate_id
                else (prior_status if prior_status != "pending_confirmation" else "exploring")
            )
            workflow.exploration_pool.update(decision.candidate_id, status=restored)
            raise

        checker_name = active_checker.agent_name
        checker_model = active_checker.agent_runtime.agent_config.model
        if not verdict.approved:
            restored_status = (
                "experimenting"
                if workflow.checkpoint.observing_candidate_id == decision.candidate_id
                else "exploring"
            )
            workflow.exploration_pool.update(
                decision.candidate_id,
                status=restored_status,
                checker_name=checker_name,
                checker_model=checker_model,
                record_entry=(
                    f"\n## Independent Checker Audit (REWORK REQUESTED)\n\n{verdict.reason}\n"
                ),
            )
            notice = (
                f"[Checker rejected mature promotion for #{decision.candidate_id}] {verdict.reason}"
            )
            previous_feedback = workflow.checkpoint.pending_feedback
            workflow.checkpoint.pending_feedback = (
                f"{previous_feedback}\n\n{notice}" if previous_feedback else notice
            )
            return False, ("checker_rework_requested",)

        settled_measurements = (
            list(decision.measurements) if decision.measurements else list(candidate.measurements)
        )
        adopted_conditions = list(
            dict.fromkeys(
                measurement.condition
                for measurement in settled_measurements
                if measurement.status == "valid"
            )
        )
        followup_block = ""
        if verdict.followup_notes:
            notes = "\n".join(f"- {note}" for note in verdict.followup_notes if note.strip())
            if notes:
                followup_block = f"\n\n### Non-Blocking Follow-up Notes\n\n{notes}"
        workflow.exploration_pool.update(
            decision.candidate_id,
            status="mature",
            experimenter_name=candidate.experimenter_name or supervisor_name,
            experimenter_model=candidate.experimenter_model or supervisor_model,
            checker_name=checker_name,
            checker_model=checker_model,
            experiment_result="succeeded",
            experiment_summary=(
                decision.experiment_summary or "Empirically verified mature workflow directory."
            ),
            analysis_summary=decision.analysis_summary,
            measurements=settled_measurements,
            adopted_conditions=adopted_conditions,
            record_entry=(
                f"\n## Independent Checker Audit (APPROVED — MATURE)\n\n"
                f"{verdict.reason}{followup_block}\n\n"
                f"### Supervisor Settlement Summary\n\n"
                f"{decision.analysis_summary}\n"
            ),
        )
        append_decision_ledger_entry(
            workflow.session_directory,
            candidate_id=decision.candidate_id,
            title=candidate.name,
            outcome="promoted",
            rationale=decision.analysis_summary or "Promoted verified workflow candidate.",
            invariant_note=verdict.reason,
        )
        workflow.write_upstream_graduation_handoff()
        if workflow.checkpoint.observing_candidate_id == decision.candidate_id:
            workflow.checkpoint.observing_candidate_id = None
        if verdict.confirmed_stop_condition or decision.finalize_session:
            stop_condition = verdict.confirmed_stop_condition or decision.confirmed_stop_condition
            if stop_condition:
                workflow.task.confirm_stop_condition(
                    revision,
                    stop_condition,
                    verdict.reason,
                )
            return True, ()
        if decision.continue_immediately:
            return False, ("candidate_promoted_continue",)
        return False, ()

    finish_candidate_id = resolve_rsi_finish_candidate_id(workflow, decision.candidate_id)
    _, verdict = await run_resilient_checker_audit(
        workflow,
        revision,
        decision=decision,
        candidate_id=finish_candidate_id,
        workspace_id=workspace_id,
        checker=checker,
    )

    if not verdict.approved:
        notice = f"[Checker rejected session finish] {verdict.reason}"
        previous_feedback = workflow.checkpoint.pending_feedback
        workflow.checkpoint.pending_feedback = (
            f"{previous_feedback}\n\n{notice}" if previous_feedback else notice
        )
        return False, ("checker_finish_rejected",)

    workflow.write_upstream_graduation_handoff()
    stop_condition = verdict.confirmed_stop_condition or decision.confirmed_stop_condition
    if stop_condition:
        workflow.task.confirm_stop_condition(
            revision,
            stop_condition,
            verdict.reason,
        )
    return True, ()


def resolve_rsi_finish_candidate_id(
    workflow: RsiDefaultWorkflow,
    requested_candidate_id: str | None,
) -> str | None:
    """Resolve the `mature` candidate ID audited by `Checker` on `action='finish'`."""
    if requested_candidate_id and requested_candidate_id.strip():
        cleaned_id = requested_candidate_id.strip().lstrip("#")
        with suppress(FileNotFoundError):
            chosen = workflow.exploration_pool.get(cleaned_id)
            if chosen.status == "mature":
                return chosen.exploration_id
    mature_items = [
        pool_item
        for pool_item in workflow.exploration_pool.list()
        if pool_item.exploration_id is not None and pool_item.status == "mature"
    ]
    mature_derived = [pool_item for pool_item in mature_items if pool_item.exploration_id != "0"]
    if mature_derived:
        return mature_derived[-1].exploration_id
    return mature_items[-1].exploration_id if mature_items else None


async def run_resilient_checker_audit(
    workflow: RsiDefaultWorkflow,
    revision: TaskRevision,
    *,
    decision: SupervisionTurnDecision,
    candidate_id: str | None,
    workspace_id: str,
    checker: CheckerAgent | None = None,
) -> tuple[CheckerAgent, WorkflowCheckDecision]:
    """Run `Checker.review_workflow_submission` with in-place transient backoff and quota failover."""

    async def invoke(active_checker: CheckerAgent) -> WorkflowCheckDecision:
        inner_snapshot = workflow.inner_monitor.snapshot(workflow.checkpoint.active_inner_session)
        candidate_item = (
            workflow.exploration_pool.get(candidate_id) if candidate_id is not None else None
        )
        return await active_checker.review_workflow_submission(
            revision,
            decision=decision,
            candidate=candidate_item,
            inner_snapshot=inner_snapshot,
        )

    return await workflow.run_resilient_checker_turn(
        workspace_id,
        invoke,
        explicit_checker=checker,
        retry_delay_seconds=30.0,
    )


def settlement_reserve_seconds(time_budget: float) -> float:
    """Return the pre-expiry outer reserve window (`30s..1500s`) for final `Checker`-audited promotion."""
    return min(1500.0, max(30.0, min(180.0, time_budget * 0.25), time_budget * 0.12))


def evaluate_rsi_stage_machine(
    workflow: RsiDefaultWorkflow,
    inner_snapshot: object | None,
    inner_context: dict[str, object] | None,
    *,
    pre_deadline_woken: bool = False,
) -> dict[str, object]:
    """Compute advisory factual inner-session health signals for `Supervisor`.

    Stage transitions (works uniformly across scalar-metric tasks like inference/Kaggle and
    qualitative/interactive deliverable tasks like UI/product design):
        [any blocking fault: overlay rollback/reject, blocker, resets, low SSD, unexpected stop]
            --> `anomaly_repair` (preempts normal cycle until resolved)
        [outer pool empty or inner #0 unsettled]
            --> `bootstrap_baseline`
        [approaching outer deadline]
            --> `settlement`
        [early wave (`settled_items < 3`)]
            --> `velocity_and_screening`
        [>= 2 unmerged inner `mature` leaves, stagnation on active workflow, or zero non-#0 `mature` milestones]
            --> `ambition_and_synthesis`
        [inner breakthroughs landed; audit human-facing deliverables & settle `promote_candidate`]
            --> `deliverable_and_ux_polish`
    """
    snapshot = inner_snapshot if isinstance(inner_snapshot, SessionSnapshot) else None
    context = inner_context or {}
    pool_items = workflow.exploration_pool.list()

    anomalies: list[str] = []
    if snapshot is not None and snapshot.exists:
        if snapshot.active_workflow_status in ("rejected", "rolled_back"):
            anomalies.append(
                f"overlay_{snapshot.active_workflow_status}: {snapshot.active_workflow_error or 'fault'}"
            )
        if snapshot.experiment_blocker:
            anomalies.append(f"inner_experiment_blocker: {snapshot.experiment_blocker}")
        if snapshot.state == "stopped" and snapshot.stop_reason:
            anomalies.append(f"inner_session_stopped: {snapshot.stop_reason}")
    resets = context.get("stateful_role_resets")
    if isinstance(resets, dict) and resets:
        anomalies.append(f"stateful_role_resets={resets}")
    disk_free_gib = context.get("disk_free_gib")
    if isinstance(disk_free_gib, int | float) and float(disk_free_gib) < 8.0:
        anomalies.append(f"low_disk_free_gib={disk_free_gib}")

    raw_usage = context.get("usage")
    usage = raw_usage if isinstance(raw_usage, dict) else {}
    unit_utilization = usage.get("time_weighted_unit_utilization")
    raw_nodes = context.get("nodes_summary")
    nodes = raw_nodes if isinstance(raw_nodes, list) else []

    mature_ids: set[str] = set()
    referenced_parents: set[str] = set()
    for node_row in nodes:
        if not isinstance(node_row, dict):
            continue
        node_id = str(node_row.get("id") or "")
        if node_row.get("status") == "mature" and node_id:
            mature_ids.add(node_id)
        for parent_id in node_row.get("parents") or ():
            referenced_parents.add(str(parent_id))
    unmerged_mature_leaves = sorted(
        mature_id
        for mature_id in mature_ids
        if mature_id != "0" and mature_id not in referenced_parents
    )
    raw_catalog = context.get("metric_progress")
    if not isinstance(raw_catalog, list):
        raw_catalog = context.get("comparison_catalog")
    catalog = raw_catalog if isinstance(raw_catalog, list) else []
    has_quantitative_catalog = bool(catalog and isinstance(catalog[0], dict))
    primary_settled_since_best = 0
    if has_quantitative_catalog and isinstance(catalog[0], dict):
        raw_since = catalog[0].get("settled_since_best")
        if isinstance(raw_since, int):
            primary_settled_since_best = raw_since

    observing_candidate_id = workflow.checkpoint.observing_candidate_id
    observed_item = (
        next((item for item in pool_items if item.exploration_id == observing_candidate_id), None)
        if observing_candidate_id and observing_candidate_id != "0"
        else None
    )
    active_workflow_directory: Path | None = None
    if observed_item is not None and observed_item.code_workspace_path:
        with suppress(OSError):
            active_workflow_directory = Path(observed_item.code_workspace_path).resolve()
    elif snapshot is not None and snapshot.active_workflow_dir:
        with suppress(OSError):
            active_workflow_directory = Path(snapshot.active_workflow_dir).resolve()

    def matches_active_workflow(node_row: dict[str, object]) -> bool:
        if active_workflow_directory is None:
            return True
        raw_source = str(node_row.get("workflow_source") or "").strip()
        if not raw_source:
            return False
        with suppress(OSError):
            source_path = Path(raw_source).resolve()
            return (
                source_path == active_workflow_directory
                or source_path.parent == active_workflow_directory
            )
        return False

    active_workflow_rows = [
        node_row
        for node_row in nodes
        if isinstance(node_row, dict)
        and str(node_row.get("id") or "") != "0"
        and node_row.get("status") in ("mature", "retired")
        and matches_active_workflow(node_row)
    ]
    settled_non_baseline = len(active_workflow_rows)
    mature_on_active_workflow = sum(
        1 for node_row in active_workflow_rows if node_row.get("status") == "mature"
    )
    if has_quantitative_catalog:
        stagnating_on_current_workflow = settled_non_baseline >= 3 and (
            primary_settled_since_best >= 3 or len(mature_ids - {"0"}) == 0
        )
    else:
        trailing_retired_streak = 0
        for node_row in reversed(active_workflow_rows):
            if node_row.get("status") == "retired":
                trailing_retired_streak += 1
            else:
                break
        stagnating_on_current_workflow = settled_non_baseline >= 3 and (
            mature_on_active_workflow == 0 or trailing_retired_streak >= 3
        )

    unsettled_outer_ids = [
        item.exploration_id
        for item in pool_items
        if item.exploration_id is not None and item.status in ("exploring", "experimenting")
    ]
    milestone_ready = bool(
        observing_candidate_id
        and observing_candidate_id in unsettled_outer_ids
        and snapshot is not None
        and snapshot.exists
        and snapshot.settled_items >= 1
        and not stagnating_on_current_workflow
    )

    if anomalies:
        stage = "anomaly_repair"
        objective = "Resolve the detected blocking fault in one clean owning-module fix before advancing other goals."
    elif pre_deadline_woken:
        stage = "settlement"
        objective = "Settle verified workflow candidates to `mature` via `promote_candidate` and conclude cleanly before budget expiry."
    elif not pool_items or (
        snapshot is not None and snapshot.exists and not snapshot.baseline_settled
    ):
        stage = "bootstrap_baseline"
        objective = "Initialize `#0`, verify full-workload inner `#0` evaluation accuracy and minute-0 live setup."
    elif snapshot is not None and snapshot.exists and snapshot.settled_items < 3:
        stage = "velocity_and_screening"
        objective = "Compress evaluation turnaround via reusable `shared/` fast-screening funnels and align role quotas with execution capacity."
    elif (
        stagnating_on_current_workflow
        or len(unmerged_mature_leaves) >= 2
        or len(mature_ids - {"0"}) == 0
    ):
        stage = "ambition_and_synthesis"
        objective = (
            "Break inner stagnation: eliminate local-tweak risk aversion by enabling two-step "
            "`mature` stepping-stone decomposition (`adopted_conditions=[]`), unblock multi-parent "
            "`mature` synthesis into one verified trunk, and drive substantive gains toward the task's true ceiling."
        )
    else:
        stage = "deliverable_and_ux_polish"
        objective = "Verify human-facing deliverables, reports, charts, `knowledge_base/`, and recovery flows firsthand while primary outcomes continue advancing, and promote verified workflow candidates."

    if milestone_ready and stage not in ("anomaly_repair", "bootstrap_baseline", "settlement"):
        objective = (
            f"{objective} Bank active candidate `#{observing_candidate_id}` into `mature` via `promote_candidate` "
            "(`continue_immediately=true` when branching the next stage) once its outcome or research-dynamics gain is verified."
        )

    return {
        "stage": stage,
        "prior_stage": workflow.checkpoint.current_stage,
        "focus_objective": objective,
        "anomalies": anomalies,
        "unmerged_mature_leaves": unmerged_mature_leaves,
        "unsettled_outer_candidates": unsettled_outer_ids,
        "ready_for_milestone_promotion": milestone_ready,
        "stagnating_on_current_workflow": stagnating_on_current_workflow,
        "has_quantitative_catalog": has_quantitative_catalog,
        "primary_settled_since_best": primary_settled_since_best,
        "unit_utilization": unit_utilization,
        "disk_free_gib": disk_free_gib,
    }


def resolve_supervision_wait_bounds(
    workflow: RsiDefaultWorkflow,
    revision: TaskRevision,
    *,
    requested_seconds: int,
    pre_deadline_woken: bool = False,
) -> tuple[float, float]:
    """Compute `(timeout_seconds, min_routine_interval_seconds)` honoring Supervisor's schedule.

    Urgent lifecycle events (`overlay_rolled_back`, `overlay_rejected`, `inner_experiment_team_blocked`,
    inner session stop, or operator steering) bypass `min_routine_interval_seconds` and wake in `0s`.
    When an outer `time_budget` is active, caps sleep duration so `Supervisor` always wakes once upon
    entering `settlement_reserve_seconds(time_budget)` (`approaching_outer_time_budget`) to promote
    verified candidates through `Checker` before hard deadline expiry.
    """
    timeout_seconds = max(10.0, float(requested_seconds))
    min_routine_seconds = 15.0
    if workflow.checkpoint.active_inner_session and timeout_seconds > 900.0:
        inner_snapshot = workflow.inner_monitor.snapshot(workflow.checkpoint.active_inner_session)
        if (
            inner_snapshot is not None
            and inner_snapshot.exists
            and inner_snapshot.state == "running"
            and inner_snapshot.settled_items < 2
        ):
            timeout_seconds = min(timeout_seconds, 900.0)
    time_budget = revision.task_submission.constraints.time_budget
    if time_budget is not None and time_budget > 0:
        remaining = max(0.0, float(time_budget) - workflow.task.elapsed_seconds)
        reserve = settlement_reserve_seconds(float(time_budget))
        if not pre_deadline_woken and remaining > reserve:
            timeout_seconds = min(timeout_seconds, max(10.0, remaining - reserve))
        elif 0.0 < remaining <= max(1200.0, reserve):
            timeout_seconds = min(timeout_seconds, max(20.0, remaining * 0.5))
            min_routine_seconds = min(min_routine_seconds, max(10.0, remaining * 0.1))

    return timeout_seconds, min(min_routine_seconds, timeout_seconds)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Coordinate the Experimenter team, menu self-selection, and experiment report settlement.

When the task enables `Experimenter` allocations, `ExperimentSubflow` reuses an existing
`shared/experiment_runbook.md` (or prepares or refreshes one once on the first resident
`Experimenter`), starts resident `Experimenter`s from clean zero-context conversations up to the
configured quota, tracks each queued or active run in a single cohesive `ExperimentEntry` inside
`self.entries`, delegates worker-pool lifecycle and dispatch to `experimenter_pool.py`, shared-pool
exclusivity and warm lineage tracking to `experiment_leases.py`, and checkpoint/fault recovery to
`experiment_recovery.py`, settles mandatory `#0` and resumed interrupted runs first, and wakes idle
`Experimenter`s to inspect the full pending candidate menu and atomically claim or return queued
items themselves. When `Experimenter` is omitted, entries use `mode="external"` and wait for
operator reports relayed via the Coordinator.
"""

import asyncio
import hashlib
import json
import math
from collections import deque
from collections.abc import Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.base_agent import (
    AgentQuotaExhaustedError,
    AgentState,
    AgentTransientTurnError,
    first_recoverable_fault,
)
from forersi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
    ExperimentReport,
    ExperimentReportSubmission,
)
from forersi.workflow_runtimes.exploration_pool import (
    format_seconds,
    read_submission,
)
from forersi.workflow_runtimes.workspace_provisioning import (
    compute_workspace_fingerprint,
    is_populated_checkout_directory,
)

from ..agents.experimenter import ExperimenterAgent
from ..checkpoint import (
    EvaluationMode,
    ExperimentQueueHint,
    InterruptedRunCheckpoint,
    QueuePriority,
)
from .experiment_leases import (
    clear_member_deferrals,
    describe_member_runs,
    describe_member_warm_state,
    describe_peer_runs,
    describe_warm_units,
    free_units,
    free_units_excluding,
    member_leased_units,
    queued_experiment_summaries,
    record_unit_warm_state,
    resolve_queue_blocker,
    resource_assignments,
    time_weighted_unit_utilization,
    unblock_satisfied_deferrals,
    validate_lease_units,
)
from .experiment_recovery import (
    failover_exhausted_experimenter,
    reconcile_experiment_ownership,
    record_fast_shutdown_interruption,
    recover_transient_experimenter,
    settle_failed_member_runs,
)
from .experiment_tracking import (
    AUTO_EARLY_CHECK_MIN_ESTIMATE_SECONDS,
    DEFAULT_CHECK_INTERVAL_SECONDS,
    EXTERNAL_CAPACITY_BACKOFF_SECONDS,
    MAX_CHECK_INTERVAL_SECONDS,
    MIN_CHECK_INTERVAL_SECONDS,
    MIN_OVERRUN_CHECK_SECONDS,
    PID_STALL_CHECK_INTERVAL_SECONDS,
    ExperimentEntry,
    MemberCapacityMode,
    RunningExperiment,
    UnitWarmState,
    is_tracked_pid_running,
    tracked_pid_create_time,
)
from .experimenter_pool import ExperimenterPoolBase

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task import TaskRevision

    from ..workflow import TaskDefaultWorkflow

__all__ = [
    "ExperimentSubflow",
    "ExperimentTrackingState",
]

type ExperimentTrackingState = Literal["running", "waiting_for_capacity"]


class ExperimentSubflow(ExperimenterPoolBase):
    """Drive experiment queueing, candidate menu self-selection, lease actions, and report settlement.

    Worker-pool sizing, quota scaling, dormant reactivation, PID/timer polling, and wave dispatch
    live in `ExperimenterPoolBase` (`experimenter_pool.py`).
    """

    def __init__(self, workflow: "TaskDefaultWorkflow", workspace_id: str) -> None:
        """Initialize shared resource pool, cohesive `entries` map, and Experimenter roster."""
        self.workflow = workflow
        self.workspace_id = workspace_id
        self.exploration_pool = workflow.exploration_pool

        # Single source of truth for every queued, launching, running, or cleanup-held experiment.
        self.entries: dict[str, ExperimentEntry] = {}
        self.restored_pins: dict[str, InterruptedRunCheckpoint] = {}
        self.restored_hints: dict[str, ExperimentQueueHint] = {}

        self.resource_units: dict[str, str] = {}
        self.unit_warm_states: dict[str, UnitWarmState] = {}
        self.members: list[ExperimenterAgent] = []
        self.dormant_members: list[ExperimenterAgent] = []
        self.busy_members: set[ExperimenterAgent] = set()
        self.active_menu_members: set[ExperimenterAgent] = set()
        self.member_capacity: dict[ExperimenterAgent, MemberCapacityMode] = {}
        self.saved_experimenter_names: deque[str] = deque()

        self.pending_team_revision: TaskRevision | None = None
        self.prepared_team_revision: TaskRevision | None = None
        self.retiring_in_flight: set[ExperimenterAgent] = set()
        self.starting_groups: set[asyncio.Task[object]] = set()
        self.runbook_study_attempted = False
        self.runbook_study_in_progress = False
        self.cleanup_in_progress = False
        self.last_cleanup_attempt_at = 0.0
        self.consecutive_team_failures = 0
        self.consecutive_experiment_failures = 0
        self.consecutive_fast_bounces = 0
        self.consecutive_positive_assessments = 0
        self.calibration_history: list[dict[str, object]] = []
        self.last_low_utilization_alert_at = 0.0
        self.dispatch_requested = asyncio.Event()
        self.tracking_changed = asyncio.Event()

    async def run(self) -> None:
        """Coordinate team sizing, background-run reminders, and shared-pool dispatch until stop.

        Called by `TaskDefaultWorkflow.run_workflow`.

        Dispatch loop:
            [if lazy resume now has runnable work] --> schedule `pending_team_revision`
            [if `pending_team_revision` needs online sync/retire] --> launch `prepare_experiment_team`
                --> [if 100% idle pool] clear stale `deferred_by`
                --> [if `can_start_measurements` or draining] --> `dispatch_to_idle_experimenters`
                --> publish waiting-queue blocker to `ExplorationPool` --> await `dispatch_requested`
        """
        preparation: asyncio.Task[None] | None = None
        try:
            async with asyncio.TaskGroup() as tasks:
                watcher = tasks.create_task(self.watch_running_experiments())
                try:
                    while not self.workflow.task.should_stop:
                        self.dispatch_requested.clear()
                        # Restore missing resource holds before offering capacity to another worker.
                        reconcile_experiment_ownership(self, monotonic())
                        current_task = self.workflow.task.current_task
                        experimenter_configured = current_task is not None and any(
                            alloc.quota != 0
                            for alloc in self.workflow.effective_team_roles(
                                current_task.task_submission.agent_team.roles
                            ).get(ExperimenterAgent.role_name, ())
                        )
                        if (
                            experimenter_configured
                            and not self.workflow.agent_scheduler.has_healthy_role_quota(
                                ExperimenterAgent
                            )
                            and (
                                self.has_runnable_team_work()
                                or (
                                    self.workflow.needs_runbook_study()
                                    and not self.runbook_study_attempted
                                )
                            )
                        ):
                            self.workflow.shutting_down = True
                            quota_tail = (
                                self.workflow.agent_scheduler.latest_quota_exhaustion_detail()
                            )
                            suffix = f" ({quota_tail})" if quota_tail else ""
                            raise AgentQuotaExhaustedError(
                                f"Model quota or billing limit reached for all configured Experimenter models.{suffix}"
                            )
                        if (
                            current_task is not None
                            and self.pending_team_revision is None
                            and not self.members
                            and not self.starting_groups
                            and (
                                self.has_runnable_team_work()
                                or (
                                    self.workflow.needs_runbook_study()
                                    and not self.runbook_study_attempted
                                )
                            )
                            and experimenter_configured
                        ):
                            self.pending_team_revision = current_task
                            self.prepared_team_revision = None

                        revision = self.pending_team_revision
                        has_active = any(e.is_active_assignment for e in self.entries.values())
                        can_prepare_team = (
                            revision is not None
                            and (preparation is None or preparation.done())
                            and self.should_run_team_preparation(revision)
                        )
                        if can_prepare_team:
                            assert revision is not None
                            preparation = tasks.create_task(self.prepare_experiment_team(revision))
                            preparation.add_done_callback(lambda _: self.dispatch_requested.set())

                        has_cleanup = any(
                            e.mode == "team" and e.phase == "cleanup_pending"
                            for e in self.entries.values()
                        )
                        if not has_active and not has_cleanup and not self.busy_members:
                            for entry in self.entries.values():
                                entry.deferred_by.clear()

                        # Invariant: Even while new measurement claims are paused for a team resize,
                        # idle Experimenters still check draining background runs and clear cleanup holds.
                        if self.can_start_measurements or has_active or has_cleanup:
                            self.dispatch_to_idle_experimenters(tasks)

                        blocker = resolve_queue_blocker(self)
                        self.exploration_pool.set_experiment_blocker(
                            blocker, set(self.unassigned_waiting_ids)
                        )
                        await self.dispatch_requested.wait()
                finally:
                    watcher.cancel()
        finally:
            self.exploration_pool.set_experiment_blocker(None, set())
            if self.workflow.is_resumable_shutdown:
                changed = False
                for item_id, entry in tuple(self.entries.items()):
                    if entry.deferred_by:
                        entry.deferred_by.clear()
                        changed = True
                    if entry.phase == "running":
                        record_fast_shutdown_interruption(self, item_id)
                        changed = True
                if changed:
                    self.workflow.save_checkpoint()

    # ------------------------------------------------------------------
    # MCP lease, menu claim/return, and capacity controls
    # ------------------------------------------------------------------

    def can_expand_member_lease(self, member: ExperimenterAgent) -> bool:
        """Return True during initial launch/check/reactive turns, False on settle-only retries."""
        if member not in self.busy_members:
            return False
        calls = member.active_step_calls
        return calls is None or (
            calls.expected.step != "settle_experiments" and calls.attempt_number == 1
        )

    def claim_member_experiment(
        self,
        member: ExperimenterAgent,
        exploration_id: str,
        resource_ids: list[str],
        reason: str,
    ) -> dict[str, object]:
        """Atomically claim a queued candidate from the menu onto `member` with `resource_ids`."""
        if (stop_reason := self.workflow.task.stop_reason) is not None:
            raise ValueError(stop_reason)
        if member not in self.members or member.state in (AgentState.RETIRED, AgentState.FAILED):
            raise ValueError("Only active resident Experimenters may claim experiments.")
        clean_id = exploration_id.strip()
        entry = self.entries.get(clean_id)
        remaining_ids = [
            str(row["exploration_id"])
            for row in queued_experiment_summaries(self, member, exclude_id=clean_id)
        ]
        if entry is None:
            raise ValueError(
                f"Exploration item {clean_id!r} is no longer in the experiment queue. "
                f"Remaining unclaimed queued items: {remaining_ids}; free resources: {list(free_units(self))}."
            )
        if entry.is_active_assignment:
            if entry.owner is member:
                updated = self.set_member_resources(
                    member, resource_ids, reason, exploration_id=clean_id
                )
                return {**updated, **self.item_menu_paths(clean_id)}
            holder = (
                entry.owner.get_full_name() if entry.owner is not None else "another Experimenter"
            )
            raise ValueError(
                f"Item #{clean_id} was already claimed by {holder} on {list(entry.leased_units)}. "
                f"Remaining unclaimed queued items: {remaining_ids}; free resources: {list(free_units(self))}."
            )
        if not self.can_start_measurements:
            raise ValueError("New experiment claims are paused while the team resizes.")
        if not entry.is_team_waiting:
            raise ValueError(
                f"Item #{clean_id} cannot be claimed in phase {entry.phase!r}. "
                f"Remaining unclaimed queued items: {remaining_ids}; free resources: {list(free_units(self))}."
            )
        if not self.accepts_experiment_member(entry, member):
            raise ValueError(
                f"Interrupted item #{clean_id} is reserved for {entry.resume_pin.owner if entry.resume_pin else 'its prior owner'}."
            )
        if not self.can_expand_member_lease(member):
            raise ValueError(
                "Claim new experiments during an initial menu or launch turn, not a settle-only retry."
            )

        free_before = set(free_units(self))
        requested = validate_lease_units(
            self, member, clean_id, resource_ids, allow_new_free_units=True
        )
        item = self.exploration_pool.get(clean_id)
        total_units = max(1, len(self.resource_units))
        raw_need = max(1, item.required_units)
        needed = 1 if raw_need > total_units else raw_need
        if len(requested) < needed:
            raise ValueError(
                f"Item #{clean_id} requires at least {needed} resource unit(s), got {list(requested)}. "
                "Claim enough units or call track_experiment(..., state='waiting_for_capacity', required_units=...)."
            )
        if (
            not any(unit in free_before for unit in requested)
            and self.member_capacity.get(member) == "multiplex_once"
        ):
            self.member_capacity.pop(member, None)

        entry.assign_launch(member, requested, monotonic(), note=reason.strip())
        member.turn_claimed_ids.add(clean_id)
        member.record_turn_node_id(clean_id)
        notice = f"{member.get_full_name()} claimed item {clean_id} on {', '.join(requested)}. {reason.strip()}"
        self.exploration_pool.update(
            clean_id,
            status="experimenting",
            experimenter_name=member.agent_name,
            experimenter_model=member.agent_runtime.agent_config.model,
            experiment_summary=None,
            record_entry=f"\n{notice}\n",
        )
        self.workflow.save_checkpoint()
        self.dispatch_requested.set()
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.wake_dispatcher()
        return {
            "exploration_id": clean_id,
            "leased_resources": list(requested),
            "free_resources": list(free_units(self)),
            "active_leases": resource_assignments(self),
            "peer_active_runs": describe_peer_runs(self, member),
            **self.item_menu_paths(clean_id),
        }

    def assess_member_queued_experiment(
        self,
        member: ExperimenterAgent,
        exploration_id: str,
        expected_gain_pct: float,
        rationale: str,
    ) -> dict[str, object]:
        """Record `member`'s independent pre-experiment expected gain (`%`) on a waiting candidate."""
        if (stop_reason := self.workflow.task.stop_reason) is not None:
            raise ValueError(stop_reason)
        if member not in self.members or member.state in (AgentState.RETIRED, AgentState.FAILED):
            raise ValueError("Only active resident Experimenters may assess queued experiments.")
        clean_id = exploration_id.strip().lstrip("#")
        clean_rationale = rationale.strip()
        if not clean_id or not clean_rationale:
            raise ValueError("Both exploration_id and a concise technical rationale are required.")
        if clean_id == BASELINE_ID:
            raise ValueError(
                "Baseline #0 is mandatory and does not take a pre-run gain assessment."
            )
        if not math.isfinite(expected_gain_pct):
            raise ValueError("expected_gain_pct must be a finite percentage.")

        entry = self.entries.get(clean_id)
        if entry is None:
            raise ValueError(f"Exploration item {clean_id!r} is no longer in the experiment queue.")
        if not entry.is_team_waiting:
            raise ValueError(
                f"Item #{clean_id} is already in phase {entry.phase!r}; assess waiting queued items only."
            )

        rounded_gain = round(float(expected_gain_pct), 2)
        actor = member.get_full_name()
        item = self.exploration_pool.get(clean_id)
        frontier_sig = tuple(
            (
                str(row.get("condition") or ""),
                str(row.get("metric") or ""),
                row.get("best_value"),
            )
            for row in self.exploration_pool.comparison_catalog()
        )
        frontier_digest = hashlib.sha256(
            json.dumps(frontier_sig, default=str, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        dedupe_key = (
            f"{item.submitted_workspace_fingerprint or item.code_workspace_path or ''}|"
            f"{frontier_digest}"
        )
        prior_gain = entry.hint.assessed_gain_pct
        prior_rationale = entry.hint.assessed_rationale
        is_duplicate_assessment = (
            entry.hint.assessed_dedupe_key == dedupe_key
            and prior_gain is not None
            and abs(prior_gain - rounded_gain) < 0.05
        )
        entry.hint.assessed_gain_pct = rounded_gain
        entry.hint.assessed_rationale = clean_rationale
        entry.hint.assessed_by = member.agent_name
        entry.hint.assessed_dedupe_key = dedupe_key
        if rounded_gain > 0:
            entry.hint.deferred = False
            if not is_duplicate_assessment:
                self.consecutive_positive_assessments += 1
        else:
            self.consecutive_positive_assessments = 0
        member.turn_assessed_ids.add(clean_id)
        member.record_turn_node_id(clean_id)
        if not is_duplicate_assessment and (
            prior_gain != rounded_gain or prior_rationale != clean_rationale
        ):
            sign = "+" if rounded_gain > 0 else ""
            self.exploration_pool.append_record(
                clean_id,
                f"\n**Pre-experiment assessment ({actor}):** {sign}{rounded_gain:g}% expected vs frontier — {clean_rationale}\n",
            )
        if (
            self.consecutive_positive_assessments >= 5
            and self.consecutive_positive_assessments % 5 == 0
        ):
            self.workflow.request_watchdog_review(
                f"Experimenter triage recorded {self.consecutive_positive_assessments} consecutive "
                "positive assessments with zero retirements, deferrals, or supersessions; audit "
                "queue estimate calibration and pruning discipline."
            )
        self.workflow.save_checkpoint()
        self.workflow.request_report_refresh()
        unassessed_ids = [
            cid
            for cid in self.unassigned_waiting_ids
            if cid != BASELINE_ID
            and (w_entry := self.entries.get(cid)) is not None
            and w_entry.resume_pin is None
            and w_entry.hint.assessed_gain_pct is None
            and not w_entry.hint.deferred
        ]
        return {
            "exploration_id": clean_id,
            "assessed_gain_pct": rounded_gain,
            "assessed_by": member.agent_name,
            "rationale": clean_rationale,
            "unassessed_queued_ids": unassessed_ids,
            "free_resources": list(free_units(self)),
        }

    def return_member_queued_experiment(
        self,
        member: ExperimenterAgent,
        exploration_id: str,
        reason: str,
        *,
        retire: bool = True,
        resources_released: bool = True,
        disposition: Literal["retire", "bounce", "defer", "supersede"] | None = None,
    ) -> dict[str, object]:
        """Return, defer, supersede, or retire a queued or pre-measurement crashed candidate cleanly."""
        from forersi.workflow_runtimes.workspace_patches import reclaim_retired_workspaces

        if (stop_reason := self.workflow.task.stop_reason) is not None:
            raise ValueError(stop_reason)
        if member not in self.members or member.state in (AgentState.RETIRED, AgentState.FAILED):
            raise ValueError("Only active resident Experimenters may return queued experiments.")
        clean_id = exploration_id.strip()
        clean_reason = reason.strip()
        if not clean_id or not clean_reason:
            raise ValueError("Both exploration_id and a concrete reason are required.")
        if clean_id == BASELINE_ID:
            raise ValueError(
                "Baseline #0 must be measured or reported via submit_experiment_report, not returned."
            )

        effective_disposition = disposition or ("retire" if retire else "bounce")
        effective_retire = effective_disposition in ("retire", "supersede")

        entry = self.entries.get(clean_id)
        if entry is None:
            raise ValueError(f"Exploration item {clean_id!r} is no longer in the experiment queue.")
        if entry.resume_pin is not None:
            raise ValueError(
                f"Item #{clean_id} is an interrupted run holding a resume pin; inspect and settle it directly."
            )
        if entry.phase == "cleanup_pending":
            raise ValueError(
                f"Item #{clean_id} is awaiting cleanup confirmation; call confirm_experiment_cleanup instead."
            )
        if effective_disposition == "defer":
            if not entry.is_team_waiting:
                raise ValueError(
                    f"Item #{clean_id} is in phase {entry.phase!r}; `disposition='defer'` applies only to unstarted queued items."
                )
            entry.hint.deferred = True
            entry.hint.priority = "low"
            entry.hint.assessed_rationale = clean_reason
            entry.hint.assessed_by = member.agent_name
            self.consecutive_positive_assessments = 0
            member.turn_assessed_ids.add(clean_id)
            self.exploration_pool.append_record(
                clean_id,
                f"\n**Deferred to back of experiment queue ({member.get_full_name()}):** {clean_reason}\n",
            )
            self.workflow.save_checkpoint()
            self.workflow.request_report_refresh()
            return {
                "exploration_id": clean_id,
                "disposition": "defer",
                "deferred": True,
                "reason": clean_reason,
                "free_resources": list(free_units(self)),
            }
        if entry.phase in ("launching", "running") and entry.owner is not member:
            holder = (
                entry.owner.get_full_name() if entry.owner is not None else "another Experimenter"
            )
            raise ValueError(f"Item #{clean_id} is currently owned by {holder}.")
        if entry.phase == "running":
            if effective_retire:
                raise ValueError(
                    f"Item #{clean_id} already started a process; use retire=False to fast-bounce a pre-measurement "
                    "crash back to its Explorer, or call submit_experiment_report to settle measured findings."
                )
            if not resources_released:
                raise ValueError(
                    f"Stop processes and release locks for item #{clean_id} before fast-bouncing with resources_released=True."
                )
            if (
                entry.running is not None
                and entry.running.pid is not None
                and is_tracked_pid_running(entry.running.pid, entry.running.pid_created_at)
            ):
                raise ValueError(
                    f"Background process {entry.running.pid} for item #{clean_id} is still alive; "
                    "terminate it and verify resources are clean before fast-bouncing."
                )

        # A rejected write must leave the lease, completion watcher and turn retryable.
        item = self.exploration_pool.get(clean_id)
        actor = member.get_full_name()
        if effective_retire:
            self.consecutive_positive_assessments = 0
            label = (
                "Superseded by stronger frontier"
                if effective_disposition == "supersede"
                else "Retired from experiment queue"
            )
            stop_note = f"{label} by {actor}: {clean_reason}"
            self.exploration_pool.update(
                clean_id,
                status="retired",
                cleanup_pending=False,
                experiment_summary=f"{label} ({member.agent_name}): {clean_reason}"[:240],
                branch_stop_reason=stop_note,
                record_entry=f"\n**{label} ({actor}):** {clean_reason}\n",
            )
        else:
            self.exploration_pool.update(
                clean_id,
                status="exploring",
                cleanup_pending=False,
                experiment_result=None,
                experiment_summary=f"Fast-bounced pre-measurement: {clean_reason}"[:240],
                measurements=[],
                record_entry=f"\n**Returned to Explorer pre-measurement ({actor}):** {clean_reason}\n",
            )

        had_leased = bool(entry.leased_units)
        was_running = entry.running is not None
        held_units = entry.claimed_units(self.resource_units)
        self.entries.pop(clean_id, None)
        if was_running:
            self.tracking_changed.set()
            for unit in held_units:
                self.unit_warm_states.pop(unit, None)
        mode = self.member_capacity.get(member)
        if mode == "paused" or (mode == "multiplex_once" and not self.member_running_ids(member)):
            self.member_capacity.pop(member, None)
        member.turn_claimed_ids.discard(clean_id)
        member.turn_settled_ids.add(clean_id)
        member.record_turn_node_id(clean_id)
        exploration = getattr(self.workflow, "exploration", None)

        entry.completion.cancel()
        if effective_retire:
            if exploration is not None:
                if (
                    item.explorer_name
                    and (author_slot := exploration.slots.get(item.explorer_name)) is not None
                ):
                    author_slot.rounds_without_progress += 1
                exploration.record_settlement_telemetry(clean_id, published=False)
            protected = (
                exploration.active_continuation_parent_ids() if exploration is not None else ()
            )
            reclaim_retired_workspaces(
                self.exploration_pool,
                self.workflow.workspaces_directory,
                protected_parent_ids=protected,
                shared_cache=self.workflow.shared_cache,
            )
        else:
            self.consecutive_fast_bounces += 1
            bounce_feedback = (
                f"Pre-measurement fast-bounce from {actor} (repair directly in-node and verify via "
                f"shared/local preflight before re-submitting):\n\n{clean_reason}"
            )
            if exploration is not None:
                exploration.enqueue_fast_fix_implementation(clean_id, feedback=bounce_feedback)
            if self.consecutive_fast_bounces >= 2 and self.consecutive_fast_bounces % 2 == 0:
                self.workflow.request_watchdog_review(
                    f"{self.consecutive_fast_bounces} consecutive candidates fast-bounced before valid "
                    "measurement; audit whether Explorers and shared/ preflight scripts are missing "
                    "symbol, compilation, or command/startup verification."
                )

        if had_leased:
            unblock_satisfied_deferrals(self, released_owner=member, exclude_item_id=clean_id)
        self.workflow.save_checkpoint()
        self.workflow.request_report_refresh()
        self.dispatch_requested.set()
        if exploration is not None:
            exploration.wake_dispatcher()
        return {
            "exploration_id": clean_id,
            "disposition": effective_disposition,
            "status": "retired" if effective_retire else "returned_to_explorer",
            "free_resources": list(free_units(self)),
            "queued_count": len(self.unassigned_waiting_ids),
        }

    def item_menu_paths(self, item_id: str) -> dict[str, str]:
        """Return workspace, artifact, record, and report file paths for `item_id`."""
        item = self.exploration_pool.get(item_id)
        artifacts_dir = (
            self.exploration_pool.item_directory(item_id, item.name) / "artifacts"
        ).resolve()
        return {
            "code_workspace_path": str(item.code_workspace_path or ""),
            "artifacts_directory": str(artifacts_dir),
            "exploration_record_path": str(
                self.exploration_pool.exploration_record_path(item_id, name=item.name)
            ),
            "report_path": str(
                self.exploration_pool.item_file(item_id, EXPERIMENT_REPORT_FILENAME, name=item.name)
            ),
            "report_markdown_path": str(
                self.exploration_pool.item_file(
                    item_id, EXPERIMENT_REPORT_MARKDOWN_FILENAME, name=item.name
                )
            ),
        }

    def set_member_resources(
        self,
        member: ExperimenterAgent,
        resource_ids: list[str],
        reason: str,
        *,
        exploration_id: str | None = None,
    ) -> dict[str, object]:
        """Atomically expand, shrink, or swap the resource lease for an active experiment (`set_experiment_resources`)."""
        if (stop_reason := self.workflow.task.stop_reason) is not None:
            raise ValueError(stop_reason)
        if member not in self.members or member.state in (AgentState.RETIRED, AgentState.FAILED):
            raise ValueError("Only active resident Experimenters may lease measurement resources.")
        has_active = any(e.is_active_assignment for e in self.entries.values())
        if not self.can_start_measurements and not has_active:
            raise ValueError("Resource lease changes are paused while the team resizes.")
        if not self.can_expand_member_lease(member):
            raise ValueError(
                "Adjust experiment resource leases during the initial launch or status-check turn."
            )

        target_id = self.resolve_owned_experiment_id(member, exploration_id)
        entry = self.entries[target_id]
        requested = validate_lease_units(
            self, member, target_id, resource_ids, allow_new_free_units=True
        )
        prior_units = entry.leased_units
        entry.leased_units = requested
        if entry.phase == "launching" and reason.strip():
            entry.launch_note = reason.strip()
        if entry.phase == "running" and entry.running is not None:
            added_units = set(requested) - set(prior_units)
            if added_units:
                target_item = self.exploration_pool.get(target_id)
                record_unit_warm_state(
                    self,
                    added_units,
                    owner=member,
                    item_id=target_id,
                    parent_ids=target_item.parent_exploration_ids,
                    note=entry.running.note or reason,
                )

        notice = (
            f"{member.get_full_name()} leased {', '.join(requested)} for item {target_id}. {reason}"
        )
        self.exploration_pool.append_record(target_id, f"\n{notice}\n")
        if set(prior_units) - set(requested):
            unblock_satisfied_deferrals(self, released_owner=member)
        self.workflow.save_checkpoint()
        self.dispatch_requested.set()
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.wake_dispatcher()
        return {
            "exploration_id": target_id,
            "leased_resources": list(requested),
            "free_resources": list(free_units(self)),
            "active_leases": resource_assignments(self),
            "peer_active_runs": describe_peer_runs(self, member),
        }

    def set_member_capacity(
        self,
        member: ExperimenterAgent,
        accept_additional: bool,
        reason: str,
        *,
        pause_member: bool = False,
    ) -> dict[str, object]:
        """Record an Experimenter's leased-unit multiplexing opt-in or host-saturation pause."""
        if (stop_reason := self.workflow.task.stop_reason) is not None:
            raise ValueError(stop_reason)
        if member not in self.members or member.state in (AgentState.RETIRED, AgentState.FAILED):
            raise ValueError("Only active resident Experimenters may update capacity.")
        if accept_additional and pause_member:
            raise ValueError("Cannot set both accept_additional=True and pause_member=True.")

        has_active_load = any(
            e.is_active_assignment and e.owner is member for e in self.entries.values()
        )
        if accept_additional:
            self.member_capacity[member] = "multiplex_once"
            clear_member_deferrals(self, member)
        elif pause_member and has_active_load:
            self.member_capacity[member] = "paused"
        else:
            self.member_capacity.pop(member, None)

        self.dispatch_requested.set()
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.wake_dispatcher()
        mode = self.member_capacity.get(member, "normal")
        return {
            "accept_additional": mode == "multiplex_once",
            "new_dispatches_paused": mode == "paused",
            "reason": reason,
            "free_resources": list(free_units(self)),
            "queued_count": len(self.unassigned_waiting_ids),
        }

    # ------------------------------------------------------------------
    # Experiment queueing, execution turns, and report settlement
    # ------------------------------------------------------------------

    def queue_exploration_item_for_experiment(
        self,
        exploration_item_id: str,
        *,
        priority: QueuePriority | None = None,
        evaluation_mode: EvaluationMode | None = None,
    ) -> asyncio.Future[str] | None:
        """Enqueue an approved exploration item for measurement and return its completion `Future`.

        Called by `ExplorationSubflow.implement_item` and baseline measurement setup.

        Routing flow:
            `Experimenter` role present --> `ExperimentEntry(mode='team', phase='queued')`
            `Experimenter` role omitted --> `ExperimentEntry(mode='external', phase='queued')`
        """
        if self.workflow.task.should_stop:
            return None
        exploration_item = self.exploration_pool.get(exploration_item_id)
        if exploration_item.experiment_result is not None:
            raise ValueError(
                f"Exploration item {exploration_item_id} already has a report. Submit a child item for new work."
            )
        if (
            exploration_item.status != "exploring"
            or not exploration_item.code_workspace_path
            or not exploration_item.experiment_spec
        ):
            raise ValueError(f"Exploration item {exploration_item_id} has no runnable experiment.")

        revision = self.workflow.task.current_task
        assert revision is not None
        team_measures = bool(
            self.workflow.effective_team_roles(revision.task_submission.agent_team.roles).get(
                ExperimenterAgent.role_name
            )
        )
        owner_label = "Experimenter queue" if team_measures else "External operator"
        units_line = (
            f"Required resource units: {exploration_item.required_units}\n\n"
            if exploration_item.required_units > 1
            else ""
        )
        record = (
            f"\n## Experiment\n\nAssigned to: {owner_label}\n\n{units_line}"
            f"Working directory: `{exploration_item.code_workspace_path}`\n\n"
            f"{exploration_item.experiment_spec}\n"
        )
        if not team_measures:
            path = self.exploration_pool.item_file(
                exploration_item_id,
                EXPERIMENT_REPORT_FILENAME,
                name=exploration_item.name,
            )
            md_path = path.with_name(EXPERIMENT_REPORT_MARKDOWN_FILENAME)
            record += f"\nExternal report Markdown: `{md_path}`\nExternal report file: `{path}`\n"
        self.exploration_pool.update(
            exploration_item_id,
            status="queued_for_experiment",
            record_entry=record,
        )
        saved_hint = self.restored_hints.pop(exploration_item_id, None)
        resolved_priority = (
            priority
            if priority is not None
            else (saved_hint.priority if saved_hint is not None else "normal")
        )
        resolved_eval_mode = (
            evaluation_mode
            if evaluation_mode is not None
            else (saved_hint.evaluation_mode if saved_hint is not None else None)
        )
        completion: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        entry = ExperimentEntry(
            exploration_id=exploration_item_id,
            completion=completion,
            mode="team" if team_measures else "external",
            hint=ExperimentQueueHint(
                priority=resolved_priority,
                evaluation_mode=resolved_eval_mode,
                assessed_gain_pct=saved_hint.assessed_gain_pct if saved_hint is not None else None,
                assessed_rationale=saved_hint.assessed_rationale
                if saved_hint is not None
                else None,
                assessed_by=saved_hint.assessed_by if saved_hint is not None else None,
            ),
        )
        if team_measures and exploration_item_id == BASELINE_ID:
            self.entries = {exploration_item_id: entry, **self.entries}
        else:
            self.entries[exploration_item_id] = entry
        self.workflow.save_checkpoint()
        self.dispatch_requested.set()
        return completion

    async def select_and_measure_menu(
        self,
        member: ExperimenterAgent,
        menu_item_ids: tuple[str, ...],
        *,
        wave_index: int = 1,
        wave_size: int = 1,
        wave_peers: tuple[str, ...] = (),
        triage_only: bool = False,
    ) -> None:
        """Wake `member` to self-select, claim, launch, assess, or return items from `menu_item_ids`."""
        failure_reason: str | None = None
        transient_interrupted = False
        member.turn_settled_ids.clear()
        member.turn_claimed_ids.clear()
        member.turn_assessed_ids.clear()
        member.triage_only_turn = triage_only
        try:
            if not self.can_start_measurements:
                return
            failure_reason = await member.run_experiments(
                (),
                menu_item_ids=menu_item_ids,
                wave_index=wave_index,
                wave_size=wave_size,
                wave_peers=wave_peers,
            )
            self.consecutive_team_failures = 0
        except AgentQuotaExhaustedError as error:
            await failover_exhausted_experimenter(self, member, error)
        except AgentTransientTurnError as error:
            transient_interrupted = True
            await recover_transient_experimenter(self, member, error)
        except BaseException as error:
            if first_recoverable_fault(error) is not None:
                self.workflow.shutting_down = True
            raise
        finally:
            member.triage_only_turn = False
            self.active_menu_members.discard(member)
            self.busy_members.discard(member)
            if not transient_interrupted:
                for item_id in tuple(member.turn_claimed_ids):
                    entry = self.entries.get(item_id)
                    if entry is not None and entry.phase == "launching" and entry.owner is member:
                        if self.workflow.is_resumable_shutdown:
                            record_fast_shutdown_interruption(self, item_id, fallback_owner=member)
                        else:
                            self.finish_measurement(
                                item_id,
                                member.unsettled_report(
                                    failure_reason or "Measurement interrupted."
                                ),
                            )
            if (
                failure_reason is not None or transient_interrupted
            ) and not self.workflow.shutting_down:
                should_backoff_all = (
                    not triage_only
                    and not member.turn_settled_ids
                    and not member.turn_claimed_ids
                    and not member.turn_assessed_ids
                )
                if should_backoff_all or triage_only:
                    backoff = monotonic() + EXTERNAL_CAPACITY_BACKOFF_SECONDS
                    backed_off = False
                    for cid in menu_item_ids:
                        c_entry = self.entries.get(cid)
                        if c_entry is None or not c_entry.is_team_waiting:
                            continue
                        if triage_only and c_entry.hint.assessed_gain_pct is not None:
                            continue
                        c_entry.retry_not_before = max(c_entry.retry_not_before, backoff)
                        backed_off = True
                    if backed_off:
                        self.tracking_changed.set()
            settle_failed_member_runs(self, member)
            self.workflow.save_checkpoint()
            if not self.workflow.shutting_down:
                self.dispatch_requested.set()

    async def measure_exploration_items(
        self,
        member: ExperimenterAgent,
        exploration_item_ids: tuple[str, ...],
    ) -> None:
        """Start or complete one or more concurrently assigned items on `member`.

        Measurement turn lifecycle:
            record initial shared-pool leases & `status="experimenting"` --> `member.run_experiments`
                +-- `submit_experiment_report`  --> lease released to shared pool in `finish_measurement`
                +-- `track_experiment(running)` --> lease retained in `entry.running` for watcher
                +-- `track_experiment(waiting_for_capacity)` --> lease returned to shared pool
                +-- unsettled / error / cancel  --> resumable on fast shutdown, else `cleanup_pending`
        """
        failure_reason: str | None = None
        transient_interrupted = False
        member.turn_settled_ids.clear()
        member.turn_claimed_ids.clear()
        try:
            if not self.can_start_measurements:
                for item_id in exploration_item_ids:
                    entry = self.entries.get(item_id)
                    if entry is not None and entry.phase == "launching" and entry.owner is member:
                        entry.cancel_unstarted_launch()
                return
            free = free_units(self)
            assignments: list[tuple[str, str]] = []
            for item_id in exploration_item_ids:
                leased = self.entries[item_id].leased_units
                assert leased
                grant = (
                    f"Leased for item {item_id}: {', '.join(leased)} "
                    f"(free shared pool: {', '.join(free) or 'none'})."
                )
                record_note = (
                    f"{member.get_full_name()} leased {', '.join(leased)} for item {item_id}."
                )
                self.exploration_pool.update(
                    item_id,
                    status="experimenting",
                    experimenter_name=member.agent_name,
                    experimenter_model=member.agent_runtime.agent_config.model,
                    experiment_summary=None,
                    record_entry=f"\n{record_note}\n",
                )
                assignments.append((item_id, grant))
            self.workflow.save_checkpoint()
            failure_reason = await member.run_experiments(assignments)
            self.consecutive_team_failures = 0
        except AgentQuotaExhaustedError as error:
            await failover_exhausted_experimenter(self, member, error)
        except AgentTransientTurnError as error:
            transient_interrupted = True
            await recover_transient_experimenter(self, member, error)
        except BaseException as error:
            if first_recoverable_fault(error) is not None:
                self.workflow.shutting_down = True
            raise
        finally:
            self.busy_members.discard(member)
            if not transient_interrupted:
                for item_id in (*exploration_item_ids, *tuple(member.turn_claimed_ids)):
                    entry = self.entries.get(item_id)
                    if entry is not None and entry.phase == "launching" and entry.owner is member:
                        if self.workflow.is_resumable_shutdown:
                            record_fast_shutdown_interruption(self, item_id, fallback_owner=member)
                        else:
                            self.finish_measurement(
                                item_id,
                                member.unsettled_report(
                                    failure_reason or "Measurement interrupted."
                                ),
                            )
            settle_failed_member_runs(self, member)
            self.workflow.save_checkpoint()
            if not self.workflow.shutting_down:
                self.dispatch_requested.set()

    async def check_member_experiments(
        self,
        member: ExperimenterAgent,
        due_ids: tuple[str, ...],
    ) -> None:
        """Run a status-check turn on `member` for due or exited background experiments."""
        failure_reason: str | None = None
        transient_interrupted = False
        member.turn_settled_ids.clear()
        member.turn_claimed_ids.clear()
        try:
            if not self.workflow.task.should_stop:
                failure_reason = await member.check_experiments(due_ids)
                self.consecutive_team_failures = 0
        except AgentQuotaExhaustedError as error:
            await failover_exhausted_experimenter(self, member, error)
        except AgentTransientTurnError as error:
            transient_interrupted = True
            await recover_transient_experimenter(self, member, error)
        except BaseException as error:
            if first_recoverable_fault(error) is not None:
                self.workflow.shutting_down = True
            raise
        finally:
            self.busy_members.discard(member)
            if not transient_interrupted:
                for item_id in due_ids:
                    entry = self.entries.get(item_id)
                    if (
                        entry is not None
                        and entry.phase == "running"
                        and entry.owner is member
                        and item_id not in member.turn_settled_ids
                    ):
                        if self.workflow.is_resumable_shutdown:
                            record_fast_shutdown_interruption(self, item_id, fallback_owner=member)
                        else:
                            self.finish_measurement(
                                item_id,
                                member.unsettled_report(
                                    failure_reason or "Experiment status check did not settle."
                                ),
                            )
            settle_failed_member_runs(self, member)
            self.workflow.save_checkpoint()
            if not self.workflow.shutting_down:
                self.dispatch_requested.set()

    async def reclaim_member_cleanup_holds(
        self,
        member: ExperimenterAgent,
        cleanup_ids: tuple[str, ...],
    ) -> None:
        """Dispatch an idle Experimenter to verify and release `cleanup_pending` resource holds."""
        try:
            if not self.workflow.task.should_stop:
                await member.reclaim_cleanup_holds(cleanup_ids)
                self.consecutive_team_failures = 0
        except AgentQuotaExhaustedError as error:
            await failover_exhausted_experimenter(self, member, error)
        except AgentTransientTurnError as error:
            await recover_transient_experimenter(self, member, error)
        except BaseException as error:
            if first_recoverable_fault(error) is not None:
                self.workflow.shutting_down = True
            raise
        finally:
            self.cleanup_in_progress = False
            self.busy_members.discard(member)
            still_held = self.pool_cleanup_pending_ids()
            if still_held:
                self.last_cleanup_attempt_at = monotonic()
                self.tracking_changed.set()
            else:
                self.last_cleanup_attempt_at = 0.0
            self.workflow.save_checkpoint()
            if not self.workflow.shutting_down:
                self.dispatch_requested.set()

    def pool_cleanup_pending_ids(self) -> tuple[str, ...]:
        """Return sorted exploration IDs holding `cleanup_pending` resources in `ExplorationPool`."""
        held: list[str] = []
        for item_id, entry in self.entries.items():
            if entry.mode != "team" or entry.phase != "cleanup_pending":
                continue
            with suppress(FileNotFoundError):
                if self.exploration_pool.get(item_id).cleanup_pending:
                    held.append(item_id)
        return tuple(sorted(held, key=lambda key: (0, int(key)) if key.isdecimal() else (1, key)))

    def track_member_experiment(
        self,
        member: ExperimenterAgent,
        exploration_id: str,
        state: ExperimentTrackingState,
        note: str,
        *,
        experiment_commands: list[str] | None = None,
        estimated_seconds: int | None = None,
        pid: int | None = None,
        check_after_seconds: float | None = None,
        resource_ids: list[str] | None = None,
        required_units: int | None = None,
    ) -> dict[str, object]:
        """Register background execution or team-wide capacity deferral (`track_experiment` MCP tool)."""
        if (stop_reason := self.workflow.task.stop_reason) is not None:
            raise ValueError(stop_reason)
        entry = self.entries.get(exploration_id)
        if entry is None:
            raise ValueError(
                f"Exploration item {exploration_id!r} is not an active unsettled or queued experiment."
            )
        if entry.is_team_waiting:
            if state == "waiting_for_capacity":
                return self.defer_member_experiment(
                    member, entry, note, required_units=required_units
                )
            if not resource_ids:
                raise ValueError(
                    f"Item #{exploration_id} has not been claimed yet; call claim_experiment(exploration_id={exploration_id!r}, "
                    "resource_ids=[...], reason=...) first or pass resource_ids=[...] to claim and track in one call."
                )
            self.claim_member_experiment(member, exploration_id, resource_ids, note)
            entry = self.entries[exploration_id]
        elif not entry.is_active_assignment or entry.owner is not member:
            raise ValueError(
                f"Exploration item {exploration_id!r} is not an active unsettled assignment on your session."
            )

        if state == "waiting_for_capacity":
            return self.defer_member_experiment(member, entry, note, required_units=required_units)

        item = self.exploration_pool.get(exploration_id)
        existing = entry.running
        resolved_commands = (
            experiment_commands if experiment_commands is not None else item.experiment_commands
        )
        resolved_estimate = (
            estimated_seconds if estimated_seconds is not None else item.estimated_seconds
        )
        if existing is None and not resolved_commands:
            raise ValueError(
                "Supply non-empty experiment_commands (the concrete command(s) launched for this run) "
                "when tracking state='running'."
            )

        if pid is not None and pid < 0:
            raise ValueError(
                "pid must be a positive OS process ID (or 0 / omitted when no local PID applies)."
            )
        tracked_pid: int | None = None
        pid_created_at: float | None = None
        pid_exited = False
        if pid is not None and pid > 0:
            tracked_pid = pid
            pid_created_at = tracked_pid_create_time(pid)
            pid_exited = not is_tracked_pid_running(pid, pid_created_at)
        elif pid is None and existing is not None and existing.pid is not None:
            previous_pid_exited = existing.pid_exited or not is_tracked_pid_running(
                existing.pid,
                existing.pid_created_at,
            )
            if not previous_pid_exited:
                tracked_pid = existing.pid
                pid_created_at = existing.pid_created_at

        now = monotonic()
        started_at = existing.started_at if existing is not None else now
        remaining_estimate = (
            max(0.0, resolved_estimate - (now - started_at))
            if resolved_estimate is not None
            else None
        )

        # Stage: Schedule coarse periodic progress inspections (`periodic_progress_check`) on long
        # multi-minute runs (`>= 360s`) without short-interval polling churn, while OS `pid` exit
        # and `report_file_ready` still wake within 2s on fast completion.
        early_check_scheduled = False
        if check_after_seconds is not None:
            interval = max(
                MIN_CHECK_INTERVAL_SECONDS,
                min(MAX_CHECK_INTERVAL_SECONDS, float(check_after_seconds)),
            )
            early_check_scheduled = True
        elif tracked_pid is not None:
            is_long_run = (
                resolved_estimate is not None
                and resolved_estimate >= AUTO_EARLY_CHECK_MIN_ESTIMATE_SECONDS
            ) or (now - started_at) >= AUTO_EARLY_CHECK_MIN_ESTIMATE_SECONDS
            if is_long_run and (remaining_estimate is None or remaining_estimate > 240.0):
                base_est = (
                    float(resolved_estimate)
                    if resolved_estimate is not None
                    else AUTO_EARLY_CHECK_MIN_ESTIMATE_SECONDS
                )
                interval = min(480.0, max(240.0, base_est * 0.35))
                early_check_scheduled = True
            elif remaining_estimate is not None and remaining_estimate > 0:
                interval = min(
                    MAX_CHECK_INTERVAL_SECONDS,
                    max(MIN_OVERRUN_CHECK_SECONDS, remaining_estimate * 1.25 + 30.0),
                )
            elif (
                remaining_estimate is not None
                and existing is not None
                and not existing.overrun_woken
            ):
                interval = MIN_OVERRUN_CHECK_SECONDS
            else:
                interval = PID_STALL_CHECK_INTERVAL_SECONDS
        else:
            interval = (
                min(480.0, max(240.0, float(resolved_estimate) * 0.35))
                if resolved_estimate is not None
                and resolved_estimate >= AUTO_EARLY_CHECK_MIN_ESTIMATE_SECONDS
                else DEFAULT_CHECK_INTERVAL_SECONDS
            )
            early_check_scheduled = True

        next_check_at = now if pid_exited else now + interval
        current_lease = entry.leased_units
        if resource_ids is not None:
            leased_units = validate_lease_units(
                self,
                member,
                exploration_id,
                resource_ids,
                allow_new_free_units=self.can_expand_member_lease(member),
            )
        else:
            leased_units = tuple(unit for unit in current_lease if unit in self.resource_units)
            if not leased_units:
                raise ValueError(
                    "Lease at least one resource unit with set_experiment_resources before tracking a running experiment."
                )

        # A reminder or a new estimate is not evidence of process or artifact progress.
        same_run = (
            existing is not None
            and tracked_pid == existing.pid
            and pid_created_at == existing.pid_created_at
        )
        overrun_deadline = (
            started_at
            + max(
                float(resolved_estimate) * 1.25,
                float(resolved_estimate) + MIN_OVERRUN_CHECK_SECONDS,
            )
            if resolved_estimate is not None
            else None
        )
        entry.start_running(
            member,
            leased_units,
            RunningExperiment(
                started_at=started_at,
                next_check_at=next_check_at,
                note=note,
                pid=tracked_pid,
                pid_created_at=pid_created_at,
                pid_exited=pid_exited,
                last_sampled_at=existing.last_sampled_at if same_run else 0.0,
                last_activity_at=existing.last_activity_at if same_run else now,
                stalled_owner=existing.stalled_owner if same_run else None,
                last_activity_signature=existing.last_activity_signature if same_run else None,
                stall_wake_count=existing.stall_wake_count if same_run else 0,
                early_check_scheduled=early_check_scheduled,
                early_check_woken=False,
                overrun_woken=overrun_deadline is not None and now >= overrun_deadline,
                wake_reason="pid_exited" if pid_exited else None,
            ),
        )
        if set(current_lease) - set(leased_units):
            unblock_satisfied_deferrals(self, released_owner=member)

        record_entry = None
        commands_changed = resolved_commands != item.experiment_commands
        if (
            existing is None
            or existing.note != note
            or current_lease != leased_units
            or commands_changed
        ):
            stamp = datetime.now(UTC).astimezone().strftime("%H:%M:%S")
            pid_suffix = f" (PID {tracked_pid})" if tracked_pid is not None else ""
            units_text = ", ".join(leased_units)
            est_suffix = (
                f" (est. {format_seconds(resolved_estimate)})"
                if resolved_estimate is not None
                else ""
            )
            entry_lines = [
                f"\n- [{stamp}] Running on {member.get_full_name()} [{units_text}]{est_suffix}{pid_suffix}: {note}"
            ]
            if commands_changed:
                cmd_block = "\n".join(resolved_commands)
                entry_lines.append(f"\n```sh\n{cmd_block}\n```")
            record_entry = "\n".join(entry_lines) + "\n"
        record_unit_warm_state(
            self,
            leased_units,
            owner=member,
            item_id=exploration_id,
            parent_ids=item.parent_exploration_ids,
            note=note,
            now=now,
        )
        self.exploration_pool.update(
            exploration_id,
            status="experimenting",
            experiment_commands=resolved_commands,
            estimated_seconds=resolved_estimate,
            experiment_summary=None,
            record_entry=record_entry,
        )
        member.turn_settled_ids.add(exploration_id)
        self.workflow.save_checkpoint()
        self.tracking_changed.set()
        self.dispatch_requested.set()
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.wake_dispatcher()
        result: dict[str, object] = {
            "exploration_id": exploration_id,
            "state": "running",
            "leased_resources": list(leased_units),
            "free_resources": list(free_units(self)),
            "pid": tracked_pid,
            "pid_running": (not pid_exited) if tracked_pid is not None else None,
            "next_check_in_seconds": round(max(0.0, next_check_at - now), 1),
        }
        if pid_exited and tracked_pid is not None:
            result["notice"] = (
                f"Process {tracked_pid} has already exited; submit_experiment_report now if finished, "
                "or inspect its output on the immediate status check."
            )
        return result

    def defer_member_experiment(
        self,
        member: ExperimenterAgent,
        entry: ExperimentEntry,
        note: str,
        *,
        required_units: int | None = None,
    ) -> dict[str, object]:
        """Return an unstarted experiment's pre-lease to the shared pool and wait for capacity."""
        exploration_id = entry.exploration_id
        if (
            entry.phase == "running"
            and entry.running is not None
            and entry.running.pid is not None
            and is_tracked_pid_running(entry.running.pid, entry.running.pid_created_at)
        ):
            raise ValueError(
                f"Background process {entry.running.pid} for experiment {exploration_id!r} is still alive; "
                "terminate it first before deferring to waiting_for_capacity, keep tracking with state='running', "
                "or submit its report."
            )
        total_units = len(self.resource_units)
        if required_units is not None and required_units < 1:
            raise ValueError("required_units must be at least 1.")
        item = self.exploration_pool.get(exploration_id)
        eff_req = required_units if required_units is not None else item.required_units
        if eff_req > total_units:
            raise ValueError(
                f"required_units ({eff_req}) exceeds total configured resource units "
                f"({total_units}: {', '.join(self.resource_units)}). Submit an experiment report "
                "documenting the resource blocker instead of waiting indefinitely."
            )
        other_claiming = any(
            other_id != exploration_id
            and other.mode == "team"
            and (
                other.phase in ("launching", "running", "cleanup_pending")
                or other.resume_pin is not None
            )
            for other_id, other in self.entries.items()
        )
        free_after_release = len(free_units_excluding(self, exploration_id))
        waiting_on_peer_lease = other_claiming and free_after_release < eff_req
        now = monotonic()
        backoff_until = 0.0 if waiting_on_peer_lease else now + EXTERNAL_CAPACITY_BACKOFF_SECONDS

        had_running = entry.running is not None
        had_leased = bool(entry.leased_units)
        healthy_peers = [
            m for m in self.members if m.state not in (AgentState.RETIRED, AgentState.FAILED)
        ]
        unit_word = "unit" if eff_req == 1 else "units"
        pool_updates: dict[str, object] = {
            "status": "queued_for_experiment",
            "experiment_summary": None,
            "record_entry": (
                f"\nDeferred by {member.get_full_name()} (waiting for {eff_req} {unit_word}): {note}\n"
            ),
        }
        if eff_req != item.required_units:
            pool_updates["required_units"] = eff_req
        self.exploration_pool.update(
            exploration_id,
            changes={k: v for k, v in pool_updates.items() if k != "record_entry"},
            record_entry=str(pool_updates["record_entry"]),
        )
        entry.defer_to_queue(
            member,
            peers=healthy_peers,
            backoff_until=backoff_until,
        )
        member.turn_claimed_ids.discard(exploration_id)
        member.record_turn_node_id(exploration_id)
        if had_running or backoff_until > 0.0:
            self.tracking_changed.set()
        if self.member_capacity.get(member) == "multiplex_once":
            self.member_capacity.pop(member, None)
        member.turn_settled_ids.add(exploration_id)
        if had_running or had_leased:
            unblock_satisfied_deferrals(self, released_owner=member, exclude_item_id=exploration_id)
        self.workflow.save_checkpoint()
        self.dispatch_requested.set()
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.wake_dispatcher()
        result: dict[str, object] = {
            "exploration_id": exploration_id,
            "state": "waiting_for_capacity",
            "required_units": eff_req,
            "free_resources": list(free_units(self)),
        }
        if backoff_until > 0.0:
            result["retry_after_seconds"] = EXTERNAL_CAPACITY_BACKOFF_SECONDS
        return result

    def list_member_experiments(self, member: ExperimenterAgent) -> dict[str, object]:
        """Return live status of shared free resources, warm units, active leases, runs, and menu."""
        mode = self.member_capacity.get(member, "normal")
        return {
            "your_leased_resources": list(member_leased_units(self, member)),
            "your_warm_state": describe_member_warm_state(self, member),
            "warm_resources": describe_warm_units(self),
            "accepting_additional_concurrent": mode == "multiplex_once",
            "new_dispatches_paused": mode == "paused",
            "free_resources": list(free_units(self)),
            "active_leases": resource_assignments(self),
            "active_runs": describe_member_runs(self, member),
            "peer_active_runs": describe_peer_runs(self, member),
            "queued_items": queued_experiment_summaries(self, member),
        }

    async def compute_item_workspace_fingerprint(self, exploration_item_id: str) -> str | None:
        """Compute `exploration_item_id`'s workspace fingerprint off the event loop via `asyncio.to_thread`."""
        try:
            item = self.exploration_pool.get(exploration_item_id)
        except (FileNotFoundError, KeyError):
            return None
        if not item.code_workspace_path:
            return None
        checkout = Path(item.code_workspace_path)
        if item.submitted_workspace_fingerprint is None and not is_populated_checkout_directory(
            checkout
        ):
            return None
        return await asyncio.to_thread(compute_workspace_fingerprint, checkout)

    def finish_measurement(
        self,
        exploration_item_id: str,
        report: ExperimentReport,
        *,
        cleanup_evidence: str | None = None,
        measured_workspace_fingerprint: str | None = None,
        fingerprint_checked: bool = False,
    ) -> None:
        """Persist `report` into `ExplorationPool`, return released leases to the shared pool, and resolve Futures.

        Invariant: When `report.resources_released` is False on a team run, `entry` transitions to
        `phase='cleanup_pending'` keeping `entry.leased_units` locked until `confirm_cleanup` runs.
        """
        entry = self.entries.get(exploration_item_id)
        assert entry is not None, f"Unknown unsettled experiment {exploration_item_id!r}"
        owner = entry.owner
        started_at = entry.started_at
        held_units = entry.claimed_units(self.resource_units)
        had_explicit_units = bool(
            entry.leased_units or (entry.resume_pin is not None and entry.resume_pin.units)
        )
        running_warm_note = (
            entry.running.note
            if entry.running is not None and entry.running.note
            else entry.launch_note
        )
        if entry.running is not None:
            self.tracking_changed.set()

        stop_reason = self.workflow.task.stop_reason
        status = "experimenting"
        item = self.exploration_pool.get(exploration_item_id)
        if report.resources_released:
            if stop_reason is not None:
                baseline_ok = not item.experiment_spec or any(
                    m.status == "valid" for m in report.measurements
                )
                status = (
                    "mature" if exploration_item_id == BASELINE_ID and baseline_ok else "retired"
                )
            else:
                status = "exploring"
        final_commands = report.experiment_commands or item.experiment_commands
        final_estimate = (
            report.estimated_seconds
            if report.estimated_seconds is not None
            else item.estimated_seconds
        )
        measured_seconds = (
            max(0, round(monotonic() - started_at))
            if cleanup_evidence is None and started_at is not None
            else None
        )
        duration_line = (
            f"Measured wall-clock duration: {measured_seconds}s\n\n"
            if measured_seconds is not None
            else ""
        )
        commands_section = (
            "Executed commands:\n\n```sh\n" + "\n".join(final_commands) + "\n```\n\n"
            if cleanup_evidence is None and final_commands and not item.experiment_commands
            else ""
        )
        record = (
            f"\n**Cleanup confirmed:** {cleanup_evidence}\n"
            if cleanup_evidence is not None
            else f"\n**Experiment result:**\n\n{duration_line}{commands_section}{report.text}\n"
        )
        if not report.resources_released:
            record += (
                "\nCleanup unconfirmed. Verify that jobs have stopped and resources "
                "have been released before reusing them.\n"
            )
        duration_fields: dict[str, object] = {
            "experiment_commands": final_commands,
            "estimated_seconds": final_estimate,
        }
        if report.resources_released and item.code_workspace_path:
            checkout_path = Path(item.code_workspace_path)
            if item.submitted_workspace_fingerprint is None and not is_populated_checkout_directory(
                checkout_path
            ):
                measured_fp = None
            else:
                measured_fp = (
                    measured_workspace_fingerprint
                    if fingerprint_checked
                    else compute_workspace_fingerprint(checkout_path)
                )
            if measured_fp is not None:
                drifted = (
                    item.submitted_workspace_fingerprint is not None
                    and measured_fp != item.submitted_workspace_fingerprint
                )
                if drifted:
                    duration_fields["verified_workspace_fingerprint"] = None
                    record += (
                        f"\n**Workspace drift warning:** Checkout fingerprint changed between "
                        f"submission (`{item.submitted_workspace_fingerprint}`) and measurement "
                        f"completion (`{measured_fp}`); re-measure the clean checkout before publishing.\n"
                    )
                elif any(m.status != "failed" for m in report.measurements):
                    duration_fields["verified_workspace_fingerprint"] = measured_fp
        if measured_seconds is not None:
            leased_count = max(item.required_units, len(held_units))
            duration_fields["experiment_duration_seconds"] = measured_seconds
            duration_fields["experiment_unit_seconds"] = measured_seconds * max(1, leased_count)
        self.exploration_pool.update(
            exploration_item_id,
            changes=duration_fields,
            record_entry=record,
            parent_entries=report.parent_record_entries() if cleanup_evidence is None else None,
            experiment_result=report.text,
            experiment_summary=report.summary,
            measurements=report.measurements,
            cleanup_pending=not report.resources_released,
            status=status,
            branch_stop_reason=stop_reason,
        )
        if entry.hint.assessed_gain_pct is not None and cleanup_evidence is None:
            self.record_calibration_outcome(
                exploration_item_id,
                predicted_pct=entry.hint.assessed_gain_pct,
                assessor=entry.hint.assessed_by,
                measurements=report.measurements,
            )
        if any(m.status != "failed" for m in report.measurements):
            self.consecutive_experiment_failures = 0
            self.consecutive_fast_bounces = 0
        elif report.resources_released:
            self.consecutive_experiment_failures += 1
            node_failures = self.exploration_pool.archived_attempt_count(exploration_item_id) + 1
            fast_crash = measured_seconds is not None and measured_seconds < 120
            if fast_crash and self.consecutive_experiment_failures >= 2:
                self.workflow.request_watchdog_review(
                    f"{self.consecutive_experiment_failures} consecutive experiments failed rapidly "
                    f"(latest #{exploration_item_id} in {measured_seconds}s with zero valid metrics); "
                    "audit command/path provenance, shared preflight checks, and fast-bounce usage."
                )
            elif (
                self.consecutive_experiment_failures >= 3
                and self.consecutive_experiment_failures % 3 == 0
            ):
                self.workflow.request_watchdog_review(
                    f"{self.consecutive_experiment_failures} consecutive experiments recorded no valid "
                    "measurements; audit shared environment, command provenance, or preflight gaps."
                )
            elif node_failures >= 3 and node_failures % 3 == 0:
                self.workflow.request_watchdog_review(
                    f"Item #{exploration_item_id} failed {node_failures} in-node experiment "
                    "attempts; audit whether repeated preflight or harness bugs are burning compute."
                )

        if cleanup_evidence is None and exploration_item_id != BASELINE_ID:
            total_units = len(self.resource_units)
            elapsed = self.workflow.task.elapsed_seconds
            now_mono = monotonic()
            if (
                total_units >= 2
                and elapsed >= 600.0
                and now_mono - self.last_low_utilization_alert_at >= 900.0
            ):
                _, _, ratio = time_weighted_unit_utilization(
                    self,
                    now=now_mono,
                    exclude_in_flight_id=exploration_item_id,
                )
                if ratio is not None and ratio < 0.40:
                    self.last_low_utilization_alert_at = now_mono
                    self.workflow.request_watchdog_review(
                        f"Time-weighted multi-unit utilization is {ratio:.0%} across {total_units} "
                        "resource units; audit Experimenter/Explorer flow balance, warm preflight, "
                        "and idle-unit parallel condition/ablation waves."
                    )

        if not report.resources_released:
            if entry.mode == "team":
                locked = (
                    held_units
                    if had_explicit_units
                    else free_units_excluding(self, exploration_item_id)
                )
                entry.hold_for_cleanup(locked)
            else:
                entry.phase = "cleanup_pending"
            return

        self.entries.pop(exploration_item_id, None)
        if owner is not None:
            mode = self.member_capacity.get(owner)
            if mode == "paused" or (
                mode == "multiplex_once" and not self.member_running_ids(owner)
            ):
                self.member_capacity.pop(owner, None)
            if cleanup_evidence is None:
                all_failed = bool(report.measurements) and all(
                    m.status == "failed" for m in report.measurements
                )
                if all_failed:
                    for unit in held_units:
                        self.unit_warm_states.pop(unit, None)
                else:
                    preserved_warm_note = running_warm_note or next(
                        (
                            st.note
                            for u in held_units
                            if (st := self.unit_warm_states.get(u)) is not None and st.note
                        ),
                        report.summary or "",
                    )
                    record_unit_warm_state(
                        self,
                        held_units,
                        owner=owner,
                        item_id=exploration_item_id,
                        parent_ids=item.parent_exploration_ids,
                        note=preserved_warm_note,
                    )
        unblock_satisfied_deferrals(self, released_owner=owner)
        if not entry.completion.done():
            entry.completion.set_result(exploration_item_id)
        self.dispatch_requested.set()
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.wake_dispatcher()

    def record_member_report(
        self,
        member: ExperimenterAgent,
        exploration_id: str | None = None,
        *,
        measured_workspace_fingerprint: str | None = None,
        fingerprint_checked: bool = False,
    ) -> str:
        """Validate `<item>/experiment_report.json` and commit measurement completion (`submit_experiment_report`)."""
        target_id = self.resolve_owned_experiment_id(member, exploration_id)
        report = self.read_experiment_report(target_id)
        self.finish_measurement(
            target_id,
            report,
            measured_workspace_fingerprint=measured_workspace_fingerprint,
            fingerprint_checked=fingerprint_checked,
        )
        member.turn_settled_ids.add(target_id)
        return target_id

    def record_external_report(
        self,
        exploration_item_id: str,
        *,
        measured_workspace_fingerprint: str | None = None,
        fingerprint_checked: bool = False,
    ) -> None:
        """Accept an operator-written `experiment_report.json` (`relay_experiment_result` MCP tool)."""
        entry = self.entries.get(exploration_item_id)
        if entry is None or entry.mode != "external":
            raise ValueError(
                f"Exploration item {exploration_item_id} is not waiting for an external report."
            )
        report = self.read_experiment_report(exploration_item_id, external=True)
        if not report.resources_released:
            raise ValueError(
                "Confirm that the operator released the resources before relaying the report."
            )
        self.finish_measurement(
            exploration_item_id,
            report,
            measured_workspace_fingerprint=measured_workspace_fingerprint,
            fingerprint_checked=fingerprint_checked,
        )

    def confirm_cleanup(
        self,
        exploration_item_id: str,
        evidence: str,
        *,
        measured_workspace_fingerprint: str | None = None,
        fingerprint_checked: bool = False,
    ) -> None:
        """Release a `cleanup_pending` experiment hold (`confirm_experiment_cleanup` MCP tool)."""
        entry = self.entries.get(exploration_item_id)
        if entry is not None:
            item = self.exploration_pool.get(exploration_item_id)
            if item.cleanup_pending:
                report = ExperimentReport(
                    text=f"{item.experiment_result}\n\nCleanup confirmed: {evidence}",
                    summary=item.experiment_summary,
                    resources_released=True,
                    measurements=item.measurements,
                )
                self.finish_measurement(
                    exploration_item_id,
                    report,
                    cleanup_evidence=evidence,
                    measured_workspace_fingerprint=measured_workspace_fingerprint,
                    fingerprint_checked=fingerprint_checked,
                )
                self.workflow.save_checkpoint()
                return
        raise ValueError(
            f"No resources are awaiting cleanup for exploration item {exploration_item_id}."
        )

    def record_calibration_outcome(
        self,
        exploration_id: str,
        *,
        predicted_pct: float,
        assessor: str | None,
        measurements: Sequence[Any],
    ) -> None:
        """Record actual vs predicted gain (%) against `#0` baseline for rolling triage calibration."""
        baseline_map: dict[tuple[str, str], float] = {}
        with suppress(FileNotFoundError):
            baseline_item = self.exploration_pool.get(BASELINE_ID)
            for bm in baseline_item.measurements:
                if bm.status == "valid" and bm.value is not None:
                    baseline_map[(bm.condition, bm.metric)] = float(bm.value)
        best_actual: float | None = None
        for meas in measurements:
            if meas.status not in ("valid", "reference") or meas.value is None:
                continue
            base_val = baseline_map.get((meas.condition, meas.metric))
            if base_val is None or abs(base_val) <= 1e-12:
                continue
            delta = (
                (float(meas.value) - base_val)
                if meas.direction == "higher"
                else (base_val - float(meas.value))
            )
            pct = (delta / abs(base_val)) * 100.0
            if best_actual is None or pct > best_actual:
                best_actual = pct
        actual_rounded = round(best_actual, 2) if best_actual is not None else None
        row: dict[str, object] = {
            "exploration_id": exploration_id,
            "predicted_pct": round(predicted_pct, 2),
            "actual_vs_baseline_pct": actual_rounded,
            "error_pct": (
                round(predicted_pct - actual_rounded, 2) if actual_rounded is not None else None
            ),
            "assessor": assessor or "experimenter",
        }
        self.calibration_history.append(row)
        if len(self.calibration_history) > 12:
            self.calibration_history = self.calibration_history[-12:]

    def stop_pending_experiments(self, reason: str) -> None:
        """Cancel unstarted `queued_for_experiment` items and flag active background runs on task stop."""
        for item_id, entry in tuple(self.entries.items()):
            if entry.phase == "running" and entry.owner is not None:
                note = entry.running.note if entry.running is not None else ""
                self.finish_measurement(
                    item_id,
                    entry.owner.unsettled_report(
                        f"Task stopped while background experiment was running ({note})."
                    ),
                )
        self.tracking_changed.set()

        for item_id, entry in tuple(self.entries.items()):
            item = self.exploration_pool.get(item_id)
            if entry.mode == "external":
                if not item.cleanup_pending:
                    self.finish_measurement(
                        item_id,
                        ExperimentReport(
                            "No external report was received. Verify whether the operator started or still owns any work.",
                            "No report",
                            resources_released=False,
                        ),
                    )
                self.exploration_pool.update(item_id, branch_stop_reason=reason)
                continue

            if entry.resume_pin is not None and not item.cleanup_pending:
                saved_run = entry.resume_pin
                if saved_run.units:
                    entry.leased_units = tuple(
                        unit for unit in saved_run.units if unit in self.resource_units
                    )
                detail = f" ({saved_run.note})" if saved_run.note else ""
                self.finish_measurement(
                    item_id,
                    ExperimentReport(
                        f"No experiment report was received.\n\n"
                        f"Task stopped before interrupted measurement settled{detail}.\n"
                        "Resource cleanup is unconfirmed.",
                        "No report",
                        resources_released=False,
                    ),
                )
            elif item.status == "queued_for_experiment":
                baseline_ok = not item.experiment_spec or any(
                    m.status == "valid" for m in item.measurements
                )
                status = "mature" if item_id == BASELINE_ID and baseline_ok else "retired"
                self.exploration_pool.update(
                    item_id,
                    status=status,
                    experiment_summary=(
                        None if item.experiment_result is None else item.experiment_summary
                    ),
                    branch_stop_reason=reason,
                    record_entry="\nStopped before measurement started.\n",
                )
                self.entries.pop(item_id, None)
                entry.completion.cancel()
            else:
                self.exploration_pool.update(item_id, branch_stop_reason=reason)

    def cancel_queued_experiment(
        self,
        exploration_item_id: str,
        reason: str,
        *,
        actor: str = "Watchdog",
    ) -> bool:
        """Retire an unstarted `queued_for_experiment` item (`Watchdog` pruning or Explorer self-supersede).

        Refuses to cancel baseline `#0`, active/running hardware jobs, or interrupted runs holding a
        `resume_pin`, returning `False` cleanly whenever the item has already launched or settled.
        """
        from forersi.workflow_runtimes.workspace_patches import reclaim_retired_workspaces

        clean_id = exploration_item_id.strip()
        clean_reason = reason.strip()
        clean_actor = actor.strip() or "Watchdog"
        if not clean_id or clean_id == BASELINE_ID or not clean_reason:
            return False
        entry = self.entries.get(clean_id)
        if entry is None or entry.phase != "queued" or entry.resume_pin is not None:
            return False
        try:
            item = self.exploration_pool.get(clean_id)
        except (FileNotFoundError, KeyError):
            return False
        if item.status != "queued_for_experiment":
            return False

        stop_note = f"Retired from experiment queue by {clean_actor}: {clean_reason}"
        self.exploration_pool.update(
            clean_id,
            status="retired",
            experiment_summary=None if item.experiment_result is None else item.experiment_summary,
            branch_stop_reason=stop_note,
            record_entry=f"\n**Retired from experiment queue ({clean_actor}):** {clean_reason}\n",
        )
        self.entries.pop(clean_id, None)
        entry.completion.cancel()
        exploration = getattr(self.workflow, "exploration", None)
        if exploration is not None:
            if (
                clean_actor == "Watchdog"
                and item.explorer_name
                and (author_slot := exploration.slots.get(item.explorer_name)) is not None
            ):
                author_slot.rounds_without_progress += 1
            exploration.record_settlement_telemetry(clean_id, published=False)
        protected = exploration.active_continuation_parent_ids() if exploration is not None else ()
        reclaim_retired_workspaces(
            self.exploration_pool,
            self.workflow.workspaces_directory,
            protected_parent_ids=protected,
            shared_cache=self.workflow.shared_cache,
        )
        self.workflow.save_checkpoint()
        self.workflow.request_report_refresh()
        self.dispatch_requested.set()
        if exploration is not None:
            exploration.wake_dispatcher()
        return True

    def read_experiment_report(
        self,
        exploration_item_id: str,
        *,
        external: bool = False,
    ) -> ExperimentReport:
        """Read and validate `experiment_report.json` (+ `experiment_report.md`) and cited evidence."""
        item = self.exploration_pool.get(exploration_item_id)
        path = self.exploration_pool.item_file(
            exploration_item_id,
            EXPERIMENT_REPORT_FILENAME,
            name=item.name,
        )
        report = read_submission(path, ExperimentReportSubmission).report_for(
            exploration_item_id,
            report_markdown_path=path.with_name(EXPERIMENT_REPORT_MARKDOWN_FILENAME),
        )
        local_roots = [self.workflow.session_directory]
        if item.code_workspace_path:
            local_roots.append(Path(item.code_workspace_path))
        entry = self.entries.get(exploration_item_id)
        is_external = external or (entry is not None and entry.mode == "external")
        if (
            report.measurements
            and not (report.experiment_commands or item.experiment_commands)
            and not is_external
        ):
            raise ValueError(
                "Include non-empty experiment_commands in experiment_report.json recording "
                "the concrete shell command(s) executed for this measurement."
            )
        report.validate_measurements(
            self.exploration_pool.ancestor_ids(exploration_item_id),
            local_roots=local_roots,
            relative_base=path.parent,
        )
        self.workflow.validate_experiment_report(item, report)
        return report

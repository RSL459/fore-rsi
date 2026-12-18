# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Worker-pool sizing, wave dispatch, PID/timer polling, and failover for `Experimenter`s."""

from __future__ import annotations

import asyncio
from collections import Counter, deque
from contextlib import suppress
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any, cast

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.base_agent import (
    AgentQuotaExhaustedError,
    AgentState,
    AgentTransientTurnError,
    extract_quota_errors,
    first_recoverable_fault,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationPool
from forersi.workflow_runtimes.workgroup import Workgroup

from ..agents.experimenter import ExperimenterAgent
from ..checkpoint import (
    EXPERIMENTERS_WORKGROUP_NAME,
    ExperimentQueueHint,
    InterruptedRunCheckpoint,
    TaskDefaultWorkflowCheckpoint,
)
from .experiment_leases import (
    cleanup_blocked_units,
    clear_member_deferrals,
    detach_member_warm_ownership,
    free_units,
    interrupted_item_units,
    member_warm_affinity,
    ordered_waiting_ids,
    record_unit_warm_state,
    reusable_member_units,
)
from .experiment_recovery import (
    adopt_interrupted_runs,
    discard_experimenter_member,
    requeue_saved_experiment,
    restore_from_checkpoint,
    settle_abandoned_member_affinities,
    settle_failed_member_runs,
    snapshot_interrupted_runs,
)
from .experiment_tracking import (
    EXTERNAL_CAPACITY_BACKOFF_SECONDS,
    MIN_OVERRUN_CHECK_SECONDS,
    PID_POLL_INTERVAL_SECONDS,
    PID_STALL_CHECK_INTERVAL_SECONDS,
    ExperimentEntry,
    MemberCapacityMode,
    UnitWarmState,
    derive_resource_units,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task import TaskRevision, TaskSubmission

    from ..workflow import TaskDefaultWorkflow

__all__ = ["ExperimenterPoolBase"]


class ExperimenterPoolBase:
    """Manage resident `Experimenter` workers, quota resizing, PID polling, and wave dispatch."""

    workflow: TaskDefaultWorkflow
    workspace_id: str
    exploration_pool: ExplorationPool
    entries: dict[str, ExperimentEntry]
    restored_pins: dict[str, InterruptedRunCheckpoint]
    restored_hints: dict[str, ExperimentQueueHint]
    resource_units: dict[str, str]
    unit_warm_states: dict[str, UnitWarmState]
    members: list[ExperimenterAgent]
    dormant_members: list[ExperimenterAgent]
    busy_members: set[ExperimenterAgent]
    active_menu_members: set[ExperimenterAgent]
    member_capacity: dict[ExperimenterAgent, MemberCapacityMode]
    saved_experimenter_names: deque[str]
    pending_team_revision: TaskRevision | None
    prepared_team_revision: TaskRevision | None
    retiring_in_flight: set[ExperimenterAgent]
    starting_groups: set[asyncio.Task[object]]
    runbook_study_attempted: bool
    runbook_study_in_progress: bool
    cleanup_in_progress: bool
    last_cleanup_attempt_at: float
    consecutive_team_failures: int
    calibration_history: list[dict[str, object]]
    dispatch_requested: asyncio.Event
    tracking_changed: asyncio.Event

    # Business-flow coroutines implemented by `ExperimentSubflow`:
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
        """Let `member` self-select, assess, or evaluate items from `menu_item_ids`."""
        raise NotImplementedError

    async def measure_exploration_items(
        self,
        member: ExperimenterAgent,
        exploration_item_ids: tuple[str, ...],
    ) -> None:
        """Run evaluation and report collection for `exploration_item_ids` on `member`."""
        raise NotImplementedError

    async def check_member_experiments(
        self,
        member: ExperimenterAgent,
        due_ids: tuple[str, ...],
    ) -> None:
        """Check live or settled background experiments `due_ids` owned by `member`."""
        raise NotImplementedError

    async def reclaim_member_cleanup_holds(
        self,
        member: ExperimenterAgent,
        cleanup_ids: tuple[str, ...],
    ) -> None:
        """Reclaim cleanup holds `cleanup_ids` on `member` before new measurements launch."""
        raise NotImplementedError

    def pool_cleanup_pending_ids(self) -> tuple[str, ...]:
        """Return candidate IDs awaiting remote or local resource cleanup."""
        raise NotImplementedError

    async def prepare_experiment_team(self, revision: TaskRevision) -> None:
        """Size the resident Experimenter pool and refresh `resource_units` for `revision`."""
        subflow = cast("Any", self)
        if self.workflow.task.should_stop:
            return
        self.sync_resource_units(revision)

        enabled = bool(
            self.workflow.effective_team_roles(revision.task_submission.agent_team.roles).get(
                ExperimenterAgent.role_name
            )
        )
        if enabled:
            for entry in self.entries.values():
                if entry.mode == "external" and entry.phase == "queued":
                    entry.mode = "team"
        team_size = self.target_team_size_for(revision)
        if team_size > 0 and not self.workflow.initial_reference_resolved.is_set():
            await self.workflow.initial_reference_resolved.wait()
            if self.workflow.task.should_stop or self.pending_team_revision is not revision:
                return
        try:
            await self.resize_team(revision, team_size)
            if self.workflow.task.should_stop or self.pending_team_revision is not revision:
                return
            adopt_interrupted_runs(subflow)
            for member in tuple(self.members):
                if member.state == AgentState.FAILED and member not in self.busy_members:
                    settle_failed_member_runs(subflow, member)
            if self.pending_team_revision is revision:
                has_failed_member = any(
                    member.state == AgentState.FAILED for member in self.members
                )
                if (
                    has_failed_member
                    and self.consecutive_team_failures < self.workflow.config.max_attempts
                ):
                    self.consecutive_team_failures += 1
                    self.schedule_team_recovery()
                    self.dispatch_requested.set()
                    return
                if has_failed_member:
                    raise AgentTransientTurnError("Experimenter startup failed repeatedly.")
                self.consecutive_team_failures = 0
                self.prepared_team_revision = revision
                for entry in self.entries.values():
                    entry.deferred_by.clear()
                if not self.has_pending_retirements(team_size):
                    self.pending_team_revision = None
                self.workflow.save_checkpoint()
                self.dispatch_requested.set()
                if hasattr(self.workflow, "exploration"):
                    self.workflow.exploration.wake_dispatcher()
        except AgentTransientTurnError:
            if self.consecutive_team_failures < self.workflow.config.max_attempts:
                self.consecutive_team_failures += 1
                self.schedule_team_recovery()
                self.dispatch_requested.set()
                return
            self.workflow.shutting_down = True
            raise
        except BaseException as error:
            if first_recoverable_fault(error) is not None:
                self.workflow.shutting_down = True
            raise

    def sync_resource_units(self, revision: TaskRevision) -> None:
        """Synchronously update `resource_units` and prune removed unit IDs from held leases."""
        self.resource_units = derive_resource_units(revision.task_submission)
        for entry in self.entries.values():
            if entry.leased_units:
                entry.leased_units = tuple(
                    unit for unit in entry.leased_units if unit in self.resource_units
                )

    def target_team_size_for(self, revision: TaskRevision) -> int:
        """Return the desired resident Experimenter pool size for `revision`."""
        effective_roles = self.workflow.effective_team_roles(
            revision.task_submission.agent_team.roles
        )
        if not effective_roles.get(ExperimenterAgent.role_name):
            return 0
        scheduler = self.workflow.agent_scheduler
        quota = scheduler.max_concurrent_workgroups((ExperimenterAgent,))
        units = derive_resource_units(revision.task_submission)
        if quota == "unlimited":
            return len(units)
        max_slots = scheduler.max_role_slots(ExperimenterAgent, quota)
        if scheduler.is_role_elastic(ExperimenterAgent) and max_slots is not None:
            return min(max(int(quota), len(units)), max_slots)
        return int(quota)

    def is_member_retirable(self, member: ExperimenterAgent) -> bool:
        """Return True when `member` is idle (or `FAILED`) and holds no active experiment assignment."""
        if member in self.busy_members:
            return False
        if member.state == AgentState.FAILED:
            return True
        return not any(
            entry.is_active_assignment and entry.owner is member for entry in self.entries.values()
        )

    def has_pending_retirements(self, team_size: int) -> bool:
        """Return True when any active member still exceeds `team_size`, failed, or holds an over-quota slot."""
        if len(self.members) > team_size:
            return True
        return (
            self.workflow.agent_scheduler.select_agent_to_retire(self.members, capacity=team_size)
            is not None
        )

    def planned_retiring_members(self) -> frozenset[ExperimenterAgent]:
        """Return the subset of `self.members` slated to drain and retire under `pending_team_revision`."""
        planned: set[ExperimenterAgent] = set(self.retiring_in_flight)
        scheduler = self.workflow.agent_scheduler
        for member in self.members:
            cfg = member.agent_runtime.agent_config
            if (
                member.state == AgentState.FAILED
                or (canonical_harness_name(cfg.harness), cfg.model) in scheduler.exhausted_models
            ):
                planned.add(member)
        revision = self.pending_team_revision
        if revision is None:
            return frozenset(planned)

        target_size = self.target_team_size_for(revision)
        ordered = [
            *(m for m in self.members if not self.is_member_retirable(m)),
            *(m for m in self.members if self.is_member_retirable(m)),
        ]
        slot_counts = Counter(scheduler.active_agents.values())
        for member in reversed(ordered):
            if member in planned:
                continue
            slot = scheduler.active_agents.get(member)
            if slot is None:
                planned.add(member)
                continue
            role, settings = slot
            limit = scheduler.quotas.get(role, {}).get(settings, 0)
            if limit != "unlimited" and slot_counts[slot] > int(limit):
                planned.add(member)
                slot_counts[slot] -= 1
        remaining = [m for m in ordered if m not in planned]
        if len(remaining) > target_size:
            for member in remaining[max(0, target_size) :]:
                planned.add(member)
        return frozenset(planned)

    def should_run_team_preparation(self, revision: TaskRevision) -> bool:
        """Return True when `revision` needs its initial sync or now has a newly idle surplus member to retire."""
        if self.prepared_team_revision is not revision:
            return True
        team_size = self.target_team_size_for(revision)
        if len(self.members) < team_size:
            return True
        retirable = [m for m in self.members if self.is_member_retirable(m)]
        idle_capacity = max(0, len(retirable) - max(0, len(self.members) - team_size))
        return (
            self.workflow.agent_scheduler.select_agent_to_retire(retirable, capacity=idle_capacity)
            is not None
        )

    def schedule_team_recovery(self) -> None:
        """Schedule an immediate team-pool recovery pass for the current task revision."""
        if (current := self.workflow.task.current_task) is not None:
            self.pending_team_revision = current
            self.prepared_team_revision = None

    async def resize_team(self, revision: TaskRevision, team_size: int) -> None:
        """Park idle surplus Experimenters dormant, discard failed ones, and scale up to `team_size`."""
        subflow = cast("Any", self)
        scheduler = self.workflow.agent_scheduler
        while self.pending_team_revision is revision:
            retirable = [m for m in self.members if self.is_member_retirable(m)]
            idle_capacity = max(0, len(retirable) - max(0, len(self.members) - team_size))
            retiring = scheduler.select_agent_to_retire(retirable, capacity=idle_capacity)
            if retiring is None:
                break
            cfg = retiring.agent_runtime.agent_config
            model_exhausted = (
                canonical_harness_name(cfg.harness),
                cfg.model,
            ) in scheduler.exhausted_models
            if retiring.state == AgentState.FAILED or model_exhausted:
                self.retiring_in_flight.add(retiring)
                try:
                    await discard_experimenter_member(subflow, retiring)
                finally:
                    self.retiring_in_flight.discard(retiring)
            else:
                self.retiring_in_flight.add(retiring)
                try:
                    await retiring.park_in_place()
                    if retiring not in self.dormant_members:
                        self.dormant_members.append(retiring)
                    if retiring in self.members:
                        self.members.remove(retiring)
                    self.member_capacity.pop(retiring, None)
                    detach_member_warm_ownership(subflow, retiring)
                    clear_member_deferrals(subflow, retiring)
                finally:
                    self.retiring_in_flight.discard(retiring)
            settle_abandoned_member_affinities(
                subflow, retiring, "Experimenter retired before resuming interrupted measurement."
            )
            self.workflow.save_checkpoint()

        while (
            len(self.members) < team_size
            and self.pending_team_revision is revision
            and not self.workflow.task.should_stop
        ):
            batch_size = 1 if self.dormant_members else (team_size - len(self.members))
            pending: set[asyncio.Task[ExperimenterAgent | None]] = {
                asyncio.create_task(self.start_experimenter()) for _ in range(batch_size)
            }
            started_any = False
            quota_exhausted: list[AgentQuotaExhaustedError] = []
            cancelled_error: asyncio.CancelledError | None = None
            fatal_error: BaseException | None = None
            try:
                while pending:
                    done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    for finished in done:
                        if finished.cancelled():
                            if cancelled_error is None:
                                cancelled_error = asyncio.CancelledError()
                        elif (exc := finished.exception()) is not None:
                            if q_errs := extract_quota_errors(exc):
                                quota_exhausted.extend(q_errs)
                            elif fatal_error is None:
                                fatal_error = exc
                        elif (outcome := finished.result()) is not None:
                            self.members.append(outcome)
                            started_any = True
                            self.workflow.save_checkpoint()
                            self.dispatch_requested.set()
            except asyncio.CancelledError:
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                raise
            if cancelled_error is not None:
                raise cancelled_error
            if fatal_error is not None:
                raise fatal_error
            if quota_exhausted:
                recovered = [
                    await self.workflow.agent_scheduler.report_quota_exhausted(
                        item.agent, reason=str(item)
                    )
                    for item in quota_exhausted
                    if item.agent is not None
                ]
                if recovered and all(recovered):
                    updated_quota = self.workflow.agent_scheduler.max_concurrent_workgroups(
                        (ExperimenterAgent,)
                    )
                    team_size = (
                        len(self.resource_units) if updated_quota == "unlimited" else updated_quota
                    )
                    logger.warning(
                        "Model quota exhausted while starting Experimenter; failing over to remaining healthy model slots: {}",
                        quota_exhausted[0],
                    )
                    continue
                raise quota_exhausted[0]
            if not started_any:
                return

    def request_team_update(
        self,
        previous: TaskRevision | None,
        revision: TaskRevision,
    ) -> None:
        """Schedule team resizing and pool refresh when `submit_task` changes quotas or `experiment_resources`."""
        submission = revision.task_submission
        has_failed = any(member.state == AgentState.FAILED for member in self.members)
        role = ExperimenterAgent.role_name
        same_roles = False
        if previous is not None and not has_failed:
            previous_submission = previous.task_submission
            same_roles = self.workflow.effective_team_roles(submission.agent_team.roles).get(
                role
            ) == self.workflow.effective_team_roles(previous_submission.agent_team.roles).get(role)
            same_resources = (
                submission.constraints.resources.experiment_resources
                == previous_submission.constraints.resources.experiment_resources
            )
            same_elastic = (
                submission.agent_team.elastic_slots == previous_submission.agent_team.elastic_slots
            )
            if same_roles and same_resources and same_elastic:
                return
        self.consecutive_team_failures = 0
        self.sync_resource_units(revision)
        self.pending_team_revision = revision
        self.prepared_team_revision = None
        if not same_roles:
            for launch_task in tuple(self.starting_groups):
                launch_task.cancel()
            self.starting_groups.clear()
        self.dispatch_requested.set()
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.wake_dispatcher()

    def validate_execution_mode(self, submission: TaskSubmission) -> None:
        """Reject removing `Experimenter` from `agent_team.roles` while team entries remain unsettled."""
        team_measures = self.workflow.effective_team_roles(submission.agent_team.roles).get(
            ExperimenterAgent.role_name
        )
        if not team_measures and any(e.mode == "team" for e in self.entries.values()):
            raise ValueError(
                "Finish the team measurements before switching to external execution. "
                "Set the Experimenter quota to zero to pause new starts."
            )

    async def watch_running_experiments(self) -> None:
        """Poll tracked local PIDs, reminder timers, and external-capacity backoff deadlines."""
        next_reconciliation = monotonic() + PID_STALL_CHECK_INTERVAL_SECONDS
        while not self.workflow.task.should_stop:
            self.tracking_changed.clear()
            now = monotonic()
            if now >= next_reconciliation:
                self.dispatch_requested.set()
                next_reconciliation = now + PID_STALL_CHECK_INTERVAL_SECONDS
            running_entries = [
                entry
                for entry in self.entries.values()
                if entry.phase == "running" and entry.running is not None
            ]
            backoff_entries = [
                entry
                for entry in self.entries.values()
                if entry.is_team_waiting and entry.retry_not_before > 0.0
            ]
            cleanup_retry_at = (
                self.last_cleanup_attempt_at + EXTERNAL_CAPACITY_BACKOFF_SECONDS
                if (
                    self.last_cleanup_attempt_at > 0.0
                    and not self.cleanup_in_progress
                    and bool(self.pool_cleanup_pending_ids())
                )
                else 0.0
            )
            next_wakeup = next_reconciliation
            if cleanup_retry_at > 0.0:
                if now >= cleanup_retry_at:
                    self.last_cleanup_attempt_at = 0.0
                    self.dispatch_requested.set()
                else:
                    next_wakeup = min(next_wakeup, cleanup_retry_at)
            for b_entry in backoff_entries:
                if now >= b_entry.retry_not_before:
                    b_entry.retry_not_before = 0.0
                    b_entry.deferred_by.clear()
                    self.dispatch_requested.set()
                elif b_entry.retry_not_before < next_wakeup:
                    next_wakeup = b_entry.retry_not_before
            for entry in running_entries:
                run = entry.running
                if run is None:
                    continue
                artifacts_dir, estimated_seconds = self.item_artifacts_and_estimate(
                    entry.exploration_id
                )
                run.refresh_pid(
                    now,
                    artifacts_dir=artifacts_dir,
                    estimated_seconds=estimated_seconds,
                )
                if run.pid_exited or now >= run.next_check_at:
                    if entry.owner in self.busy_members:
                        continue
                    self.dispatch_requested.set()
                    wake_at = now + 1.0
                else:
                    wake_at = run.next_check_at
                    if estimated_seconds is not None and not run.overrun_woken:
                        overrun_at = run.started_at + max(
                            float(estimated_seconds) * 1.25,
                            float(estimated_seconds) + MIN_OVERRUN_CHECK_SECONDS,
                        )
                        wake_at = min(wake_at, overrun_at)
                    if (run.pid is not None and not run.pid_exited) or not run.report_ready_woken:
                        wake_at = min(wake_at, now + PID_POLL_INTERVAL_SECONDS)

                next_wakeup = min(next_wakeup, wake_at)

            delay = max(0.2, next_wakeup - monotonic())
            with suppress(TimeoutError):
                await asyncio.wait_for(self.tracking_changed.wait(), timeout=delay)

    def dispatch_to_idle_experimenters(self, tasks: asyncio.TaskGroup) -> None:
        """Dispatch due checks, mandatory `#0`/resumed pins, or candidate menu waves to idle Experimenters."""
        subflow = cast("Any", self)
        idle_entries = [
            (len(self.member_running_ids(member)), index, member)
            for index, member in enumerate(self.members)
            if member not in self.busy_members
            and member.state not in (AgentState.RETIRED, AgentState.FAILED)
        ]
        idle_entries.sort(key=lambda row: (row[0], row[1]))

        idle_for_cleanup: list[ExperimenterAgent] = []
        available_members: list[ExperimenterAgent] = []
        member_order: dict[ExperimenterAgent, int] = {}
        retiring_set = self.planned_retiring_members()
        can_claim = self.can_start_measurements
        for _, index, member in idle_entries:
            if self.workflow.task.should_stop:
                return
            if due_ids := self.due_running_ids(member):
                self.busy_members.add(member)
                tasks.create_task(self.check_member_experiments(member, due_ids))
                continue
            idle_for_cleanup.append(member)
            if can_claim and member not in retiring_set:
                available_members.append(member)
                member_order[member] = index

        if not idle_for_cleanup or not self.resource_units:
            return

        total_units = len(self.resource_units)
        now = monotonic()
        pinned_batches: dict[ExperimenterAgent, list[str]] = {}

        # Keep cleanup from starving behind an endless stream of new measurements.
        cleanup_ids = self.pool_cleanup_pending_ids()
        if (
            cleanup_ids
            and not self.cleanup_in_progress
            and (
                self.last_cleanup_attempt_at <= 0.0
                or now - self.last_cleanup_attempt_at >= EXTERNAL_CAPACITY_BACKOFF_SECONDS
            )
        ):
            oldest = min((self.entries[cid] for cid in cleanup_ids), key=lambda e: e.cleanup_since)
            reclaimer = min(
                idle_for_cleanup,
                key=lambda m: (m in retiring_set, m.agent_name == oldest.last_reclaimer),
            )
            for cid in cleanup_ids:
                self.entries[cid].last_reclaimer = reclaimer.agent_name
            self.cleanup_in_progress = True
            self.busy_members.add(reclaimer)
            if reclaimer in available_members:
                available_members.remove(reclaimer)
            tasks.create_task(self.reclaim_member_cleanup_holds(reclaimer, cleanup_ids))

        # Stage 1: Settle mandatory non-choice head items (`#0` baseline & `resume_pin` recoveries).
        mandatory_ids = [
            cid
            for cid in ordered_waiting_ids(subflow, now=now)
            if cid == BASELINE_ID or self.entries[cid].resume_pin is not None
        ]
        for item_id in mandatory_ids:
            if not available_members or self.workflow.task.should_stop:
                break
            entry = self.entries[item_id]
            item = self.exploration_pool.get(item_id)
            raw_need = max(1, item.required_units)
            needed = 1 if raw_need > total_units else raw_need
            free = free_units(subflow)
            ordered_candidates = sorted(
                available_members,
                key=lambda m: (
                    -member_warm_affinity(subflow, item, m, free, now),
                    len(self.member_running_ids(m)) + len(pinned_batches.get(m, ())),
                    member_order[m],
                ),
            )
            matched_member: ExperimenterAgent | None = None
            initial_lease: tuple[str, ...] = ()
            for member in ordered_candidates:
                if member in entry.deferred_by or not self.accepts_experiment_member(entry, member):
                    continue
                existing_batch = pinned_batches.get(member, ())
                if existing_batch and (item_id == BASELINE_ID or BASELINE_ID in existing_batch):
                    continue
                cap_mode = self.member_capacity.get(member, "normal")
                has_load = bool(self.member_running_ids(member)) or bool(existing_batch)
                if cap_mode == "paused" and has_load and entry.resume_pin is None:
                    continue
                pinned_for_item = interrupted_item_units(subflow, item_id, member)
                combined_free = tuple(dict.fromkeys((*pinned_for_item, *free)))
                if len(combined_free) >= needed:
                    matched_member = member
                    initial_lease = combined_free[:needed]
                    break
            if matched_member is not None:
                entry.assign_launch(matched_member, initial_lease, monotonic())
                pinned_batches.setdefault(matched_member, []).append(item_id)

        for member, item_ids in pinned_batches.items():
            self.busy_members.add(member)
            if member in available_members:
                available_members.remove(member)
            tasks.create_task(self.measure_exploration_items(member, tuple(item_ids)))

        # Stage 2: Wake idle Experimenters into a candidate menu self-selection wave.
        waiting_candidates = [
            cid
            for cid in ordered_waiting_ids(subflow, now=now)
            if cid != BASELINE_ID and self.entries[cid].resume_pin is None
        ]
        woke_menu = False
        if available_members and waiting_candidates and not self.workflow.task.should_stop:
            usable_free, has_coalescing = self.usable_menu_free_units()
            actionable_by_member: dict[ExperimenterAgent, tuple[str, ...]] = {}
            actionable_union: set[str] = set()
            for member in available_members:
                act_ids = self.actionable_menu_ids(
                    member,
                    waiting_candidates,
                    usable_free=usable_free,
                    has_coalescing_hold=has_coalescing,
                )
                if act_ids:
                    actionable_by_member[member] = act_ids
                    actionable_union.update(act_ids)

            if actionable_by_member and actionable_union:
                eligible_members = list(actionable_by_member)
                uncommitted_menu = [
                    m
                    for m in self.active_menu_members
                    if not m.turn_claimed_ids
                    and not m.turn_settled_ids
                    and m.state not in (AgentState.RETIRED, AgentState.FAILED)
                ]
                multiplex_slots = (
                    sum(
                        1
                        for m in dict.fromkeys((*eligible_members, *uncommitted_menu))
                        if self.member_capacity.get(m) == "multiplex_once"
                        and bool(reusable_member_units(subflow, m))
                    )
                    if not has_coalescing
                    else 0
                )
                capacity_slots = len(usable_free) + multiplex_slots
                needed_slots = max(
                    0,
                    min(len(actionable_union), capacity_slots) - len(uncommitted_menu),
                )
                wave_size = min(len(eligible_members), needed_slots)
                if wave_size > 0:

                    def member_wave_key(m: ExperimenterAgent) -> tuple[int, int, int, int]:
                        best_warm = max(
                            (
                                member_warm_affinity(
                                    subflow,
                                    self.exploration_pool.get(cid),
                                    m,
                                    usable_free,
                                    now,
                                )
                                for cid in actionable_by_member[m]
                            ),
                            default=0,
                        )
                        mux_rank = (
                            0
                            if not usable_free and self.member_capacity.get(m) == "multiplex_once"
                            else 1
                        )
                        return (
                            -best_warm,
                            mux_rank,
                            len(self.member_running_ids(m)),
                            member_order[m],
                        )

                    wave_members = sorted(eligible_members, key=member_wave_key)[:wave_size]
                    all_wave_members = [*uncommitted_menu, *wave_members]
                    menu_snapshot = tuple(waiting_candidates)
                    for wave_idx, member in enumerate(wave_members):
                        member.turn_settled_ids.clear()
                        member.turn_claimed_ids.clear()
                        self.busy_members.add(member)
                        self.active_menu_members.add(member)
                        peers = tuple(
                            peer.get_full_name() for peer in all_wave_members if peer is not member
                        )
                        tasks.create_task(
                            self.select_and_measure_menu(
                                member,
                                menu_snapshot,
                                wave_index=len(uncommitted_menu) + wave_idx + 1,
                                wave_size=len(all_wave_members),
                                wave_peers=peers,
                            )
                        )
                    woke_menu = True

        # Stage 3: When all hardware units are busy (`not woke_menu`), wake 1 idle Experimenter to
        # prune noise, fast-bounce defects, and pre-rank `>= 2` unassessed candidates in background.
        if (
            not woke_menu
            and not self.active_menu_members
            and can_claim
            and waiting_candidates
            and not self.workflow.task.should_stop
        ):
            unassessed_waiting = [
                cid
                for cid in waiting_candidates
                if self.entries[cid].hint.assessed_gain_pct is None
                and not self.entries[cid].hint.deferred
            ]
            triage_candidates = [
                m
                for m in available_members
                if m not in self.busy_members
                and self.member_capacity.get(m) != "paused"
                and type(m).run_experiments is ExperimenterAgent.run_experiments
            ]
            if len(unassessed_waiting) >= 2 and triage_candidates:
                triage_member = min(
                    triage_candidates,
                    key=lambda m: (len(self.member_running_ids(m)), member_order[m]),
                )
                triage_member.turn_settled_ids.clear()
                triage_member.turn_claimed_ids.clear()
                triage_member.turn_assessed_ids.clear()
                self.busy_members.add(triage_member)
                self.active_menu_members.add(triage_member)
                tasks.create_task(
                    self.select_and_measure_menu(
                        triage_member,
                        tuple(waiting_candidates),
                        triage_only=True,
                    )
                )
                woke_menu = True

        if (pinned_batches or woke_menu) and hasattr(self.workflow, "exploration"):
            self.workflow.exploration.wake_dispatcher()

    def usable_menu_free_units(self) -> tuple[tuple[str, ...], bool]:
        """Return `(free_units, has_coalescing_hold)` without freezing free units away from 1-unit menu items."""
        subflow = cast("Any", self)
        free = free_units(subflow)
        if not free:
            return (), False
        total_units = max(1, len(self.resource_units))
        healthy_pool_size = total_units - len(cleanup_blocked_units(subflow))
        active_non_cleanup = sum(1 for e in self.entries.values() if e.is_active_assignment)
        if active_non_cleanup <= 0:
            return free, False
        has_coalescing = False
        for item_id, entry in self.entries.items():
            if not entry.is_team_waiting or not entry.deferred_by:
                continue
            raw_need = max(1, self.exploration_pool.get(item_id).required_units)
            needed = 1 if raw_need > total_units else raw_need
            if needed > 1 and needed <= healthy_pool_size and len(free) < needed:
                has_coalescing = True
                break
        return free, has_coalescing

    def actionable_menu_ids(
        self,
        member: ExperimenterAgent,
        candidate_ids: tuple[str, ...] | list[str],
        *,
        usable_free: tuple[str, ...],
        has_coalescing_hold: bool,
    ) -> tuple[str, ...]:
        """Return candidate IDs in `candidate_ids` that `member` can currently claim or act upon."""
        subflow = cast("Any", self)
        cap_mode = self.member_capacity.get(member, "normal")
        if cap_mode == "paused" and bool(self.member_running_ids(member)):
            return ()
        total_units = max(1, len(self.resource_units))
        can_multiplex = (
            not has_coalescing_hold
            and cap_mode == "multiplex_once"
            and bool(reusable_member_units(subflow, member))
        )
        actionable: list[str] = []
        for cid in candidate_ids:
            entry = self.entries.get(cid)
            if entry is None or not entry.is_team_waiting or member in entry.deferred_by:
                continue
            item = self.exploration_pool.get(cid)
            raw_need = max(1, item.required_units)
            needed = 1 if raw_need > total_units else raw_need
            if len(usable_free) >= needed or (needed == 1 and can_multiplex):
                actionable.append(cid)
        return tuple(actionable)

    def has_actionable_menu_capacity(self, member: ExperimenterAgent) -> bool:
        """Return True while at least one unclaimed candidate can still be claimed by `member`."""
        subflow = cast("Any", self)
        if not self.can_start_measurements:
            return False
        waiting_candidates = [
            cid
            for cid in ordered_waiting_ids(subflow)
            if cid != BASELINE_ID and self.entries[cid].resume_pin is None
        ]
        if not waiting_candidates:
            return False
        usable_free, has_coalescing = self.usable_menu_free_units()
        return bool(
            self.actionable_menu_ids(
                member,
                waiting_candidates,
                usable_free=usable_free,
                has_coalescing_hold=has_coalescing,
            )
        )

    def restore_from_checkpoint(self, checkpoint: TaskDefaultWorkflowCheckpoint) -> None:
        """Restore prioritized resident Experimenter group names and saved resume state."""
        restore_from_checkpoint(cast("Any", self), checkpoint)

    def requeue_saved_experiment(self, exploration_item_id: str) -> asyncio.Future[str]:
        """Re-enqueue or settle a `queued_for_experiment` or `experimenting` item on session resume."""
        return requeue_saved_experiment(cast("Any", self), exploration_item_id)

    def snapshot_interrupted_runs(self) -> dict[str, InterruptedRunCheckpoint]:
        """Serialize resumable interrupted, live, and cleanup-pending leases for `checkpoint.json`."""
        return snapshot_interrupted_runs(cast("Any", self))

    def snapshot_queue_hints(self) -> dict[str, ExperimentQueueHint]:
        """Serialize active queued-item scheduling hints for `checkpoint.json`."""
        snapshots = {
            item_id: hint.model_copy(deep=True) for item_id, hint in self.restored_hints.items()
        }
        for item_id, entry in self.entries.items():
            if (
                entry.mode == "team"
                and entry.phase != "cleanup_pending"
                and entry.hint.is_non_default
            ):
                snapshots[item_id] = entry.hint.model_copy(deep=True)
        return snapshots

    def snapshot_calibration_history(self) -> list[dict[str, object]]:
        """Serialize recent Experimenter prediction-calibration rows for `checkpoint.json`."""
        return [dict(row) for row in self.calibration_history[-12:]]

    def has_runnable_team_work(self) -> bool:
        """Return True when any team entry is queued, launching, running, or awaiting cleanup."""
        return any(
            entry.mode == "team"
            and (entry.phase != "cleanup_pending" or bool(self.pool_cleanup_pending_ids()))
            for entry in self.entries.values()
        )

    def accepts_experiment_member(
        self,
        entry: ExperimentEntry,
        member: ExperimenterAgent,
    ) -> bool:
        """Return whether `member` may claim `entry` under interrupted-run owner affinity."""
        if entry.resume_pin is None or entry.resume_pin.owner is None:
            return True
        return entry.resume_pin.owner in (member.get_full_name(), member.agent_name)

    def resolve_owned_experiment_id(
        self,
        member: ExperimenterAgent,
        exploration_id: str | None,
    ) -> str:
        """Resolve and validate `exploration_id` among `member`'s active assignments."""
        owned = [
            item_id
            for item_id, entry in self.entries.items()
            if entry.is_active_assignment and entry.owner is member
        ]
        if exploration_id is None:
            if len(owned) == 1:
                return owned[0]
            if not owned:
                raise ValueError("No unsettled experiment is currently assigned to your session.")
            raise ValueError(
                f"Multiple experiments are assigned to you ({', '.join(owned)}); "
                "pass exploration_id explicitly."
            )
        if exploration_id not in owned:
            raise ValueError(
                f"Exploration item {exploration_id!r} is not an active unsettled assignment on your session."
            )
        return exploration_id

    def member_running_ids(self, member: ExperimenterAgent) -> tuple[str, ...]:
        """Return exploration IDs currently in `phase='running'` on `member`."""
        return tuple(
            item_id
            for item_id, entry in self.entries.items()
            if entry.phase == "running" and entry.owner is member
        )

    def item_artifacts_and_estimate(self, item_id: str) -> tuple[Path, int | None]:
        """Return the resolved `artifacts/` directory and `estimated_seconds` for `item_id`."""
        item = self.exploration_pool.get(item_id)
        artifacts_dir = (
            self.exploration_pool.item_directory(item_id, item.name) / "artifacts"
        ).resolve()
        return artifacts_dir, item.estimated_seconds

    def due_running_ids(self, member: ExperimenterAgent) -> tuple[str, ...]:
        """Return `member`'s tracked background runs whose PID exited, stalled, overran, or became due."""
        now = monotonic()
        due: list[str] = []
        for item_id, entry in self.entries.items():
            if entry.phase != "running" or entry.owner is not member or entry.running is None:
                continue
            run = entry.running
            artifacts_dir, estimated_seconds = self.item_artifacts_and_estimate(item_id)
            run.refresh_pid(now, artifacts_dir=artifacts_dir, estimated_seconds=estimated_seconds)
            if run.pid_exited or now >= run.next_check_at:
                due.append(item_id)
        return tuple(due)

    @property
    def can_start_measurements(self) -> bool:
        """Return True when resident Experimenters may start new queued measurements."""
        if (
            self.workflow.task.should_stop
            or self.runbook_study_in_progress
            or any(e.mode == "external" for e in self.entries.values())
        ):
            return False
        if (revision := self.pending_team_revision) is not None:
            if self.workflow.needs_runbook_study() and not self.runbook_study_attempted:
                return False
            if self.prepared_team_revision is not revision and any(
                e.mode == "team" and e.resume_pin is not None for e in self.entries.values()
            ):
                return False
            target_size = self.target_team_size_for(revision)
            if target_size <= 0:
                return False
            retiring_set = self.planned_retiring_members()
            if self.members and all(member in retiring_set for member in self.members):
                return False
        return True

    @property
    def unassigned_waiting_ids(self) -> tuple[str, ...]:
        """Return unassigned queued IDs (`#0`/resumed first, then candidate arrival order)."""
        return ordered_waiting_ids(cast("Any", self))

    def ensure_experimenter_workgroup(
        self, workgroup_name: str = EXPERIMENTERS_WORKGROUP_NAME
    ) -> Workgroup:
        """Return or register the shared `experimenters` pool `Workgroup`."""
        return self.workflow.workgroups.ensure(workgroup_name)

    def snapshot_agent_names(self) -> list[str]:
        """Return active, dormant, starting, and saved `experimenters` member names for `checkpoint.json`."""
        seen: list[str] = [member.agent_name for member in (*self.members, *self.dormant_members)]
        if group := self.workflow.workgroups.workgroups_by_name.get(EXPERIMENTERS_WORKGROUP_NAME):
            for live_name in group.agents:
                if live_name not in seen:
                    seen.append(live_name)
        for pending in self.saved_experimenter_names:
            if pending not in seen:
                seen.append(pending)
        return seen

    def retain_retired_group_records(self, group: Workgroup) -> None:
        """Merge `group.retired_records` into `global_workgroup` before removing an empty group."""
        for name, paths in group.retired_records.items():
            if paths:
                prior = self.workflow.workgroups.global_workgroup.retired_records.get(name, ())
                self.workflow.workgroups.global_workgroup.retired_records[name] = tuple(
                    dict.fromkeys((*prior, *paths))
                )

    async def start_experimenter(self) -> ExperimenterAgent | None:
        """Reactivate a dormant `ExperimenterAgent` if available, else launch and seed one in `experimenters`."""
        for dormant in tuple(self.dormant_members):
            if await self.workflow.agent_scheduler.reactivate_agent(dormant):
                self.dormant_members.remove(dormant)
                return dormant
            cfg = dormant.agent_runtime.agent_config
            if (
                dormant.state == AgentState.FAILED
                or (canonical_harness_name(cfg.harness), cfg.model)
                in self.workflow.agent_scheduler.exhausted_models
            ):
                self.dormant_members.remove(dormant)
                await dormant.workgroup.discard_member(dormant)

        active_names = {member.agent_name for member in (*self.members, *self.dormant_members)}
        saved_member_name: str | None = None
        while self.saved_experimenter_names:
            candidate_name = self.saved_experimenter_names.popleft()
            if candidate_name not in active_names:
                saved_member_name = candidate_name
                break
        created_group: Workgroup | None = None
        persisted_member_name: str | None = None
        succeeded = False
        failed_by_quota = False

        async def create_and_seed() -> ExperimenterAgent | None:
            nonlocal created_group, persisted_member_name, failed_by_quota
            group = created_group = self.ensure_experimenter_workgroup(EXPERIMENTERS_WORKGROUP_NAME)
            scheduler = self.workflow.agent_scheduler
            quota = scheduler.max_concurrent_workgroups((ExperimenterAgent,))
            allow_elastic = (
                quota != "unlimited"
                and scheduler.is_role_elastic(ExperimenterAgent)
                and len(self.members) >= int(quota)
            )
            member = await scheduler.create_agent(
                agent_class=ExperimenterAgent,
                workgroup=group,
                workflow=self.workflow,
                workspace_id=self.workspace_id,
                is_entry_agent=False,
                saved_agent_name=saved_member_name,
                allow_over_quota=allow_elastic,
            )
            if member.agent_runtime.has_saved_conversation():
                persisted_member_name = member.agent_name
            should_study_runbook = (
                self.workflow.needs_runbook_study()
                and not self.runbook_study_attempted
                and not self.runbook_study_in_progress
            )
            if should_study_runbook:
                self.runbook_study_attempted = True
                self.runbook_study_in_progress = True
                try:
                    if self.workflow.task.should_stop:
                        self.runbook_study_attempted = False
                        await group.discard_member(member)
                        return None
                    await member.study_framework(self.workflow.task.current_revision_file)
                    self.workflow.reference_runbook_needs_refresh = False
                    if not self.unit_warm_states and self.resource_units:
                        first_unit = next(iter(self.resource_units))
                        record_unit_warm_state(
                            cast("Any", self),
                            (first_unit,),
                            owner=member,
                            item_id=BASELINE_ID,
                            parent_ids=(),
                            note=f"Startup bring-up warm unit (see {self.workflow.runbook_path.name})",
                        )
                    self.workflow.save_checkpoint()
                except BaseException as error:
                    if (
                        not self.workflow.has_experiment_runbook()
                        or self.workflow.reference_runbook_needs_refresh
                    ):
                        self.runbook_study_attempted = False
                    if extract_quota_errors(error):
                        failed_by_quota = True
                        if (
                            group.saved_agent_names.get(ExperimenterAgent.role_name)
                            == member.agent_name
                        ):
                            group.saved_agent_names.pop(ExperimenterAgent.role_name, None)
                    await group.discard_member(member)
                    raise
                finally:
                    self.runbook_study_in_progress = False
                    self.dispatch_requested.set()
                    if hasattr(self.workflow, "exploration"):
                        self.workflow.exploration.wake_dispatcher()
            return member

        launch = asyncio.create_task(create_and_seed())
        self.starting_groups.add(launch)
        try:
            try:
                member = await launch
            except asyncio.CancelledError:
                launch.cancel()
                with suppress(asyncio.CancelledError):
                    await launch
                current = asyncio.current_task()
                if current is not None and current.cancelling():
                    raise
                return None
            if member is not None:
                succeeded = True
                return member
            return None
        finally:
            self.starting_groups.discard(launch)
            if not succeeded:
                if (
                    created_group is not None
                    and not created_group.agents
                    and created_group.workgroup_name != self.workflow.config.GLOBAL_WORKGROUP_NAME
                ):
                    self.retain_retired_group_records(created_group)
                    self.workflow.workgroups.workgroups_by_name.pop(
                        created_group.workgroup_name, None
                    )
                live_names = set(created_group.agents) if created_group is not None else set()
                if (
                    not failed_by_quota
                    and saved_member_name is not None
                    and saved_member_name not in live_names
                ):
                    self.saved_experimenter_names.appendleft(saved_member_name)
                elif (
                    not failed_by_quota
                    and persisted_member_name is not None
                    and persisted_member_name not in live_names
                ):
                    self.saved_experimenter_names.appendleft(persisted_member_name)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Worker-slot scheduling, quota scaling, fault failover, and checkpointing for `Explorer`s."""

from __future__ import annotations

import asyncio
import re
from collections import deque
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Literal

from loguru import logger

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.agent_scheduler import Quota
from forersi.workflow_runtimes.base_agent import (
    AgentQuotaExhaustedError,
    AgentState,
    AgentTransientTurnError,
    extract_quota_errors,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationPool
from forersi.workflow_runtimes.workgroup import Workgroup

from ..agents.explorer import ExplorerAgent
from ..checkpoint import (
    EXPLORERS_WORKGROUP_NAME,
    BaselineMeasurementEntry,
    DeferredPublicationCheckpoint,
    ExplorerSlotCheckpoint,
    ExplorerSlotStage,
    TaskDefaultWorkflowCheckpoint,
)

if TYPE_CHECKING:
    from ..workflow import TaskDefaultWorkflow

__all__ = [
    "ConclusionOutcome",
    "ExplorerPoolBase",
    "ExplorerSlot",
    "ImplementationOutcome",
    "InNodeContinuation",
    "NewExplorationRound",
    "NoViableDirectionFound",
    "ReadyToConclude",
    "RoundDecision",
    "SearchState",
    "TaskStopped",
    "explorer_sort_key",
]

type SearchState = tuple[int, tuple[tuple[str, str], ...]]


@dataclass(frozen=True)
class NewExplorationRound:
    """Assignment parameters for an Explorer slot beginning direction selection on a new node."""

    suggested_direction: str | None = None
    required_parent_exploration_id: str | None = None
    initial_feedback: str | None = None


@dataclass(frozen=True)
class NoViableDirectionFound:
    """Returned when an Explorer finds no viable direction at `search_state` or awaits queue drain."""

    search_state: SearchState


@dataclass(frozen=True)
class ReadyToConclude:
    """Returned when implementation completes without queueing a measurement."""

    initial_feedback: str | None = None


@dataclass(frozen=True)
class InNodeContinuation:
    """Returned when `conclude_item` loops back to `implement_item` on the same node."""

    feedback: str | None = None


type TaskStopped = Literal["task_stopped"]
type RoundDecision = NewExplorationRound | NoViableDirectionFound | TaskStopped
type ImplementationOutcome = ReadyToConclude | RoundDecision
type ConclusionOutcome = InNodeContinuation | RoundDecision


@dataclass
class ExplorerSlot:
    """Single source of truth for one `ExplorerAgent` slot (`explorers/explorer-k`).

    Each `ExplorerAgent` preserves one continuous auto-compacted conversation across its full
    lifetime so codebase understanding, external research, and probe findings compound across nodes.

    Stage transitions:
        [Priority 1: `pending_baseline_publications` / `ready_to_conclude`] --> author-preferred warm slot
            +-- `InNodeContinuation` (`retry_experiment` / `advance_experiment`) --> `implement`
            +-- `publish=False` (`start_new_round` / `continue_exploration`)     --> self-retire
            +-- `publish=True` or `finish` --> `review_publication` (`AttachedCheckerSidecar`, or deferred until `#0` settles)
        [Priority 2: new node] --> continuous warm session --> `select_direction` (inline `submit_exploration_update`, or `implement`)
            +-- `has_experiment=True`  --> detach async experiment & continue next round
            +-- `has_experiment=False` --> `conclude` immediately in same session
    """

    explorer_name: str
    explorer: ExplorerAgent | None = None
    stage: ExplorerSlotStage = "select_direction"
    item_id: str | None = None
    suggested_direction: str | None = None
    required_parent_exploration_id: str | None = None
    direction_feedback: str | None = None
    continuation_conclusion: str | None = None
    continuation_publish: bool = False
    continuation_is_finish: bool = False
    continuation_baseline_snapshot: tuple[BaselineMeasurementEntry, ...] | None = None
    continuation_candidate_measurements_snapshot: tuple[BaselineMeasurementEntry, ...] | None = None
    continuation_candidate_adopted_conditions: tuple[str, ...] | None = None

    dormant: bool = False
    awaiting_experiment_id: str | None = None
    idle_search_state: SearchState | None = None
    waiting_on_backpressure: bool = False
    proposing_direction: bool = False
    active_llm_step: bool = False
    working_focus: str | None = None
    finish_review_attempts: int = 0
    rounds_without_progress: int = 0
    consecutive_aborted_rounds: int = 0
    transient_recoveries: int = 0
    paused_error: AgentTransientTurnError | None = None
    round_started_at: float | None = None
    driver_task: asyncio.Task[None] | None = None

    def current_round_spec(self) -> NewExplorationRound:
        """Return the active direction-selection parameters held by this slot."""
        return NewExplorationRound(
            suggested_direction=self.suggested_direction,
            required_parent_exploration_id=self.required_parent_exploration_id,
            initial_feedback=self.direction_feedback,
        )

    def begin_round(self, assignment: NewExplorationRound | None = None) -> None:
        """Reset per-item fields and enter `select_direction` for `assignment`."""
        resolved = assignment if assignment is not None else NewExplorationRound()
        self.stage = "select_direction"
        self.item_id = None
        self.suggested_direction = resolved.suggested_direction
        self.required_parent_exploration_id = resolved.required_parent_exploration_id
        self.direction_feedback = resolved.initial_feedback
        self.continuation_conclusion = None
        self.continuation_publish = False
        self.continuation_is_finish = False
        self.continuation_baseline_snapshot = None
        self.continuation_candidate_measurements_snapshot = None
        self.continuation_candidate_adopted_conditions = None
        self.working_focus = None

    def enter_implement(
        self,
        item_id: str,
        *,
        feedback: str | None = None,
    ) -> None:
        """Transition into `implement` on `item_id` within this slot's continuous session."""
        self.stage = "implement"
        self.item_id = item_id
        self.direction_feedback = feedback
        self.continuation_conclusion = None
        self.continuation_publish = False
        self.continuation_is_finish = False
        self.continuation_baseline_snapshot = None
        self.continuation_candidate_measurements_snapshot = None
        self.continuation_candidate_adopted_conditions = None

    def enter_conclude(
        self,
        item_id: str,
    ) -> None:
        """Transition into `conclude` once measurement or unmeasured implementation settles."""
        self.stage = "conclude"
        self.item_id = item_id
        self.continuation_conclusion = None
        self.continuation_publish = False
        self.continuation_is_finish = False
        self.continuation_baseline_snapshot = None
        self.continuation_candidate_measurements_snapshot = None
        self.continuation_candidate_adopted_conditions = None

    def enter_publication_review(
        self,
        item_id: str,
        *,
        required_parent_id: str | None,
        conclusion: str,
        publish: bool,
        is_finish: bool,
        baseline_snapshot: tuple[BaselineMeasurementEntry, ...] | None = None,
        candidate_measurements_snapshot: tuple[BaselineMeasurementEntry, ...] | None = None,
        candidate_adopted_conditions: tuple[str, ...] | None = None,
    ) -> None:
        """Record a pending `AttachedCheckerSidecar.review_publication` request for resumability."""
        self.stage = "review_publication"
        self.item_id = item_id
        self.required_parent_exploration_id = required_parent_id
        self.continuation_conclusion = conclusion
        self.continuation_publish = publish
        self.continuation_is_finish = is_finish
        self.continuation_baseline_snapshot = baseline_snapshot
        self.continuation_candidate_measurements_snapshot = candidate_measurements_snapshot
        self.continuation_candidate_adopted_conditions = candidate_adopted_conditions

    def reset_round_counters(self) -> None:
        """Clear per-node review and abort counters without erasing cross-node unadopted streaks."""
        self.finish_review_attempts = 0
        self.consecutive_aborted_rounds = 0
        self.round_started_at = None

    def clear_pause(self) -> None:
        """Clear transient pause error state on this slot."""
        self.paused_error = None

    def is_working_slot(self) -> bool:
        """Return True when this slot occupies an active working Explorer concurrency unit."""
        return (
            not self.dormant
            and self.awaiting_experiment_id is None
            and self.idle_search_state is None
            and not self.waiting_on_backpressure
        )

    def apply_checkpoint(self, cp: ExplorerSlotCheckpoint) -> None:
        """Populate slot fields from a reconciled `ExplorerSlotCheckpoint`."""
        self.awaiting_experiment_id = cp.awaiting_experiment_id
        self.stage = cp.stage
        self.item_id = cp.item_id
        self.suggested_direction = cp.suggested_direction
        self.required_parent_exploration_id = cp.required_parent_exploration_id
        self.direction_feedback = cp.direction_feedback
        self.continuation_conclusion = cp.continuation_conclusion
        self.continuation_publish = cp.continuation_publish
        self.continuation_is_finish = cp.continuation_is_finish
        self.continuation_baseline_snapshot = (
            tuple(cp.continuation_baseline_snapshot)
            if cp.continuation_baseline_snapshot is not None
            else None
        )
        self.continuation_candidate_measurements_snapshot = (
            tuple(cp.continuation_candidate_measurements_snapshot)
            if cp.continuation_candidate_measurements_snapshot is not None
            else None
        )
        self.continuation_candidate_adopted_conditions = (
            tuple(cp.continuation_candidate_adopted_conditions)
            if cp.continuation_candidate_adopted_conditions is not None
            else None
        )
        self.finish_review_attempts = cp.finish_review_attempts
        self.rounds_without_progress = cp.rounds_without_progress

    def to_checkpoint(self, pool: ExplorationPool) -> ExplorerSlotCheckpoint:
        """Serialize this slot's current step position and counters into `ExplorerSlotCheckpoint`."""
        completed_stages: int | None = None
        if self.item_id is not None:
            with suppress(FileNotFoundError):
                completed_stages = len(pool.get(self.item_id).prior_stage_durations)
        return ExplorerSlotCheckpoint(
            explorer_name=self.explorer_name,
            dormant=self.dormant,
            idle_search=self.idle_search_state is not None,
            awaiting_experiment_id=self.awaiting_experiment_id,
            finish_review_attempts=self.finish_review_attempts,
            rounds_without_progress=self.rounds_without_progress,
            stage=self.stage,
            item_id=self.item_id,
            completed_stages=completed_stages,
            suggested_direction=self.suggested_direction,
            required_parent_exploration_id=self.required_parent_exploration_id,
            direction_feedback=self.direction_feedback,
            continuation_conclusion=self.continuation_conclusion,
            continuation_publish=self.continuation_publish,
            continuation_is_finish=self.continuation_is_finish,
            continuation_baseline_snapshot=(
                list(self.continuation_baseline_snapshot)
                if self.continuation_baseline_snapshot is not None
                else None
            ),
            continuation_candidate_measurements_snapshot=(
                list(self.continuation_candidate_measurements_snapshot)
                if self.continuation_candidate_measurements_snapshot is not None
                else None
            ),
            continuation_candidate_adopted_conditions=(
                list(self.continuation_candidate_adopted_conditions)
                if self.continuation_candidate_adopted_conditions is not None
                else None
            ),
        )


class ExplorerPoolBase:
    """Manage `explorers` worker slots, quota scaling, transient/quota recovery, and checkpoints."""

    PAUSED_SLOT_COOLDOWN_SECONDS: ClassVar[float] = 30.0
    EARLY_STARTUP_AUDIT_CANDIDATES: ClassVar[int] = 2

    workflow: TaskDefaultWorkflow
    workspace_id: str
    workgroup: Workgroup | None
    slots: dict[str, ExplorerSlot]
    in_flight_experiments: dict[str, asyncio.Task[None]]
    ready_to_conclude: deque[str]
    pending_baseline_publications: dict[str, DeferredPublicationCheckpoint]
    pending_implementation_items: deque[str]
    pending_implementation_feedback: dict[str, str]
    pending_continuation_parents: deque[str]
    requested_directions: deque[str]
    state_changed: asyncio.Event
    baseline_initialized: bool
    baseline_settled: bool
    baseline_attempts: int
    target_profile_attempted: bool
    target_profile_in_progress: bool
    target_profile_done: asyncio.Event
    settled_candidates_total: int
    startup_audit_requested: bool

    # Methods implemented by `ExplorationSubflow` business flow:
    async def run_slot(self, slot: ExplorerSlot) -> None:
        """Drive `slot`'s `Explorer` member across direction selection, implementation, and conclusion."""
        raise NotImplementedError

    def register_in_flight_experiment(self, item_id: str, completion: asyncio.Future[str]) -> None:
        """Track `completion` for `item_id` while `ExperimentSubflow` evaluates it."""
        raise NotImplementedError

    def enqueue_ready_conclusion(self, item_id: str) -> None:
        """Queue `item_id` for post-experiment `conclude_exploration` handling."""
        raise NotImplementedError

    def can_implement_deferred_item(self, item_id: str) -> bool:
        """Return whether deferred `item_id` is currently eligible for implementation."""
        raise NotImplementedError

    def has_pending_implementations(self) -> bool:
        """Return whether any approved or deferred exploration item awaits implementation."""
        raise NotImplementedError

    def has_fast_fix_implementations(self) -> bool:
        """Return whether any fast-fix continuation awaits immediate implementation."""
        raise NotImplementedError

    def is_viable_continuation_parent(self, parent_id: str) -> bool:
        """Return whether `parent_id` remains eligible for multi-stage continuation."""
        raise NotImplementedError

    def has_continuation_parents(self) -> bool:
        """Return whether stashed continuation parents are queued for assignment."""
        raise NotImplementedError

    def stash_continuation_parent(self, parent_id: str) -> None:
        """Return `parent_id` to the continuation queue when its slot releases early."""
        raise NotImplementedError

    def has_claimable_round_assignment(self) -> bool:
        """Return whether an idle `Explorer` can claim a fresh or continuation round."""
        raise NotImplementedError

    def stash_round_assignment(self, slot: ExplorerSlot) -> None:
        """Return `slot`'s unclaimed round assignment back to the subflow queues."""
        raise NotImplementedError

    def claim_next_round_assignment(
        self, *, ignore_pending_implementations: bool = False
    ) -> NewExplorationRound:
        """Claim the next continuation, requested-direction, or open exploration round."""
        raise NotImplementedError

    def waiting_author_names(self) -> set[str]:
        """Return `Explorer` member names whose authored items are still awaiting experiment results."""
        raise NotImplementedError

    def ensure_workgroup(self) -> Workgroup:
        """Return or register the shared `explorers` pool `Workgroup`."""
        if self.workgroup is not None:
            return self.workgroup
        self.workgroup = self.workflow.workgroups.ensure(EXPLORERS_WORKGROUP_NAME)
        return self.workgroup

    def slot_for_explorer(self, explorer: ExplorerAgent) -> ExplorerSlot | None:
        """Return the `ExplorerSlot` owning `explorer`."""
        return self.slots.get(explorer.agent_name)

    def slot(self, explorer_name: str) -> ExplorerSlot:
        """Return or create the `ExplorerSlot` tracking `explorer_name`."""
        existing = self.slots.get(explorer_name)
        if existing is None:
            existing = ExplorerSlot(explorer_name=explorer_name)
            self.slots[explorer_name] = existing
        return existing

    def can_start_new_direction(self) -> bool:
        """Gate Wave-1 until Wave-0 runbook study settles, then apply async queue backpressure."""
        exp_subflow = getattr(self.workflow, "experiments", None)
        if exp_subflow is None:
            return True
        if self.workflow.needs_runbook_study() and exp_subflow.runbook_study_in_progress:
            return False
        waiting = len(exp_subflow.unassigned_waiting_ids)
        if waiting == 0:
            return True
        quota = self.explorer_pool_quota()
        if quota == 0:
            return False
        eff_units = max(1, len(exp_subflow.resource_units))
        slot_count = quota if isinstance(quota, int) else max(4, len(self.slots))
        return waiting < max(4, slot_count, eff_units * 2)

    def max_elastic_explorer_slots(self, quota: Quota) -> int | None:
        """Return total non-dormant Explorer slot ceiling from `AgentScheduler.max_role_slots`."""
        return self.workflow.agent_scheduler.max_role_slots(ExplorerAgent, quota)

    async def reconcile_explorer_pool(
        self,
        quota: Quota,
        tasks: asyncio.TaskGroup,
    ) -> None:
        """Wake ready slots, release passive-waiter quota, and scale working Explorers to `quota`."""
        if self.workflow.checker_sidecar is not None:
            await self.workflow.checker_sidecar.reconcile_idle_members()
        changed = False
        if self.wake_idle_search_slots():
            changed = True

        # Ensure passively waiting slots (awaiting queued/running experiments, frontier changes, or
        # queue backpressure) do not hold active scheduler reservations while idle.
        for slot in self.slots.values():
            if (
                not slot.dormant
                and not slot.is_working_slot()
                and (slot.driver_task is None or slot.driver_task.done())
            ):
                await self.park_slot_waiting(slot)

        # Stage 1: Discard reconfigured idle-search/backpressure members (never discarding a slot
        # awaiting its own in-flight experiment) and park surplus unbound working slots dormant.
        for slot in tuple(self.slots.values()):
            if (
                not slot.dormant
                and slot.awaiting_experiment_id is None
                and (slot.idle_search_state is not None or slot.waiting_on_backpressure)
                and (slot.driver_task is None or slot.driver_task.done())
                and not self.can_reuse_slot(slot)
            ):
                await self.discard_slot_member(slot)
                if slot.idle_search_state is not None:
                    slot.idle_search_state = None
                changed = True

        working_slots = [s for s in self.slots.values() if s.is_working_slot()]
        max_total_slots = self.max_elastic_explorer_slots(quota)
        occupied_slots = sum(1 for s in self.slots.values() if not s.dormant)
        if (quota != "unlimited" and len(working_slots) > quota) or (
            max_total_slots is not None and occupied_slots > max_total_slots
        ):
            park_order = [
                *[s for s in reversed(working_slots) if not self.can_reuse_slot(s)],
                *[s for s in reversed(working_slots) if self.can_reuse_slot(s)],
            ]
            for slot in park_order:
                if (quota == "unlimited" or len(working_slots) <= quota) and (
                    max_total_slots is None or occupied_slots <= max_total_slots
                ):
                    break
                if slot.item_id is not None or (
                    slot.driver_task is not None and not slot.driver_task.done()
                ):
                    continue
                if (
                    self.next_claimable_baseline_publication_id(
                        slot.explorer_name, excluded_ids=set()
                    )
                    is not None
                    or self.next_claimable_conclusion_id(slot.explorer_name, excluded_ids=set())
                    is not None
                    or self.next_claimable_implementation_id(
                        slot.explorer_name, excluded_ids=set(), fast_fix_only=True
                    )
                    is not None
                ):
                    continue
                await self.park_slot_dormant(slot)
                working_slots.remove(slot)
                occupied_slots -= 1
                changed = True

        # Stage 2: Launch `run_slot` for ready working slots.
        ready_existing = sorted(
            (s for s in working_slots if s.driver_task is None or s.driver_task.done()),
            key=lambda s: (
                0 if s.item_id == BASELINE_ID else 1,
                0 if s.item_id is not None else 1,
                0 if s.explorer is not None and s.explorer.state != AgentState.RETIRED else 1,
                explorer_sort_key(s.explorer_name),
            ),
        )
        for slot in ready_existing:
            if self.workflow.task.should_stop or quota == 0:
                break
            slot.driver_task = tasks.create_task(self.run_slot(slot))
            slot.driver_task.add_done_callback(lambda done_task: self.wake_dispatcher())

        # Stage 3: Wake free dormant slots first, then spawn new `explorer-k` members (`explorer-5`,
        # `explorer-6`, ...) whenever earlier Explorers are waiting on queued/running experiments so
        # concurrently working Explorers stay at `quota`.
        claimed_pub_ids, claimed_conclude_ids, claimed_impl_ids = self.preclaim_poised_slot_queues()
        can_open = self.can_start_new_direction()
        self.has_fast_fix_implementations()
        self.has_pending_implementations()
        conclude_authors = self.conclude_author_names()
        waiting_authors = self.waiting_author_names()
        dormant_candidates = sorted(
            (s for s in self.slots.values() if s.dormant and s.awaiting_experiment_id is None),
            key=lambda s: (
                0
                if s.explorer_name in conclude_authors
                else (1 if s.explorer_name in waiting_authors else 2),
                explorer_sort_key(s.explorer_name),
            ),
        )
        has_dormant_claimable = any(
            self.next_claimable_baseline_publication_id(
                s.explorer_name, excluded_ids=claimed_pub_ids
            )
            is not None
            or self.next_claimable_conclusion_id(s.explorer_name, excluded_ids=claimed_conclude_ids)
            is not None
            or self.next_claimable_implementation_id(
                s.explorer_name,
                excluded_ids=claimed_impl_ids,
                fast_fix_only=not can_open,
            )
            is not None
            for s in dormant_candidates
        )
        has_new_slot_claimable = (
            self.next_claimable_baseline_publication_id(None, excluded_ids=claimed_pub_ids)
            is not None
            or self.next_claimable_conclusion_id(None, excluded_ids=claimed_conclude_ids)
            is not None
            or self.next_claimable_implementation_id(
                None,
                excluded_ids=claimed_impl_ids,
                fast_fix_only=not can_open,
            )
            is not None
        )
        search_open = (
            has_dormant_claimable
            or has_new_slot_claimable
            or (can_open and self.needs_search_slot())
        )
        if not search_open or self.workflow.task.should_stop or quota == 0:
            if changed:
                self.workflow.save_checkpoint()
            return

        baseline_pubs_ready = self.baseline_settled or not self.has_active_baseline()
        unclaimed_pub_total = (
            sum(
                1
                for cid in self.pending_baseline_publications
                if cid not in claimed_pub_ids
                and (
                    not self.is_item_reserved_for_other_live_author(cid, None)
                    or any(
                        self.next_claimable_baseline_publication_id(
                            s.explorer_name, excluded_ids=claimed_pub_ids
                        )
                        == cid
                        for s in dormant_candidates
                    )
                )
            )
            if baseline_pubs_ready
            else 0
        )
        unclaimed_conclude_total = unclaimed_pub_total + sum(
            1
            for cid in self.ready_to_conclude
            if cid not in claimed_conclude_ids
            and self.can_conclude_item(cid)
            and (
                not self.is_item_reserved_for_other_live_author(cid, None)
                or any(
                    self.next_claimable_conclusion_id(
                        s.explorer_name, excluded_ids=claimed_conclude_ids
                    )
                    == cid
                    for s in dormant_candidates
                )
            )
        )
        unclaimed_impl_total = sum(
            1
            for cid in self.pending_implementation_items
            if cid not in claimed_impl_ids
            and (can_open or cid in self.pending_implementation_feedback)
            and self.can_implement_deferred_item(cid)
            and (
                not self.is_item_reserved_for_other_live_author(cid, None)
                or any(
                    self.next_claimable_implementation_id(
                        s.explorer_name,
                        excluded_ids=claimed_impl_ids,
                        fast_fix_only=not can_open,
                    )
                    == cid
                    for s in dormant_candidates
                )
            )
        )
        priority2_demand = unclaimed_impl_total + (
            len(self.pending_continuation_parents) + len(self.requested_directions)
            if can_open
            else 0
        )
        max_total_slots = self.max_elastic_explorer_slots(quota)
        occupied_slots = sum(1 for s in self.slots.values() if not s.dormant)
        target_count = (
            max(
                1,
                len(working_slots) + unclaimed_conclude_total + priority2_demand,
            )
            if quota == "unlimited"
            else max(quota, len(working_slots) + unclaimed_conclude_total)
        )
        while len(working_slots) < target_count and not self.workflow.task.should_stop:
            over_quota = quota != "unlimited" and len(working_slots) >= quota
            if over_quota:
                dormant_match_idx = next(
                    (
                        idx
                        for idx, cand in enumerate(dormant_candidates)
                        if self.next_claimable_baseline_publication_id(
                            cand.explorer_name, excluded_ids=claimed_pub_ids
                        )
                        is not None
                        or self.next_claimable_conclusion_id(
                            cand.explorer_name, excluded_ids=claimed_conclude_ids
                        )
                        is not None
                    ),
                    None,
                )
                if dormant_match_idx is None:
                    break
                cand_name: str | None = dormant_candidates[dormant_match_idx].explorer_name
            else:
                dormant_match_idx = 0 if dormant_candidates else None
                cand_name = dormant_candidates[0].explorer_name if dormant_candidates else None
            claim_pub = self.next_claimable_baseline_publication_id(
                cand_name, excluded_ids=claimed_pub_ids
            )
            claim_conclude = self.next_claimable_conclusion_id(
                cand_name, excluded_ids=claimed_conclude_ids
            )
            for_conclude = claim_pub is not None or claim_conclude is not None
            if over_quota and not for_conclude:
                break
            at_slot_cap = max_total_slots is not None and (
                occupied_slots >= max_total_slots
                or (dormant_match_idx is None and len(self.slots) >= max_total_slots)
            )
            can_wake_dormant_for_pub = claim_pub is not None and dormant_match_idx is not None
            if at_slot_cap and claim_conclude is None and not can_wake_dormant_for_pub:
                break
            claim_impl = (
                None
                if for_conclude or over_quota
                else self.next_claimable_implementation_id(
                    cand_name,
                    excluded_ids=claimed_impl_ids,
                    fast_fix_only=not can_open,
                )
            )
            if (
                not for_conclude
                and claim_impl is None
                and (not can_open or not self.needs_search_slot())
            ):
                break
            if dormant_match_idx is not None:
                slot = dormant_candidates.pop(dormant_match_idx)
                slot.dormant = False
                if slot.explorer is not None and not self.can_reuse_slot(
                    slot, allow_over_quota=for_conclude
                ):
                    await self.discard_slot_member(slot)
            else:
                slot = await self.allocate_new_slot(allow_over_quota=for_conclude)
                if slot is None:
                    break
            occupied_slots += 1
            if claim_pub is not None:
                claimed_pub_ids.add(claim_pub)
                assignment = NewExplorationRound()
            elif claim_conclude is not None:
                claimed_conclude_ids.add(claim_conclude)
                assignment = NewExplorationRound()
            elif claim_impl is not None:
                claimed_impl_ids.add(claim_impl)
                assignment = NewExplorationRound()
            elif not can_open:
                assignment = NewExplorationRound()
            else:
                assignment = self.claim_next_round_assignment(
                    ignore_pending_implementations=True,
                )
            slot.begin_round(assignment)
            slot.driver_task = tasks.create_task(self.run_slot(slot))
            slot.driver_task.add_done_callback(lambda done_task: self.wake_dispatcher())
            working_slots.append(slot)
            changed = True

        if changed:
            self.publish_explorer_slots()
            self.workflow.save_checkpoint()

    async def ensure_initial_slot(self) -> ExplorerSlot | None:
        """Return or spawn the initial `explorer-1` slot in `explorers` for baseline setup."""
        ordered = sorted(self.slots.values(), key=lambda s: explorer_sort_key(s.explorer_name))
        if ordered:
            slot = ordered[0]
            if await self.ensure_slot_explorer(slot) is None:
                return None
            return slot
        return await self.allocate_new_slot()

    async def allocate_new_slot(
        self,
        *,
        allow_over_quota: bool = False,
    ) -> ExplorerSlot | None:
        """Spawn a new `ExplorerAgent` inside `explorers` and bind its `ExplorerSlot`."""
        if self.workflow.task.should_stop:
            return None
        group = self.ensure_workgroup()
        group.saved_member_names = [
            name for name in group.saved_member_names if name not in self.slots
        ]
        for existing_name in self.slots:
            suffix = existing_name.removeprefix("explorer-")
            if suffix.isdecimal():
                self.workflow.agent_scheduler.agent_name_counters["explorer"] = max(
                    self.workflow.agent_scheduler.agent_name_counters["explorer"],
                    int(suffix),
                )
        explorer = await self.workflow.agent_scheduler.create_agent(
            agent_class=ExplorerAgent,
            workgroup=group,
            workflow=self.workflow,
            workspace_id=self.workspace_id,
            is_entry_agent=False,
            allow_over_quota=allow_over_quota,
        )
        slot = self.slot(explorer.agent_name)
        slot.explorer = explorer
        self.workflow.save_checkpoint()
        return slot

    async def ensure_slot_explorer(
        self,
        slot: ExplorerSlot,
        *,
        allow_over_quota: bool = False,
    ) -> ExplorerAgent | None:
        """Reactivate or spawn `slot.explorer_name` inside `explorers`."""
        if self.workflow.task.should_stop:
            return None
        group = self.ensure_workgroup()
        existing = slot.explorer or group.agents.get(slot.explorer_name)
        if isinstance(existing, ExplorerAgent):
            slot.explorer = existing
            if existing.state == AgentState.FAILED:
                await self.discard_slot_member(slot)
            elif (
                existing.state == AgentState.RETIRED
                or existing in self.workflow.agent_scheduler.dormant_agents
            ):
                if not await self.workflow.agent_scheduler.reactivate_agent(
                    existing, allow_over_quota=allow_over_quota
                ):
                    await self.discard_slot_member(slot)
                else:
                    if self.baseline_initialized and self.workflow.needs_target_profile_study():
                        await self.ensure_target_profile(existing)
                    return existing
            else:
                if self.baseline_initialized and self.workflow.needs_target_profile_study():
                    await self.ensure_target_profile(existing)
                return existing

        spawned = await self.workflow.agent_scheduler.create_agent(
            agent_class=ExplorerAgent,
            workgroup=group,
            workflow=self.workflow,
            workspace_id=self.workspace_id,
            is_entry_agent=False,
            saved_agent_name=slot.explorer_name,
            allow_over_quota=allow_over_quota,
        )
        slot.explorer = spawned
        slot.explorer_name = spawned.agent_name
        self.slots[spawned.agent_name] = slot
        self.workflow.save_checkpoint()
        if self.baseline_initialized and self.workflow.needs_target_profile_study():
            await self.ensure_target_profile(spawned)
        return None if self.workflow.task.should_stop else spawned

    async def ensure_target_profile(
        self,
        explorer: ExplorerAgent,
    ) -> None:
        """Generate or refresh `shared/target_profile.md` once, holding cold-start peers until written."""
        if self.workflow.task.should_stop or not self.workflow.needs_target_profile_study():
            if self.target_profile_in_progress and not self.workflow.has_target_profile():
                await self.workflow.wait_for_first_signal(
                    self.target_profile_done.wait(),
                    self.workflow.stop_requested.wait(),
                )
            return
        if self.target_profile_attempted:
            if self.target_profile_in_progress and not self.workflow.has_target_profile():
                await self.workflow.wait_for_first_signal(
                    self.target_profile_done.wait(),
                    self.workflow.stop_requested.wait(),
                )
            return
        refresh_existing = self.workflow.reference_profile_needs_refresh
        cold_missing = not self.workflow.has_target_profile()
        self.target_profile_attempted = True
        self.target_profile_in_progress = True
        if cold_missing:
            self.target_profile_done.clear()
        self.workflow.reference_profile_needs_refresh = False
        try:
            await explorer.study_framework(self.workflow.task.current_revision_file)
            self.workflow.save_checkpoint()
        except BaseException:
            if not self.workflow.has_target_profile():
                self.target_profile_attempted = False
            elif refresh_existing:
                self.workflow.reference_profile_needs_refresh = True
                self.target_profile_attempted = False
            raise
        finally:
            self.target_profile_in_progress = False
            self.target_profile_done.set()

    def can_reuse_slot(
        self,
        slot: ExplorerSlot,
        *,
        allow_over_quota: bool = False,
    ) -> bool:
        """Return whether `slot.explorer` can keep its warm conversation without model replacement."""
        member = slot.explorer
        if member is None:
            return True
        return self.workflow.agent_scheduler.can_keep_slot_agent(
            member, allow_over_quota=allow_over_quota
        )

    async def replace_reconfigured_slot_member(
        self,
        slot: ExplorerSlot,
        *,
        allow_over_quota: bool = False,
    ) -> None:
        """Discard `slot.explorer` only if failed, model-exhausted, or superseded by a rebalanced model."""
        member = slot.explorer
        if member is None:
            return
        if member.state == AgentState.FAILED or not self.can_reuse_slot(
            slot, allow_over_quota=allow_over_quota
        ):
            await self.discard_slot_member(slot)

    async def discard_slot_member(self, slot: ExplorerSlot) -> None:
        """Close `slot.explorer` and detach it from `explorers` while keeping `slot` registered."""
        member = slot.explorer
        slot.explorer = None
        if member is not None:
            group = self.ensure_workgroup()
            await group.discard_member(member)

    async def discard_failed_slot_member(self, slot: ExplorerSlot) -> None:
        """Discard `slot.explorer` if in `FAILED` state."""
        if slot.explorer is not None and slot.explorer.state == AgentState.FAILED:
            await self.discard_slot_member(slot)

    @asynccontextmanager
    async def llm_step_gate(self, slot: ExplorerSlot) -> AsyncGenerator[None]:
        """Bound concurrent Explorer LLM turns to `explorer_pool_quota()`, exempting `conclude` and `#0`."""
        scheduler = self.workflow.agent_scheduler
        while not self.workflow.task.should_stop:
            state_changed = self.state_changed
            quota_changed = scheduler.quota_changed
            quota = self.explorer_pool_quota()
            active_llm = sum(1 for s in self.slots.values() if s.active_llm_step)
            if quota == "unlimited" or (
                quota > 0
                and (
                    active_llm < quota
                    or slot.item_id == BASELINE_ID
                    or slot.stage in ("conclude", "review_publication")
                )
            ):
                break
            await self.wait_for_signal(state_changed, quota_changed)
        slot.active_llm_step = True
        try:
            yield
        finally:
            slot.active_llm_step = False
            self.wake_dispatcher()

    def should_park_surplus(self, slot: ExplorerSlot) -> bool:
        """Return True at a round boundary when working or non-dormant slots exceed pool bounds."""
        quota = self.explorer_pool_quota()
        if quota == "unlimited" or slot.item_id == BASELINE_ID:
            return False
        working_slots = [s for s in self.slots.values() if s.is_working_slot()]
        if len(working_slots) > quota:
            return True
        max_total = self.max_elastic_explorer_slots(quota)
        return (
            max_total is not None
            and sum(1 for s in self.slots.values() if not s.dormant) > max_total
        )

    async def park_slot_waiting(self, slot: ExplorerSlot) -> None:
        """Release `slot.explorer`'s active scheduler quota while keeping its pane open in `SLEEPING`."""
        if (
            slot.explorer is not None
            and slot.explorer.state
            not in (
                AgentState.RETIRED,
                AgentState.FAILED,
            )
            and await self.workflow.agent_scheduler.park_agent(slot.explorer)
        ):
            await slot.explorer.set_state(AgentState.SLEEPING)

    async def park_slot_dormant(self, slot: ExplorerSlot) -> None:
        """Park `slot` into `dormant` state, keeping its terminal pane open."""
        self.stash_round_assignment(slot)
        slot.awaiting_experiment_id = None
        slot.idle_search_state = None
        slot.waiting_on_backpressure = False
        slot.round_started_at = None
        slot.dormant = True
        slot.begin_round(NewExplorationRound())
        if slot.explorer is not None and slot.explorer.state not in (
            AgentState.RETIRED,
            AgentState.FAILED,
        ):
            await slot.explorer.park_in_place()
        self.workflow.save_checkpoint()

    async def wait_transient_recovery(
        self,
        slot: ExplorerSlot,
        error: AgentTransientTurnError,
    ) -> bool:
        """Cool down `slot` in place on its existing warm session, returning True to retry or False to stop."""
        if slot.transient_recoveries >= self.workflow.config.max_attempts:
            if not self.has_unpaused_live_progress(exclude=slot):
                return False
            logger.warning(
                "Explorer {} remained paused after exhausting recovery budget while siblings continue: {}",
                slot.explorer_name,
                error,
            )
            while not self.workflow.task.should_stop:
                state_changed = self.state_changed
                quota_changed = self.workflow.agent_scheduler.quota_changed
                if not self.has_unpaused_live_progress(exclude=slot):
                    break
                await self.wait_for_signal(state_changed, quota_changed)
            return False

        slot.transient_recoveries += 1
        deadline = asyncio.get_running_loop().time() + self.PAUSED_SLOT_COOLDOWN_SECONDS
        logger.warning(
            "{} paused after transient errors; scheduling in-place recovery {}/{} in {:.0f}s: {}",
            slot.explorer_name,
            slot.transient_recoveries,
            self.workflow.config.max_attempts,
            self.PAUSED_SLOT_COOLDOWN_SECONDS,
            error,
        )
        while not self.workflow.task.should_stop:
            state_changed = self.state_changed
            quota_changed = self.workflow.agent_scheduler.quota_changed
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                slot.clear_pause()
                return True
            await self.wait_for_signal(state_changed, quota_changed, timeout=remaining)
        return False

    async def try_recover_quota_fault(
        self, error: BaseException
    ) -> AgentQuotaExhaustedError | None:
        """Shift quotas off exhausted `(harness, model)` pairs when healthy role slots remain."""
        quota_errors = extract_quota_errors(error)
        if not quota_errors:
            return None
        scheduler = self.workflow.agent_scheduler
        recovered = [
            await scheduler.report_quota_exhausted(item.agent, reason=str(item))
            for item in quota_errors
            if item.agent is not None
        ]
        if (
            recovered
            and all(recovered)
            and scheduler.has_healthy_quota(self.workflow.active_required_roles())
        ):
            return quota_errors[0]
        return None

    async def wait_for_signal(
        self,
        state_changed: asyncio.Event,
        extra_event: asyncio.Event,
        *,
        timeout: float | None = None,
    ) -> None:
        """Wait until `state_changed`, `extra_event`, or optional `timeout` fires."""
        waiters = (
            asyncio.create_task(state_changed.wait()),
            asyncio.create_task(extra_event.wait()),
        )
        try:
            await asyncio.wait(
                waiters,
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for waiter in waiters:
                waiter.cancel()
            await asyncio.gather(*waiters, return_exceptions=True)

    def wake_dispatcher(self) -> None:
        """Broadcast a state transition to `run()` and waiting slots without `.clear()` races."""
        self.state_changed.set()
        self.state_changed = asyncio.Event()

    def request_direction(self, direction: str) -> None:
        """Enqueue a user- or Watchdog-requested exploration direction."""
        cleaned = direction.strip()
        if not cleaned:
            return
        self.requested_directions.append(cleaned)
        self.wake_idle_search_slots()
        self.workflow.save_checkpoint()
        self.wake_dispatcher()

    def conclude_author_names(self) -> set[str]:
        """Return `explorer_name`s whose own settled conclusions or ready deferred publications wait."""
        authors: set[str] = set()
        pool = self.workflow.exploration_pool
        ready_pubs = (
            tuple(self.pending_baseline_publications)
            if (self.baseline_settled or not self.has_active_baseline())
            else ()
        )
        for cid in (*ready_pubs, *self.ready_to_conclude):
            with suppress(FileNotFoundError, KeyError):
                owner = pool.get(cid).explorer_name
                if owner:
                    authors.add(owner)
        return authors

    def is_item_reserved_for_other_live_author(
        self,
        item_id: str,
        claimer_explorer_name: str | None = None,
    ) -> bool:
        """Return True when `item_id` belongs to a different active non-dormant `ExplorerSlot`."""
        if item_id == BASELINE_ID:
            return False
        with suppress(FileNotFoundError, KeyError):
            author = self.workflow.exploration_pool.get(item_id).explorer_name
            if author and author != claimer_explorer_name:
                author_slot = self.slots.get(author)
                if (
                    author_slot is not None
                    and not author_slot.dormant
                    and author_slot.paused_error is None
                    and (
                        author_slot.awaiting_experiment_id is None
                        or author_slot.awaiting_experiment_id == item_id
                    )
                ):
                    return True
        return False

    def next_claimable_baseline_publication_id(
        self,
        claimer_explorer_name: str | None,
        *,
        excluded_ids: set[str],
    ) -> str | None:
        """Return the next deferred `#1+` publication ready to enter blind Checker review."""
        if not self.pending_baseline_publications:
            return None
        if not self.baseline_settled and self.has_active_baseline():
            return None
        pool = self.workflow.exploration_pool
        if claimer_explorer_name:
            for cand_id in self.pending_baseline_publications:
                if cand_id in excluded_ids:
                    continue
                with suppress(FileNotFoundError, KeyError):
                    if pool.get(cand_id).explorer_name == claimer_explorer_name:
                        return cand_id
        for alt_id in self.pending_baseline_publications:
            if alt_id in excluded_ids:
                continue
            if self.is_item_reserved_for_other_live_author(alt_id, claimer_explorer_name):
                continue
            return alt_id
        return None

    def next_claimable_conclusion_id(
        self,
        claimer_explorer_name: str | None,
        *,
        excluded_ids: set[str],
    ) -> str | None:
        """Return the next conclude-ready item ID claimable by `claimer_explorer_name`."""
        if not self.ready_to_conclude:
            return None
        if (
            self.ready_to_conclude[0] == BASELINE_ID
            and BASELINE_ID not in excluded_ids
            and self.can_conclude_item(BASELINE_ID)
        ):
            return BASELINE_ID
        pool = self.workflow.exploration_pool
        if claimer_explorer_name:
            for cand_id in self.ready_to_conclude:
                if cand_id in excluded_ids or not self.can_conclude_item(cand_id):
                    continue
                with suppress(FileNotFoundError, KeyError):
                    if pool.get(cand_id).explorer_name == claimer_explorer_name:
                        return cand_id
        for alt_id in self.ready_to_conclude:
            if alt_id in excluded_ids or not self.can_conclude_item(alt_id):
                continue
            if self.is_item_reserved_for_other_live_author(alt_id, claimer_explorer_name):
                continue
            return alt_id
        return None

    def next_claimable_implementation_id(
        self,
        claimer_explorer_name: str | None,
        *,
        excluded_ids: set[str],
        fast_fix_only: bool,
    ) -> str | None:
        """Return the next fast-fix or deferred implementation ID claimable by `claimer_explorer_name`."""
        if not self.pending_implementation_items:
            return None
        if fast_fix_only and not self.has_fast_fix_implementations():
            return None
        pool = self.workflow.exploration_pool
        if claimer_explorer_name:
            for cand_id in self.pending_implementation_items:
                if cand_id in excluded_ids:
                    continue
                if fast_fix_only and cand_id not in self.pending_implementation_feedback:
                    continue
                if not self.can_implement_deferred_item(cand_id):
                    continue
                with suppress(FileNotFoundError, KeyError):
                    if pool.get(cand_id).explorer_name == claimer_explorer_name:
                        return cand_id
        for alt_id in self.pending_implementation_items:
            if alt_id in excluded_ids:
                continue
            if fast_fix_only and alt_id not in self.pending_implementation_feedback:
                continue
            if not self.can_implement_deferred_item(alt_id):
                continue
            if self.is_item_reserved_for_other_live_author(alt_id, claimer_explorer_name):
                continue
            return alt_id
        return None

    def preclaim_poised_slot_queues(self) -> tuple[set[str], set[str], set[str]]:
        """Reserve ready deferred publications, conclusions, and implementations poised on active slots."""
        claimed_pub_ids: set[str] = set()
        claimed_conclude_ids: set[str] = set()
        claimed_impl_ids: set[str] = set()
        can_open = self.can_start_new_direction()
        poised_slots = sorted(
            (
                s
                for s in self.slots.values()
                if s.is_working_slot()
                and s.stage == "select_direction"
                and s.item_id is None
                and s.direction_feedback is None
                and not s.proposing_direction
                and s.paused_error is None
            ),
            key=lambda s: explorer_sort_key(s.explorer_name),
        )
        for slot in poised_slots:
            pid = self.next_claimable_baseline_publication_id(
                slot.explorer_name, excluded_ids=claimed_pub_ids
            )
            if pid is not None:
                claimed_pub_ids.add(pid)
                continue
            cid = self.next_claimable_conclusion_id(
                slot.explorer_name, excluded_ids=claimed_conclude_ids
            )
            if cid is not None:
                claimed_conclude_ids.add(cid)
                continue
            iid = self.next_claimable_implementation_id(
                slot.explorer_name,
                excluded_ids=claimed_impl_ids,
                fast_fix_only=not can_open,
            )
            if iid is not None:
                claimed_impl_ids.add(iid)
        return claimed_pub_ids, claimed_conclude_ids, claimed_impl_ids

    def wake_idle_search_slots(self) -> bool:
        """Wake parked slots when deferred publications, conclusions, fast-fixes, frontier, or backpressure change."""
        woke_any = False
        can_open = self.can_start_new_direction()
        self.has_fast_fix_implementations()
        self.has_pending_implementations()
        claimed_pub_ids, claimed_conclude_ids, claimed_impl_ids = self.preclaim_poised_slot_queues()
        current = self.current_search_state()
        conclude_authors = self.conclude_author_names()
        waiting_authors = self.waiting_author_names()
        ordered_slots = sorted(
            self.slots.values(),
            key=lambda s: (
                0
                if s.explorer_name in conclude_authors
                else (1 if s.explorer_name in waiting_authors else 2),
                explorer_sort_key(s.explorer_name),
            ),
        )

        for slot in ordered_slots:
            if slot.awaiting_experiment_id is not None:
                aid = slot.awaiting_experiment_id
                if (
                    aid in self.ready_to_conclude
                    and aid not in claimed_conclude_ids
                    and self.can_conclude_item(aid)
                ):
                    slot.awaiting_experiment_id = None
                    slot.dormant = False
                    claimed_conclude_ids.add(aid)
                    slot.begin_round(NewExplorationRound())
                    woke_any = True
                elif (
                    aid in self.pending_implementation_feedback
                    and aid not in claimed_impl_ids
                    and self.can_implement_deferred_item(aid)
                ):
                    slot.awaiting_experiment_id = None
                    slot.dormant = False
                    claimed_impl_ids.add(aid)
                    slot.begin_round(NewExplorationRound())
                    woke_any = True
                elif aid not in self.in_flight_experiments and aid not in self.ready_to_conclude:
                    still_running = False
                    with suppress(FileNotFoundError, KeyError):
                        still_running = self.workflow.exploration_pool.get(aid).status in (
                            "queued_for_experiment",
                            "experimenting",
                        )
                    if not still_running:
                        slot.awaiting_experiment_id = None
                        slot.begin_round(NewExplorationRound())
                        woke_any = True
                continue
            if not slot.waiting_on_backpressure and slot.idle_search_state is None:
                continue
            claim_pub = self.next_claimable_baseline_publication_id(
                slot.explorer_name, excluded_ids=claimed_pub_ids
            )
            claim_conclude = (
                self.next_claimable_conclusion_id(
                    slot.explorer_name, excluded_ids=claimed_conclude_ids
                )
                if claim_pub is None
                else None
            )
            claim_impl = (
                self.next_claimable_implementation_id(
                    slot.explorer_name, excluded_ids=claimed_impl_ids, fast_fix_only=not can_open
                )
                if claim_pub is None and claim_conclude is None
                else None
            )
            if claim_pub is not None:
                claimed_pub_ids.add(claim_pub)
                slot.begin_round()
            elif claim_conclude is not None:
                claimed_conclude_ids.add(claim_conclude)
                slot.begin_round()
            elif claim_impl is not None:
                claimed_impl_ids.add(claim_impl)
                slot.begin_round()
            elif can_open and (
                slot.waiting_on_backpressure
                or self.has_claimable_round_assignment()
                or slot.idle_search_state != current
            ):
                slot.begin_round(
                    self.claim_next_round_assignment(ignore_pending_implementations=True)
                )
            else:
                continue
            slot.waiting_on_backpressure = False
            slot.idle_search_state = None
            woke_any = True

        # If every Explorer slot is parked on `awaiting_experiment_id` (`working_slots == []` and
        # no free dormant slot exists), wake one parked slot (preferring the deferred item's author)
        # so ready `pending_baseline_publications` never starve under `elastic_slots=False`.
        if not any(s.is_working_slot() for s in self.slots.values()) and not any(
            s.dormant and s.awaiting_experiment_id is None for s in self.slots.values()
        ):
            for slot in ordered_slots:
                if slot.awaiting_experiment_id is None:
                    continue
                claim_pub = self.next_claimable_baseline_publication_id(
                    slot.explorer_name, excluded_ids=claimed_pub_ids
                )
                if claim_pub is not None:
                    slot.awaiting_experiment_id = None
                    slot.dormant = False
                    claimed_pub_ids.add(claim_pub)
                    slot.begin_round(NewExplorationRound())
                    woke_any = True
                    break
        return woke_any

    def clear_idle_search_states(self) -> None:
        """Wake all parked idle search slots explicitly (e.g. `resume_workflow`)."""
        woke = False
        unclaimed_implementations = (
            len(self.pending_implementation_items) if self.has_pending_implementations() else 0
        )
        for slot in self.slots.values():
            if slot.idle_search_state is not None or slot.waiting_on_backpressure:
                self.stash_round_assignment(slot)
                slot.idle_search_state = None
                slot.waiting_on_backpressure = False
                if unclaimed_implementations > 0:
                    unclaimed_implementations -= 1
                    slot.begin_round(NewExplorationRound())
                else:
                    slot.begin_round(
                        self.claim_next_round_assignment(
                            ignore_pending_implementations=True,
                        )
                    )
                woke = True
        if woke or any(s.dormant for s in self.slots.values()):
            self.wake_dispatcher()

    def mark_baseline_settled(self) -> None:
        """Release the baseline conclude barrier and wake parked candidate conclusions."""
        self.baseline_settled = True
        self.wake_dispatcher()

    async def wait_until_can_conclude(self, exploration_item_id: str) -> None:
        """Hold candidate conclusions with `adoptable_conditions` until `#0` has measurements or settles."""
        scheduler = self.workflow.agent_scheduler
        while not self.workflow.task.should_stop:
            state_changed = self.state_changed
            quota_changed = scheduler.quota_changed
            if self.can_conclude_item(exploration_item_id):
                break
            await self.wait_for_signal(state_changed, quota_changed)

    def needs_settled_baseline_for_publication(
        self,
        item_id: str,
        *,
        publish: bool,
        is_finish: bool,
    ) -> bool:
        """Return True when publishing `item_id` depends on `#0`'s settled baseline measurements."""
        if item_id == BASELINE_ID:
            return False
        if is_finish:
            return True
        if not publish:
            return False
        try:
            item = self.workflow.exploration_pool.get(item_id)
        except (FileNotFoundError, KeyError):
            return False
        return bool(item.adopted_conditions)

    def has_baseline_measurements(self) -> bool:
        """Return True once `#0` has settled, needs no experiment, or has usable measurements on disk."""
        if self.baseline_settled:
            return True
        try:
            baseline = self.workflow.exploration_pool.get(BASELINE_ID)
        except (FileNotFoundError, KeyError):
            return True
        if baseline.status in ("mature", "retired"):
            return True
        if not baseline.experiment_spec:
            return True
        return (
            baseline.experiment_result is not None
            and not baseline.cleanup_pending
            and any(m.status != "failed" for m in baseline.measurements)
        )

    def item_measurements_snapshot(
        self, item_id: str
    ) -> tuple[tuple[str, str, str, float | None], ...]:
        """Return `item_id`'s current measurement signature to detect re-measurement or invalidation."""
        try:
            item = self.workflow.exploration_pool.get(item_id)
        except (FileNotFoundError, KeyError):
            return ()
        return tuple((m.condition, m.metric, m.status, m.value) for m in item.measurements)

    def baseline_measurements_snapshot(self) -> tuple[tuple[str, str, str, float | None], ...]:
        """Return `#0`'s current measurement signature to detect re-measurement during parallel conclusions."""
        return self.item_measurements_snapshot(BASELINE_ID)

    def can_conclude_item(self, exploration_item_id: str) -> bool:
        """Return False only when a candidate with valid metrics waits for `#0`'s measurements."""
        if (
            self.baseline_settled
            or exploration_item_id == BASELINE_ID
            or self.has_baseline_measurements()
        ):
            return True
        if not self.has_active_baseline():
            self.mark_baseline_settled()
            return True
        return not self.workflow.exploration_pool.get(exploration_item_id).adoptable_conditions

    def has_active_baseline(self) -> bool:
        """Return True while `#0` is in flight, ready to conclude, or actively bound to a slot."""
        if BASELINE_ID in self.in_flight_experiments or BASELINE_ID in self.ready_to_conclude:
            return True
        return any(
            slot.item_id == BASELINE_ID and not slot.dormant and slot.idle_search_state is None
            for slot in self.slots.values()
        )

    def restore_from_checkpoint(self, checkpoint: TaskDefaultWorkflowCheckpoint) -> None:
        """Restore `explorers` pool slots, async experiments, and `ready_to_conclude` on resume."""
        self.slots.clear()
        self.pending_baseline_publications = {}
        self.pending_implementation_items = deque(
            dict.fromkeys(checkpoint.pending_implementation_items)
        )
        self.pending_implementation_feedback = dict(checkpoint.pending_implementation_feedback)
        self.pending_continuation_parents = deque(
            dict.fromkeys(checkpoint.pending_continuation_parents)
        )
        self.requested_directions = deque(checkpoint.requested_directions)
        self.baseline_settled = checkpoint.baseline_settled
        self.baseline_attempts = checkpoint.baseline_attempts
        self.settled_since_watchdog = checkpoint.settled_since_watchdog
        self.ready_to_conclude = deque(dict.fromkeys(checkpoint.pending_conclusion_items))

        items_by_id = {
            item.exploration_id: item
            for item in self.workflow.exploration_pool.list()
            if item.exploration_id is not None
        }
        if BASELINE_ID in items_by_id:
            baseline_item = items_by_id[BASELINE_ID]
            self.baseline_settled = baseline_item.status in ("mature", "retired")
            self.baseline_initialized = not (
                baseline_item.status == "exploring"
                and baseline_item.experiment_result is None
                and self.baseline_attempts == 0
                and not baseline_item.prior_stage_durations
            )
        self.settled_candidates_total = sum(
            1
            for cid, it in items_by_id.items()
            if cid != BASELINE_ID and it.status in ("mature", "retired")
        )
        self.startup_audit_requested = (
            self.settled_candidates_total >= self.EARLY_STARTUP_AUDIT_CANDIDATES
        )

        exp_subflow = getattr(self.workflow, "experiments", None)
        if exp_subflow is not None:
            for item_id, item in items_by_id.items():
                if item.status in ("queued_for_experiment", "experimenting"):
                    completion = exp_subflow.requeue_saved_experiment(item_id)
                    if completion is not None:
                        self.register_in_flight_experiment(item_id, completion)

        claimed_items: set[str] = set()
        reconciled_slots: list[ExplorerSlotCheckpoint] = []
        for saved in checkpoint.explorer_pool_slots:
            cp = saved.model_copy(deep=True)
            if cp.awaiting_experiment_id is not None:
                awaited_item = items_by_id.get(cp.awaiting_experiment_id)
                if awaited_item is None or awaited_item.status not in (
                    "queued_for_experiment",
                    "experimenting",
                ):
                    cp.awaiting_experiment_id = None
            item = items_by_id.get(cp.item_id) if cp.item_id is not None else None
            if cp.item_id is not None and item is None:
                cp.stage = "select_direction"
                cp.item_id = None
            elif cp.item_id is not None and item is not None:
                if item.status in ("queued_for_experiment", "experimenting"):
                    if cp.item_id != BASELINE_ID:
                        cp.awaiting_experiment_id = cp.item_id
                    cp.stage = "select_direction"
                    cp.item_id = None
                    cp.direction_feedback = None
                elif item.status in ("mature", "retired") and cp.stage != "review_publication":
                    cp.stage = "select_direction"
                    cp.item_id = None
                    cp.direction_feedback = None
                elif item.status in ("approved", "exploring", "pending_confirmation"):
                    claimed_items.add(cp.item_id)
                    if cp.item_id in self.ready_to_conclude:
                        self.ready_to_conclude.remove(cp.item_id)
                    if item.experiment_result is not None and not item.cleanup_pending:
                        retrying = cp.stage == "implement" and (
                            cp.item_id != BASELINE_ID or self.baseline_attempts > 0
                        )
                        if not retrying and cp.stage not in ("conclude", "review_publication"):
                            cp.stage = "conclude"
                    else:
                        stage_advanced = (
                            cp.completed_stages is not None
                            and len(item.prior_stage_durations) > cp.completed_stages
                        )
                        if stage_advanced or cp.stage not in ("conclude", "review_publication"):
                            cp.stage = "implement"
                            if stage_advanced:
                                cp.direction_feedback = None
                                cp.continuation_conclusion = None
                                cp.continuation_publish = False
                                cp.continuation_is_finish = False
                                cp.continuation_baseline_snapshot = None
                                cp.continuation_candidate_measurements_snapshot = None
                                cp.continuation_candidate_adopted_conditions = None
                    cp.completed_stages = len(item.prior_stage_durations)
            reconciled_slots.append(cp)

        self.pending_baseline_publications = {
            dp.item_id: dp.model_copy(deep=True)
            for dp in checkpoint.pending_baseline_publications
            if dp.item_id != BASELINE_ID
            and dp.item_id in items_by_id
            and dp.item_id not in claimed_items
            and dp.item_id not in self.in_flight_experiments
            and items_by_id[dp.item_id].status in ("exploring", "approved")
        }
        self.ready_to_conclude = deque(
            cid
            for cid in self.ready_to_conclude
            if cid in items_by_id
            and cid not in claimed_items
            and cid not in self.pending_baseline_publications
            and items_by_id[cid].status in ("exploring", "approved")
        )
        self.pending_implementation_items = deque(
            cid
            for cid in self.pending_implementation_items
            if cid != BASELINE_ID
            and cid in items_by_id
            and cid not in claimed_items
            and cid not in self.in_flight_experiments
            and cid not in self.ready_to_conclude
            and cid not in self.pending_baseline_publications
            and items_by_id[cid].status in ("exploring", "approved", "pending_confirmation")
            and items_by_id[cid].experiment_result is None
        )
        known_names = {cp.explorer_name for cp in reconciled_slots}
        for item_id, item in items_by_id.items():
            if (
                item_id in claimed_items
                or item_id in self.in_flight_experiments
                or item_id in self.ready_to_conclude
                or item_id in self.pending_baseline_publications
                or item_id in self.pending_implementation_items
                or item.status not in ("exploring", "approved", "pending_confirmation")
            ):
                continue
            if item.experiment_result is not None and not item.cleanup_pending:
                self.enqueue_ready_conclusion(item_id)
                continue
            free_cp = next(
                (
                    cp
                    for cp in reconciled_slots
                    if cp.item_id is None and cp.awaiting_experiment_id is None and not cp.dormant
                ),
                None,
            )
            if free_cp is not None:
                if free_cp.required_parent_exploration_id is not None:
                    self.stash_continuation_parent(free_cp.required_parent_exploration_id)
                    free_cp.required_parent_exploration_id = None
                if free_cp.suggested_direction:
                    if free_cp.suggested_direction in self.requested_directions:
                        self.requested_directions.remove(free_cp.suggested_direction)
                    self.requested_directions.appendleft(free_cp.suggested_direction)
                    free_cp.suggested_direction = None
                free_cp.stage = "implement"
                free_cp.item_id = item_id
                claimed_items.add(item_id)
            else:
                self.workflow.agent_scheduler.agent_name_counters["explorer"] += 1
                new_name = (
                    f"explorer-{self.workflow.agent_scheduler.agent_name_counters['explorer']}"
                )
                while new_name in known_names:
                    self.workflow.agent_scheduler.agent_name_counters["explorer"] += 1
                    new_name = (
                        f"explorer-{self.workflow.agent_scheduler.agent_name_counters['explorer']}"
                    )
                known_names.add(new_name)
                reconciled_slots.append(
                    ExplorerSlotCheckpoint(
                        explorer_name=new_name,
                        stage="implement",
                        item_id=item_id,
                    )
                )

        reconciled_slots.sort(key=lambda entry: explorer_sort_key(entry.explorer_name))
        reconciled_names = {cp.explorer_name for cp in reconciled_slots}
        group = self.ensure_workgroup()
        group.saved_member_names = [
            name for name in group.saved_member_names if name not in reconciled_names
        ]
        search_state_now = self.current_search_state()
        for cp in reconciled_slots:
            slot = ExplorerSlot(explorer_name=cp.explorer_name)
            slot.apply_checkpoint(cp)
            if cp.dormant:
                self.stash_round_assignment(slot)
                slot.dormant = True
            elif cp.item_id is None and cp.idle_search:
                slot.idle_search_state = search_state_now
            self.slots[cp.explorer_name] = slot
        self.pending_implementation_items = deque(
            cid
            for cid in dict.fromkeys(self.pending_implementation_items)
            if self.can_implement_deferred_item(cid)
        )
        self.pending_implementation_feedback = {
            cid: fb
            for cid, fb in self.pending_implementation_feedback.items()
            if cid in self.pending_implementation_items
        }
        self.pending_continuation_parents = deque(
            cid
            for cid in dict.fromkeys(self.pending_continuation_parents)
            if self.is_viable_continuation_parent(cid)
        )

    def snapshot_slot_checkpoints(self) -> list[ExplorerSlotCheckpoint]:
        """Return updated `ExplorerSlotCheckpoint` entries for all `explorers` pool slots."""
        pool = self.workflow.exploration_pool
        ordered = sorted(
            self.slots.values(),
            key=lambda s: explorer_sort_key(s.explorer_name),
        )
        return [slot.to_checkpoint(pool) for slot in ordered]

    def snapshot_pending_conclusions(self) -> list[str]:
        """Return `ready_to_conclude` item IDs for `checkpoint.json`."""
        return list(self.ready_to_conclude)

    def snapshot_pending_baseline_publications(self) -> list[DeferredPublicationCheckpoint]:
        """Return deferred `#1+` publication payloads awaiting `#0` settlement for `checkpoint.json`."""
        return [dp.model_copy(deep=True) for dp in self.pending_baseline_publications.values()]

    def snapshot_pending_implementations(self) -> list[str]:
        """Return deferred `pending_implementation_items` IDs for `checkpoint.json`."""
        return [
            cid
            for cid in self.pending_implementation_items
            if self.can_implement_deferred_item(cid)
        ]

    def snapshot_pending_implementation_feedback(self) -> dict[str, str]:
        """Return feedback entries for valid `pending_implementation_items` for `checkpoint.json`."""
        valid = set(self.snapshot_pending_implementations())
        return {cid: fb for cid, fb in self.pending_implementation_feedback.items() if cid in valid}

    def clear_group_states(self) -> None:
        """Clear persistent slot and conclusion queues when the session finalizes completely."""
        self.slots.clear()
        self.ready_to_conclude.clear()
        self.pending_baseline_publications.clear()
        self.pending_implementation_items.clear()
        self.pending_implementation_feedback.clear()
        self.pending_continuation_parents.clear()
        self.requested_directions.clear()

    def live_selecting_focuses(self) -> tuple[str, ...]:
        """Return sorted `explorer-k: <focus>` strings for active slots with a live `working_focus`."""
        focuses: list[str] = []
        for slot in sorted(self.slots.values(), key=lambda s: explorer_sort_key(s.explorer_name)):
            if (
                not slot.is_working_slot()
                or slot.stage != "select_direction"
                or not slot.working_focus
            ):
                continue
            focuses.append(f"{slot.explorer_name}: {slot.working_focus}")
        return tuple(focuses)

    def selecting_peer_names(self, *, exclude: ExplorerAgent) -> list[str]:
        """Return sorted `explorer-k` labels (with live `working_focus`) actively in `select_direction`."""
        peers: list[str] = []
        for slot in sorted(self.slots.values(), key=lambda s: explorer_sort_key(s.explorer_name)):
            if (
                slot.explorer is exclude
                or not slot.is_working_slot()
                or slot.stage != "select_direction"
            ):
                continue
            if slot.working_focus:
                peers.append(f"{slot.explorer_name} (focus: {slot.working_focus})")
            else:
                peers.append(slot.explorer_name)
        return peers

    def needs_search_slot(self) -> bool:
        """Open a search for assigned work or while no Explorer has exhausted the frontier."""
        return self.has_claimable_round_assignment() or not any(
            s.idle_search_state is not None for s in self.slots.values()
        )

    def paused_errors(self) -> list[AgentTransientTurnError]:
        """Return active `AgentTransientTurnError`s held by paused slots."""
        return [s.paused_error for s in self.slots.values() if s.paused_error is not None]

    def has_unpaused_live_progress(self, *, exclude: ExplorerSlot | None = None) -> bool:
        """Return True while in-flight experiments, conclusions, directions, or sibling slots can advance."""
        if (
            self.in_flight_experiments
            or self.ready_to_conclude
            or self.pending_baseline_publications
            or self.has_pending_implementations()
            or self.has_continuation_parents()
            or self.requested_directions
        ):
            return True
        return any(
            slot is not exclude and slot.is_working_slot() and slot.paused_error is None
            for slot in self.slots.values()
        )

    def current_search_state(self) -> SearchState:
        """Return `(goal_signature_hash, settled_items)` ignoring pure quota-rebalance revisions."""
        revision = self.workflow.task.current_task
        goal_sig = hash(revision.task_submission.goal) if revision is not None else 0
        settled = tuple(
            (item.exploration_id, item.status)
            for item in self.workflow.exploration_pool.list()
            if item.exploration_id is not None
            and item.status in ("mature", "retired")
            and (
                item.status == "mature"
                or item.experiment_result is not None
                or item.analysis_summary is not None
            )
        )
        return (goal_sig, settled)

    def active_continuation_parent_ids(self) -> set[str]:
        """Return `required_parent_exploration_id`s held by active slots or deferred on conclusion drain."""
        active = {
            slot.required_parent_exploration_id
            for slot in self.slots.values()
            if slot.is_working_slot() and slot.required_parent_exploration_id is not None
        }
        active.update(self.pending_continuation_parents)
        active.update(
            dp.required_parent_exploration_id
            for dp in self.pending_baseline_publications.values()
            if dp.required_parent_exploration_id is not None
        )
        return active

    def explorer_pool_quota(self) -> Quota:
        """Return concurrent `Explorer` pool capacity once `Explorer` and `Checker` have quota."""
        scheduler = self.workflow.agent_scheduler
        if not scheduler.has_healthy_quota(self.workflow.exploration_roles):
            return 0
        quota = scheduler.max_concurrent_role(ExplorerAgent)
        cap = self.workflow.explorer_quota_cap
        if cap is not None and (quota == "unlimited" or quota > cap):
            return max(0, cap)
        return quota

    async def wait_for_team_quota(self) -> None:
        """Block until `AgentScheduler` permits at least one Explorer and one Checker."""
        scheduler = self.workflow.agent_scheduler
        while (
            self.explorer_pool_quota() == 0 or scheduler.companion_role_quota("Checker") == 0
        ) and not self.workflow.task.should_stop:
            await scheduler.quota_changed.wait()

    def publish_explorer_slots(self) -> None:
        """Write active `Explorer` pool occupancy and quota into `ExplorationPool.session_progress`."""
        if self.workflow.task.current_task is None:
            return
        scheduler = self.workflow.agent_scheduler
        explorers = [agent for agent in scheduler.active_agents if isinstance(agent, ExplorerAgent)]
        self.workflow.exploration_pool.set_explorer_slots(
            len(explorers), self.explorer_pool_quota()
        )
        self.wake_dispatcher()
        if scheduler.exhausted_models and hasattr(self.workflow, "experiments"):
            self.workflow.experiments.schedule_team_recovery()
            self.workflow.experiments.dispatch_requested.set()


def explorer_sort_key(explorer_name: str) -> tuple[int, int | str]:
    """Order `explorer-1..N` numerically ahead of custom explorer names."""
    if match := re.fullmatch(r"explorer-(\d+)", explorer_name):
        return (0, int(match[1]))
    return (1, explorer_name)

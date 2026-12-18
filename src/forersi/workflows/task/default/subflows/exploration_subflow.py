# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Decoupled `explorers` pool (`explorer-1..K`) with async experiments and batch `mature` review.

`ExplorationSubflow` runs baseline `#0` setup (or `--reference` frontier adoption) on `explorer-1`,
scales `explorer-1..K` inside the shared `explorers` pool, preserves one continuous auto-compacted
conversation across each `Explorer`'s lifetime so codebase understanding and probe lessons compound
across nodes, detaches queued experiments asynchronously so `Explorer`s never sit blocked waiting
on GPU hardware, prioritizes settled measurements (`ready_to_conclude`) on their author's warm
session ahead of opening new branches, self-retires `publish=False` branches directly, and routes
`publish=True` (`mature` promotions) and `finish` claims to `AttachedCheckerSidecar` for verification.
"""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import suppress
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Literal

from loguru import logger

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.base_agent import (
    AgentQuotaExhaustedError,
    AgentTransientTurnError,
)
from forersi.workflow_runtimes.exploration_pool import ACTIVE_EXPLORATION_STATUSES
from forersi.workflow_runtimes.task_pool_workflow import append_decision_ledger_entry
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspace_patches import (
    provision_workspace_from_parent,
    reclaim_retired_workspaces,
)
from forersi.workflow_runtimes.workspace_provisioning import (
    inside_directory,
    same_directory,
)

from ..checkpoint import (
    EXPLORERS_WORKGROUP_NAME,
    BaselineMeasurementEntry,
    DeferredPublicationCheckpoint,
    ExperimentQueueHint,
)
from ..workspaces import release_empty_checkout
from .baseline_lifecycle import (
    broadcast_baseline_notice,
    broadcast_mature_node_notice,
    initialize_explorers,
    settle_baseline,
)
from .experiment_recovery import reconcile_experiment_ownership
from .explorer_pool import (
    ConclusionOutcome,
    ExplorerPoolBase,
    ExplorerSlot,
    ImplementationOutcome,
    InNodeContinuation,
    NewExplorationRound,
    NoViableDirectionFound,
    ReadyToConclude,
    RoundDecision,
    SearchState,
    TaskStopped,
    explorer_sort_key,
)

if TYPE_CHECKING:
    from ..workflow import TaskDefaultWorkflow

__all__ = [
    "ConclusionOutcome",
    "ExplorationSubflow",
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


class ExplorationSubflow(ExplorerPoolBase):
    """Drive baseline `#0` setup, Priority-1/2 node handoffs, and per-node exploration lifecycles.

    Worker-slot sizing, quota rebalancing, transient cooldowns, model-quota failover, and slot
    checkpoint serialization live in `ExplorerPoolBase` (`explorer_pool.py`).

    Exploration flow:
        [explorer-1 baseline] (`baseline_lifecycle.py`)
            +-- `--reference` attached --> `initialize_empty_pool` (adopt `#0..#K` & `shared/` docs,
            |                              or fall back to `ensure_target_profile` + fresh `#0`)
            +-- cold start             --> `ensure_target_profile` (`shared/target_profile.md`)
                                           --> `prepare_baseline` (`#0`)
            +-- `experiment_spec` set  --> head-queue `#0` (`register_in_flight_experiment`) &
            |                              launch full `explorer-1..K` pool in parallel while `#0` runs
            +-- `experiment_spec` null --> conclude & batch-review `#0` (`mature`)
        [`explorers/explorer-1..K` slot coroutines (`run_slot`)]
            Priority 1: pop ready `pending_baseline_publications` or `ready_to_conclude`
                        --> author-preferred continuous session --> `conclude_item`
                        (`retry_experiment` / `advance_experiment` stays in same session)
            Priority 2: continuous warm session --> `select_direction` (inline `submit_exploration_update`, or `implement_item`)
                        (`has_experiment=True` detaches async; `has_experiment=False` concludes)
    """

    def __init__(self, workflow: TaskDefaultWorkflow, workspace_id: str) -> None:
        """Initialize `explorers` pool slots, async conclusion queue, and companion Checker sidecar."""
        self.workflow = workflow
        self.workspace_id = workspace_id
        self.workgroup: Workgroup | None = None
        self.slots: dict[str, ExplorerSlot] = {}
        self.in_flight_experiments: dict[str, asyncio.Task[None]] = {}
        self.ready_to_conclude: deque[str] = deque()
        self.pending_baseline_publications: dict[str, DeferredPublicationCheckpoint] = {}
        self.pending_implementation_items: deque[str] = deque()
        self.pending_implementation_feedback: dict[str, str] = {}
        self.pending_continuation_parents: deque[str] = deque()
        self.requested_directions: deque[str] = deque()
        self.state_changed = asyncio.Event()

        self.baseline_initialized = False
        self.baseline_settled = False
        self.baseline_attempts = 0
        self.target_profile_attempted = False
        self.target_profile_in_progress = False
        self.target_profile_done = asyncio.Event()
        self.target_profile_done.set()
        self.consecutive_no_direction_count = 0
        self.settled_candidates_total = 0
        self.startup_audit_requested = False
        self.settled_since_watchdog = 0
        self.probe_retirements_since_watchdog = 0
        self.unpromoted_settled_streak = 0

        if workflow.checker_sidecar is None:
            workflow.checker_sidecar = workflow.build_checker_sidecar(workspace_id)
        workflow.agent_scheduler.on_capacity_change = self.publish_explorer_slots

    async def run(self) -> None:
        """Prepare baseline `#0` and supervise `ExplorerSlot` coroutines until all work settles."""
        if self.workflow.task.should_stop:
            self.workflow.initial_reference_resolved.set()
            return
        try:
            if not self.baseline_initialized:
                try:
                    await initialize_explorers(self)
                finally:
                    self.workflow.initial_reference_resolved.set()
                if not self.baseline_initialized:
                    return
            else:
                self.workflow.initial_reference_resolved.set()
                await self.wait_for_team_quota()

            scheduler = self.workflow.agent_scheduler
            async with asyncio.TaskGroup() as tasks:
                while not self.workflow.task.should_stop:
                    state_changed = self.state_changed
                    quota_changed = scheduler.quota_changed
                    quota = self.explorer_pool_quota()
                    await self.reconcile_explorer_pool(quota, tasks)

                    for slot in self.slots.values():
                        if slot.driver_task is not None and slot.driver_task.done():
                            slot.driver_task.result()

                    running_drivers = [
                        slot
                        for slot in self.slots.values()
                        if slot.driver_task is not None and not slot.driver_task.done()
                    ]
                    if self.paused_errors() and not self.has_unpaused_live_progress():
                        for slot in running_drivers:
                            assert slot.driver_task is not None
                            slot.driver_task.cancel()
                        break
                    if (
                        not running_drivers
                        and not self.in_flight_experiments
                        and not any(
                            s.awaiting_experiment_id is not None for s in self.slots.values()
                        )
                        and not self.ready_to_conclude
                        and not self.pending_baseline_publications
                        and not self.has_pending_implementations()
                        and not self.has_continuation_parents()
                        and not self.requested_directions
                        and quota != 0
                    ):
                        # A lost completion watcher must not let the last slot finish the session.
                        reconcile_experiment_ownership(self.workflow.experiments, monotonic())
                        if not self.in_flight_experiments:
                            break
                    await self.wait_for_signal(state_changed, quota_changed)

            if not self.workflow.task.should_stop and (paused := self.paused_errors()):
                raise paused[0]
        finally:
            for watcher in tuple(self.in_flight_experiments.values()):
                if not watcher.done():
                    watcher.cancel()
            if self.in_flight_experiments:
                await asyncio.gather(*self.in_flight_experiments.values(), return_exceptions=True)
            self.in_flight_experiments.clear()
            if self.workflow.checker_sidecar is not None:
                await self.workflow.checker_sidecar.close()

    # ------------------------------------------------------------------
    # Async experiment completion handoff (`in_flight_experiments` -> `ready_to_conclude`)
    # ------------------------------------------------------------------

    def register_in_flight_experiment(
        self,
        item_id: str,
        completion: asyncio.Future[str],
    ) -> None:
        """Watch `completion` asynchronously and enqueue `item_id` onto `ready_to_conclude` when done."""
        existing = self.in_flight_experiments.pop(item_id, None)
        if existing is not None and not existing.done():
            existing.cancel()

        async def watch_completion() -> None:
            try:
                await completion
            except asyncio.CancelledError:
                return
            except (OSError, RuntimeError, ValueError) as error:
                logger.warning(
                    "Async experiment watcher for #{} observed error: {}", item_id, error
                )
                return
            finally:
                if self.in_flight_experiments.get(item_id) is asyncio.current_task():
                    self.in_flight_experiments.pop(item_id, None)
                if not self.workflow.shutting_down:
                    self.wake_dispatcher()

            if self.workflow.task.should_stop:
                if item_id == BASELINE_ID:
                    self.mark_baseline_settled()
                self.wake_dispatcher()
                return
            self.enqueue_ready_conclusion(item_id)
            self.workflow.save_checkpoint()
            self.wake_dispatcher()

        self.in_flight_experiments[item_id] = asyncio.create_task(watch_completion())
        self.wake_dispatcher()

    def enqueue_ready_conclusion(self, item_id: str) -> None:
        """Insert `item_id` into `ready_to_conclude` (baseline `#0` at the head, candidates FIFO)."""
        if item_id in self.ready_to_conclude or item_id in self.pending_baseline_publications:
            return
        if any(
            slot.item_id == item_id
            and slot.stage in ("conclude", "review_publication")
            and not slot.dormant
            for slot in self.slots.values()
        ):
            return
        if item_id == BASELINE_ID:
            self.ready_to_conclude.appendleft(item_id)
        else:
            self.ready_to_conclude.append(item_id)

    def pop_ready_conclusion(self, *, preferred_explorer: str | None = None) -> str | None:
        """Pop the next conclude-ready item, keeping authored nodes on their live author's warm session."""
        cand_id = self.next_claimable_conclusion_id(preferred_explorer, excluded_ids=set())
        if cand_id is not None:
            self.ready_to_conclude.remove(cand_id)
        return cand_id

    def pop_ready_baseline_publication(
        self,
        *,
        preferred_explorer: str | None = None,
    ) -> DeferredPublicationCheckpoint | None:
        """Pop the next deferred `#1+` publication once `#0` settles, preferring its live author."""
        cand_id = self.next_claimable_baseline_publication_id(
            preferred_explorer,
            excluded_ids=set(),
        )
        if cand_id is None:
            return None
        if not self.baseline_settled and not self.has_active_baseline():
            self.mark_baseline_settled()
        return self.pending_baseline_publications.pop(cand_id)

    def can_implement_deferred_item(self, item_id: str) -> bool:
        """Return True when `item_id` is an unstarted `exploring` candidate unbound to any active slot."""
        if item_id == BASELINE_ID:
            return False
        if any(not slot.dormant and slot.item_id == item_id for slot in self.slots.values()):
            return False
        try:
            item = self.workflow.exploration_pool.get(item_id)
        except (FileNotFoundError, KeyError):
            return False
        return (
            item.status in ("exploring", "approved", "pending_confirmation")
            and item.experiment_result is None
        )

    def has_pending_implementations(self) -> bool:
        """Prune stale or claimed head entries and return True if a deferred proposal awaits coding."""
        while self.pending_implementation_items and not self.can_implement_deferred_item(
            self.pending_implementation_items[0]
        ):
            stale_id = self.pending_implementation_items.popleft()
            self.pending_implementation_feedback.pop(stale_id, None)
        return bool(self.pending_implementation_items)

    def has_fast_fix_implementations(self) -> bool:
        """Return True when any fast-bounced pre-measurement repair awaits an Explorer turn."""
        if not self.pending_implementation_feedback:
            return False
        for cid in tuple(self.pending_implementation_feedback):
            if cid not in self.pending_implementation_items or not self.can_implement_deferred_item(
                cid
            ):
                self.pending_implementation_feedback.pop(cid, None)
        return bool(self.pending_implementation_feedback)

    def enqueue_pending_implementation(
        self,
        item_id: str,
        *,
        high_priority: bool = False,
    ) -> None:
        """Defer an unstarted `exploring` proposal (`item_id`) behind Priority-1 conclusions."""
        if item_id not in self.pending_implementation_items and self.can_implement_deferred_item(
            item_id
        ):
            self.pending_implementation_items.append(item_id)
        if (
            high_priority
            and (exp_subflow := getattr(self.workflow, "experiments", None)) is not None
        ):
            existing = exp_subflow.restored_hints.get(item_id)
            exp_subflow.restored_hints[item_id] = ExperimentQueueHint(
                priority="high",
                evaluation_mode=existing.evaluation_mode if existing is not None else None,
            )

    def enqueue_fast_fix_implementation(self, item_id: str, *, feedback: str) -> None:
        """Route a pre-measurement fast-bounced `item_id` straight back to `implement_item`."""
        if not self.can_implement_deferred_item(item_id):
            return
        if item_id in self.pending_implementation_items:
            self.pending_implementation_items.remove(item_id)
        self.pending_implementation_items.appendleft(item_id)
        self.pending_implementation_feedback[item_id] = feedback
        if (exp_subflow := getattr(self.workflow, "experiments", None)) is not None:
            existing = exp_subflow.restored_hints.get(item_id)
            exp_subflow.restored_hints[item_id] = ExperimentQueueHint(
                priority="high",
                evaluation_mode=existing.evaluation_mode if existing is not None else None,
            )
        self.wake_idle_search_slots()

    def pop_fast_fix_implementation(
        self,
        *,
        preferred_explorer: str | None = None,
    ) -> tuple[str, str] | None:
        """Pop the next fast-bounced item and its feedback, keeping authored nodes on their live author."""
        cand_id = self.next_claimable_implementation_id(
            preferred_explorer,
            excluded_ids=set(),
            fast_fix_only=True,
        )
        if cand_id is None:
            return None
        self.pending_implementation_items.remove(cand_id)
        fb = self.pending_implementation_feedback.pop(cand_id)
        return cand_id, fb

    def pop_pending_implementation(
        self,
        *,
        preferred_explorer: str | None = None,
    ) -> tuple[str, str | None] | None:
        """Pop `(item_id, feedback)` for the next deferred proposal, keeping authored nodes on their live author."""
        self.has_pending_implementations()
        cand_id = self.next_claimable_implementation_id(
            preferred_explorer,
            excluded_ids=set(),
            fast_fix_only=False,
        )
        if cand_id is None:
            return None
        self.pending_implementation_items.remove(cand_id)
        return cand_id, self.pending_implementation_feedback.pop(cand_id, None)

    def waiting_author_names(self) -> set[str]:
        """Return `explorer_name`s whose own deferred publications, conclusions, or implementations wait."""
        authors: set[str] = set()
        pool = self.workflow.exploration_pool
        ready_pubs = (
            tuple(self.pending_baseline_publications)
            if (self.baseline_settled or not self.has_active_baseline())
            else ()
        )
        for cid in (*ready_pubs, *self.ready_to_conclude, *self.pending_implementation_items):
            with suppress(FileNotFoundError, KeyError):
                owner = pool.get(cid).explorer_name
                if owner:
                    authors.add(owner)
        return authors

    def is_viable_continuation_parent(self, parent_id: str) -> bool:
        """Return True when `parent_id` is a valid, unclaimed `mature` or completed `retired` parent."""
        if any(
            not slot.dormant
            and slot.idle_search_state is None
            and slot.required_parent_exploration_id == parent_id
            for slot in self.slots.values()
        ):
            return False
        try:
            parent = self.workflow.exploration_pool.get(parent_id)
        except (FileNotFoundError, KeyError):
            return False
        return parent.status == "mature" or (
            parent.status == "retired" and bool(parent.analysis_summary or parent.experiment_result)
        )

    def has_continuation_parents(self) -> bool:
        """Prune stale or already-claimed head entries and return True if a continuation waits."""
        while self.pending_continuation_parents and not self.is_viable_continuation_parent(
            self.pending_continuation_parents[0]
        ):
            self.pending_continuation_parents.popleft()
        return bool(self.pending_continuation_parents)

    def stash_continuation_parent(self, parent_id: str) -> None:
        """Prepend `parent_id` onto `pending_continuation_parents` without duplicate or stale entries.

        Called when a slot holding `required_parent_exploration_id` yields to Priority-1
        `ready_to_conclude` settlement, backpressure, transient pause, or dormant parking,
        preserving both continuation lineage and `active_continuation_parent_ids()` protection.
        """
        if parent_id in self.pending_continuation_parents:
            self.pending_continuation_parents.remove(parent_id)
        if self.is_viable_continuation_parent(parent_id):
            self.pending_continuation_parents.appendleft(parent_id)

    def pop_continuation_parent(self) -> str | None:
        """Pop the next valid `required_parent_exploration_id` deferred during conclusion drain."""
        while self.pending_continuation_parents:
            candidate_id = self.pending_continuation_parents.popleft()
            if self.is_viable_continuation_parent(candidate_id):
                return candidate_id
        return None

    def has_claimable_round_assignment(self) -> bool:
        """Return True when a queued continuation parent or requested direction awaits claiming."""
        return self.has_continuation_parents() or bool(self.requested_directions)

    def stash_round_assignment(self, slot: ExplorerSlot) -> None:
        """Return any unstarted continuation parent or requested direction held by `slot` to pool queues."""
        if slot.required_parent_exploration_id is not None:
            parent_id = slot.required_parent_exploration_id
            slot.required_parent_exploration_id = None
            self.stash_continuation_parent(parent_id)
        if slot.suggested_direction:
            direction = slot.suggested_direction
            slot.suggested_direction = None
            if direction in self.requested_directions:
                self.requested_directions.remove(direction)
            self.requested_directions.appendleft(direction)

    def claim_next_round_assignment(
        self,
        *,
        ignore_pending_implementations: bool = False,
    ) -> NewExplorationRound:
        """Claim the next Priority-2 assignment when no conclusions or backpressure block."""
        if self.pending_baseline_publications and (
            self.baseline_settled or not self.has_active_baseline()
        ):
            return NewExplorationRound()
        if any(self.can_conclude_item(cid) for cid in self.ready_to_conclude):
            return NewExplorationRound()
        if not self.can_start_new_direction():
            return NewExplorationRound()
        if not ignore_pending_implementations and self.has_pending_implementations():
            return NewExplorationRound()
        if (parent_id := self.pop_continuation_parent()) is not None:
            return NewExplorationRound(required_parent_exploration_id=parent_id)
        if self.requested_directions:
            return NewExplorationRound(
                suggested_direction=self.requested_directions.popleft(),
            )
        return NewExplorationRound()

    # ------------------------------------------------------------------
    # Per-slot lifecycle coroutine: conclude ready items | propose -> implement -> conclude
    # ------------------------------------------------------------------

    async def run_slot(self, slot: ExplorerSlot) -> None:
        """Drive one `ExplorerSlot` across async conclusions and exploration rounds until parked."""
        try:
            while not self.workflow.task.should_stop and slot.is_working_slot():
                try:
                    decision = await self.execute_slot_round(slot)
                except AgentTransientTurnError as error:
                    slot.paused_error = error
                    if (
                        slot.stage == "select_direction"
                        and slot.item_id is None
                        and slot.direction_feedback is None
                    ):
                        self.stash_round_assignment(slot)
                    await self.discard_failed_slot_member(slot)
                    self.workflow.save_checkpoint()
                    self.wake_dispatcher()
                    if not await self.wait_transient_recovery(slot, error):
                        return
                    continue
                except BaseException as error:
                    if (
                        not isinstance(error, asyncio.CancelledError)
                        and (quota_err := await self.try_recover_quota_fault(error)) is not None
                    ):
                        await self.discard_failed_slot_member(slot)
                        self.workflow.save_checkpoint()
                        logger.warning(
                            "Model quota exhausted on {}; failing over to remaining healthy model slots: {}",
                            slot.explorer_name,
                            quota_err,
                        )
                        self.wake_dispatcher()
                        continue
                    raise

                slot.clear_pause()
                slot.transient_recoveries = 0
                match decision:
                    case NewExplorationRound() as next_round:
                        slot.begin_round(next_round)
                        self.workflow.save_checkpoint()
                        self.wake_dispatcher()
                    case NoViableDirectionFound(search_state=search_state):
                        # Reconciliation also sees work queued while this turn was in progress.
                        slot.reset_round_counters()
                        slot.begin_round()
                        slot.idle_search_state = search_state
                        await self.park_slot_waiting(slot)
                        self.workflow.save_checkpoint()
                        return
                    case "task_stopped":
                        slot.reset_round_counters()
                        self.workflow.save_checkpoint()
                        return
        finally:
            self.wake_dispatcher()

    async def execute_slot_round(self, slot: ExplorerSlot) -> RoundDecision:
        """Execute the highest-priority unit of work (`ready_to_conclude` first, else new round)."""
        if slot.stage == "select_direction" or slot.item_id is None:
            # Priority 1: Immediately resume deferred `#1+` publications once `#0` settles, or
            # conclude any finished experiment from the async pool before parking surplus slots,
            # so quota downscales never starve already-measured nodes.
            if (
                slot.direction_feedback is None
                and (
                    deferred_pub := self.pop_ready_baseline_publication(
                        preferred_explorer=slot.explorer_name
                    )
                )
                is not None
            ):
                self.stash_round_assignment(slot)
                slot.enter_publication_review(
                    deferred_pub.item_id,
                    required_parent_id=deferred_pub.required_parent_exploration_id,
                    conclusion=deferred_pub.conclusion,
                    publish=deferred_pub.publish,
                    is_finish=deferred_pub.is_finish,
                    baseline_snapshot=(
                        tuple(deferred_pub.baseline_snapshot)
                        if deferred_pub.baseline_snapshot is not None
                        else None
                    ),
                    candidate_measurements_snapshot=(
                        tuple(deferred_pub.candidate_measurements_snapshot)
                        if deferred_pub.candidate_measurements_snapshot is not None
                        else None
                    ),
                    candidate_adopted_conditions=(
                        tuple(deferred_pub.candidate_adopted_conditions)
                        if deferred_pub.candidate_adopted_conditions is not None
                        else None
                    ),
                )
                self.workflow.save_checkpoint()
                return await self.drive_item(slot, deferred_pub.item_id)

            if (
                slot.direction_feedback is None
                and (ready_id := self.pop_ready_conclusion(preferred_explorer=slot.explorer_name))
                is not None
            ):
                self.stash_round_assignment(slot)
                slot.enter_conclude(ready_id)
                self.workflow.save_checkpoint()
                return await self.drive_item(slot, ready_id)

            # Priority 1.2: Fast-bounced pre-measurement repairs resume directly in `implement_item`
            # before surplus parking or new-direction backpressure.
            if (
                slot.direction_feedback is None
                and (
                    fast_fix := self.pop_fast_fix_implementation(
                        preferred_explorer=slot.explorer_name
                    )
                )
                is not None
            ):
                fast_id, fast_fb = fast_fix
                self.stash_round_assignment(slot)
                slot.enter_implement(fast_id, feedback=fast_fb)
                self.workflow.save_checkpoint()
                return await self.drive_item(slot, fast_id)

            if self.should_park_surplus(slot):
                await self.park_slot_dormant(slot)
                return "task_stopped"

            # Natural queue backpressure when unstarted GPU backlog is already deep.
            if not self.can_start_new_direction():
                self.stash_round_assignment(slot)
                slot.waiting_on_backpressure = True
                await self.park_slot_waiting(slot)
                self.workflow.save_checkpoint()
                return "task_stopped"

            # Priority 1.5: Implement any proposal deferred when an async conclusion preempted it.
            if (
                slot.direction_feedback is None
                and (
                    deferred_pair := self.pop_pending_implementation(
                        preferred_explorer=slot.explorer_name
                    )
                )
                is not None
            ):
                deferred_id, deferred_fb = deferred_pair
                self.stash_round_assignment(slot)
                slot.enter_implement(deferred_id, feedback=deferred_fb)
                self.workflow.save_checkpoint()
                return await self.drive_item(slot, deferred_id)

            async with self.llm_step_gate(slot):
                if slot.round_started_at is None:
                    slot.round_started_at = self.workflow.task.elapsed_seconds
                await self.replace_reconfigured_slot_member(slot)
                explorer = await self.ensure_slot_explorer(slot, allow_over_quota=True)
                if explorer is None:
                    return "task_stopped"
                if (
                    slot.direction_feedback is None
                    and slot.required_parent_exploration_id is None
                    and slot.suggested_direction is None
                ):
                    claimed = self.claim_next_round_assignment()
                    if (
                        claimed.required_parent_exploration_id is not None
                        or claimed.suggested_direction is not None
                    ):
                        slot.required_parent_exploration_id = claimed.required_parent_exploration_id
                        slot.suggested_direction = claimed.suggested_direction
                        self.workflow.save_checkpoint()
                selected = await self.select_direction(slot, slot.current_round_spec())
            if isinstance(selected, (NewExplorationRound, NoViableDirectionFound)):
                await self.reclaim_workspaces_if_needed()
                return selected
            if selected is None:
                return "task_stopped"
            seeded_high = bool(slot.suggested_direction)
            implemented_in_same_turn = (
                slot.explorer is not None and slot.explorer.turn_submitted_update_id == selected
            )
            if implemented_in_same_turn:
                assert slot.explorer is not None
                slot.explorer.turn_submitted_update_id = None
                slot.required_parent_exploration_id = None
                slot.suggested_direction = None
                impl_outcome = await self.finalize_implemented_item(
                    slot,
                    selected,
                    seeded_high=seeded_high,
                )
                match impl_outcome:
                    case ReadyToConclude(initial_feedback=fb):
                        slot.enter_conclude(selected)
                        self.workflow.save_checkpoint()
                        return await self.drive_item(slot, selected, initial_conclude_feedback=fb)
                    case decision:
                        await self.reclaim_workspaces_if_needed()
                        return decision
            # Re-check Priority-1 publications, conclusions, and queue backpressure before starting
            # a separate implementation turn when `select_direction` only registered `selected`.
            if (
                deferred_pub := self.pop_ready_baseline_publication(
                    preferred_explorer=slot.explorer_name
                )
            ) is not None:
                slot.required_parent_exploration_id = None
                slot.suggested_direction = None
                self.enqueue_pending_implementation(selected, high_priority=seeded_high)
                slot.enter_publication_review(
                    deferred_pub.item_id,
                    required_parent_id=deferred_pub.required_parent_exploration_id,
                    conclusion=deferred_pub.conclusion,
                    publish=deferred_pub.publish,
                    is_finish=deferred_pub.is_finish,
                    baseline_snapshot=(
                        tuple(deferred_pub.baseline_snapshot)
                        if deferred_pub.baseline_snapshot is not None
                        else None
                    ),
                    candidate_measurements_snapshot=(
                        tuple(deferred_pub.candidate_measurements_snapshot)
                        if deferred_pub.candidate_measurements_snapshot is not None
                        else None
                    ),
                    candidate_adopted_conditions=(
                        tuple(deferred_pub.candidate_adopted_conditions)
                        if deferred_pub.candidate_adopted_conditions is not None
                        else None
                    ),
                )
                self.workflow.save_checkpoint()
                self.wake_dispatcher()
                return await self.drive_item(slot, deferred_pub.item_id)
            if (
                ready_id := self.pop_ready_conclusion(preferred_explorer=slot.explorer_name)
            ) is not None:
                slot.required_parent_exploration_id = None
                slot.suggested_direction = None
                self.enqueue_pending_implementation(selected, high_priority=seeded_high)
                slot.enter_conclude(ready_id)
                self.workflow.save_checkpoint()
                self.wake_dispatcher()
                return await self.drive_item(slot, ready_id)
            if (
                fast_fix := self.pop_fast_fix_implementation(preferred_explorer=slot.explorer_name)
            ) is not None:
                fast_id, fast_fb = fast_fix
                slot.required_parent_exploration_id = None
                slot.suggested_direction = None
                self.enqueue_pending_implementation(selected, high_priority=seeded_high)
                slot.enter_implement(fast_id, feedback=fast_fb)
                self.workflow.save_checkpoint()
                return await self.drive_item(slot, fast_id)
            if not self.can_start_new_direction():
                slot.begin_round(NewExplorationRound())
                self.enqueue_pending_implementation(selected, high_priority=seeded_high)
                slot.waiting_on_backpressure = True
                await self.park_slot_waiting(slot)
                self.workflow.save_checkpoint()
                return "task_stopped"
            slot.enter_implement(selected)
            self.workflow.save_checkpoint()

        assert slot.item_id is not None
        return await self.drive_item(slot, slot.item_id)

    async def drive_item(
        self,
        slot: ExplorerSlot,
        item_id: str,
        *,
        initial_conclude_feedback: str | None = None,
    ) -> RoundDecision:
        """Run coherent `implement -> [async detach | conclude]` or `conclude -> [implement]` steps."""
        conclude_feedback: str | None = initial_conclude_feedback

        while not self.workflow.task.should_stop:
            if slot.stage == "implement":
                async with self.llm_step_gate(slot):
                    if item_id != BASELINE_ID:
                        await self.replace_reconfigured_slot_member(slot, allow_over_quota=True)
                    explorer = await self.ensure_slot_explorer(slot, allow_over_quota=True)
                    if explorer is None:
                        if item_id == BASELINE_ID:
                            self.mark_baseline_settled()
                        return "task_stopped"
                    impl_outcome = await self.implement_item(
                        slot,
                        item_id,
                        initial_feedback=slot.direction_feedback,
                    )
                match impl_outcome:
                    case ReadyToConclude(initial_feedback=fb):
                        conclude_feedback = fb
                        slot.enter_conclude(item_id)
                        self.workflow.save_checkpoint()
                    case decision:
                        await self.reclaim_workspaces_if_needed()
                        return decision

            await self.wait_until_can_conclude(item_id)
            if self.workflow.task.should_stop:
                if item_id == BASELINE_ID:
                    self.mark_baseline_settled()
                return "task_stopped"

            async with self.llm_step_gate(slot):
                if item_id != BASELINE_ID:
                    await self.replace_reconfigured_slot_member(slot, allow_over_quota=True)
                explorer = await self.ensure_slot_explorer(slot, allow_over_quota=True)
                if explorer is None:
                    if item_id == BASELINE_ID:
                        self.mark_baseline_settled()
                    return "task_stopped"
                conc_outcome = await self.conclude_item(
                    slot,
                    item_id,
                    initial_feedback=conclude_feedback,
                )
            conclude_feedback = None
            if isinstance(conc_outcome, InNodeContinuation):
                slot.enter_implement(item_id, feedback=conc_outcome.feedback)
                self.workflow.save_checkpoint()
                continue
            await self.reclaim_workspaces_if_needed()
            return conc_outcome

        if item_id == BASELINE_ID:
            self.mark_baseline_settled()
        return "task_stopped"

    # ------------------------------------------------------------------
    # Self-checked direction selection & implementation, and batch-checked publication
    # ------------------------------------------------------------------

    async def select_direction(
        self,
        slot: ExplorerSlot,
        assignment: NewExplorationRound,
    ) -> str | NewExplorationRound | NoViableDirectionFound | None:
        """Self-check and register a candidate direction (`status='exploring'`)."""
        explorer = slot.explorer
        assert explorer is not None
        pending_suggestion = assignment.suggested_direction
        feedback = assignment.initial_feedback
        if self.workflow.task.should_stop:
            return None

        explorer.current_exploration_item_id = None
        explorer.refresh_system_prompt()
        slot.begin_round(assignment)
        self.workflow.save_checkpoint()
        state_before_propose = self.current_search_state()
        if pending_suggestion is not None:
            explorer.add_to_inbox(f"Consider this requested direction: {pending_suggestion}")
        if slot.round_started_at is None:
            slot.round_started_at = self.workflow.task.elapsed_seconds

        explorer.unadopted_reflection = self.prepare_unadopted_reflection(slot)
        slot.proposing_direction = True
        try:
            exploration_item_id = await explorer.propose_direction(
                feedback,
                assignment.required_parent_exploration_id,
            )
        except BaseException:
            if (
                explorer.current_exploration_item_id is not None
                and explorer.current_exploration_item_id != BASELINE_ID
                and explorer.turn_submitted_update_id != explorer.current_exploration_item_id
                and slot.item_id is None
            ):
                slot.enter_implement(explorer.current_exploration_item_id)
            raise
        finally:
            explorer.unadopted_reflection = None
            had_focus = bool(slot.working_focus)
            slot.proposing_direction = False
            slot.working_focus = None
            if had_focus:
                self.workflow.request_report_refresh()
            explorer.current_exploration_item_id = None
            if pending_suggestion is not None and explorer.inbox:
                notice_text = f"Consider this requested direction: {pending_suggestion}"
                explorer.inbox = [
                    entry for entry in explorer.inbox if entry.get("message") != notice_text
                ]

        if self.workflow.task.should_stop:
            if exploration_item_id is not None:
                stop = self.workflow.task.stop_decision
                already_submitted = explorer.turn_submitted_update_id == exploration_item_id
                explorer.turn_submitted_update_id = None
                if stop is not None and stop.is_budget_limit:
                    if already_submitted:
                        submitted_item = self.workflow.exploration_pool.get(exploration_item_id)
                        if submitted_item.experiment_spec:
                            self.workflow.exploration_pool.update(
                                exploration_item_id, status="queued_for_experiment"
                            )
                            exp_subflow = getattr(self.workflow, "experiments", None)
                            if exp_subflow is not None and (
                                pending_suggestion or explorer.submitted_evaluation_mode
                            ):
                                existing_hint = exp_subflow.restored_hints.get(exploration_item_id)
                                exp_subflow.restored_hints[exploration_item_id] = (
                                    ExperimentQueueHint(
                                        priority=(
                                            "high"
                                            if pending_suggestion
                                            else (
                                                existing_hint.priority
                                                if existing_hint is not None
                                                else "normal"
                                            )
                                        ),
                                        evaluation_mode=(
                                            explorer.submitted_evaluation_mode
                                            or (
                                                existing_hint.evaluation_mode
                                                if existing_hint is not None
                                                else None
                                            )
                                        ),
                                    )
                                )
                            if exploration_item_id != BASELINE_ID:
                                slot.awaiting_experiment_id = exploration_item_id
                            slot.begin_round(NewExplorationRound())
                        else:
                            slot.required_parent_exploration_id = None
                            slot.suggested_direction = None
                            slot.enter_conclude(exploration_item_id)
                    else:
                        slot.required_parent_exploration_id = None
                        slot.suggested_direction = None
                        slot.enter_implement(exploration_item_id)
                    self.workflow.save_checkpoint()
                elif not already_submitted:
                    await self.retire_pending_direction(
                        exploration_item_id,
                        self.workflow.task.stop_reason or "Task stopped.",
                    )
            return None

        if exploration_item_id is None:
            slot.required_parent_exploration_id = None
            slot.suggested_direction = None
            if explorer.reported_no_viable_direction:
                has_in_flight = any(
                    it.exploration_id != BASELINE_ID and it.status in ACTIVE_EXPLORATION_STATUSES
                    for it in self.workflow.exploration_pool.list()
                )
                if not has_in_flight:
                    self.consecutive_no_direction_count += 1
                    if (
                        self.consecutive_no_direction_count >= 3
                        and self.consecutive_no_direction_count % 3 == 0
                    ):
                        self.workflow.request_watchdog_review(
                            f"{self.consecutive_no_direction_count} consecutive Explorers reported no "
                            "viable direction with zero in-flight candidates; audit whether the "
                            "frontier is saturated or stuck in local optima."
                        )
            return NoViableDirectionFound(state_before_propose)

        self.consecutive_no_direction_count = 0
        return exploration_item_id

    async def implement_item(
        self,
        slot: ExplorerSlot,
        exploration_item_id: str,
        *,
        initial_feedback: str | None = None,
    ) -> ImplementationOutcome:
        """Implement candidate changes, run Explorer local preflight, and detach async experiments."""
        workflow = self.workflow
        if workflow.task.should_stop:
            return "task_stopped"
        explorer = slot.explorer
        assert explorer is not None

        exploration_pool = workflow.exploration_pool
        exploration_pool.update(
            exploration_item_id,
            status="exploring",
            workgroup_name=EXPLORERS_WORKGROUP_NAME,
            explorer_name=explorer.agent_name,
            explorer_model=explorer.agent_runtime.agent_config.model,
        )
        seeded_high = bool(slot.suggested_direction)
        if exploration_item_id != BASELINE_ID:
            await self.ensure_candidate_workspace_provisioned(exploration_item_id)
        slot.enter_implement(exploration_item_id, feedback=initial_feedback)
        slot.required_parent_exploration_id = None
        slot.suggested_direction = None
        workflow.save_checkpoint()

        if not await explorer.explore_item(exploration_item_id, initial_feedback):
            self.finalize_aborted_item(
                slot,
                exploration_item_id,
                "Explorer did not submit implementation notes.",
            )
            return self.round_after_aborted_item(slot)

        if workflow.task.should_stop:
            return "task_stopped"

        return await self.finalize_implemented_item(
            slot,
            exploration_item_id,
            seeded_high=seeded_high,
        )

    async def finalize_implemented_item(
        self,
        slot: ExplorerSlot,
        exploration_item_id: str,
        *,
        seeded_high: bool = False,
    ) -> ImplementationOutcome:
        """Queue a submitted candidate's experiment asynchronously or route unmeasured work to conclude."""
        workflow = self.workflow
        if workflow.task.should_stop:
            return "task_stopped"
        explorer = slot.explorer
        assert explorer is not None
        item = workflow.exploration_pool.get(exploration_item_id)
        if exploration_item_id == BASELINE_ID:
            broadcast_baseline_notice(
                self,
                f"[Baseline #{BASELINE_ID} evaluation update] Baseline #{BASELINE_ID} revised its "
                "experiment_spec; check exploration #0's record if your branch shares the same setup.",
                exclude_explorer=explorer,
                include_experimenters=True,
            )
        if not item.experiment_spec:
            return ReadyToConclude()

        effective_priority = "high" if seeded_high else None
        completion = workflow.experiments.queue_exploration_item_for_experiment(
            exploration_item_id,
            priority=effective_priority,
            evaluation_mode=explorer.submitted_evaluation_mode,
        )
        if completion is None:
            return "task_stopped"
        self.register_in_flight_experiment(exploration_item_id, completion)

        # Park candidate authors in `awaiting_experiment_id` (`SLEEPING` in `dormant_agents`,
        # releasing their active working quota slot while preserving their dedicated per-branch
        # conversation) so `reconcile_explorer_pool` opens new `explorer-k` workers to keep
        # concurrent exploration full while queued/running experiments wait on hardware.
        slot.consecutive_aborted_rounds = 0
        if exploration_item_id != BASELINE_ID:
            slot.awaiting_experiment_id = exploration_item_id
            slot.begin_round(NewExplorationRound())
            await self.park_slot_waiting(slot)
            next_round = NewExplorationRound()
        else:
            next_round = self.next_unconstrained_round()
            slot.begin_round(next_round)
        workflow.save_checkpoint()
        return next_round

    async def conclude_item(
        self,
        slot: ExplorerSlot,
        exploration_item_id: str,
        *,
        initial_feedback: str | None = None,
    ) -> ConclusionOutcome:
        """Conclude `exploration_item_id` via self-checked retirement/iteration or batch Checker review."""
        is_baseline = exploration_item_id == BASELINE_ID
        explorer = slot.explorer
        assert explorer is not None
        pool = self.workflow.exploration_pool
        feedback: str | None = initial_feedback

        if slot.stage == "review_publication" and slot.continuation_conclusion is not None:
            next_round = NewExplorationRound(
                required_parent_exploration_id=slot.required_parent_exploration_id,
            )
            outcome = await self.review_publication_or_finish(
                slot,
                exploration_item_id,
                slot.continuation_conclusion,
                publish=True if is_baseline else slot.continuation_publish,
                is_finish=slot.continuation_is_finish,
                next_round=next_round,
                baseline_snapshot=slot.continuation_baseline_snapshot,
                candidate_measurements_snapshot=slot.continuation_candidate_measurements_snapshot,
                candidate_adopted_conditions=slot.continuation_candidate_adopted_conditions,
            )
            if not isinstance(outcome, tuple):
                slot.finish_review_attempts = 0
                return outcome
            if outcome[0] == "rejected":
                slot.finish_review_attempts += 1
            feedback = outcome[1]

        slot.enter_conclude(exploration_item_id)
        self.workflow.save_checkpoint()
        limit = self.workflow.config.max_attempts

        while slot.finish_review_attempts < limit:
            if self.workflow.task.should_stop:
                if is_baseline:
                    self.mark_baseline_settled()
                return "task_stopped"

            baseline_snapshot = None if is_baseline else self.baseline_measurements_snapshot()
            decision = await explorer.conclude_exploration(exploration_item_id, feedback)

            if decision is None:
                self.finalize_aborted_item(
                    slot, exploration_item_id, "Explorer did not submit a conclusion."
                )
                return self.round_after_aborted_item(slot)
            if self.workflow.task.should_stop:
                if is_baseline:
                    self.mark_baseline_settled()
                return "task_stopped"

            action = decision.action
            conclusion = decision.summary
            publish = True if is_baseline else decision.publish

            if action in ("retry_experiment", "advance_experiment"):
                slot.finish_review_attempts = 0
                if is_baseline:
                    self.baseline_attempts += 1
                if action == "advance_experiment":
                    pool.advance_experiment_stage(exploration_item_id)
                return InNodeContinuation(
                    feedback=None if action == "advance_experiment" else conclusion
                )

            required_parent = (
                None
                if is_baseline
                else (exploration_item_id if action == "continue_exploration" else None)
            )
            next_round = NewExplorationRound(required_parent_exploration_id=required_parent)

            # Routine non-published conclusions self-retire directly, EXCEPT high-spend (>20m)
            # zero-measurement abandonments get one brief cross-family Socratic check first.
            if not is_baseline and not publish and action != "finish":
                item_snapshot = pool.get(exploration_item_id)
                started_at = (
                    item_snapshot.started_at_seconds
                    if item_snapshot.started_at_seconds is not None
                    else slot.round_started_at
                )
                elapsed_node_s = (
                    max(0.0, self.workflow.task.elapsed_seconds - started_at)
                    if started_at is not None
                    else 0.0
                )
                if (
                    not item_snapshot.measurements
                    and elapsed_node_s >= 1200.0
                    and slot.finish_review_attempts == 0
                    and self.workflow.checker_sidecar is not None
                ):
                    rec_path = pool.exploration_record_path(
                        exploration_item_id, name=item_snapshot.name
                    )
                    challenge_note: str | None = None
                    try:
                        challenge_note = await self.workflow.checker_sidecar.challenge_member(
                            explorer,
                            target_member=explorer.get_full_name(),
                            trigger_reason=(
                                f"Explorer spent {int(elapsed_node_s // 60)}m on #{exploration_item_id} "
                                "and is self-retiring with zero measurements (`publish=False`)"
                            ),
                            artifact_paths=(rec_path,),
                            topics=("eval", "oversight"),
                            node_ids=(exploration_item_id,),
                        )
                    except (AgentQuotaExhaustedError, AgentTransientTurnError) as challenge_err:
                        logger.warning(
                            "Skipping advisory self-retirement Socratic challenge on #{}: {}",
                            exploration_item_id,
                            challenge_err,
                        )
                    if challenge_note:
                        feedback = challenge_note
                        slot.finish_review_attempts += 1
                        continue
                pool.update(
                    exploration_item_id,
                    record_entry=f"\n**Retired after Explorer self-check:** {conclusion}\n",
                    status="retired",
                )
                append_decision_ledger_entry(
                    self.workflow.session_directory,
                    candidate_id=exploration_item_id,
                    title=item_snapshot.name,
                    outcome="retired",
                    rationale=conclusion,
                )
                slot.consecutive_aborted_rounds = 0
                slot.rounds_without_progress += 1
                resolved_next = (
                    self.claim_next_round_assignment()
                    if next_round.required_parent_exploration_id is None
                    else next_round
                )
                slot.begin_round(resolved_next)
                self.record_settlement_telemetry(exploration_item_id, published=False)
                self.workflow.save_checkpoint()
                return resolved_next

            cand_measurements_snapshot = (
                None if is_baseline else self.item_measurements_snapshot(exploration_item_id)
            )
            cand_adopted_snapshot = (
                None if is_baseline else tuple(pool.get(exploration_item_id).adopted_conditions)
            )
            outcome = await self.review_publication_or_finish(
                slot,
                exploration_item_id,
                conclusion,
                publish=publish,
                is_finish=(action == "finish"),
                next_round=next_round,
                baseline_snapshot=baseline_snapshot,
                candidate_measurements_snapshot=cand_measurements_snapshot,
                candidate_adopted_conditions=cand_adopted_snapshot,
            )
            if isinstance(outcome, tuple):
                if outcome[0] == "rejected":
                    slot.finish_review_attempts += 1
                slot.enter_conclude(exploration_item_id)
                self.workflow.save_checkpoint()
                feedback = outcome[1]
                continue
            slot.finish_review_attempts = 0
            return outcome

        self.finalize_aborted_item(
            slot,
            exploration_item_id,
            f"Publication review limit ({limit}) reached: {feedback}",
        )
        return self.round_after_aborted_item(slot)

    async def review_publication_or_finish(
        self,
        slot: ExplorerSlot,
        exploration_item_id: str,
        conclusion: str,
        *,
        publish: bool,
        is_finish: bool,
        next_round: NewExplorationRound,
        baseline_snapshot: tuple[BaselineMeasurementEntry, ...] | None = None,
        candidate_measurements_snapshot: tuple[BaselineMeasurementEntry, ...] | None = None,
        candidate_adopted_conditions: tuple[str, ...] | None = None,
    ) -> RoundDecision | tuple[Literal["rejected", "baseline_revised", "candidate_revised"], str]:
        """Verify `publish=True` or `action='finish'` via `AttachedCheckerSidecar.review_publication`."""
        is_baseline = exploration_item_id == BASELINE_ID
        explorer = slot.explorer
        assert explorer is not None
        pool = self.workflow.exploration_pool

        slot.enter_publication_review(
            exploration_item_id,
            required_parent_id=next_round.required_parent_exploration_id,
            conclusion=conclusion,
            publish=publish,
            is_finish=is_finish,
            baseline_snapshot=baseline_snapshot,
            candidate_measurements_snapshot=candidate_measurements_snapshot,
            candidate_adopted_conditions=candidate_adopted_conditions,
        )
        self.workflow.save_checkpoint()
        if not is_baseline and (
            (
                candidate_measurements_snapshot is not None
                and self.item_measurements_snapshot(exploration_item_id)
                != candidate_measurements_snapshot
            )
            or (
                candidate_adopted_conditions is not None
                and tuple(pool.get(exploration_item_id).adopted_conditions)
                != candidate_adopted_conditions
            )
        ):
            reason = (
                f"Candidate #{exploration_item_id}'s measurements or adopted_conditions changed "
                "after your draft conclusion (e.g., invalidated while parked); re-check its "
                "current measurements and record before resubmitting."
            )
            pool.append_record(
                exploration_item_id, f"\n**Candidate measurements revised:** {reason}\n"
            )
            return ("candidate_revised", reason)
        if self.needs_settled_baseline_for_publication(
            exploration_item_id,
            publish=publish,
            is_finish=is_finish,
        ):
            if not self.baseline_settled and self.has_active_baseline():
                self.pending_baseline_publications[exploration_item_id] = (
                    DeferredPublicationCheckpoint(
                        item_id=exploration_item_id,
                        conclusion=conclusion,
                        publish=publish,
                        is_finish=is_finish,
                        required_parent_exploration_id=next_round.required_parent_exploration_id,
                        baseline_snapshot=(
                            list(baseline_snapshot) if baseline_snapshot is not None else None
                        ),
                        candidate_measurements_snapshot=(
                            list(candidate_measurements_snapshot)
                            if candidate_measurements_snapshot is not None
                            else None
                        ),
                        candidate_adopted_conditions=(
                            list(candidate_adopted_conditions)
                            if candidate_adopted_conditions is not None
                            else None
                        ),
                    )
                )
                if self.workflow.task.should_stop:
                    self.workflow.save_checkpoint()
                    return "task_stopped"
                resolved_next = self.claim_next_round_assignment()
                slot.begin_round(resolved_next)
                self.workflow.save_checkpoint()
                self.wake_dispatcher()
                return resolved_next
            if not self.baseline_settled:
                self.mark_baseline_settled()
            if (
                baseline_snapshot is not None
                and self.baseline_measurements_snapshot() != baseline_snapshot
            ):
                reason = (
                    "Baseline #0 was revised and re-measured after your draft conclusion; "
                    "re-check #0's settled measurements in comparison_catalog and resubmit."
                )
                pool.append_record(exploration_item_id, f"\n**Baseline revised:** {reason}\n")
                return ("baseline_revised", reason)
        assert self.workflow.checker_sidecar is not None
        review, stopped_by_checker = await self.workflow.checker_sidecar.review_publication(
            explorer,
            exploration_item_id,
            conclusion,
            publish=publish,
            is_finish=is_finish,
        )
        if review is None:
            self.finalize_aborted_item(
                slot, exploration_item_id, "Checker did not submit the publication review."
            )
            return self.round_after_aborted_item(slot)

        reason = review["reason"]
        if not review["approved"]:
            if review.get("invalidate_measurements"):
                prior_status = pool.get(exploration_item_id).status
                affected = pool.invalidate_measurements(exploration_item_id, reason)
                if (
                    affected
                    and prior_status == "mature"
                    and pool.get(exploration_item_id).status == "retired"
                ):
                    self.workflow.broadcast_demoted_node_notice(exploration_item_id, reason)
                await self.reclaim_workspaces_if_needed()
            heading = (
                "Baseline #0 publication rejected: revise #0"
                if is_baseline
                else "Publication / finish rejected: continue current node"
            )
            pool.append_record(exploration_item_id, f"\n**{heading}:** {reason}\n")
            return ("rejected", reason)

        made_progress = review["made_progress"]
        label = (
            "Published mature" if publish else ("Progress" if made_progress else "No new progress")
        )
        raw_followups = review.get("followup_notes") or ()
        followup_block = ""
        if raw_followups:
            followup_lines = "\n".join(f"- {note}" for note in raw_followups if str(note).strip())
            if followup_lines:
                followup_block = f"\n\n**Non-blocking follow-up notes:**\n{followup_lines}\n"
        record_note = f"\n**{label}:** {reason}\n{followup_block}"
        settled_item = pool.get(exploration_item_id)
        current_status = settled_item.status
        if is_baseline:
            if current_status != "mature":
                pool.append_record(BASELINE_ID, record_note)
                pool.update(BASELINE_ID, status="mature")
            append_decision_ledger_entry(
                self.workflow.session_directory,
                candidate_id=BASELINE_ID,
                title=settled_item.name,
                outcome="promoted",
                rationale=conclusion,
                invariant_note=reason,
            )
            settle_baseline(self, exclude=explorer)
        else:
            if current_status not in ("mature", "retired"):
                pool.update(
                    exploration_item_id,
                    record_entry=record_note,
                    status="mature" if publish else "retired",
                )
            append_decision_ledger_entry(
                self.workflow.session_directory,
                candidate_id=exploration_item_id,
                title=settled_item.name,
                outcome="promoted" if publish else "retired",
                rationale=conclusion,
                invariant_note=reason,
            )
            if publish or made_progress:
                slot.rounds_without_progress = 0
            else:
                slot.rounds_without_progress += 1
            self.record_settlement_telemetry(exploration_item_id, published=publish)
            if publish and not stopped_by_checker and not self.workflow.task.should_stop:
                broadcast_mature_node_notice(self, exploration_item_id, exclude_explorer=explorer)

        slot.consecutive_aborted_rounds = 0
        if stopped_by_checker or self.workflow.task.should_stop:
            self.workflow.save_checkpoint()
            return "task_stopped"
        if is_finish:
            slot.reset_round_counters()
            slot.begin_round(NewExplorationRound())
            self.workflow.save_checkpoint()
            return NoViableDirectionFound(self.current_search_state())
        resolved_next = (
            self.claim_next_round_assignment()
            if (is_baseline or next_round.required_parent_exploration_id is None)
            else next_round
        )
        slot.begin_round(resolved_next)
        self.workflow.save_checkpoint()
        return resolved_next

    def record_settlement_telemetry(
        self,
        exploration_item_id: str | None = None,
        *,
        published: bool = False,
    ) -> None:
        """Trigger first-wave, stagnation, and Watchdog-scheduled audits while coalescing zero-eval probes."""
        was_evaluated = True
        if not published and exploration_item_id is not None:
            with suppress(FileNotFoundError, KeyError):
                settled_item = self.workflow.exploration_pool.get(exploration_item_id)
                was_evaluated = bool(settled_item.measurements or settled_item.experiment_result)

        if was_evaluated:
            self.settled_candidates_total += 1
            self.settled_since_watchdog += 1
            self.probe_retirements_since_watchdog = 0
            if published:
                self.unpromoted_settled_streak = 0
            else:
                self.unpromoted_settled_streak += 1
        else:
            self.probe_retirements_since_watchdog += 1
            if self.probe_retirements_since_watchdog >= 3:
                self.probe_retirements_since_watchdog = 0
                self.settled_candidates_total += 1
                self.settled_since_watchdog += 1

        if (
            not self.startup_audit_requested
            and self.baseline_settled
            and self.settled_candidates_total >= self.EARLY_STARTUP_AUDIT_CANDIDATES
        ):
            self.startup_audit_requested = True
            self.settled_since_watchdog = 0
            self.probe_retirements_since_watchdog = 0
            self.workflow.save_checkpoint()
            self.workflow.request_watchdog_review(
                f"Early first-wave check ({self.settled_candidates_total} settled candidate nodes): "
                "verify live physical hardware vs experiment_resources.units vs Experimenter quota, "
                "benchmark protocol fidelity, initial research/code depth, and schedule your next wakeup."
            )
            return

        reasons: list[str] = []
        target = self.workflow.watchdog_wake_settled_target
        if target is not None and self.settled_since_watchdog >= target:
            self.workflow.watchdog_wake_settled_target = None
            reasons.append(
                f"Watchdog-scheduled condition reached ({target} newly settled candidate node(s))."
            )
        if self.unpromoted_settled_streak > 0 and self.unpromoted_settled_streak % 4 == 0:
            reasons.append(
                f"{self.unpromoted_settled_streak} consecutive evaluated candidates settled without "
                "promoting a mature milestone; audit full transcripts and code checkouts for root "
                "causes, missing foundation stepping stones, or overstated knowledge-base bounds."
            )
        if reasons:
            self.settled_since_watchdog = 0
            self.probe_retirements_since_watchdog = 0
            self.workflow.save_checkpoint()
            for reason in reasons:
                self.workflow.request_watchdog_review(reason)
        else:
            self.workflow.save_checkpoint()

    async def ensure_candidate_workspace_provisioned(self, exploration_item_id: str) -> None:
        """Populate an empty candidate `code_workspace_path` from its primary parent checkout.

        Provisioning flow:
            validate managed `dest` under `workspaces_directory`
                +-- already non-empty --> stamp `provisioned_from_parent_id` if reusing a parent path
                +-- empty             --> BFS `parent_exploration_ids` (+ `#0` fallback) via
                                          `provision_workspace_from_parent` (live checkout or `workspace.patch`)
                                      --> record actual `provisioned_from_parent_id` in `ExplorationPool`
                                          and log an explicit fallback note if it differs from `parents[0]`
        """
        pool = self.workflow.exploration_pool
        item = pool.get(exploration_item_id)
        if not item.code_workspace_path:
            return
        dest = Path(item.code_workspace_path)
        if dest.is_symlink():
            return
        code_root = self.workflow.workspaces_directory.resolve()
        resolved_dest = dest.resolve()
        if not inside_directory(resolved_dest, code_root) or same_directory(
            resolved_dest, code_root
        ):
            return
        if dest.exists() and any(dest.iterdir()):
            if item.provisioned_from_parent_id is None:
                for parent_id in dict.fromkeys(item.parent_exploration_ids):
                    with suppress(FileNotFoundError, KeyError):
                        parent_item = pool.get(parent_id)
                        if parent_item.code_workspace_path and same_directory(
                            Path(parent_item.code_workspace_path).resolve(), resolved_dest
                        ):
                            pool.update(exploration_item_id, provisioned_from_parent_id=parent_id)
                            break
            return

        ordered_parents = list(dict.fromkeys(item.parent_exploration_ids or [BASELINE_ID]))
        requested_primary = item.parent_exploration_ids[0] if item.parent_exploration_ids else None
        queue: deque[str] = deque(ordered_parents)
        visited: set[str] = set()
        provisioned_parent_id: str | None = None
        while queue:
            parent_id = queue.popleft()
            if parent_id in visited:
                continue
            visited.add(parent_id)
            if await asyncio.to_thread(
                provision_workspace_from_parent, pool, parent_id, resolved_dest
            ):
                provisioned_parent_id = parent_id
                break
            with suppress(FileNotFoundError, KeyError):
                parent_item = pool.get(parent_id)
                for ancestor_id in parent_item.parent_exploration_ids:
                    if ancestor_id not in visited:
                        queue.append(ancestor_id)
        if (
            provisioned_parent_id is None
            and BASELINE_ID not in visited
            and await asyncio.to_thread(
                provision_workspace_from_parent, pool, BASELINE_ID, resolved_dest
            )
        ):
            provisioned_parent_id = BASELINE_ID
        if provisioned_parent_id is None:
            return

        fallback_note: str | None = None
        if requested_primary is not None and provisioned_parent_id != requested_primary:
            logger.warning(
                "Candidate #{} workspace fell back from primary parent #{} to #{} (primary checkout unavailable).",
                exploration_item_id,
                requested_primary,
                provisioned_parent_id,
            )
            fallback_note = (
                f"\n**Workspace provisioning fallback:** Primary parent `#{requested_primary}` "
                f"had no usable checkout; workspace was provisioned from `#{provisioned_parent_id}` instead.\n"
            )
        pool.update(
            exploration_item_id,
            provisioned_from_parent_id=provisioned_parent_id,
            record_entry=fallback_note,
        )

    # ------------------------------------------------------------------
    # Round outcome helpers and candidate workspace lifecycle
    # ------------------------------------------------------------------

    def next_unconstrained_round(self) -> NewExplorationRound:
        """Build a fresh frontier round using Priority-2 queue ordering when open."""
        return self.claim_next_round_assignment()

    def round_after_aborted_item(self, slot: ExplorerSlot) -> RoundDecision:
        """Continue onto a fresh frontier round after an isolated node abort, parking repeated loops."""
        slot.consecutive_aborted_rounds += 1
        limit = max(2, self.workflow.config.max_attempts)
        if slot.consecutive_aborted_rounds >= limit:
            slot.consecutive_aborted_rounds = 0
            logger.warning(
                "{} aborted {} consecutive nodes without completing a round; parking until frontier state changes.",
                slot.explorer_name,
                limit,
            )
            return NoViableDirectionFound(self.current_search_state())
        return self.next_unconstrained_round()

    async def reclaim_workspaces_if_needed(self) -> None:
        """Archive `workspace.patch` and reclaim unreferenced `retired`/`rejected` checkouts."""
        if not any(
            it.status in ("retired", "rejected") and it.code_workspace_path
            for it in self.workflow.exploration_pool.list()
        ):
            return
        await asyncio.to_thread(
            reclaim_retired_workspaces,
            self.workflow.exploration_pool,
            self.workflow.workspaces_directory,
            protected_parent_ids=self.active_continuation_parent_ids(),
            shared_cache=self.workflow.shared_cache,
        )

    async def retire_pending_direction(self, exploration_item_id: str, reason: str) -> None:
        """Retire an unstarted proposal and reclaim any empty or CoW-provisioned checkout it reserved."""
        exploration_pool = self.workflow.exploration_pool
        item = exploration_pool.get(exploration_item_id)
        if item.status in ("pending_confirmation", "exploring") and item.experiment_result is None:
            checkout_path = item.code_workspace_path
            release_empty_checkout(checkout_path, self.workflow.workspaces_directory)
            checkout_removed = not checkout_path or not Path(checkout_path).exists()
            exploration_pool.update(
                exploration_item_id,
                status="retired",
                code_workspace_path=None if checkout_removed else checkout_path,
                branch_stop_reason=reason,
                record_entry=f"\n**Direction stopped:** {reason}\n",
            )
            if not checkout_removed:
                await self.reclaim_workspaces_if_needed()

    def finalize_aborted_item(
        self,
        slot: ExplorerSlot,
        exploration_item_id: str,
        reason: str,
    ) -> None:
        """Finalize `exploration_item_id` (`mature` for verified/unmeasured `#0`, `retired` otherwise)."""
        status = "retired"
        if exploration_item_id == BASELINE_ID:
            with suppress(FileNotFoundError, KeyError):
                base_item = self.workflow.exploration_pool.get(BASELINE_ID)
                if not base_item.experiment_spec or any(
                    m.status == "valid" for m in base_item.measurements
                ):
                    status = "mature"
        self.workflow.exploration_pool.update(
            exploration_item_id,
            status=status,
            branch_stop_reason=reason,
        )
        if exploration_item_id == BASELINE_ID:
            self.mark_baseline_settled()
        elif status == "retired":
            slot.rounds_without_progress += 1
        slot.finish_review_attempts = 0

    def recent_unadopted_items(
        self,
        explorer_name: str,
        *,
        limit: int,
    ) -> list[dict[str, object]]:
        """Return up to `limit` trailing consecutive `retired` items authored by `explorer_name`."""
        if limit <= 0:
            return []
        authored = [
            it
            for it in self.workflow.exploration_pool.list()
            if it.explorer_name == explorer_name
            and it.exploration_id is not None
            and it.exploration_id != BASELINE_ID
            and it.status in ("mature", "retired")
        ]
        trailing: list[dict[str, object]] = []
        for it in reversed(authored):
            if it.status == "mature":
                break
            reason = (
                it.analysis_summary
                or it.branch_stop_reason
                or it.experiment_summary
                or "Retired without frontier adoption."
            )
            trailing.append(
                {
                    "exploration_id": it.exploration_id,
                    "name": it.name,
                    "parents": list(it.parent_exploration_ids),
                    "reason": " ".join(str(reason).split())[:260],
                }
            )
            if len(trailing) >= limit:
                break
        trailing.reverse()
        return trailing

    def prepare_unadopted_reflection(
        self,
        slot: ExplorerSlot,
    ) -> dict[str, object] | None:
        """Build factual unadopted-trail reflection context inside `slot`'s continuous conversation."""
        explorer = slot.explorer
        streak = slot.rounds_without_progress
        if explorer is None or streak <= 0:
            return None
        recent_items = self.recent_unadopted_items(
            explorer.agent_name, limit=min(max(streak, 3), 8)
        )
        if not recent_items:
            return None
        return {
            "streak": streak,
            "items": recent_items,
        }

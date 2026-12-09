# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Decoupled `explorers` pool (`explorer-1..K`) with async experiments and batch `mature` review.

`ExplorationSubflow` runs baseline `#0` setup (or `--reference` frontier adoption) on `explorer-1`,
scales `explorer-1..K` inside the shared `explorers` pool, keeps a coherent single session within
each node's coding loop while resetting conversations across nodes, detaches queued experiments
asynchronously so `Explorer`s never sit blocked waiting on GPU hardware, prioritizes settled
measurements (`ready_to_conclude`) ahead of opening new branches, self-retires `publish=False`
branches directly, and routes `publish=True` (`mature` promotions) and `finish` claims to
`CheckerPool` for side-by-side batch verification.
"""

from __future__ import annotations

import asyncio
import re
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

from loguru import logger

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.agent_scheduler import Quota
from forersi.workflow_runtimes.base_agent import (
    AgentQuotaExhaustedError,
    AgentState,
    AgentTransientTurnError,
    extract_quota_errors,
    first_recoverable_fault,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationPool
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspace_provisioning import (
    provision_workspace_checkout,
)

from ..agents.explorer import ExplorerAgent
from ..checkpoint import (
    EXPLORERS_WORKGROUP_NAME,
    DefaultWorkflowCheckpoint,
    ExperimentQueueHint,
    ExplorerSlotCheckpoint,
    ExplorerSlotStage,
)
from ..workspaces import (
    frontier_leader_exploration_ids,
    inside_directory,
    reclaim_retired_workspaces,
    release_empty_checkout,
    same_directory,
)
from .baseline_lifecycle import (
    broadcast_baseline_notice,
    broadcast_mature_node_notice,
    initialize_explorers,
    settle_baseline,
)
from .checker_pool import CheckerPool

if TYPE_CHECKING:
    from ..workflow import DefaultWorkflow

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

    Stage transitions:
        [Priority 1: `ready_to_conclude`] --> `reset_conversation` --> `conclude`
            +-- `InNodeContinuation` (`retry_experiment` / `advance_experiment`) --> `implement`
            +-- `publish=False` (`start_new_round` / `continue_exploration`)     --> self-retire
            +-- `publish=True` or `finish` --> `review_publication` (`CheckerPool`)
        [Priority 2: new node] --> `reset_conversation` --> `select_direction` --> `implement`
            +-- `has_experiment=True`  --> enqueue async experiment & return `NewExplorationRound`
            +-- `has_experiment=False` --> `conclude` in same coherent session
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

    dormant: bool = False
    idle_search_state: SearchState | None = None
    waiting_on_backpressure: bool = False
    proposing_direction: bool = False
    concluding_item: bool = False
    active_llm_step: bool = False
    fresh_node_session: bool = False
    needs_entry_reset: bool = False
    finish_review_attempts: int = 0
    rounds_without_progress: int = 0
    consecutive_aborted_rounds: int = 0
    transient_recoveries: int = 0
    paused_error: AgentTransientTurnError | None = None
    paused_retry_at: float | None = None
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
        self.fresh_node_session = False
        self.needs_entry_reset = False

    def enter_implement(
        self,
        item_id: str,
        *,
        feedback: str | None = None,
        needs_entry_reset: bool = False,
    ) -> None:
        """Transition into `implement` on `item_id` within the current or restored session."""
        self.stage = "implement"
        self.item_id = item_id
        self.direction_feedback = feedback
        self.continuation_conclusion = None
        self.continuation_publish = False
        self.continuation_is_finish = False
        self.needs_entry_reset = needs_entry_reset

    def enter_conclude(
        self,
        item_id: str,
        *,
        needs_entry_reset: bool = False,
    ) -> None:
        """Transition into `conclude` once measurement or unmeasured implementation settles."""
        self.stage = "conclude"
        self.item_id = item_id
        self.continuation_conclusion = None
        self.continuation_publish = False
        self.continuation_is_finish = False
        self.needs_entry_reset = needs_entry_reset

    def enter_publication_review(
        self,
        item_id: str,
        *,
        required_parent_id: str | None,
        conclusion: str,
        publish: bool,
        is_finish: bool,
    ) -> None:
        """Record a pending `CheckerPool.review_publication` request for resumability."""
        self.stage = "review_publication"
        self.item_id = item_id
        self.required_parent_exploration_id = required_parent_id
        self.continuation_conclusion = conclusion
        self.continuation_publish = publish
        self.continuation_is_finish = is_finish

    def reset_round_counters(self) -> None:
        """Clear per-node review, abort, and stall-streak counters when a branch finishes."""
        self.finish_review_attempts = 0
        self.consecutive_aborted_rounds = 0
        self.rounds_without_progress = 0
        self.round_started_at = None

    def clear_pause(self) -> None:
        """Clear transient pause error and scheduled retry timestamp."""
        self.paused_error = None
        self.paused_retry_at = None

    def apply_checkpoint(self, cp: ExplorerSlotCheckpoint) -> None:
        """Populate slot fields from a reconciled `ExplorerSlotCheckpoint`."""
        self.stage = cp.stage
        self.item_id = cp.item_id
        self.needs_entry_reset = cp.needs_entry_reset
        self.suggested_direction = cp.suggested_direction
        self.required_parent_exploration_id = cp.required_parent_exploration_id
        self.direction_feedback = cp.direction_feedback
        self.continuation_conclusion = cp.continuation_conclusion
        self.continuation_publish = cp.continuation_publish
        self.continuation_is_finish = cp.continuation_is_finish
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
            needs_entry_reset=self.needs_entry_reset,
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
        )


class ExplorationSubflow:
    """Own baseline `#0` initialization, async experiment handoffs, and `explorers` pool coroutines.

    Pool lifecycle:
        [explorer-1 baseline] (`baseline_lifecycle.py`)
            +-- `--reference` attached --> `initialize_empty_pool` (adopt `#0..#K` & `shared/` docs,
            |                              or fall back to `ensure_target_profile` + fresh `#0`)
            +-- cold start             --> `ensure_target_profile` (`shared/target_profile.md`)
                                           --> `prepare_baseline` (`#0`)
            +-- `experiment_spec` set  --> head-queue `#0` (`register_in_flight_experiment`),
            |                              open up to `COLD_START_SCOUT_EXPLORERS` scouts while `#0` runs,
            |                              & scale to full `explorer-1..K` once `#0` settles
            +-- `experiment_spec` null --> conclude & batch-review `#0` (`mature`)
        [`explorers/explorer-1..K` slot coroutines (`run_slot`)]
            Priority 1: pop `ready_to_conclude` --> fresh session --> `conclude_item`
                        (`retry_experiment` / `advance_experiment` stays in same session)
            Priority 2: fresh session --> `select_direction` --> `implement_item`
                        (`has_experiment=True` detaches async; `has_experiment=False` concludes)
    """

    PAUSED_SLOT_COOLDOWN_SECONDS: ClassVar[float] = 60.0
    COLD_START_SCOUT_EXPLORERS: ClassVar[int] = 2
    EARLY_STARTUP_AUDIT_CANDIDATES: ClassVar[int] = 2

    def __init__(self, workflow: DefaultWorkflow, workspace_id: str) -> None:
        """Initialize `explorers` pool slots, async conclusion queue, and `CheckerPool`."""
        self.workflow = workflow
        self.workspace_id = workspace_id
        self.workgroup: Workgroup | None = None
        self.slots: dict[str, ExplorerSlot] = {}
        self.in_flight_experiments: dict[str, asyncio.Task[None]] = {}
        self.ready_to_conclude: deque[str] = deque()
        self.pending_implementation_items: deque[str] = deque()
        self.pending_implementation_feedback: dict[str, str] = {}
        self.pending_continuation_parents: deque[str] = deque()
        self.requested_directions: deque[str] = deque()
        self.state_changed = asyncio.Event()

        self.baseline_initialized = False
        self.baseline_settled = False
        self.baseline_attempts = 0
        self.target_profile_attempted = False
        self.target_profile_lock = asyncio.Lock()
        self.consecutive_no_direction_count = 0
        self.settled_candidates_total = 0
        self.startup_audit_requested = False
        self.settled_since_watchdog = 0

        if workflow.checker_pool is None:
            workflow.checker_pool = CheckerPool(workflow, workspace_id)
        workflow.agent_scheduler.on_capacity_change = self.publish_explorer_slots

    def ensure_workgroup(self) -> Workgroup:
        """Return or register the shared `explorers` pool `Workgroup`."""
        if self.workgroup is not None:
            return self.workgroup
        self.workgroup = self.workflow.workgroups.ensure(EXPLORERS_WORKGROUP_NAME)
        return self.workgroup

    def slot_for_explorer(self, explorer: ExplorerAgent) -> ExplorerSlot | None:
        """Return the `ExplorerSlot` owning `explorer`."""
        return self.slots.get(explorer.agent_name)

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
                        and not self.ready_to_conclude
                        and not self.has_pending_implementations()
                        and not self.has_continuation_parents()
                        and not self.requested_directions
                        and quota != 0
                    ):
                        break
                    await self.wait_for_signal(state_changed, quota_changed)

            if not self.workflow.task.should_stop and (paused := self.paused_errors()):
                raise paused[0]
        except BaseException as error:
            if first_recoverable_fault(error) is not None:
                self.workflow.shutting_down = True
            raise
        finally:
            for watcher in tuple(self.in_flight_experiments.values()):
                if not watcher.done():
                    watcher.cancel()
            if self.in_flight_experiments:
                await asyncio.gather(*self.in_flight_experiments.values(), return_exceptions=True)
            self.in_flight_experiments.clear()
            if self.workflow.checker_pool is not None:
                await self.workflow.checker_pool.close()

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
                logger.warning("Async experiment watcher for #{} observed error: {}", item_id, error)
                return
            finally:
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
        if item_id in self.ready_to_conclude:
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
        """Pop the next conclude-ready item, preferring `#0` first, then `preferred_explorer`'s own node."""
        if not self.ready_to_conclude:
            return None
        if self.ready_to_conclude[0] == BASELINE_ID and self.can_conclude_item(BASELINE_ID):
            return self.ready_to_conclude.popleft()
        if preferred_explorer:
            pool = self.workflow.exploration_pool
            for idx, cand_id in enumerate(self.ready_to_conclude):
                if not self.can_conclude_item(cand_id):
                    continue
                with suppress(FileNotFoundError, KeyError):
                    if pool.get(cand_id).explorer_name == preferred_explorer:
                        del self.ready_to_conclude[idx]
                        return cand_id
        for idx, alt_id in enumerate(self.ready_to_conclude):
            if self.can_conclude_item(alt_id):
                del self.ready_to_conclude[idx]
                return alt_id
        return None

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
            if cid not in self.pending_implementation_items or not self.can_implement_deferred_item(cid):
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
        if high_priority and (exp_subflow := getattr(self.workflow, "experiments", None)) is not None:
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
        """Pop the next fast-bounced item and its feedback, preferring `preferred_explorer`."""
        if not self.has_fast_fix_implementations():
            return None
        pool = self.workflow.exploration_pool
        if preferred_explorer:
            for idx, cand_id in enumerate(self.pending_implementation_items):
                if cand_id not in self.pending_implementation_feedback:
                    continue
                if not self.can_implement_deferred_item(cand_id):
                    self.pending_implementation_feedback.pop(cand_id, None)
                    continue
                with suppress(FileNotFoundError, KeyError):
                    if pool.get(cand_id).explorer_name == preferred_explorer:
                        del self.pending_implementation_items[idx]
                        fb = self.pending_implementation_feedback.pop(cand_id)
                        return cand_id, fb
        for idx, alt_id in enumerate(tuple(self.pending_implementation_items)):
            if alt_id not in self.pending_implementation_feedback:
                continue
            if not self.can_implement_deferred_item(alt_id):
                self.pending_implementation_items.remove(alt_id)
                self.pending_implementation_feedback.pop(alt_id, None)
                continue
            self.pending_implementation_items.remove(alt_id)
            fb = self.pending_implementation_feedback.pop(alt_id)
            return alt_id, fb
        return None

    def pop_pending_implementation(
        self,
        *,
        preferred_explorer: str | None = None,
    ) -> tuple[str, str | None] | None:
        """Pop `(item_id, feedback)` for the next deferred proposal, preferring `preferred_explorer`."""
        if not self.pending_implementation_items:
            return None
        if preferred_explorer:
            pool = self.workflow.exploration_pool
            for idx, cand_id in enumerate(self.pending_implementation_items):
                if not self.can_implement_deferred_item(cand_id):
                    continue
                with suppress(FileNotFoundError, KeyError):
                    if pool.get(cand_id).explorer_name == preferred_explorer:
                        del self.pending_implementation_items[idx]
                        return cand_id, self.pending_implementation_feedback.pop(cand_id, None)
        while self.pending_implementation_items:
            alt_id = self.pending_implementation_items.popleft()
            fb = self.pending_implementation_feedback.pop(alt_id, None)
            if self.can_implement_deferred_item(alt_id):
                return alt_id, fb
        return None

    async def activate_or_reset_for_node(self, explorer: ExplorerAgent, item_id: str) -> bool:
        """Resume `explorer`'s stashed `node-<item_id>` conversation when present, else clean reset."""
        scope = f"node-{item_id}"
        restored = False
        with suppress(OSError, RuntimeError):
            restored = await explorer.activate_conversation(scope)
        if not restored and explorer.agent_runtime.has_saved_conversation():
            with suppress(OSError, RuntimeError):
                await explorer.reset_conversation()
        return restored

    def release_node_conversations(self, item_id: str) -> None:
        """Release stashed `node-<item_id>` conversation handles once `item_id` settles permanently."""
        scope = f"node-{item_id}"
        seen: set[ExplorerAgent] = set()
        for slot in self.slots.values():
            if slot.explorer is not None and slot.explorer not in seen:
                seen.add(slot.explorer)
                with suppress(OSError, RuntimeError):
                    slot.explorer.release_stashed_conversation(scope)
        if self.workgroup is not None:
            for agent in self.workgroup.agents.values():
                if isinstance(agent, ExplorerAgent) and agent not in seen:
                    seen.add(agent)
                    with suppress(OSError, RuntimeError):
                        agent.release_stashed_conversation(scope)

    def waiting_author_names(self) -> set[str]:
        """Return `explorer_name`s whose own settled conclusions or pending implementations are waiting."""
        authors: set[str] = set()
        pool = self.workflow.exploration_pool
        for cid in (*self.ready_to_conclude, *self.pending_implementation_items):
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
            parent.status == "retired"
            and bool(parent.analysis_summary or parent.experiment_result)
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
            while (
                not self.workflow.task.should_stop
                and not slot.dormant
                and slot.idle_search_state is None
                and not slot.waiting_on_backpressure
            ):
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
                        slot.reset_round_counters()
                        has_conclusions = any(
                            self.can_conclude_item(cid) for cid in self.ready_to_conclude
                        )
                        can_open = self.can_start_new_direction()
                        if has_conclusions or (
                            can_open
                            and (
                                self.has_pending_implementations()
                                or self.has_claimable_round_assignment()
                            )
                        ):
                            slot.begin_round(self.claim_next_round_assignment())
                            self.workflow.save_checkpoint()
                        elif can_open and search_state != self.current_search_state():
                            slot.begin_round(NewExplorationRound())
                            self.workflow.save_checkpoint()
                        else:
                            slot.idle_search_state = search_state
                            slot.begin_round(NewExplorationRound())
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
            if self.should_park_surplus(slot):
                await self.park_slot_dormant(slot)
                return "task_stopped"

            # Priority 1: Immediately conclude any finished experiment from the async pool!
            # Defer any held `required_parent_exploration_id` onto `pending_continuation_parents`
            # so `continue_exploration` never starves settled measurements waiting in `ready_to_conclude`.
            if (
                slot.direction_feedback is None
                and (
                    ready_id := self.pop_ready_conclusion(preferred_explorer=slot.explorer_name)
                )
                is not None
            ):
                self.stash_round_assignment(slot)
                slot.enter_conclude(ready_id, needs_entry_reset=True)
                slot.fresh_node_session = False
                self.workflow.save_checkpoint()
                return await self.drive_item(slot, ready_id)

            # Priority 1.2: Fast-bounced pre-measurement repairs resume directly in `implement_item`
            # without waiting on new-direction backpressure or running a redundant conclusion turn.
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
                slot.enter_implement(fast_id, feedback=fast_fb, needs_entry_reset=True)
                slot.fresh_node_session = False
                self.workflow.save_checkpoint()
                return await self.drive_item(slot, fast_id)

            # Natural queue backpressure when unstarted GPU backlog is already deep.
            if not self.can_start_new_direction():
                self.stash_round_assignment(slot)
                slot.waiting_on_backpressure = True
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
                slot.enter_implement(deferred_id, feedback=deferred_fb, needs_entry_reset=True)
                slot.fresh_node_session = False
                self.workflow.save_checkpoint()
                return await self.drive_item(slot, deferred_id)

            async with self.llm_step_gate(slot):
                if slot.round_started_at is None:
                    slot.round_started_at = self.workflow.task.elapsed_seconds
                explorer = await self.ensure_slot_explorer(slot)
                if explorer is None:
                    return "task_stopped"
                await self.replace_reconfigured_slot_member(slot)
                explorer = await self.ensure_slot_explorer(slot)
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
                if slot.direction_feedback is None and not slot.fresh_node_session:
                    with suppress(OSError, RuntimeError):
                        await explorer.reset_conversation()
                    slot.fresh_node_session = True
                selected = await self.select_direction(slot, slot.current_round_spec())
            if isinstance(selected, (NewExplorationRound, NoViableDirectionFound)):
                await self.reclaim_workspaces_if_needed()
                return selected
            if selected is None:
                return "task_stopped"
            # Re-check Priority-1 conclusions and queue backpressure before starting implementation:
            # `select_direction` already persisted `selected` (`status='exploring'`) in `ExplorationPool`,
            # so deferring `selected` onto `pending_implementation_items` loses zero research tokens while
            # preventing settled GPU measurements from starving behind a new coding turn.
            if (
                ready_id := self.pop_ready_conclusion(preferred_explorer=slot.explorer_name)
            ) is not None:
                if slot.explorer is not None:
                    with suppress(OSError, RuntimeError):
                        await slot.explorer.stash_conversation(f"node-{selected}")
                seeded_high = bool(slot.suggested_direction)
                slot.required_parent_exploration_id = None
                slot.suggested_direction = None
                self.enqueue_pending_implementation(selected, high_priority=seeded_high)
                slot.enter_conclude(ready_id, needs_entry_reset=True)
                slot.fresh_node_session = False
                self.workflow.save_checkpoint()
                self.wake_dispatcher()
                return await self.drive_item(slot, ready_id)
            if not self.can_start_new_direction(already_selected=True):
                if slot.explorer is not None:
                    with suppress(OSError, RuntimeError):
                        await slot.explorer.stash_conversation(f"node-{selected}")
                seeded_high = bool(slot.suggested_direction)
                slot.begin_round(NewExplorationRound())
                self.enqueue_pending_implementation(selected, high_priority=seeded_high)
                slot.waiting_on_backpressure = True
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
        reset_on_entry: bool = False,
    ) -> RoundDecision:
        """Run coherent `implement -> [async detach | conclude]` or `conclude -> [implement]` steps."""
        conclude_feedback: str | None = None
        needs_reset = reset_on_entry or slot.needs_entry_reset

        while not self.workflow.task.should_stop:
            if slot.stage == "implement":
                async with self.llm_step_gate(slot):
                    if needs_reset and item_id != BASELINE_ID:
                        await self.replace_reconfigured_slot_member(slot)
                    explorer = await self.ensure_slot_explorer(slot)
                    if explorer is None:
                        if item_id == BASELINE_ID:
                            self.mark_baseline_settled()
                        return "task_stopped"
                    if needs_reset:
                        await self.activate_or_reset_for_node(explorer, item_id)
                        needs_reset = False
                        if slot.needs_entry_reset:
                            slot.needs_entry_reset = False
                            self.workflow.save_checkpoint()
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
                if needs_reset and item_id != BASELINE_ID:
                    await self.replace_reconfigured_slot_member(slot)
                explorer = await self.ensure_slot_explorer(slot)
                if explorer is None:
                    if item_id == BASELINE_ID:
                        self.mark_baseline_settled()
                    return "task_stopped"
                warm_session = explorer.agent_runtime.has_saved_conversation()
                if needs_reset:
                    warm_session = await self.activate_or_reset_for_node(explorer, item_id)
                    needs_reset = False
                    if slot.needs_entry_reset:
                        slot.needs_entry_reset = False
                        self.workflow.save_checkpoint()
                explorer.warm_node_session = warm_session
                try:
                    conc_outcome = await self.conclude_item(
                        slot,
                        item_id,
                        initial_feedback=conclude_feedback,
                    )
                finally:
                    explorer.warm_node_session = False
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
        slot.begin_round(assignment)
        slot.fresh_node_session = True
        self.workflow.save_checkpoint()
        state_before_propose = self.current_search_state()
        was_unconstrained = (
            pending_suggestion is None
            and assignment.suggested_direction is None
            and assignment.required_parent_exploration_id is None
        )
        if pending_suggestion is not None:
            explorer.add_to_inbox(f"Consider this requested direction: {pending_suggestion}")
        if slot.round_started_at is None:
            slot.round_started_at = self.workflow.task.elapsed_seconds

        slot.proposing_direction = True
        try:
            exploration_item_id = await explorer.propose_direction(
                feedback,
                assignment.required_parent_exploration_id,
            )
        finally:
            slot.proposing_direction = False
            explorer.current_exploration_item_id = None
            if pending_suggestion is not None and explorer.inbox:
                notice_text = f"Consider this requested direction: {pending_suggestion}"
                explorer.inbox = [
                    entry for entry in explorer.inbox if entry.get("message") != notice_text
                ]

        if self.workflow.task.should_stop:
            if exploration_item_id is not None:
                stop = self.workflow.task.stop_decision
                if stop is not None and stop.is_budget_limit:
                    slot.enter_implement(exploration_item_id)
                    self.workflow.save_checkpoint()
                else:
                    self.retire_pending_direction(
                        exploration_item_id,
                        self.workflow.task.stop_reason or "Task stopped.",
                    )
            return None

        if exploration_item_id is None:
            if explorer.reported_no_viable_direction and not was_unconstrained:
                slot.rounds_without_progress = 0
                return NewExplorationRound()
            if explorer.reported_no_viable_direction:
                self.consecutive_no_direction_count += 1
                if (
                    self.consecutive_no_direction_count >= 3
                    and self.consecutive_no_direction_count % 3 == 0
                ):
                    self.workflow.request_watchdog_review(
                        f"{self.consecutive_no_direction_count} consecutive Explorers reported no "
                        "viable direction; audit whether the frontier is saturated or stuck in local optima."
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

        item = exploration_pool.get(exploration_item_id)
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

        # Asynchronous pool decoupling: stash this node's warm coding session for later continuation,
        # clear slot ownership, and detach from GPU queue immediately.
        with suppress(OSError, RuntimeError):
            await explorer.stash_conversation(f"node-{exploration_item_id}")
        next_round = self.next_unconstrained_round()
        slot.begin_round(next_round)
        slot.fresh_node_session = True
        slot.consecutive_aborted_rounds = 0
        workflow.save_checkpoint()
        self.register_in_flight_experiment(exploration_item_id, completion)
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
            )
            if not (isinstance(outcome, tuple) and outcome[0] == "rejected"):
                slot.finish_review_attempts = 0
                return outcome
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

            slot.concluding_item = True
            if self.workflow.checker_pool is not None:
                self.workflow.checker_pool.notify_concluder_progress()
            try:
                decision = await explorer.conclude_exploration(exploration_item_id, feedback)
            finally:
                slot.concluding_item = False
                if self.workflow.checker_pool is not None:
                    self.workflow.checker_pool.notify_concluder_progress()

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

            # Routine non-published conclusions self-retire directly without waking CheckerPool!
            if not is_baseline and not publish and action != "finish":
                streak = unpromoted_continuation_streak(pool, exploration_item_id)
                stop_reason: str | None = (
                    f"{streak} consecutive continuation rounds without progress"
                    if (
                        action == "continue_exploration"
                        and streak >= self.workflow.config.max_rounds_without_progress
                    )
                    else None
                )
                pool.update(
                    exploration_item_id,
                    record_entry=f"\n**Retired after Explorer self-check:** {conclusion}\n",
                    status="retired",
                    branch_stop_reason=stop_reason,
                )
                self.release_node_conversations(exploration_item_id)
                slot.consecutive_aborted_rounds = 0
                slot.rounds_without_progress = 0 if stop_reason else streak
                resolved_next = (
                    self.claim_next_round_assignment()
                    if (stop_reason or next_round.required_parent_exploration_id is None)
                    else next_round
                )
                slot.begin_round(resolved_next)
                self.record_settlement_telemetry()
                self.workflow.save_checkpoint()
                return resolved_next

            outcome = await self.review_publication_or_finish(
                slot,
                exploration_item_id,
                conclusion,
                publish=publish,
                is_finish=(action == "finish"),
                next_round=next_round,
            )
            if isinstance(outcome, tuple) and outcome[0] == "rejected":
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
    ) -> RoundDecision | tuple[Literal["rejected"], str]:
        """Batch-audit `publish=True` or `action='finish'` via `CheckerPool.review_publication`."""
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
        )
        self.workflow.save_checkpoint()
        assert self.workflow.checker_pool is not None
        review, stopped_by_checker = await self.workflow.checker_pool.review_publication(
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
            if review.get("invalidate_measurements") and not is_baseline:
                pool.invalidate_measurements(exploration_item_id, reason)
                reclaim_retired_workspaces(
                    pool,
                    self.workflow.workspaces_directory,
                    shared_cache=self.workflow.shared_cache,
                )
            heading = (
                "Baseline #0 publication rejected — revise #0"
                if is_baseline
                else "Publication / finish rejected — continue current node"
            )
            pool.append_record(exploration_item_id, f"\n**{heading}:** {reason}\n")
            return ("rejected", reason)

        made_progress = review["made_progress"]
        label = "Published mature" if publish else ("Progress" if made_progress else "No new progress")
        stop_reason: str | None = None
        if is_baseline:
            pool.append_record(BASELINE_ID, f"\n**{label}:** {reason}\n")
            pool.update(BASELINE_ID, status="mature")
            settle_baseline(self, exclude=explorer)
        else:
            streak = (
                0
                if (publish or made_progress)
                else unpromoted_continuation_streak(pool, exploration_item_id)
            )
            stop_reason = (
                f"{streak} consecutive continuation rounds without progress"
                if (
                    not is_finish
                    and not publish
                    and next_round.required_parent_exploration_id is not None
                    and streak >= self.workflow.config.max_rounds_without_progress
                )
                else None
            )
            pool.update(
                exploration_item_id,
                record_entry=f"\n**{label}:** {reason}\n",
                status="mature" if publish else "retired",
                branch_stop_reason=stop_reason,
            )
            slot.rounds_without_progress = 0 if (publish or made_progress or stop_reason) else streak
            self.record_settlement_telemetry()
            if publish and not stopped_by_checker and not self.workflow.task.should_stop:
                broadcast_mature_node_notice(self, exploration_item_id, exclude_explorer=explorer)
        self.release_node_conversations(exploration_item_id)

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
            if (is_baseline or stop_reason or next_round.required_parent_exploration_id is None)
            else next_round
        )
        slot.begin_round(resolved_next)
        self.workflow.save_checkpoint()
        return resolved_next

    def record_settlement_telemetry(self) -> None:
        """Trigger the initial first-wave audit once, then honor Watchdog's own settled-node schedule."""
        self.settled_candidates_total += 1
        self.settled_since_watchdog += 1

        if (
            not self.startup_audit_requested
            and self.baseline_settled
            and self.settled_candidates_total >= self.EARLY_STARTUP_AUDIT_CANDIDATES
        ):
            self.startup_audit_requested = True
            self.settled_since_watchdog = 0
            self.workflow.request_watchdog_review(
                f"Early first-wave check ({self.settled_candidates_total} settled candidate nodes): "
                "verify live physical hardware vs experiment_resources.units vs Experimenter quota, "
                "benchmark protocol fidelity, initial research/code depth, and schedule your next wakeup."
            )
            return

        target = self.workflow.watchdog_wake_settled_target
        if target is not None and self.settled_since_watchdog >= target:
            self.workflow.watchdog_wake_settled_target = None
            self.settled_since_watchdog = 0
            self.workflow.request_watchdog_review(
                f"Watchdog-scheduled condition reached ({target} newly settled candidate node(s))."
            )

    async def ensure_candidate_workspace_provisioned(self, exploration_item_id: str) -> None:
        """Populate an empty candidate `code_workspace_path` from its primary parent checkout."""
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
            return

        queue: deque[str] = deque(item.parent_exploration_ids or [BASELINE_ID])
        visited: set[str] = set()
        source_checkout: Path | None = None
        while queue:
            pid = queue.popleft()
            if pid in visited:
                continue
            visited.add(pid)
            try:
                parent_item = pool.get(pid)
            except FileNotFoundError:
                continue
            if parent_item.code_workspace_path:
                cand = Path(parent_item.code_workspace_path)
                if (
                    cand.is_dir()
                    and not cand.is_symlink()
                    and not same_directory(cand.resolve(), resolved_dest)
                    and any(cand.iterdir())
                ):
                    source_checkout = cand.resolve()
                    break
            for anc_id in parent_item.parent_exploration_ids:
                if anc_id not in visited:
                    queue.append(anc_id)
        if source_checkout is None and BASELINE_ID not in visited:
            with suppress(FileNotFoundError):
                base_item = pool.get(BASELINE_ID)
                if base_item.code_workspace_path:
                    cand = Path(base_item.code_workspace_path)
                    if cand.is_dir() and not cand.is_symlink() and any(cand.iterdir()):
                        source_checkout = cand.resolve()
        if source_checkout is None:
            return
        await asyncio.to_thread(provision_workspace_checkout, source_checkout, resolved_dest)

    # ------------------------------------------------------------------
    # `explorers` pool sizing, backpressure, concurrency gates, and recovery
    # ------------------------------------------------------------------

    def can_start_new_direction(self, *, already_selected: bool = False) -> bool:
        """Apply async queue backpressure once one full next wave is pre-staged or endgame drains."""
        exp_subflow = getattr(self.workflow, "experiments", None)
        if exp_subflow is None:
            return True
        waiting = len(exp_subflow.unassigned_waiting_ids)
        remaining = self.workflow.task.remaining_time_seconds
        if remaining is not None:
            if (
                (waiting > 0 or bool(exp_subflow.entries))
                and exp_subflow.estimated_new_run_completion_seconds() >= remaining * 0.85
            ):
                # When active + queued hardware work already fills >= 85% of the remaining time budget,
                # avoid spending tokens opening new branches that cannot drain before deadline.
                return False
            if not already_selected and not self.has_pending_implementations():
                est_branch = exp_subflow.estimated_new_branch_valid_seconds()
                if est_branch is not None and est_branch >= remaining * 0.9:
                    has_live_execution = (
                        bool(exp_subflow.entries)
                        or bool(self.ready_to_conclude)
                        or any(
                            not s.dormant
                            and s.idle_search_state is None
                            and not s.waiting_on_backpressure
                            and s.item_id is not None
                            for s in self.slots.values()
                        )
                    )
                    if has_live_execution:
                        return False
        if waiting == 0:
            return True
        quota = self.explorer_pool_quota()
        eff_explorers = 8 if quota == "unlimited" else max(1, int(quota))
        eff_units = max(1, len(exp_subflow.resource_units))
        max_backlog = max(eff_explorers, eff_units)
        return waiting < max_backlog

    async def reconcile_explorer_pool(
        self,
        quota: Quota,
        tasks: asyncio.TaskGroup,
    ) -> None:
        """Wake idle slots on ready conclusions/frontier changes, park surplus, and scale up to `quota`."""
        if self.workflow.checker_pool is not None:
            await self.workflow.checker_pool.reconcile_idle_members()
        changed = False
        active_slots = [s for s in self.slots.values() if not s.dormant]

        # Stage 1: Park surplus idle slots dormant (preferring over-quota model allocations first)
        # and swap out idle slots whose model allocation was rebalanced to 0 before waking queues.
        if quota != "unlimited" and len(active_slots) > quota:
            park_order = [
                *[s for s in reversed(active_slots) if not self.can_reuse_slot(s)],
                *[s for s in reversed(active_slots) if self.can_reuse_slot(s)],
            ]
            for slot in park_order:
                if len(active_slots) <= quota:
                    break
                if slot.idle_search_state is None and not slot.waiting_on_backpressure:
                    continue
                if slot.driver_task is not None and not slot.driver_task.done():
                    continue
                await self.park_slot_dormant(slot)
                active_slots.remove(slot)
                changed = True

        for slot in tuple(active_slots):
            if (
                (slot.idle_search_state is not None or slot.waiting_on_backpressure)
                and (slot.driver_task is None or slot.driver_task.done())
                and not self.can_reuse_slot(slot)
            ):
                await self.discard_slot_member(slot)
                if slot.idle_search_state is not None:
                    slot.idle_search_state = None
                changed = True

        if self.wake_idle_search_slots():
            changed = True

        # Stage 2: Launch `run_slot` for ready non-dormant slots.
        ready_existing = sorted(
            (
                s
                for s in active_slots
                if s.idle_search_state is None
                and not s.waiting_on_backpressure
                and (s.driver_task is None or s.driver_task.done())
            ),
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

        # Stage 3: Wake dormant slots first, then open new `explorer-k` members in `explorers`.
        conclude_ready_count = sum(
            1 for cid in self.ready_to_conclude if self.can_conclude_item(cid)
        )
        has_conclusions = conclude_ready_count > 0
        unclaimed_conclusions = self.unclaimed_ready_conclusions(conclude_ready_count)
        can_open = self.can_start_new_direction()
        has_fast_fixes = self.has_fast_fix_implementations()
        fast_fix_count = len(self.pending_implementation_feedback) if has_fast_fixes else 0
        has_pending_implementations = self.has_pending_implementations()
        has_pending_continuations = self.has_continuation_parents()
        search_open = (
            (has_conclusions if can_open else unclaimed_conclusions > 0)
            or has_fast_fixes
            or (
                can_open
                and (
                    has_pending_implementations
                    or has_pending_continuations
                    or bool(self.requested_directions)
                    or not self.has_idle_search_slots()
                )
            )
        )
        if not search_open or self.workflow.task.should_stop or quota == 0:
            if changed:
                self.workflow.save_checkpoint()
            return

        priority2_demand = (
            len(self.pending_implementation_items)
            + len(self.pending_continuation_parents)
            + len(self.requested_directions)
            if can_open
            else fast_fix_count
        )
        target_count = (
            max(
                1,
                len(active_slots)
                + (conclude_ready_count if can_open else unclaimed_conclusions)
                + priority2_demand,
            )
            if quota == "unlimited"
            else quota
        )
        if not self.baseline_settled and self.has_active_baseline():
            # Stage: Progressive cold-start ramp — while baseline `#0` is still measuring and zero
            # baseline metrics exist yet, cap unconstrained parallel branches to a small scout wave
            # (`COLD_START_SCOUT_EXPLORERS`) so remaining slots scale up once `#0` numbers settle.
            cold_floor = max(
                self.COLD_START_SCOUT_EXPLORERS,
                conclude_ready_count + priority2_demand,
            )
            target_count = min(target_count, cold_floor)
        waiting_authors = self.waiting_author_names()
        dormant_candidates = sorted(
            (s for s in self.slots.values() if s.dormant),
            key=lambda s: (
                0 if s.explorer_name in waiting_authors else 1,
                explorer_sort_key(s.explorer_name),
            ),
        )
        unclaimed_implementations = (
            len(self.pending_implementation_items) if can_open else fast_fix_count
        )
        while len(active_slots) < target_count and not self.workflow.task.should_stop:
            if not can_open:
                if unclaimed_conclusions <= 0 and unclaimed_implementations <= 0:
                    break
            elif (
                not has_conclusions
                and not self.has_pending_implementations()
                and not self.has_continuation_parents()
                and not self.requested_directions
                and self.has_idle_search_slots()
            ):
                break
            if dormant_candidates:
                slot = dormant_candidates.pop(0)
                slot.dormant = False
                if slot.explorer is not None and not self.can_reuse_slot(slot):
                    await self.discard_slot_member(slot)
            else:
                slot = await self.allocate_new_slot()
                if slot is None:
                    break
            if not can_open:
                if unclaimed_conclusions > 0:
                    unclaimed_conclusions -= 1
                elif unclaimed_implementations > 0:
                    unclaimed_implementations -= 1
                assignment = NewExplorationRound()
            elif unclaimed_conclusions > 0:
                unclaimed_conclusions = max(0, unclaimed_conclusions - 1)
                assignment = NewExplorationRound()
            elif unclaimed_implementations > 0:
                unclaimed_implementations -= 1
                assignment = NewExplorationRound()
            else:
                assignment = self.claim_next_round_assignment(
                    ignore_pending_implementations=True,
                )
            slot.begin_round(assignment)
            slot.driver_task = tasks.create_task(self.run_slot(slot))
            slot.driver_task.add_done_callback(lambda done_task: self.wake_dispatcher())
            active_slots.append(slot)
            changed = True

        if changed:
            self.workflow.save_checkpoint()

    def slot(self, explorer_name: str) -> ExplorerSlot:
        """Return or create the `ExplorerSlot` tracking `explorer_name`."""
        existing = self.slots.get(explorer_name)
        if existing is None:
            existing = ExplorerSlot(explorer_name=explorer_name)
            self.slots[explorer_name] = existing
        return existing

    async def ensure_initial_slot(self) -> ExplorerSlot | None:
        """Return or spawn the initial `explorer-1` slot in `explorers` for baseline setup."""
        ordered = sorted(self.slots.values(), key=lambda s: explorer_sort_key(s.explorer_name))
        if ordered:
            slot = ordered[0]
            if await self.ensure_slot_explorer(slot) is None:
                return None
            return slot
        return await self.allocate_new_slot()

    async def allocate_new_slot(self) -> ExplorerSlot | None:
        """Spawn a new `ExplorerAgent` inside `explorers` and bind its `ExplorerSlot`."""
        if self.workflow.task.should_stop:
            return None
        group = self.ensure_workgroup()
        explorer = await self.workflow.agent_scheduler.create_agent(
            agent_class=ExplorerAgent,
            workgroup=group,
            workflow=self.workflow,
            workspace_id=self.workspace_id,
            is_entry_agent=False,
        )
        slot = self.slot(explorer.agent_name)
        slot.explorer = explorer
        self.workflow.save_checkpoint()
        return slot

    async def ensure_slot_explorer(self, slot: ExplorerSlot) -> ExplorerAgent | None:
        """Reactivate or spawn `slot.explorer_name` inside `explorers`."""
        if self.workflow.task.should_stop:
            return None
        group = self.ensure_workgroup()
        existing = slot.explorer or group.agents.get(slot.explorer_name)
        if isinstance(existing, ExplorerAgent):
            slot.explorer = existing
            if existing.state == AgentState.FAILED:
                await self.discard_slot_member(slot)
            elif existing.state == AgentState.RETIRED:
                if not await self.workflow.agent_scheduler.reactivate_agent(existing):
                    await self.discard_slot_member(slot)
                else:
                    if self.baseline_initialized and not self.workflow.has_target_profile():
                        await self.ensure_target_profile(existing)
                    return existing
            else:
                if self.baseline_initialized and not self.workflow.has_target_profile():
                    await self.ensure_target_profile(existing)
                return existing

        spawned = await self.workflow.agent_scheduler.create_agent(
            agent_class=ExplorerAgent,
            workgroup=group,
            workflow=self.workflow,
            workspace_id=self.workspace_id,
            is_entry_agent=False,
            saved_agent_name=slot.explorer_name,
        )
        slot.explorer = spawned
        slot.explorer_name = spawned.agent_name
        self.slots[spawned.agent_name] = slot
        self.workflow.save_checkpoint()
        if self.baseline_initialized and not self.workflow.has_target_profile():
            await self.ensure_target_profile(spawned)
        return None if self.workflow.task.should_stop else spawned

    def can_reuse_slot(self, slot: ExplorerSlot) -> bool:
        """Return whether `slot.explorer` fits within current `Explorer` model quotas."""
        member = slot.explorer
        if member is None:
            return True
        return self.workflow.agent_scheduler.select_agent_to_retire([member]) is None

    async def replace_reconfigured_slot_member(self, slot: ExplorerSlot) -> None:
        """Discard `slot.explorer` if failed, model-exhausted, or over slot quota before a round."""
        member = slot.explorer
        if member is None:
            return
        if member.state == AgentState.FAILED or not self.can_reuse_slot(slot):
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
    async def llm_step_gate(self, slot: ExplorerSlot) -> AsyncIterator[None]:
        """Bound concurrent Explorer LLM turns to `explorer_pool_quota()` across mid-round resizes."""
        scheduler = self.workflow.agent_scheduler
        while not self.workflow.task.should_stop:
            state_changed = self.state_changed
            quota_changed = scheduler.quota_changed
            quota = self.explorer_pool_quota()
            active_llm = sum(1 for s in self.slots.values() if s.active_llm_step)
            if quota == "unlimited" or (
                quota > 0 and (active_llm < quota or slot.item_id == BASELINE_ID)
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
        """Return True at a round boundary when active non-dormant slots exceed shrunk `quota`."""
        quota = self.explorer_pool_quota()
        if quota == "unlimited" or slot.item_id == BASELINE_ID:
            return False
        active_slots = [s for s in self.slots.values() if not s.dormant]
        if len(active_slots) <= quota:
            return False
        if not self.can_reuse_slot(slot):
            return True
        within_model_quota = sum(1 for s in active_slots if self.can_reuse_slot(s))
        return within_model_quota > quota

    async def park_slot_dormant(self, slot: ExplorerSlot) -> None:
        """Park `slot` into `dormant` state, keeping its terminal pane open."""
        self.stash_round_assignment(slot)
        slot.idle_search_state = None
        slot.waiting_on_backpressure = False
        slot.round_started_at = None
        slot.dormant = True
        slot.begin_round(NewExplorationRound())
        if (
            slot.explorer is not None
            and slot.explorer.state not in (AgentState.RETIRED, AgentState.FAILED)
        ):
            await slot.explorer.park_in_place()
        self.workflow.save_checkpoint()

    async def wait_transient_recovery(
        self,
        slot: ExplorerSlot,
        error: AgentTransientTurnError,
    ) -> bool:
        """Cool down `slot` while siblings remain active, returning True to retry or False to stop."""
        if not self.has_unpaused_live_progress(exclude=slot):
            return False
        if slot.transient_recoveries >= self.workflow.config.max_attempts:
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
        slot.paused_retry_at = deadline
        logger.warning(
            "{} paused after transient errors; scheduling recovery {}/{} in {:.0f}s while siblings continue: {}",
            slot.explorer_name,
            slot.transient_recoveries,
            self.workflow.config.max_attempts,
            self.PAUSED_SLOT_COOLDOWN_SECONDS,
            error,
        )
        while not self.workflow.task.should_stop:
            state_changed = self.state_changed
            quota_changed = self.workflow.agent_scheduler.quota_changed
            if not self.has_unpaused_live_progress(exclude=slot):
                slot.paused_retry_at = None
                return False
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                slot.clear_pause()
                return True
            await self.wait_for_signal(state_changed, quota_changed, timeout=remaining)
        slot.paused_retry_at = None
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
            await scheduler.report_quota_exhausted(item.agent)
            for item in quota_errors
            if item.agent is not None
        ]
        if recovered and all(recovered) and scheduler.has_healthy_quota(
            self.workflow.exploration_roles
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

    # ------------------------------------------------------------------
    # Frontier wakeups, direction requests, and checkpoint persistence
    # ------------------------------------------------------------------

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

    def unclaimed_ready_conclusions(self, conclude_ready_count: int) -> int:
        """Return ready conclusions exceeding free non-parked slots poised at `select_direction`."""
        free_selecting = sum(
            1
            for s in self.slots.values()
            if not s.dormant
            and s.stage == "select_direction"
            and s.item_id is None
            and s.direction_feedback is None
            and not s.proposing_direction
            and s.idle_search_state is None
            and not s.waiting_on_backpressure
            and s.paused_error is None
        )
        return max(0, conclude_ready_count - free_selecting)

    def wake_idle_search_slots(self) -> bool:
        """Wake parked slots when `ready_to_conclude`, frontier state, backpressure, or directions change."""
        woke_any = False
        conclude_ready_count = sum(
            1 for cid in self.ready_to_conclude if self.can_conclude_item(cid)
        )
        has_conclusions = conclude_ready_count > 0
        unclaimed_conclusions = self.unclaimed_ready_conclusions(conclude_ready_count)
        can_open = self.can_start_new_direction()
        has_fast_fixes = self.has_fast_fix_implementations()
        fast_fix_count = len(self.pending_implementation_feedback) if has_fast_fixes else 0
        unclaimed_implementations = (
            len(self.pending_implementation_items)
            if (can_open and self.has_pending_implementations())
            else fast_fix_count
        )
        current = self.current_search_state()
        waiting_authors = self.waiting_author_names()
        ordered_slots = sorted(
            self.slots.values(),
            key=lambda s: (
                0 if s.explorer_name in waiting_authors else 1,
                explorer_sort_key(s.explorer_name),
            ),
        )

        for slot in ordered_slots:
            can_wake_for_conclude = has_conclusions if can_open else unclaimed_conclusions > 0
            can_wake_for_fast_fix = has_fast_fixes and (can_open or unclaimed_implementations > 0)
            if slot.waiting_on_backpressure and (
                can_wake_for_conclude or can_wake_for_fast_fix or can_open
            ):
                slot.waiting_on_backpressure = False
                if not can_open:
                    if unclaimed_conclusions > 0:
                        unclaimed_conclusions -= 1
                    elif unclaimed_implementations > 0:
                        unclaimed_implementations -= 1
                    slot.begin_round(NewExplorationRound())
                elif unclaimed_conclusions > 0:
                    unclaimed_conclusions = max(0, unclaimed_conclusions - 1)
                    slot.begin_round(NewExplorationRound())
                elif unclaimed_implementations > 0:
                    unclaimed_implementations -= 1
                    slot.begin_round(NewExplorationRound())
                else:
                    slot.begin_round(
                        self.claim_next_round_assignment(
                            ignore_pending_implementations=True,
                        )
                    )
                woke_any = True
                continue
            if slot.idle_search_state is not None and (
                can_wake_for_conclude
                or can_wake_for_fast_fix
                or (
                    can_open
                    and (
                        self.has_pending_implementations()
                        or self.has_claimable_round_assignment()
                        or slot.idle_search_state != current
                    )
                )
            ):
                slot.idle_search_state = None
                if not can_open:
                    if unclaimed_conclusions > 0:
                        unclaimed_conclusions -= 1
                    elif unclaimed_implementations > 0:
                        unclaimed_implementations -= 1
                    slot.begin_round(NewExplorationRound())
                elif unclaimed_conclusions > 0:
                    unclaimed_conclusions = max(0, unclaimed_conclusions - 1)
                    slot.begin_round(NewExplorationRound())
                elif unclaimed_implementations > 0:
                    unclaimed_implementations -= 1
                    slot.begin_round(NewExplorationRound())
                else:
                    slot.begin_round(
                        self.claim_next_round_assignment(
                            ignore_pending_implementations=True,
                        )
                    )
                woke_any = True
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
        """Hold candidate conclusions with `adoptable_conditions` until `#0` settles."""
        scheduler = self.workflow.agent_scheduler
        while not self.workflow.task.should_stop:
            state_changed = self.state_changed
            quota_changed = scheduler.quota_changed
            if self.can_conclude_item(exploration_item_id):
                break
            await self.wait_for_signal(state_changed, quota_changed)

    def can_conclude_item(self, exploration_item_id: str) -> bool:
        """Return False only when a candidate with valid metrics reaches conclusion before `#0` settles."""
        if self.baseline_settled or exploration_item_id == BASELINE_ID:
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

    def restore_from_checkpoint(self, checkpoint: DefaultWorkflowCheckpoint) -> None:
        """Restore `explorers` pool slots, async experiments, and `ready_to_conclude` on resume."""
        self.slots.clear()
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

        # Re-attach any `queued_for_experiment` or `experimenting` items into `in_flight_experiments`.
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
            item = items_by_id.get(cp.item_id) if cp.item_id is not None else None
            if cp.item_id is not None and item is None:
                cp.stage = "select_direction"
                cp.item_id = None
                cp.needs_entry_reset = False
            elif cp.item_id is not None and item is not None:
                if item.status in ("mature", "retired") and cp.stage != "review_publication" or item.status in ("queued_for_experiment", "experimenting"):
                    cp.stage = "select_direction"
                    cp.item_id = None
                    cp.direction_feedback = None
                    cp.needs_entry_reset = False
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
                    cp.completed_stages = len(item.prior_stage_durations)
            reconciled_slots.append(cp)

        # Ensure any remaining `exploring` items are in `ready_to_conclude`, bound to a slot, or deferred.
        self.ready_to_conclude = deque(
            cid
            for cid in self.ready_to_conclude
            if cid in items_by_id
            and cid not in claimed_items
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
            and items_by_id[cid].status in ("exploring", "approved", "pending_confirmation")
            and items_by_id[cid].experiment_result is None
        )
        known_names = {cp.explorer_name for cp in reconciled_slots}
        rebound_slot_names: set[str] = set()
        for item_id, item in items_by_id.items():
            if (
                item_id in claimed_items
                or item_id in self.in_flight_experiments
                or item_id in self.ready_to_conclude
                or item_id in self.pending_implementation_items
                or item.status not in ("exploring", "approved", "pending_confirmation")
            ):
                continue
            if item.experiment_result is not None and not item.cleanup_pending:
                self.enqueue_ready_conclusion(item_id)
                continue
            free_cp = next(
                (cp for cp in reconciled_slots if cp.item_id is None and not cp.dormant),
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
                rebound_slot_names.add(free_cp.explorer_name)
            else:
                self.workflow.agent_scheduler.agent_name_counters["explorer"] += 1
                new_name = f"explorer-{self.workflow.agent_scheduler.agent_name_counters['explorer']}"
                while new_name in known_names:
                    self.workflow.agent_scheduler.agent_name_counters["explorer"] += 1
                    new_name = (
                        f"explorer-{self.workflow.agent_scheduler.agent_name_counters['explorer']}"
                    )
                known_names.add(new_name)
                rebound_slot_names.add(new_name)
                reconciled_slots.append(
                    ExplorerSlotCheckpoint(
                        explorer_name=new_name,
                        stage="implement",
                        item_id=item_id,
                    )
                )

        reconciled_slots.sort(key=lambda entry: explorer_sort_key(entry.explorer_name))
        group = self.ensure_workgroup()
        for cp in reconciled_slots:
            if cp.explorer_name not in group.saved_member_names:
                group.saved_member_names.append(cp.explorer_name)
        search_state_now = self.current_search_state()
        for cp in reconciled_slots:
            slot = ExplorerSlot(explorer_name=cp.explorer_name)
            slot.apply_checkpoint(cp)
            slot.needs_entry_reset = cp.needs_entry_reset or (
                cp.explorer_name in rebound_slot_names
            )
            if cp.dormant:
                self.stash_round_assignment(slot)
                slot.dormant = True
            elif (
                cp.idle_search
                and not self.ready_to_conclude
                and not self.pending_implementation_items
                and not self.pending_continuation_parents
                and not self.requested_directions
            ):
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

    def snapshot_pending_implementations(self) -> list[str]:
        """Return deferred `pending_implementation_items` IDs for `checkpoint.json`."""
        return [cid for cid in self.pending_implementation_items if self.can_implement_deferred_item(cid)]

    def snapshot_pending_implementation_feedback(self) -> dict[str, str]:
        """Return feedback entries for valid `pending_implementation_items` for `checkpoint.json`."""
        valid = set(self.snapshot_pending_implementations())
        return {cid: fb for cid, fb in self.pending_implementation_feedback.items() if cid in valid}

    def clear_group_states(self) -> None:
        """Clear persistent slot and conclusion queues when the session finalizes completely."""
        with suppress(OSError, RuntimeError):
            for item in self.workflow.exploration_pool.list():
                if item.exploration_id is not None:
                    self.release_node_conversations(item.exploration_id)
        self.slots.clear()
        self.ready_to_conclude.clear()
        self.pending_implementation_items.clear()
        self.pending_implementation_feedback.clear()
        self.pending_continuation_parents.clear()
        self.requested_directions.clear()

    # ------------------------------------------------------------------
    # Slot queries, workspace cleanup, and target-profile bootstrap
    # ------------------------------------------------------------------

    def selecting_peer_names(self, *, exclude: ExplorerAgent) -> list[str]:
        """Return sorted `explorer-k` names actively in `select_direction`, excluding `exclude`."""
        return sorted(
            slot.explorer_name
            for slot in self.slots.values()
            if slot.explorer is not exclude
            and not slot.dormant
            and slot.idle_search_state is None
            and not slot.waiting_on_backpressure
            and slot.stage == "select_direction"
        )

    def active_concluders_count(self) -> int:
        """Return the number of `Explorer`s actively inside `conclude_exploration` right now."""
        return sum(1 for slot in self.slots.values() if slot.concluding_item)

    def has_idle_search_slots(self) -> bool:
        """Return True when at least one managed slot is parked awaiting frontier changes."""
        return any(s.idle_search_state is not None for s in self.slots.values())

    def paused_errors(self) -> list[AgentTransientTurnError]:
        """Return active `AgentTransientTurnError`s held by paused slots."""
        return [s.paused_error for s in self.slots.values() if s.paused_error is not None]

    def has_unpaused_live_progress(self, *, exclude: ExplorerSlot | None = None) -> bool:
        """Return True while in-flight experiments, conclusions, directions, or sibling slots can advance."""
        if (
            self.in_flight_experiments
            or self.ready_to_conclude
            or self.has_pending_implementations()
            or self.has_continuation_parents()
            or self.requested_directions
        ):
            return True
        return any(
            slot is not exclude
            and not slot.dormant
            and slot.idle_search_state is None
            and slot.paused_error is None
            for slot in self.slots.values()
        )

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

    def current_search_state(self) -> SearchState:
        """Return `(task_revision_number, settled_items)` visible to unconstrained direction search."""
        revision = self.workflow.task.current_task
        revision_number = revision.revision_number if revision is not None else 0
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
        return (revision_number, settled)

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

    def active_continuation_parent_ids(self) -> set[str]:
        """Return `required_parent_exploration_id`s held by active slots or deferred on conclusion drain."""
        active = {
            slot.required_parent_exploration_id
            for slot in self.slots.values()
            if not slot.dormant
            and slot.idle_search_state is None
            and slot.required_parent_exploration_id is not None
        }
        active.update(self.pending_continuation_parents)
        return active

    def retire_pending_direction(self, exploration_item_id: str, reason: str) -> None:
        """Retire an unstarted proposal and remove any empty checkout directory it reserved."""
        exploration_pool = self.workflow.exploration_pool
        item = exploration_pool.get(exploration_item_id)
        if item.status in ("pending_confirmation", "exploring") and item.experiment_result is None:
            exploration_pool.update(
                exploration_item_id,
                status="retired",
                code_workspace_path=None,
                branch_stop_reason=reason,
                record_entry=f"\n**Direction stopped:** {reason}\n",
            )
            release_empty_checkout(item.code_workspace_path, self.workflow.workspaces_directory)
        self.release_node_conversations(exploration_item_id)

    def finalize_aborted_item(
        self,
        slot: ExplorerSlot,
        exploration_item_id: str,
        reason: str,
    ) -> None:
        """Finalize `exploration_item_id` (`mature` for `#0`, `retired` otherwise) and reset counters."""
        status = "mature" if exploration_item_id == BASELINE_ID else "retired"
        self.workflow.exploration_pool.update(
            exploration_item_id,
            status=status,
            branch_stop_reason=reason,
        )
        self.release_node_conversations(exploration_item_id)
        if exploration_item_id == BASELINE_ID:
            self.mark_baseline_settled()
        slot.finish_review_attempts = 0

    async def ensure_target_profile(self, explorer: ExplorerAgent) -> None:
        """Generate `shared/target_profile.md` once when absent, skipping immediately if persisted."""
        if (
            self.workflow.task.should_stop
            or self.workflow.has_target_profile()
            or self.target_profile_attempted
        ):
            return
        async with self.target_profile_lock:
            if (
                self.workflow.task.should_stop
                or self.workflow.has_target_profile()
                or self.target_profile_attempted
            ):
                return
            await explorer.study_framework(self.workflow.task.current_revision_file)
            self.target_profile_attempted = True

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
        while self.explorer_pool_quota() == 0 and not self.workflow.task.should_stop:
            await scheduler.quota_changed.wait()

    def publish_explorer_slots(self) -> None:
        """Write active `Explorer` pool occupancy and quota into `ExplorationPool.session_progress`."""
        if self.workflow.task.current_task is None:
            return
        scheduler = self.workflow.agent_scheduler
        explorers = [
            agent for agent in scheduler.active_agents if isinstance(agent, ExplorerAgent)
        ]
        self.workflow.exploration_pool.set_explorer_slots(
            len(explorers), self.explorer_pool_quota()
        )
        self.wake_dispatcher()


def unpromoted_continuation_streak(
    pool: ExplorationPool,
    exploration_item_id: str,
) -> int:
    """Count consecutive unpromoted non-leader nodes along `exploration_item_id`'s single-parent chain."""
    items_by_id = {
        it.exploration_id: it for it in pool.list() if it.exploration_id is not None
    }
    leader_ids = frontier_leader_exploration_ids(pool)
    if exploration_item_id in leader_ids:
        return 0
    streak = 1
    visited = {exploration_item_id}
    current = items_by_id.get(exploration_item_id)
    while current is not None and len(current.parent_exploration_ids) == 1:
        parent_id = current.parent_exploration_ids[0]
        if parent_id in visited or parent_id == BASELINE_ID or parent_id in leader_ids:
            break
        visited.add(parent_id)
        parent = items_by_id.get(parent_id)
        if parent is None or parent.status != "retired":
            break
        streak += 1
        current = parent
    return streak


def explorer_sort_key(explorer_name: str) -> tuple[int, int | str]:
    """Order `explorer-1..N` numerically ahead of custom explorer names."""
    if match := re.fullmatch(r"explorer-(\d+)", explorer_name):
        return (0, int(match[1]))
    return (1, explorer_name)

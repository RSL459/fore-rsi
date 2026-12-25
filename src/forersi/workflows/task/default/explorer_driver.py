# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Table-driven `EXPLORER_STATE_GRAPH` slot executor, dynamic elastic scaling, and Option-A respawn."""

from __future__ import annotations

import asyncio
import hashlib
import subprocess
from collections import Counter
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name, find_saved_member_harnesses
from forersi.config import WorkflowConfig
from forersi.reporting import (
    BASELINE_ID,
    comparable_groups,
    comparison_baseline,
    comparison_key,
    evaluate_landmark_gaps,
    format_improvement_percent,
    format_landmark_number,
    group_measurements,
    improvement_percent,
    relative_improvement_percent,
    resolve_parent_metric_anchors,
)
from forersi.reporting.frontier_lineage import rank_mature_frontier_nodes
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import format_human_catalog_summary, merge_prompts
from forersi.workflow_runtimes.agent_scheduler import ModelSettings, infer_model_family
from forersi.workflow_runtimes.base_agent import AgentState
from forersi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
)
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationPool,
    compute_settled_since_primary_advance,
    count_trailing_closed_door_candidates,
    format_synthesis_cadence_summary,
    is_zero_hardware_local_retirement,
    item_settlement_order_key,
    measure_self_retire_escalation,
)
from forersi.workflow_runtimes.knowledge_base import validate_knowledge_tree
from forersi.workflow_runtimes.member_state_snapshot import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.pool_handoff import (
    extract_recent_decision_ledger_lines,
    extract_recent_retired_ledger_entries,
)
from forersi.workflow_runtimes.session_monitor import (
    count_settled_candidates_behind_external_reference,
    read_active_explorer_slot_count,
)
from forersi.workflow_runtimes.shared_docs import (
    extract_session_untested_leads,
    probe_network_reachability,
)
from forersi.workflow_runtimes.task_pool_workflow import (
    append_decision_ledger_entry,
    decision_ledger_file_path,
    operator_intent_digest,
    operator_intent_file_path,
)
from forersi.workflow_runtimes.task_state import (
    DEFAULT_IMPASSE_RESTUDY_STREAK,
    TaskStop,
    read_reference_landmarks,
    record_checker_falsified_landmarks,
)
from forersi.workflow_runtimes.turn1_briefing import (
    DeadEndAutopsy,
    KickDirective,
    Turn1Briefing,
    VerifiedFact,
    check_boundary_rotation_due,
    clear_pending_turn1_briefing,
    rebind_pending_turn1_briefing,
    retire_agent_onto_successor_seat,
    write_pending_turn1_briefing,
)
from forersi.workflow_runtimes.turn_errors import (
    AgentKickedTurnError,
    AgentQuotaExhaustedError,
    AgentTransientTurnError,
    is_closed_runtime_turn_race,
)
from forersi.workflow_runtimes.working_register import (
    append_working_register_reminder,
    should_replenish_full_principles,
)
from forersi.workflow_runtimes.workspace_change_ledger import collect_workspace_numstat_lines
from forersi.workflow_runtimes.workspace_patches import archive_retired_workspace
from forersi.workflows.principles import resolve_principle_paths
from forersi.workflows.sidecar.checker.checker import (
    KnowledgeNoteProposal,
    PublicationCandidateSpec,
)

from .checkpoint import EXPLORERS_WORKGROUP_NAME, ExplorerSlotCheckpoint
from .state_machine import (
    EXPLORER_STATE_GRAPH,
    ExplorerSlot,
    ExplorerStep,
    compute_desired_active_explorers,
)
from .tools import ExplorerAgent

if TYPE_CHECKING:
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "ExplorerPoolDriver",
    "commit_approved_knowledge_note",
]

ARTIFACTS_DIR_NAME = "artifacts"
IMPASSE_RESTUDY_STREAK = DEFAULT_IMPASSE_RESTUDY_STREAK
_FOUNDATION_STUDY_MODES: frozenset[str] = frozenset(
    {
        "cold_start",
        "calibrate_baseline",
        "refresh_reference_ceiling",
    }
)


class ExplorerPoolDriver:
    """Single owner of `ExplorerSlot` instances, dynamic slot scaling, and `EXPLORER_STATE_GRAPH` turns."""

    def __init__(self, workflow: TaskDefaultWorkflow) -> None:
        self.workflow = workflow
        self.slots: list[ExplorerSlot] = []
        self._slot_wake = asyncio.Event()
        self.primary_study_owner_slot: int | None = None
        self.baseline_claim_owner_slot: int | None = None
        self.last_all_parked_restudy_pool_count: int = -1
        self.has_published_blocker: bool = False
        self._slot_tasks: dict[int, asyncio.Task[None]] = {}
        self._slot_locks: dict[int, asyncio.Lock] = {}

    def _slot_lock(self, slot_index: int) -> asyncio.Lock:
        """Return the per-slot agent lifecycle lock so one waiting slot never blocks peer retirements."""
        return self._slot_locks.setdefault(slot_index, asyncio.Lock())

    async def run_slot_loop(self, slot: ExplorerSlot, workspace_id: str) -> None:
        """Drive `slot` across `EXPLORER_STATE_GRAPH` with elastic zero-token sleep and clean kick resets.

        Called by `TaskDefaultWorkflow.run_workflow` as one background coroutine per `ExplorerSlot`.
        Persists `checkpoint.json` on every validated `EXPLORER_STATE_GRAPH` step transition, retires
        poisoned in-flight nodes on `AgentKickedTurnError`, and fails over onto backup quota on
        `AgentQuotaExhaustedError`.

        Slot step loop:
            claim_foundation_state_if_needed() + desired_active_slots()
                +-- [removed model family on non-AWAIT_EXPERIMENT node] --> deterministic host retirement
                +-- [above desired cap / awaiting single-writer / yielding / parked] --> 0-token event wait
                +-- [AWAIT_EXPERIMENT] --> wait_until_measured() --> CONCLUDE | IMPLEMENT (bounced) | SELECT
                +-- [BLIND_CHECK] --> Checker review --> mature | 1-shot prose fix | Option-A kick respawn
                +-> render_slot_step_prompt() --> agent.request_submission() --> validate_transition()
        """
        draft_dir = self.workflow.workflow_runtime_directory / "drafts" / f"slot-{slot.slot_index}"
        draft_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        record_draft = draft_dir / "record_draft.md"
        spec_draft = draft_dir / "spec_draft.md"

        while not self.workflow.should_stop_execution():
            if slot not in self.slots:
                return
            # Capture the wake event before any await (including sidebar pane sync on sleep).
            wake = self._slot_wake
            locked_family = self._locked_slot_model_family(slot)
            if (
                slot.active_item_id is not None
                and slot.state != ExplorerStep.AWAIT_EXPERIMENT
                and locked_family is not None
                and not self.workflow.agent_scheduler.has_configured_role_family(
                    ExplorerAgent,
                    locked_family,
                )
            ):
                await self._settle_removed_family_slot(
                    slot,
                    locked_family=locked_family,
                    record_draft=record_draft,
                    spec_draft=spec_draft,
                )
                continue

            can_proceed = self.claim_foundation_state_if_needed(slot)
            desired = self.desired_active_slots()
            has_available_direction = bool(slot.suggested_direction) or bool(
                self.workflow.checkpoint.requested_directions
            )
            parked = (
                slot.no_viable_direction_parked
                and slot.state == ExplorerStep.SELECT_DIRECTION
                and slot.active_item_id is None
                and not has_available_direction
            )
            if (
                parked
                and can_proceed
                and slot.slot_index < desired
                and not self.has_published_blocker
                and self.is_all_parked_deadlock()
            ):
                resolved_step = self.resolve_all_parked_impasse(
                    slot,
                    reason="all active Explorer slots parked with empty experiment queue",
                )
                if resolved_step == ExplorerStep.STUDY_PRIMARY:
                    parked = False
                    slot.state = ExplorerStep.STUDY_PRIMARY
                    self.workflow.save_checkpoint()

            family_quota_blocked = (
                slot.active_item_id is not None
                and slot.state != ExplorerStep.AWAIT_EXPERIMENT
                and locked_family is not None
                and not self.workflow.agent_scheduler.has_healthy_role_quota(
                    ExplorerAgent,
                    required_family=locked_family,
                )
            )
            if family_quota_blocked and not self._session_has_other_live_progress(slot):
                reason = self.workflow.agent_scheduler._describe_role_exhaustion(
                    ExplorerAgent,
                    required_family=locked_family,
                )
                raise AgentQuotaExhaustedError(
                    f"Explorer slot #{slot.slot_index} bound to #{slot.active_item_id} has no "
                    f"healthy quota in locked model family {locked_family!r}: {reason}"
                )
            is_yielding_to_bound_overflow = (
                slot.active_item_id is None and self._should_yield_seat_to_bound_overflow(slot)
            )
            should_sleep = (
                not can_proceed
                or family_quota_blocked
                or is_yielding_to_bound_overflow
                or (self.workflow.has_pending_closeout_request() and slot.active_item_id is None)
                or (
                    slot.active_item_id is None
                    and slot.slot_index >= desired
                    and self.primary_study_owner_slot != slot.slot_index
                    and self.baseline_claim_owner_slot != slot.slot_index
                )
                or parked
            )
            if should_sleep:
                if slot.active_item_id is None and self._return_direction(slot):
                    self.workflow.save_checkpoint()
                    self.wake_all(reconsider_parked=False)
                is_unbound_overflow_slot = (
                    slot.active_item_id is None
                    and slot.slot_index >= self.workflow.authorized_explorer_slots()
                    and self.primary_study_owner_slot != slot.slot_index
                    and self.baseline_claim_owner_slot != slot.slot_index
                )
                if slot.agent is not None and (
                    is_unbound_overflow_slot
                    or is_yielding_to_bound_overflow
                    or self.workflow.agent_scheduler.is_agent_over_quota(slot.agent)
                ):
                    async with self._slot_lock(slot.slot_index):
                        if is_unbound_overflow_slot and slot.agent is not None:
                            await self._discard_idle_slot_agent(slot, clear_saved_name=True)
                        elif (
                            is_yielding_to_bound_overflow
                            and slot.agent is not None
                            and self._should_yield_seat_to_bound_overflow(slot)
                        ):
                            await self._yield_idle_slot_agent_preserving_identity(slot)
                        else:
                            await self._retire_slot_agent_if_over_quota(
                                slot,
                                record_draft=record_draft,
                                spec_draft=spec_draft,
                            )
                if (
                    is_unbound_overflow_slot
                    and slot.agent is None
                    and self.slots
                    and self.slots[-1] is slot
                ):
                    self.slots.pop()
                    self._slot_tasks.pop(slot.slot_index, None)
                    self._slot_locks.pop(slot.slot_index, None)
                    self._trim_idle_slots(self.workflow.authorized_explorer_slots())
                    self.workflow.save_checkpoint()
                    self.workflow.publish_agent_states()
                    await sync_workflow_sidebar_panes(self.workflow)
                    return
                self.workflow.publish_agent_states()
                if slot.agent is None:
                    await sync_workflow_sidebar_panes(self.workflow)
                await self.workflow.wait_for_first_signal(
                    wake.wait(),
                    self.workflow.stop_requested.wait(),
                    self.workflow.task.wait_for_stop(),
                )
                continue

            if slot.state == ExplorerStep.AWAIT_EXPERIMENT:
                assert slot.active_item_id is not None
                if slot.agent is not None:
                    slot.agent.step_next_state = None
                    family_removed = (
                        locked_family is not None
                        and not self.workflow.agent_scheduler.has_configured_role_family(
                            ExplorerAgent,
                            locked_family,
                        )
                    )
                    if (
                        family_removed
                        or self._should_yield_seat_to_bound_overflow(slot)
                        or self.workflow.agent_scheduler.is_agent_over_quota(slot.agent)
                    ):
                        async with self._slot_lock(slot.slot_index):
                            if slot.agent is not None and family_removed:
                                await self._discard_idle_slot_agent(slot, clear_saved_name=False)
                            elif (
                                slot.agent is not None
                                and self._should_yield_seat_to_bound_overflow(slot)
                            ):
                                await self._yield_idle_slot_agent_preserving_identity(slot)
                            elif slot.agent is not None:
                                await self._retire_slot_agent_if_over_quota(
                                    slot,
                                    record_draft=record_draft,
                                    spec_draft=spec_draft,
                                )
                if slot.agent is None and not slot.saved_agent_name:
                    with suppress(FileNotFoundError):
                        bound_item = self.workflow.exploration_pool.get(slot.active_item_id)
                        slot.saved_agent_name = (
                            bound_item.explorer_name or f"explorer-{slot.slot_index + 1}"
                        )
                    if not slot.saved_agent_name:
                        slot.saved_agent_name = f"explorer-{slot.slot_index + 1}"
                self.workflow.publish_agent_states()
                if slot.agent is None:
                    await sync_workflow_sidebar_panes(self.workflow)
                await self.workflow.experiments.wait_until_measured(slot.active_item_id)
                if self.workflow.should_stop_execution():
                    return
                item = self.workflow.exploration_pool.get(slot.active_item_id)
                if item.status == "retired":
                    slot.active_item_id = None
                    slot.kick_preserve_node = False
                    slot.preserve_existing_drafts_once = False
                    default_origin = (
                        ExplorerStep.SELECT_DIRECTION
                        if self.workflow.has_baseline_item()
                        else (
                            ExplorerStep.ADOPT_REFERENCE
                            if self.workflow.reference_sessions
                            else ExplorerStep.PREPARE_BASELINE
                        )
                    )
                    next_step = slot.kick_reset_target or default_origin
                    slot.kick_reset_target = None
                    if (
                        next_step == ExplorerStep.SELECT_DIRECTION
                        and not self.workflow.has_baseline_item()
                    ):
                        next_step = default_origin
                    if next_step == ExplorerStep.STUDY_PRIMARY:
                        if self.primary_study_owner_slot in (None, slot.slot_index):
                            self.primary_study_owner_slot = slot.slot_index
                            slot.study_mode = "self_requested"
                        else:
                            next_step = default_origin
                elif item.status == "exploring" and not item.experiment_result:
                    slot.kick_reset_target = None
                    slot.kick_preserve_node = False
                    slot.feedback = item.experiment_summary
                    next_step = ExplorerStep.IMPLEMENT_AND_PROBE
                else:
                    slot.kick_reset_target = None
                    slot.kick_preserve_node = False
                    next_step = ExplorerStep.CONCLUDE_EXPLORATION
                EXPLORER_STATE_GRAPH.validate_transition(
                    slot.state,
                    next_step,
                    is_kick_reset=(
                        next_step in EXPLORER_STATE_GRAPH.reset_origins and item.status == "retired"
                    ),
                )
                slot.state = next_step
                self.workflow.save_checkpoint()
                if slot.agent is not None:
                    await self._rotate_slot_agent_if_needed(slot, slot.agent)
                continue

            # Claim a queued direction atomically before `ensure_slot_agent` yields so a single
            # requested direction activates only one parked slot rather than a thundering herd.
            if (
                slot.state == ExplorerStep.SELECT_DIRECTION
                and slot.active_item_id is None
                and slot.suggested_direction is None
                and self.workflow.checkpoint.requested_directions
            ):
                slot.suggested_direction = self.workflow.checkpoint.requested_directions.pop(0)
                slot.no_viable_direction_parked = False
                self.workflow.save_checkpoint()

            agent = await self.ensure_slot_agent(slot, workspace_id)
            agent.bound_slot = slot
            agent.record_draft_path = record_draft
            agent.spec_draft_path = spec_draft
            agent.step_next_state = None
            if slot.preserve_existing_drafts_once:
                slot.preserve_existing_drafts_once = False
            else:
                record_draft.unlink(missing_ok=True)
                spec_draft.unlink(missing_ok=True)

            if slot.state == ExplorerStep.BLIND_CHECK:
                if (
                    slot.agent is not agent
                    or agent.agent_runtime.closed
                    or agent.state in (AgentState.RETIRED, AgentState.FAILED)
                ):
                    if slot.agent is agent:
                        slot.agent = None
                    continue
                self.workflow.publish_agent_states()
                await self.execute_blind_check_step(slot, agent)
                self.workflow.save_checkpoint()
                self.workflow.publish_agent_states()
                await self._rotate_slot_agent_if_needed(slot, agent)
                continue

            spec = EXPLORER_STATE_GRAPH.get(slot.state)
            assert spec.template is not None
            agent.refresh_system_prompt(exploration_id=slot.active_item_id)
            prompt = await self.build_slot_step_prompt(
                slot,
                agent,
                template=spec.template,
                record_draft=record_draft,
                spec_draft=spec_draft,
            )
            if (
                slot.agent is not agent
                or agent.agent_runtime.closed
                or agent.state in (AgentState.RETIRED, AgentState.FAILED)
            ):
                if slot.agent is agent:
                    slot.agent = None
                continue

            try:
                usage_nodes = (
                    (slot.active_item_id,)
                    if (slot.active_item_id and slot.active_item_id != BASELINE_ID)
                    else ()
                )
                prior_bound = agent.temporary_bound_node_ids
                agent.temporary_bound_node_ids = usage_nodes
                try:
                    await agent.request_submission(
                        prompt,
                        spec.expected_tool_calls(),
                        retry_prompt=(
                            f"Your visible analysis is already in context: call one of "
                            f"{', '.join(f'`{t}`' for t in sorted(spec.exit_tools))} directly now "
                            f"to complete `{slot.state}` without repeating your prose."
                        ),
                    )
                finally:
                    agent.temporary_bound_node_ids = prior_bound
                next_state = agent.step_next_state or ExplorerStep.SELECT_DIRECTION
                EXPLORER_STATE_GRAPH.validate_transition(
                    slot.state,
                    next_state,
                    trigger=str(slot.state),
                )
                was_study = slot.state == ExplorerStep.STUDY_PRIMARY
                slot.state = next_state
                if next_state in (ExplorerStep.PREPARE_BASELINE, ExplorerStep.ADOPT_REFERENCE):
                    self.baseline_claim_owner_slot = slot.slot_index
                if (
                    was_study
                    and next_state != ExplorerStep.STUDY_PRIMARY
                    and self.primary_study_owner_slot == slot.slot_index
                ):
                    self.primary_study_owner_slot = None
                    self.wake_all()
                elif next_state in (ExplorerStep.AWAIT_EXPERIMENT, ExplorerStep.BLIND_CHECK):
                    # Passive wait frees elastic capacity before new measurement evidence arrives.
                    self.wake_all(reconsider_parked=False)
                self.workflow.save_checkpoint()
                if agent.post_submission_quota_error is not None:
                    post_quota_err = agent.post_submission_quota_error
                    agent.post_submission_quota_error = None
                    await self.handle_explorer_quota_failover(
                        slot,
                        agent,
                        post_quota_err,
                        record_draft=record_draft,
                        spec_draft=spec_draft,
                    )
                    continue
                if next_state != ExplorerStep.BLIND_CHECK:
                    await self._rotate_slot_agent_if_needed(slot, agent)

            except AgentKickedTurnError as kick:
                self.apply_in_flight_kick_reset(slot, kick)
                if slot.state == ExplorerStep.STUDY_PRIMARY:
                    if self.primary_study_owner_slot in (None, slot.slot_index):
                        self.primary_study_owner_slot = slot.slot_index
                elif self.primary_study_owner_slot == slot.slot_index:
                    self.primary_study_owner_slot = None
                if slot.state in (ExplorerStep.PREPARE_BASELINE, ExplorerStep.ADOPT_REFERENCE):
                    if self.baseline_claim_owner_slot in (None, slot.slot_index):
                        self.baseline_claim_owner_slot = slot.slot_index
                elif self.baseline_claim_owner_slot == slot.slot_index:
                    self.baseline_claim_owner_slot = None
                self.workflow.save_checkpoint()
            except AgentTransientTurnError:
                await asyncio.sleep(1.0)
            except AgentQuotaExhaustedError as quota_err:
                await self.handle_explorer_quota_failover(
                    slot,
                    agent,
                    quota_err,
                    record_draft=record_draft,
                    spec_draft=spec_draft,
                )
            except RuntimeError as rt_err:
                if is_closed_runtime_turn_race(
                    rt_err,
                    agent,
                    workflow_stopping=self.workflow.should_stop_execution(),
                ):
                    if slot.agent is agent:
                        slot.agent = None
                    continue
                raise

    # ------------------------------------------------------------------
    # Read-only slot scaling, focus snapshots, and step prompt assembly
    # ------------------------------------------------------------------

    def is_foundation_ready(self) -> bool:
        """Return `True` once `#0`, calibrated `target_profile.md`, and `experiment_runbook.md` are ready."""
        self.workflow.refresh_baseline_profile_calibration()
        has_settled_base = (
            self.workflow.has_baseline_item() and self.workflow.checkpoint.baseline_settled
        )
        has_calibrated_profile = (
            self.workflow.target_profile_path.is_file()
            and self.workflow.checkpoint.target_profile_baseline_calibrated
            and not (
                self.workflow.reference_profile_needs_refresh
                or self.workflow.checkpoint.reference_profile_needs_refresh
            )
        )
        runbook_ok = (
            not self.workflow.has_team_experimenter()
            or self.workflow.experiments.runbook_ready
            or self.workflow.runbook_path.is_file()
        )
        return has_settled_base and has_calibrated_profile and runbook_ok

    def is_foundation_study_active(self) -> bool:
        """Return `True` only when `primary_study_owner_slot` is executing a foundation study mode."""
        owner_idx = self.primary_study_owner_slot
        if owner_idx is None:
            return False
        if not self.is_foundation_ready():
            return True
        if 0 <= owner_idx < len(self.slots):
            return (self.slots[owner_idx].study_mode or "cold_start") in _FOUNDATION_STUDY_MODES
        return True

    def _pending_directions_count(self) -> int:
        """Count queued plus unbound-slot-claimed operator/Coordinator directions."""
        claimed_unbound = sum(
            1 for s in self.slots if s.active_item_id is None and bool(s.suggested_direction)
        )
        return len(self.workflow.checkpoint.requested_directions) + claimed_unbound

    def _return_direction(self, slot: ExplorerSlot) -> bool:
        """Return an unfinished `slot.suggested_direction` to the head of `requested_directions`."""
        direction = slot.suggested_direction
        if not direction:
            return False
        slot.suggested_direction = None
        directions = self.workflow.checkpoint.requested_directions
        if direction in directions:
            directions.remove(direction)
        directions.insert(0, direction)
        return True

    def desired_active_slots(self) -> int:
        """Compute current dynamic active `Explorer` slot target (`1..authorized_max`)."""
        max_slots = self.workflow.authorized_explorer_slots()
        foundation_ready = self.is_foundation_ready()
        foundation_study = self.is_foundation_study_active()
        has_base = self.workflow.has_baseline_item()
        parallel_cold_start = max_slots >= 2 and (
            not self.workflow.reference_sessions
            or (has_base and self.workflow.target_profile_path.is_file())
        )
        mid_run_study_slots = (
            1 if (self.primary_study_owner_slot is not None and not foundation_study) else 0
        )
        in_flight_bound = sum(1 for s in self.slots if s.active_item_id is not None)
        raw_base_quota = self.workflow.agent_scheduler.max_concurrent_role(ExplorerAgent)
        base_quota = (
            max_slots
            if raw_base_quota == "unlimited"
            else max(1, min(max_slots, int(raw_base_quota)))
        )
        is_elastic = self.workflow.agent_scheduler.is_role_elastic(ExplorerAgent)
        passive_waiting = (
            self._count_elastic_passive_waiting_slots(max_slots=max_slots, base_quota=base_quota)
            if is_elastic
            else 0
        )
        return compute_desired_active_explorers(
            authorized_max_slots=max_slots,
            foundation_ready=foundation_ready,
            primary_study_in_progress=foundation_study,
            suggested_orthogonal_tracks=self.workflow.checkpoint.suggested_orthogonal_tracks,
            requested_directions_count=self._pending_directions_count(),
            total_experiment_units=len(self.workflow.experiments.resource_units),
            in_flight_bound_slots=in_flight_bound,
            parallel_cold_start_baseline=parallel_cold_start,
            mid_run_study_slots=mid_run_study_slots,
            base_role_quota=base_quota,
            passive_waiting_slots=passive_waiting,
            elastic_slots=is_elastic,
        )

    def _count_elastic_passive_waiting_slots(self, *, max_slots: int, base_quota: int) -> int:
        """Count externally waiting slots strictly within per-`(ExplorerAgent, settings)` elastic headroom."""
        total_headroom = max(0, max_slots - base_quota)
        if total_headroom <= 0:
            return 0
        scheduler = self.workflow.agent_scheduler
        role_quotas = scheduler.quotas.get(ExplorerAgent, {})
        if not role_quotas:
            return 0
        waiting_by_settings: Counter[ModelSettings] = Counter()
        for slot in self.slots:
            if not slot.is_waiting_externally:
                continue
            resolved: ModelSettings | None = None
            if slot.agent is not None:
                bound = scheduler.active_agents.get(slot.agent) or scheduler.dormant_agents.get(
                    slot.agent
                )
                if bound is not None:
                    resolved = bound[1]
                else:
                    cfg = slot.agent.agent_runtime.agent_config
                    resolved = (canonical_harness_name(cfg.harness), cfg.model, cfg.effort)
            if resolved is None:
                pref_settings, _ = self._resolve_slot_preferred_settings(slot)
                if isinstance(pref_settings, tuple) and len(pref_settings) == 3:
                    resolved = (
                        canonical_harness_name(str(pref_settings[0])),
                        pref_settings[1],
                        pref_settings[2],
                    )
            if resolved is None:
                continue
            if resolved not in role_quotas:
                resolved = next(
                    (s for s in role_quotas if s[:2] == resolved[:2]),
                    next((s for s in role_quotas if resolved[1] and s[1] == resolved[1]), None),
                )
            if resolved is not None and resolved in role_quotas:
                waiting_by_settings[resolved] += 1

        elastic_waiting = 0
        for settings, wait_cnt in waiting_by_settings.items():
            base_lim = role_quotas.get(settings, 0)
            if scheduler.is_pair_exhausted(settings[0], settings[1]) or base_lim == 0:
                continue
            slot_cap = scheduler.max_role_slots(ExplorerAgent, base_lim, settings=settings)
            if slot_cap is None or base_lim == "unlimited":
                elastic_waiting += wait_cnt
            else:
                bucket_headroom = max(0, int(slot_cap) - int(base_lim))
                elastic_waiting += min(wait_cnt, bucket_headroom)
        return min(total_headroom, elastic_waiting)

    def live_focuses(self) -> tuple[str, ...]:
        """Return active pre-registration direction focus strings across slots."""
        return tuple(s.live_focus for s in self.slots if s.live_focus)

    def snapshot_slot_checkpoints(self) -> list[ExplorerSlotCheckpoint]:
        """Serialize `ExplorerSlot` states for `checkpoint.json`."""
        out: list[ExplorerSlotCheckpoint] = []
        for slot in self.slots:
            name = (
                slot.agent.agent_name
                if slot.agent is not None
                else (slot.saved_agent_name or f"explorer-{slot.slot_index + 1}")
            )
            is_spawned = (
                (
                    slot.agent is not None
                    and slot.agent.state not in (AgentState.RETIRED, AgentState.FAILED)
                )
                or bool(slot.saved_agent_name)
                or (slot.active_item_id is not None)
            )
            out.append(
                ExplorerSlotCheckpoint(
                    explorer_name=name,
                    step_state=str(slot.state),
                    item_id=slot.active_item_id,
                    suggested_direction=(
                        slot.suggested_direction if slot.active_item_id is None else None
                    ),
                    prose_fix_used=slot.prose_fix_used,
                    dormant=not is_spawned,
                    latest_working_mode_reflection=slot.latest_working_mode_reflection,
                )
            )
        return out

    def _render_slot_step_body(
        self,
        slot: ExplorerSlot,
        agent: ExplorerAgent,
        *,
        template: str,
        record_draft: Path,
        spec_draft: Path,
        pool_items_all: list[ExplorationItem],
        untested_leads: list[str] | None = None,
    ) -> tuple[str, list[str], Path | None, bool]:
        """Render `common/user.j2` + the active small-step `.j2` template body on the event loop."""
        rev = self.workflow.task.current_task
        assert rev is not None
        user_hdr = self.workflow.render_role_prompt(
            "common/user.j2",
            {
                "viewer_workgroup": agent.workgroup.workgroup_name,
                "viewer_member": agent.get_full_name(),
            },
            exploration_id=slot.active_item_id,
        )
        compaction_reanchor_due = agent.reanchor_due
        reanchor_paths = [
            operator_intent_file_path(self.workflow.session_directory),
            *(
                [self.workflow.reference_landmarks_path]
                if self.workflow.reference_landmarks_path.is_file()
                else []
            ),
            *resolve_principle_paths(("eval", "oversight", "code_style")),
        ]
        stagnant_now = compute_settled_since_primary_advance(
            pool_items_all,
            landmarks=read_reference_landmarks(self.workflow.session_directory),
        )
        is_cycle_origin = slot.state == ExplorerStep.SELECT_DIRECTION
        inflection_due = bool(slot.feedback) or (
            slot.state == ExplorerStep.STUDY_PRIMARY
            and slot.study_mode in ("refresh_reference_ceiling", "restudy_impasse")
        )
        replenish_due = should_replenish_full_principles(
            turn_index=(len(pool_items_all) + 1) if is_cycle_origin else 1,
            compacted=compaction_reanchor_due,
            stage_inflection=inflection_due,
            stagnant_streak=stagnant_now if is_cycle_origin else 0,
        )
        ctx: dict[str, Any] = {
            "task_file": rev.revision_file_path.resolve(),
            "record_draft_path": record_draft,
            "spec_draft_path": spec_draft,
            "feedback": slot.feedback,
            "member_specialty": agent.specialty,
            "mounted_skills": agent.mounted_skills(),
            **agent.seat_prompt_knowledge_context(self.workflow.knowledge_base),
            "comparison_catalog": self.workflow.comparison_catalog_summary(),
            "compaction_reanchor_due": compaction_reanchor_due,
            "replenish_full_principles": replenish_due,
            "principle_reanchor_due": replenish_due,
            "principle_reanchor_paths": reanchor_paths,
        }

        if slot.state == ExplorerStep.STUDY_PRIMARY:
            reachability = (
                self.workflow.checkpoint.network_reachability or probe_network_reachability()
            )
            self.workflow.checkpoint.network_reachability = reachability
            ctx.update(
                {
                    "study_mode": slot.study_mode or "cold_start",
                    "study_rounds": self.workflow.checkpoint.study_rounds,
                    "research_corpus_path": self.workflow.research_corpus_path,
                    "literature_dir": self.workflow.shared_cache.literature_dir,
                    "network_reachability": reachability,
                    "tool": "complete_primary_study",
                }
            )
        elif slot.state in (ExplorerStep.ADOPT_REFERENCE, ExplorerStep.PREPARE_BASELINE):
            ctx.update(
                {
                    "can_adopt_references": bool(
                        self.workflow.reference_sessions and not self.workflow.has_baseline_item()
                    ),
                    "target_profile_exists": self.workflow.target_profile_path.is_file(),
                    "adoption_tool": "submit_reference_adoption",
                    "tool": "submit_exploration_item",
                }
            )
        elif slot.state == ExplorerStep.SELECT_DIRECTION:
            continuation_mature: ExplorationItem | None = None
            continuation_snapshot: ExplorationItem | None = None
            if slot.continuation_parent_id:
                with suppress(FileNotFoundError):
                    cont_item = self.workflow.exploration_pool.get(slot.continuation_parent_id)
                    if cont_item.status == "mature":
                        continuation_mature = cont_item
                    else:
                        continuation_snapshot = cont_item
            if continuation_snapshot is not None and continuation_snapshot.exploration_id:
                cdir = self.workflow.exploration_pool.item_directory(
                    continuation_snapshot.exploration_id,
                    continuation_snapshot.name,
                )
                ctx["continuation_snapshot_item"] = continuation_snapshot
                ctx["continuation_snapshot_record_path"] = (
                    cdir / continuation_snapshot.exploration_record_path
                )
            resolved_leads = (
                untested_leads
                if untested_leads is not None
                else extract_session_untested_leads(
                    self.workflow.research_corpus_path,
                    pool_items_all,
                )[:8]
            )
            policy_now = self.workflow.effective_exploration_policy()
            ctx.update(
                {
                    "starting_anchors": _select_starting_anchor_entries(
                        self.workflow.exploration_pool,
                        pool_items_all,
                        continuation_mature=continuation_mature,
                    ),
                    "peer_slot_activities": _collect_peer_slot_activities(
                        self.slots,
                        pool_items_all,
                        viewer_slot_index=slot.slot_index,
                    ),
                    "synthesis_cadence_summary": format_synthesis_cadence_summary(
                        pool_items_all,
                        max_inflight_merges=policy_now.max_inflight_syntheses,
                        min_non_merge_spacing=policy_now.min_non_merge_nodes_between_syntheses,
                    ),
                    "suggested_direction": slot.suggested_direction,
                    "research_corpus_path": self.workflow.research_corpus_path,
                    "untested_corpus_leads": resolved_leads,
                    "settled_since_primary_advance": stagnant_now,
                    "tool": "submit_exploration_item",
                    "study_tool": "request_primary_study",
                }
            )
        elif slot.state in (ExplorerStep.IMPLEMENT_AND_PROBE, ExplorerStep.CONCLUDE_EXPLORATION):
            assert slot.active_item_id is not None
            if (
                slot.state == ExplorerStep.CONCLUDE_EXPLORATION
                and slot.active_item_id == BASELINE_ID
                and self.workflow.checkpoint.baseline_measured_profile_sha256 is None
            ):
                self.workflow.record_baseline_measured_profile_digest()
            item = self.workflow.exploration_pool.get(slot.active_item_id)
            item_dir = self.workflow.exploration_pool.item_directory(slot.active_item_id, item.name)
            parent_ws: list[tuple[str, str]] = []
            for pid in item.parent_exploration_ids:
                with suppress(FileNotFoundError):
                    p_it = self.workflow.exploration_pool.get(pid)
                    if p_it.code_workspace_path and Path(p_it.code_workspace_path).is_dir():
                        parent_ws.append((pid, p_it.code_workspace_path))
            reachability = (
                self.workflow.checkpoint.network_reachability or probe_network_reachability()
            )
            self.workflow.checkpoint.network_reachability = reachability
            primary_parent_id = (
                item.parent_exploration_ids[0] if item.parent_exploration_ids else None
            )
            primary_parent_fallback = bool(
                primary_parent_id
                and item.provisioned_from_parent_id
                and item.provisioned_from_parent_id != primary_parent_id
            )
            report_md_candidate = item_dir / EXPERIMENT_REPORT_MARKDOWN_FILENAME
            recorded_measurement_lines: list[str] = []
            if slot.state == ExplorerStep.CONCLUDE_EXPLORATION and item.measurements:
                items_by_id = {
                    it.exploration_id: it for it in pool_items_all if it.exploration_id is not None
                }
                base_idx, m_groups = group_measurements(pool_items_all)
                comp_groups = comparable_groups(pool_items_all, m_groups)
                baselines_by_key = {
                    k: comparison_baseline(obs, base_idx) for k, obs in comp_groups.items()
                }
                landmarks = read_reference_landmarks(self.workflow.session_directory)
                expected_by_pair = {
                    (tm.condition.strip().lower(), tm.metric.strip().lower()): float(
                        tm.expected_value
                    )
                    for tm in item.target_metrics
                    if tm.expected_value is not None
                }
                matched_expected_pairs: set[tuple[str, str]] = set()
                for m in item.measurements:
                    m_key = comparison_key(m)
                    usuf = f" {m.unit}" if m.unit else ""
                    val_txt = (
                        f"{format_landmark_number(m.value)}{usuf}"
                        if m.value is not None
                        else "null"
                    )
                    clauses: list[str] = []
                    pair_low = (m.condition.strip().lower(), m.metric.strip().lower())
                    exp_val = expected_by_pair.get(pair_low)
                    if slot.active_item_id != BASELINE_ID and exp_val is not None:
                        matched_expected_pairs.add(pair_low)
                        exp_txt = f"{format_landmark_number(exp_val)}{usuf}"
                        if m.value is not None:
                            diff_exp = format_landmark_number(m.value - exp_val, signed=True)
                            pct_exp = relative_improvement_percent(
                                m,
                                exp_val,
                                allow_reference=True,
                            )
                            pct_exp_txt = (
                                f" / {format_improvement_percent(pct_exp)}"
                                if pct_exp is not None
                                else ""
                            )
                            clauses.append(
                                f"pre-run expected {exp_txt} (actual vs expected: {diff_exp}{usuf}{pct_exp_txt})"
                            )
                        else:
                            clauses.append(f"pre-run expected {exp_txt}")
                    if slot.active_item_id != BASELINE_ID and m.value is not None:
                        allow_ref = m.status == "reference"
                        p_sum = resolve_parent_metric_anchors(
                            item,
                            m_key,
                            items_by_id,
                            same_run_controls=m.parents,
                            allow_reference=allow_ref,
                            candidate_is_reference=allow_ref,
                        )
                        sp = p_sum.strongest_parent
                        if m.status in ("valid", "reference") and sp is not None:
                            sp_pct = relative_improvement_percent(
                                m,
                                sp.value,
                                allow_reference=True,
                            )
                            if sp_pct is not None:
                                sp_delta = format_landmark_number(
                                    m.value - sp.value,
                                    signed=True,
                                )
                                sp_lbl = (
                                    f"strongest parent #{sp.resolved_id}"
                                    if len(p_sum.anchors) > 1
                                    else (
                                        f"nearest ancestor #{sp.resolved_id}"
                                        if sp.is_ancestor_fallback
                                        else f"parent #{sp.resolved_id}"
                                    )
                                )
                                clauses.append(
                                    f"{sp_delta}{usuf} / {format_improvement_percent(sp_pct)} vs {sp_lbl} ({format_landmark_number(sp.value)}{usuf})"
                                )
                        base = baselines_by_key.get(m_key)
                        if base is not None and m.status in ("valid", "reference"):
                            g0 = improvement_percent(m, base, allow_reference=allow_ref)
                            if g0 is not None:
                                b_eid = base.source.exploration_id
                                b_lbl = (
                                    f"#{b_eid} cumulative"
                                    if sp is not None and b_eid == BASELINE_ID
                                    else f"#{b_eid}"
                                )
                                clauses.append(
                                    f"{format_improvement_percent(g0)} vs {b_lbl} ({format_landmark_number(base.value)}{usuf})"
                                )
                        for delta in evaluate_landmark_gaps(m_key, m.value, landmarks).all_deltas:
                            clauses.append(delta.format_clause(include_label=True, is_zh=False))
                    clause_txt = f" ({'; '.join(clauses)})" if clauses else ""
                    recorded_measurement_lines.append(
                        f"`{m.condition} / {m.metric}` (`{m.status}`): `{val_txt}`{clause_txt}"
                    )
                if slot.active_item_id != BASELINE_ID:
                    unmatched_expected = [
                        f"`{tm.condition} / {tm.metric}`={format_landmark_number(tm.expected_value)}{f' {tm.unit}' if tm.unit else ''}"
                        for tm in item.target_metrics
                        if tm.expected_value is not None
                        and (tm.condition.strip().lower(), tm.metric.strip().lower())
                        not in matched_expected_pairs
                    ]
                    if not expected_by_pair:
                        recorded_measurement_lines.append(
                            "Pre-run `expected_value` alignment note: no `expected_value` was declared in `target_metrics` for the measured condition(s)."
                        )
                    elif unmatched_expected:
                        recorded_measurement_lines.append(
                            "Pre-run `expected_value` condition mismatch (declared on unmeasured condition(s)): "
                            + ", ".join(unmatched_expected[:4])
                        )
            ctx.update(
                {
                    "exploration_item": item,
                    "exploration_record_path": item_dir / item.exploration_record_path,
                    "artifacts_directory": item_dir / ARTIFACTS_DIR_NAME,
                    "experiment_report_json_path": item_dir / EXPERIMENT_REPORT_FILENAME,
                    "experiment_report_markdown_path": (
                        report_md_candidate if report_md_candidate.is_file() else None
                    ),
                    "recorded_measurement_lines": recorded_measurement_lines,
                    "research_corpus_path": self.workflow.research_corpus_path,
                    "network_reachability": reachability,
                    "parent_workspaces": parent_ws,
                    "parent_workspace_path": parent_ws[0][1] if parent_ws else None,
                    "primary_parent_id": primary_parent_id,
                    "primary_parent_fallback": primary_parent_fallback,
                    "provisioned_from_parent_id": item.provisioned_from_parent_id,
                    "calibrate_target_profile": (
                        slot.active_item_id == BASELINE_ID
                        and not self.workflow.checkpoint.target_profile_baseline_calibrated
                        and self.primary_study_owner_slot in (None, slot.slot_index)
                    ),
                    "tool": (
                        "submit_exploration_update"
                        if slot.state == ExplorerStep.IMPLEMENT_AND_PROBE
                        else "submit_next_action"
                    ),
                }
            )

        body = self.workflow.render_role_prompt(
            template,
            ctx,
            exploration_id=slot.active_item_id,
        )
        merged = merge_prompts([user_hdr, body])
        active_ws: Path | None = None
        slot_rows: list[str] = [
            f"- Slot #{slot.slot_index}: step=`{slot.state}`, active_node=`{slot.active_item_id or 'none'}`"
        ]
        if slot.active_item_id:
            with suppress(FileNotFoundError):
                active_node = self.workflow.exploration_pool.get(slot.active_item_id)
                if (
                    active_node.code_workspace_path
                    and Path(active_node.code_workspace_path).is_dir()
                ):
                    active_ws = Path(active_node.code_workspace_path).resolve()
                slot_rows.append(
                    f"- Active node `#{slot.active_item_id}` (`{active_node.name}`): "
                    f"parents={list(active_node.parent_exploration_ids)}, "
                    f"provisioned_base=`#{active_node.provisioned_from_parent_id or 'root'}`, "
                    f"workspace=`{active_node.code_workspace_path}`"
                )
        if slot.suggested_direction:
            slot_rows.append(f"- Queued requested direction: {slot.suggested_direction}")
        if slot.latest_working_mode_reflection:
            slot_rows.append(
                f"- Prior reference-frame reflection: {slot.latest_working_mode_reflection}"
            )
        if slot.feedback:
            slot_rows.append(f"- Active step feedback: {slot.feedback}")
        return merged, slot_rows, active_ws, compaction_reanchor_due

    def render_slot_step_prompt(
        self,
        slot: ExplorerSlot,
        agent: ExplorerAgent,
        *,
        template: str,
        record_draft: Path,
        spec_draft: Path,
    ) -> str:
        """Render `common/user.j2` + the active small-step `.j2` template with exact disk paths."""
        pool_items_all = self.workflow.exploration_pool.list()
        merged, slot_rows, active_ws, compaction_reanchor_due = self._render_slot_step_body(
            slot,
            agent,
            template=template,
            record_draft=record_draft,
            spec_draft=spec_draft,
            pool_items_all=pool_items_all,
        )
        return append_working_register_reminder(
            merged,
            self.workflow.session_directory,
            active_step=str(slot.state),
            active_member=agent.get_full_name(),
            compaction_events=agent.observed_compaction_events,
            compaction_reanchor_due=compaction_reanchor_due,
            dynamic_sections=(("Active Explorer Slot State & Invariants", slot_rows),),
            active_workspace=active_ws,
            default_topics=("eval", "oversight", "code_style"),
            items=tuple(pool_items_all),
        )

    async def build_slot_step_prompt(
        self,
        slot: ExplorerSlot,
        agent: ExplorerAgent,
        *,
        template: str,
        record_draft: Path,
        spec_draft: Path,
    ) -> str:
        """Assemble the active step prompt while offloading disk scans and network probes off the event loop."""
        if not self.workflow.checkpoint.network_reachability and slot.state in (
            ExplorerStep.STUDY_PRIMARY,
            ExplorerStep.IMPLEMENT_AND_PROBE,
            ExplorerStep.CONCLUDE_EXPLORATION,
        ):
            self.workflow.checkpoint.network_reachability = await asyncio.to_thread(
                probe_network_reachability
            )
        pool_items_all = self.workflow.exploration_pool.list()
        items_snapshot = tuple(pool_items_all)
        untested_leads: list[str] | None = None
        if slot.state == ExplorerStep.SELECT_DIRECTION:
            untested_leads = (
                await asyncio.to_thread(
                    extract_session_untested_leads,
                    self.workflow.research_corpus_path,
                    items_snapshot,
                )
            )[:8]
        merged, slot_rows, active_ws, compaction_reanchor_due = self._render_slot_step_body(
            slot,
            agent,
            template=template,
            record_draft=record_draft,
            spec_draft=spec_draft,
            pool_items_all=pool_items_all,
            untested_leads=untested_leads,
        )
        return await asyncio.to_thread(
            append_working_register_reminder,
            merged,
            self.workflow.session_directory,
            active_step=str(slot.state),
            active_member=agent.get_full_name(),
            compaction_events=agent.observed_compaction_events,
            compaction_reanchor_due=compaction_reanchor_due,
            dynamic_sections=(("Active Explorer Slot State & Invariants", tuple(slot_rows)),),
            active_workspace=active_ws,
            default_topics=("eval", "oversight", "code_style"),
            items=items_snapshot,
        )

    def build_slot_depoisoned_briefing(
        self,
        slot: ExplorerSlot,
        *,
        reason: str,
        latest_autopsy: DeadEndAutopsy | None = None,
    ) -> Turn1Briefing:
        """Synthesize a four-section `Turn1Briefing` grounded in Stigmergy disk excerpts."""
        wf = self.workflow
        facts: list[VerifiedFact] = []
        rev = wf.task.current_task
        intent_path = operator_intent_file_path(wf.session_directory)
        intent_exists = intent_path.is_file()
        if rev is not None:
            sub = rev.task_submission
            goal_line = (
                f"Active task revision r{rev.revision_number} (`{rev.revision_file_path.resolve()}`; "
                f"full goal and constraints in `{intent_path.resolve()}`)"
                if intent_exists
                else f"Task goal: {sub.goal.strip()}"
            )
            facts.append(
                VerifiedFact(
                    source=str(rev.revision_file_path.resolve()),
                    fact=(
                        f"{goal_line}\n"
                        f"Workspaces root: `{wf.workspaces_directory.resolve()}` | "
                        f"Shared directory: `{wf.shared_directory.resolve()}` | "
                        f"Shared cache: `{wf.shared_cache.root.resolve()}`"
                    ),
                )
            )
        facts.append(
            VerifiedFact(
                source=str(wf.shared_cache.root.resolve()),
                fact=(
                    f"Shared literature cache: `{wf.shared_cache.literature_dir.resolve()}` | "
                    f"Shared external repos cache: `{wf.shared_cache.repos_dir.resolve()}`"
                ),
            )
        )
        archive_root = (
            wf.session_directory / WorkflowConfig.RUNTIME_DIR_NAME / "reference_shared_archive"
        )
        if archive_root.is_dir():
            archived_names = sorted(p.name for p in archive_root.iterdir() if p.is_dir())
            if archived_names:
                facts.append(
                    VerifiedFact(
                        source=str(archive_root.resolve()),
                        fact=(
                            "Read-only archive of prior `--reference` `shared/` scripts & history: "
                            f"`{archive_root.resolve()}` ({', '.join(archived_names)})"
                        ),
                    )
                )
        if intent_exists:
            digest = operator_intent_digest(intent_path)
            size_bytes = 0
            with suppress(OSError):
                size_bytes = intent_path.stat().st_size
            facts.append(
                VerifiedFact(
                    source=str(intent_path.resolve()),
                    fact=(
                        f"Task requirements & user notes (`shared/operator_intent.md`, "
                        f"sha256=`{digest}`, {size_bytes:,} bytes). Read `{intent_path.resolve()}` "
                        "in full on Turn 1 before selecting or implementing a direction."
                    ),
                )
            )
        for doc_path, label, limit in (
            (
                wf.target_profile_path,
                "Calibrated bottleneck model & fast probes (`target_profile.md`)",
                2800,
            ),
            (
                wf.research_corpus_path,
                "Cross-disciplinary literature & repo corpus (`research_corpus.md`)",
                2000,
            ),
            (
                wf.reference_landmarks_path,
                "Calibrated external reference landmarks (`reference_landmarks.json`)",
                1600,
            ),
            (
                wf.runbook_path,
                "Verified hardware units, locks & canonical commands (`experiment_runbook.md`)",
                2400,
            ),
            (
                wf.frontier_brief_path,
                "Live `#0` vs `mature` frontier scoreboard (`frontier_brief.md`)",
                2200,
            ),
        ):
            if excerpt := read_bounded_excerpt(doc_path, max_chars=limit):
                facts.append(
                    VerifiedFact(
                        source=str(doc_path.resolve()),
                        fact=f"{label}:\n{excerpt}",
                    )
                )
        ledger_path = decision_ledger_file_path(wf.session_directory)
        ledger_tail, _ = extract_recent_decision_ledger_lines(ledger_path, max_entries=8)
        if ledger_tail:
            facts.append(
                VerifiedFact(
                    source=str(ledger_path.resolve()),
                    fact=(
                        "Recent session decision & falsification ledger (`decision_ledger.md`):\n"
                        + "\n".join(ledger_tail)
                    ),
                )
            )
        if catalog := wf.comparison_catalog_summary():
            facts.append(
                VerifiedFact(
                    source=str(wf.exploration_pool.database_path.resolve()),
                    fact=(
                        "Verified `#0` vs strongest frontier measurements: "
                        f"{format_human_catalog_summary(catalog)[:1800]}"
                    ),
                )
            )
        dead_ends: list[DeadEndAutopsy] = []
        if latest_autopsy is not None:
            dead_ends.append(latest_autopsy)
        seen_dead_keys: set[tuple[str, str]] = set()
        for settled_item in reversed(wf.exploration_pool.list()):
            if len(dead_ends) >= 6:
                break
            if (
                settled_item.exploration_id
                and settled_item.exploration_id != BASELINE_ID
                and settled_item.status == "retired"
                and settled_item.branch_stop_reason
            ):
                route = f"#{settled_item.exploration_id} ({settled_item.name})"
                seen_dead_keys.add(
                    (settled_item.exploration_id, " ".join(settled_item.name.split()).lower())
                )
                if not any(d.attempted_route == route for d in dead_ends):
                    patch_file = wf.exploration_pool.item_file(
                        settled_item.exploration_id,
                        "workspace.patch",
                        name=settled_item.name,
                    )
                    dead_ends.append(
                        DeadEndAutopsy(
                            attempted_route=route,
                            physical_falsification=settled_item.branch_stop_reason[:400],
                            archived_patch_path=str(patch_file) if patch_file.is_file() else None,
                        )
                    )
        if len(dead_ends) < 6:
            for cand_id, title, rationale, _ in reversed(
                extract_recent_retired_ledger_entries(ledger_path, max_entries=10)
            ):
                if len(dead_ends) >= 6:
                    break
                if (cand_id, title.lower()) in seen_dead_keys:
                    continue
                route = f"#{cand_id} ({title})" if title else f"#{cand_id}"
                if any(d.attempted_route == route for d in dead_ends):
                    continue
                dead_ends.append(
                    DeadEndAutopsy(
                        attempted_route=route,
                        physical_falsification=(rationale or route)[:400],
                        archived_patch_path=None,
                    )
                )
        stops = list(rev.task_submission.constraints.stop_conditions) if rev is not None else []
        return Turn1Briefing(
            kind="kick",
            attribution_categories=("stochastic_worker_drift",),
            clarified_stage_goal=(
                "Select and validate one causally attributable hypothesis (pushing a climbing route "
                "further, keeping a parent's engineering foundation while swapping in a different "
                "core solver approach, recombining complementary branches, or branching cleanly "
                "from `#0`) after checking primary sources, bottleneck headroom in "
                "`target_profile.md`, and a `<5-15s` capability probe aligned with `#0`."
            ),
            applicable_principles=(
                "Inspect firsthand raw content beyond `git diff` (`git diff` only locates changed files; read complete post-edit target source modules plus upstream callers and downstream consumers end to end, complete rendered prompts/docs, and raw `artifacts/` step-by-step or sample-by-sample behavior distributions and raw execution logs rather than diff hunks, summaries, or counters), and re-read relevant principle and code/doc style files in full.",
                "Stand on the strongest permissible external floor (`cache/repos/`, solvers, or reference assets) by reading full core modules to reproduce, warm-start, or absorb at parity before layering original mechanisms; on open problems with no external floor, redesign the dominant bottleneck rather than micro-tuning weak baselines.",
                "Separate wiring smoke checks from `<5-15s` bottleneck capability probes that test real headroom and intermediate physical observables on representative hard sub-problems; retire low-headroom or disproved premises immediately via `has_experiment=false, disproof_summary=...`.",
                "Train and optimize thoroughly along the convergence trajectory to the expected target level (stopping early only when the asymptote plateaus far below target), open raw `artifacts/` directly after every run to dissect behavior distributions and loss breakdowns, and keep single-owner deep modules free of shallow single-caller micro-helpers, wrapper glue, or newly added unit tests.",
            ),
            observed_defect_phenomena=(reason[:600],),
            verified_code_and_env_facts=tuple(facts),
            falsified_dead_ends=tuple(dead_ends),
            invariants_and_acceptance=(
                "Preserve 100% `#0` workload, dataset, precision, and invariant parity on all `valid` runs.",
                "Keep candidate checkouts free of scratch clutter and leave shared host dependencies/harnesses to `Experimenter`.",
                f"Whole-task stop conditions: {stops}",
            ),
        )

    # ------------------------------------------------------------------
    # Slot state transitions, blind Checker settlement, and failover
    # ------------------------------------------------------------------

    def restore_from_checkpoint(self) -> None:
        """Restore `ExplorerSlot` step positions and reconcile interrupted pool items."""
        saved_slots = list(self.workflow.checkpoint.explorer_pool_slots)
        self.slots = []
        self.primary_study_owner_slot = None
        self.baseline_claim_owner_slot = None
        claimed_items: set[str] = set()
        for idx, saved in enumerate(saved_slots):
            try:
                step = ExplorerStep(saved.step_state)
            except ValueError:
                step = ExplorerStep.SELECT_DIRECTION
            item_id = saved.item_id
            if item_id:
                try:
                    item = self.workflow.exploration_pool.get(item_id)
                    if item.status == "pending_confirmation":
                        self.workflow.exploration_pool.update(item_id, status="exploring")
                        step = ExplorerStep.CONCLUDE_EXPLORATION
                    elif item.status in ("queued_for_experiment", "experimenting"):
                        step = ExplorerStep.AWAIT_EXPERIMENT
                    elif item.status == "exploring":
                        step = (
                            ExplorerStep.CONCLUDE_EXPLORATION
                            if item.experiment_result
                            else ExplorerStep.IMPLEMENT_AND_PROBE
                        )
                    else:
                        item_id = None
                        step = ExplorerStep.SELECT_DIRECTION
                except FileNotFoundError:
                    item_id = None
                    step = ExplorerStep.SELECT_DIRECTION
            if item_id:
                claimed_items.add(item_id)
            restored_study_mode = None
            if step == ExplorerStep.STUDY_PRIMARY and item_id is None:
                if self.primary_study_owner_slot is None:
                    self.primary_study_owner_slot = idx
                    if (
                        not self.workflow.target_profile_path.is_file()
                        and not self.workflow.reference_sessions
                    ):
                        restored_study_mode = "cold_start"
                    elif (
                        self.workflow.reference_profile_needs_refresh
                        or self.workflow.checkpoint.reference_profile_needs_refresh
                    ):
                        restored_study_mode = "refresh_reference_ceiling"
                    elif (
                        self.workflow.checkpoint.baseline_settled
                        and not self.workflow.checkpoint.target_profile_baseline_calibrated
                    ):
                        restored_study_mode = "calibrate_baseline"
                    elif self.workflow.checkpoint.impasse_restudy_pending:
                        restored_study_mode = "restudy_impasse"
                    else:
                        restored_study_mode = "self_requested"
                else:
                    step = ExplorerStep.SELECT_DIRECTION
            elif (
                step in (ExplorerStep.PREPARE_BASELINE, ExplorerStep.ADOPT_REFERENCE)
                and item_id is None
                and not self.workflow.has_baseline_item()
            ):
                if self.baseline_claim_owner_slot is None:
                    self.baseline_claim_owner_slot = idx
                else:
                    step = ExplorerStep.SELECT_DIRECTION
            restored_saved_name = (
                None
                if (saved.dormant and item_id is None)
                else (saved.explorer_name or f"explorer-{idx + 1}")
            )
            self.slots.append(
                ExplorerSlot(
                    slot_index=idx,
                    saved_agent_name=restored_saved_name,
                    state=step,
                    study_mode=restored_study_mode,  # type: ignore[arg-type]
                    active_item_id=item_id,
                    suggested_direction=saved.suggested_direction if item_id is None else None,
                    prose_fix_used=saved.prose_fix_used,
                    latest_working_mode_reflection=saved.latest_working_mode_reflection,
                )
            )

        self._trim_idle_slots(self.workflow.authorized_explorer_slots())

        for item in self.workflow.exploration_pool.list():
            eid = item.exploration_id
            if not eid or eid in claimed_items:
                continue
            if item.status == "pending_confirmation":
                self.workflow.exploration_pool.update(eid, status="exploring")
                item = self.workflow.exploration_pool.get(eid)
            if item.status in ("exploring", "queued_for_experiment", "experimenting"):
                step = (
                    ExplorerStep.AWAIT_EXPERIMENT
                    if item.status in ("queued_for_experiment", "experimenting")
                    else (
                        ExplorerStep.CONCLUDE_EXPLORATION
                        if item.experiment_result
                        else ExplorerStep.IMPLEMENT_AND_PROBE
                    )
                )
                free_slot = next((s for s in self.slots if s.active_item_id is None), None)
                if free_slot is not None:
                    self._return_direction(free_slot)
                    free_slot.active_item_id = eid
                    free_slot.state = step
                    if not free_slot.saved_agent_name:
                        free_slot.saved_agent_name = (
                            item.explorer_name or f"explorer-{free_slot.slot_index + 1}"
                        )
                else:
                    next_idx = len(self.slots)
                    self.slots.append(
                        ExplorerSlot(
                            slot_index=next_idx,
                            saved_agent_name=(item.explorer_name or f"explorer-{next_idx + 1}"),
                            state=step,
                            active_item_id=eid,
                        )
                    )
                claimed_items.add(eid)

    def _trim_idle_slots(self, max_slots: int) -> None:
        """Trim unbound, agentless trailing overflow slots and return any held directions."""
        cap = max(1, int(max_slots))
        current_task: asyncio.Task[Any] | None = None
        with suppress(RuntimeError):
            current_task = asyncio.current_task()
        returned_any = False
        while len(self.slots) > cap:
            tail = self.slots[-1]
            slot_lock = self._slot_locks.get(tail.slot_index)
            worker = self._slot_tasks.get(tail.slot_index)
            if (
                tail.active_item_id is not None
                or tail.agent is not None
                or (slot_lock is not None and slot_lock.locked())
                or (worker is not None and worker is current_task)
                or self.primary_study_owner_slot == tail.slot_index
                or self.baseline_claim_owner_slot == tail.slot_index
            ):
                break
            self.slots.pop()
            if self._return_direction(tail):
                returned_any = True
            self._slot_tasks.pop(tail.slot_index, None)
            self._slot_locks.pop(tail.slot_index, None)
            if worker is not None and not worker.done():
                worker.cancel()
        if returned_any:
            self.wake_all(reconsider_parked=False)

    def ensure_slot_capacity(self, max_slots: int) -> None:
        """Align `self.slots` with `max_slots` (preserving bound overflow slots) and spawn worker tasks."""
        target_cap = max(1, int(max_slots))
        self._trim_idle_slots(target_cap)
        while len(self.slots) < target_cap:
            self.slots.append(ExplorerSlot(slot_index=len(self.slots)))
        workspace_id = self.workflow.active_pool_workspace_id
        if workspace_id is None or self.workflow.should_stop_execution():
            return
        ordered_slots = sorted(
            self.slots,
            key=lambda s: (
                0
                if (
                    s.active_item_id is not None
                    or self.primary_study_owner_slot == s.slot_index
                    or self.baseline_claim_owner_slot == s.slot_index
                )
                else 1,
                s.slot_index,
            ),
        )
        for slot in ordered_slots:
            existing = self._slot_tasks.get(slot.slot_index)
            if existing is None or existing.done():
                self._slot_tasks[slot.slot_index] = self.workflow.spawn_pool_worker_task(
                    self.run_slot_loop(slot, workspace_id)
                )

    def clear_slot_tasks(self) -> None:
        """Clear tracked `run_slot_loop` handles when `run_workflow` tears down."""
        self._slot_tasks.clear()

    def wake_all(self, *, reconsider_parked: bool = True) -> None:
        """Wake waiting `ExplorerSlot` coroutines; reopen all parked searches only on new evidence."""
        if reconsider_parked:
            for slot in self.slots:
                slot.no_viable_direction_parked = False
        if (
            self.has_published_blocker
            and (reconsider_parked or self._pending_directions_count() > 0)
            and not self.workflow.storage_abandoned
        ):
            self.has_published_blocker = False
            with suppress(OSError, PermissionError):
                self.workflow.exploration_pool.set_experiment_blocker(None)
        prior = self._slot_wake
        self._slot_wake = asyncio.Event()
        prior.set()

    def is_all_parked_deadlock(self) -> bool:
        """Return True when every active Explorer slot is parked and zero candidates or leases remain."""
        if (
            self.primary_study_owner_slot is not None
            or self.baseline_claim_owner_slot is not None
            or self._pending_directions_count() > 0
            or self.workflow.experiments.fifo_queue
            or self.workflow.experiments.active_leases
        ):
            return False
        desired = max(1, min(self.desired_active_slots(), len(self.slots)))
        eligible_slots = self.slots[:desired]
        if not eligible_slots:
            return False
        if any(s.active_item_id is not None for s in self.slots):
            return False
        if not all(s.no_viable_direction_parked for s in eligible_slots):
            return False
        items = self.workflow.exploration_pool.list()
        return bool(items) and not any(it.status in ACTIVE_EXPLORATION_STATUSES for it in items)

    def resolve_all_parked_impasse(
        self,
        trigger_slot: ExplorerSlot,
        *,
        reason: str,
        member_name: str | None = None,
    ) -> ExplorerStep:
        """Wake Watchdog when a slot parks, and route to `STUDY_PRIMARY` or escalate if all slots deadlock."""
        trigger_slot.no_viable_direction_parked = True
        trigger_slot.live_focus = None
        summary_reason = " ".join(reason.split())[:180]
        resolved_member = (
            member_name
            or (trigger_slot.agent.get_full_name() if trigger_slot.agent is not None else None)
            or (
                f"{EXPLORERS_WORKGROUP_NAME}/{trigger_slot.saved_agent_name}"
                if trigger_slot.saved_agent_name
                else f"{EXPLORERS_WORKGROUP_NAME}/slot-{trigger_slot.slot_index}"
            )
        )
        if not self.is_all_parked_deadlock():
            self.workflow.request_watchdog_review(
                f"explorer_reported_no_viable_direction("
                f"member={resolved_member},slot={trigger_slot.slot_index},"
                f"reason={summary_reason or 'unspecified'})"
            )
            return ExplorerStep.SELECT_DIRECTION

        items = self.workflow.exploration_pool.list()
        pool_count = len(items)
        if self.last_all_parked_restudy_pool_count != pool_count:
            self.last_all_parked_restudy_pool_count = pool_count
            trigger_slot.no_viable_direction_parked = False
            trigger_slot.study_mode = "restudy_impasse"
            self.primary_study_owner_slot = trigger_slot.slot_index
            self.workflow.checkpoint.impasse_restudy_pending = True
            self.workflow.request_watchdog_review(
                f"explorer_reported_no_viable_direction("
                f"member={resolved_member},slot={trigger_slot.slot_index},"
                f"reason={summary_reason or 'unspecified'}); "
                f"all_explorer_slots_parked_restudy(pool_nodes={pool_count})"
            )
            return ExplorerStep.STUDY_PRIMARY

        desired = max(1, min(self.desired_active_slots(), len(self.slots)))
        blocker = (
            f"All {desired} active Explorer slot(s) parked via report_no_viable_direction "
            f"after restudy_impasse ({summary_reason})"
        )
        with suppress(OSError, PermissionError):
            self.workflow.exploration_pool.set_experiment_blocker(blocker)
            self.has_published_blocker = True
        self.workflow.request_watchdog_review(
            f"explorer_reported_no_viable_direction("
            f"member={resolved_member},slot={trigger_slot.slot_index},"
            f"reason={summary_reason or 'unspecified'}); "
            f"all_explorer_slots_parked_impasse(pool_nodes={pool_count})",
            urgent=True,
        )
        if self.workflow.is_resident_coordinator_enabled():
            self.workflow.emit_coordinator_event(
                kind="escalation_request",
                source="explorer-impasse",
                coalesce_key="all_slots_parked_impasse",
                summary=(
                    f"{blocker}. All active Explorer slots remain parked even after "
                    "`restudy_impasse`; inspect `shared/decision_ledger.md`, "
                    "`shared/experiment_runbook.md`, and recent raw `artifacts/` to verify "
                    "whether evaluation budgets, hardware concurrency, baseline floor, or "
                    "task constraints are blocking further progress."
                ),
            )
        return ExplorerStep.SELECT_DIRECTION

    def claim_foundation_state_if_needed(self, slot: ExplorerSlot) -> bool:
        """Assign cold-start `STUDY_PRIMARY`, parallel `#0` setup, or baseline calibration cleanly."""
        has_base = self.workflow.has_baseline_item()
        if has_base:
            self.baseline_claim_owner_slot = None
        if slot.active_item_id is not None:
            return True
        if slot.slot_index >= self.workflow.authorized_explorer_slots():
            return False

        self.workflow.refresh_baseline_profile_calibration()
        allow_parallel_cold_start_baseline = (
            not self.workflow.reference_sessions and self.workflow.authorized_explorer_slots() >= 2
        )

        # Stage 1: Cold-start `target_profile.md` overlapped with `#0` bring-up when `slots >= 2`.
        if not self.workflow.target_profile_path.is_file() and not self.workflow.reference_sessions:
            if (
                self.primary_study_owner_slot in (None, slot.slot_index)
                and self.baseline_claim_owner_slot != slot.slot_index
            ):
                self.primary_study_owner_slot = slot.slot_index
                slot.state = ExplorerStep.STUDY_PRIMARY
                slot.study_mode = "cold_start"
                return True
            if (
                allow_parallel_cold_start_baseline
                and not has_base
                and self.baseline_claim_owner_slot in (None, slot.slot_index)
            ):
                self.baseline_claim_owner_slot = slot.slot_index
                slot.state = ExplorerStep.PREPARE_BASELINE
                return True
            return False

        # Stage 2: `#0` baseline or `--reference` adoption owned by a single non-study slot.
        if not has_base:
            if self.primary_study_owner_slot == slot.slot_index:
                return True
            if self.baseline_claim_owner_slot not in (None, slot.slot_index):
                return False
            if self.primary_study_owner_slot is not None and not allow_parallel_cold_start_baseline:
                return False
            self.baseline_claim_owner_slot = slot.slot_index
            if slot.state not in (
                ExplorerStep.STUDY_PRIMARY,
                ExplorerStep.ADOPT_REFERENCE,
                ExplorerStep.PREPARE_BASELINE,
            ):
                slot.state = (
                    ExplorerStep.ADOPT_REFERENCE
                    if self.workflow.reference_sessions
                    else ExplorerStep.PREPARE_BASELINE
                )
            return True

        if slot.state in (ExplorerStep.PREPARE_BASELINE, ExplorerStep.ADOPT_REFERENCE):
            slot.state = ExplorerStep.SELECT_DIRECTION
        if self.primary_study_owner_slot == slot.slot_index:
            return True
        if not self.workflow.target_profile_path.is_file():
            if self.primary_study_owner_slot is None and not self.workflow.reference_sessions:
                self.primary_study_owner_slot = slot.slot_index
                slot.state = ExplorerStep.STUDY_PRIMARY
                slot.study_mode = "cold_start"
                return True
            return False

        # Stage 3: Single-writer `--reference` ceiling refresh or `#0` baseline calibration
        # without freezing peer CPU exploration slots once `#0` and `target_profile.md` exist.
        if (
            self.workflow.reference_profile_needs_refresh
            or self.workflow.checkpoint.reference_profile_needs_refresh
        ):
            if self.primary_study_owner_slot in (None, slot.slot_index):
                if (
                    not self.workflow.checkpoint.inherited_target_profile_sha256
                    and self.workflow.target_profile_path.is_file()
                ):
                    self.workflow.checkpoint.inherited_target_profile_sha256 = hashlib.sha256(
                        self.workflow.target_profile_path.read_bytes()
                    ).hexdigest()
                self.primary_study_owner_slot = slot.slot_index
                slot.state = ExplorerStep.STUDY_PRIMARY
                slot.study_mode = "refresh_reference_ceiling"
            return True
        if (
            self.workflow.checkpoint.baseline_settled
            and not self.workflow.checkpoint.target_profile_baseline_calibrated
        ):
            if self.primary_study_owner_slot in (None, slot.slot_index):
                self.primary_study_owner_slot = slot.slot_index
                slot.state = ExplorerStep.STUDY_PRIMARY
                slot.study_mode = "calibrate_baseline"
            return True

        # Stage 4: Foundation is ready. Mid-run single-writer restudy (`restudy_impasse` /
        # `self_requested`) claims `primary_study_owner_slot` without freezing healthy peer slots.
        if self.workflow.checkpoint.impasse_restudy_pending and self.primary_study_owner_slot in (
            None,
            slot.slot_index,
        ):
            self.primary_study_owner_slot = slot.slot_index
            slot.state = ExplorerStep.STUDY_PRIMARY
            slot.study_mode = "restudy_impasse"
            return True

        return True

    async def execute_blind_check_step(
        self,
        slot: ExplorerSlot,
        agent: ExplorerAgent,
    ) -> None:
        """Run fresh cross-family blind `Checker` sign-off and apply approval, 1-shot prose fix, or Option-A respawn."""
        pending = slot.pending_conclusion
        if pending is None or slot.active_item_id is None:
            slot.state = ExplorerStep.SELECT_DIRECTION
            return
        eid = pending.exploration_id
        item = self.workflow.exploration_pool.get(eid)
        is_base = eid == BASELINE_ID
        is_finish = pending.action == "finish"

        spec = PublicationCandidateSpec(
            exploration_id=eid,
            is_baseline=is_base,
            publish=pending.publish,
            is_finish=is_finish,
            requested_adopted_conditions=pending.adopted_conditions,
            author_claim_headline=pending.analysis_summary,
            knowledge_note=pending.knowledge_note,
            working_mode_reflection=pending.working_mode_reflection,
        )
        check, checker_name, checker_model = await self.workflow.checker_sidecar.review_publication(
            [spec],
            author=agent,
        )
        verdict = check.verdicts[0]
        if verdict.falsified_landmark_labels:
            record_checker_falsified_landmarks(
                self.workflow.session_directory,
                verdict.falsified_landmark_labels,
                falsified_by_node_id=eid,
            )
            self.workflow.request_report_refresh()

        if verdict.approved:
            prior_status = item.status
            mature_updates: dict[str, Any] = {
                "status": "mature",
                "adopted_conditions": [] if is_base else list(verdict.adopted_conditions),
                "analysis_summary": pending.analysis_summary,
                "checker_name": checker_name,
                "checker_model": checker_model,
            }
            if pending.reusable_contributions is not None:
                mature_updates["reusable_contributions"] = list(pending.reusable_contributions)
            self.workflow.exploration_pool.update(eid, mature_updates)
            append_decision_ledger_entry(
                self.workflow.session_directory,
                candidate_id=eid,
                title=item.name,
                outcome="mature",
                rationale=verdict.reason,
            )
            if (
                pending.knowledge_note is not None
                and verdict.approve_knowledge_note
                and isinstance(pending.knowledge_note, KnowledgeNoteProposal)
            ):
                try:
                    await asyncio.to_thread(
                        commit_approved_knowledge_note,
                        self.workflow,
                        pending.knowledge_note,
                    )
                except (OSError, ValueError) as error:
                    logger.warning(
                        "Skipping approved knowledge note on #{}: {}",
                        eid,
                        error,
                    )

            if is_base:
                self.workflow.checkpoint.baseline_settled = True
                self.workflow.refresh_baseline_profile_calibration()

            promoted_item = self.workflow.exploration_pool.get(eid)
            is_closeout_candidate = bool(
                check.stop_confirmation is not None or (is_finish and not is_base)
            )
            use_resident_closeout = bool(
                is_closeout_candidate
                and self.workflow.is_resident_coordinator_enabled()
                and self.workflow.coordinator is not None
            )

            if use_resident_closeout:
                stop_cond_txt = (
                    check.stop_confirmation.stop_condition
                    if check.stop_confirmation is not None
                    else None
                )
                stop_ev_txt = (
                    check.stop_confirmation.reason
                    if check.stop_confirmation is not None
                    else verdict.reason
                )
                self.workflow.checkpoint.pending_closeout_candidate_id = eid
                self.workflow.checkpoint.pending_closeout_hook_due = True
                self.workflow.checkpoint.pending_stop_condition = stop_cond_txt
                self.workflow.checkpoint.pending_stop_evidence = stop_ev_txt
                self.workflow.checkpoint.pending_closeout_is_finish = bool(is_finish)
                self.workflow.save_checkpoint()
                cond_clause = (
                    f"confirmed stop_condition `{stop_cond_txt}`"
                    if stop_cond_txt
                    else "proposed `action='finish'` open-ended closeout"
                )
                self.workflow.emit_coordinator_event(
                    kind="closeout_request",
                    source="blind-checker",
                    candidate_id=eid,
                    coalesce_key="active_closeout",
                    summary=(
                        f"Blind Checker approved candidate `#{eid}` (`{item.name}`) and {cond_clause}: "
                        f"{stop_ev_txt}"
                    ),
                )
            else:
                await self.workflow.promotion_hooks.schedule_or_await(
                    promoted_item,
                    prior_status=prior_status,
                    wait=is_closeout_candidate,
                )
                if is_closeout_candidate:
                    rev = self.workflow.task.current_task
                    if check.stop_confirmation is not None:
                        self.workflow.task.record_stop(
                            TaskStop(
                                cause="condition",
                                reason=check.stop_confirmation.stop_condition,
                                revision_number=rev.revision_number if rev is not None else 1,
                                evidence=check.stop_confirmation.reason,
                            )
                        )
                    else:
                        self.workflow.task.record_stop(
                            TaskStop(
                                cause="condition",
                                reason="Verified final candidate deliverable",
                                revision_number=rev.revision_number if rev is not None else 1,
                                evidence=verdict.reason,
                            )
                        )
                elif (
                    self.workflow.is_resident_coordinator_enabled()
                    and not self.workflow.watchdog_sidecar_running
                ):
                    milestone_kind = (
                        f"Baseline `#0` (`{item.name}`) settled as `mature`"
                        if is_base
                        else f"Candidate `#{eid}` (`{item.name}`) promoted to `mature` (adopted: {list(verdict.adopted_conditions)})"
                    )
                    self.workflow.emit_coordinator_event(
                        kind="checkpoint_review",
                        source="blind-checker",
                        candidate_id=eid,
                        coalesce_key="stage_checkpoint",
                        summary=f"{milestone_kind}: {verdict.reason}",
                    )

            slot.active_item_id = None
            slot.pending_conclusion = None
            slot.prose_fix_used = False
            slot.feedback = None
            needs_fallback_calibration = (
                is_base
                and not self.workflow.checkpoint.target_profile_baseline_calibrated
                and self.primary_study_owner_slot in (None, slot.slot_index)
            )
            next_step = (
                ExplorerStep.STUDY_PRIMARY
                if needs_fallback_calibration
                else ExplorerStep.SELECT_DIRECTION
            )
            if next_step == ExplorerStep.STUDY_PRIMARY:
                slot.study_mode = "calibrate_baseline"
                self.primary_study_owner_slot = slot.slot_index
            EXPLORER_STATE_GRAPH.validate_transition(ExplorerStep.BLIND_CHECK, next_step)
            slot.state = next_step
            self.wake_all()
            return

        if verdict.rejection_kind == "prose_only" and not slot.prose_fix_used and not is_base:
            slot.prose_fix_used = True
            slot.pending_conclusion = None
            slot.feedback = verdict.reason
            self.workflow.exploration_pool.update(eid, status="exploring")
            EXPLORER_STATE_GRAPH.validate_transition(
                ExplorerStep.BLIND_CHECK,
                ExplorerStep.CONCLUDE_EXPLORATION,
            )
            slot.state = ExplorerStep.CONCLUDE_EXPLORATION
            return

        if is_base:
            slot.pending_conclusion = None
            slot.feedback = verdict.reason
            self.workflow.exploration_pool.update(eid, status="exploring")
            slot.state = ExplorerStep.CONCLUDE_EXPLORATION
            return

        # Stage: Option-A directional, premise, parity, regression, or bloat rejection on `#1+`.
        patch_path = self.workflow.exploration_pool.item_file(
            eid, "workspace.patch", name=item.name
        )
        if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
            with suppress(OSError, subprocess.SubprocessError, ValueError):
                await asyncio.to_thread(
                    archive_retired_workspace,
                    Path(item.code_workspace_path),
                    patch_path,
                )

        if verdict.invalidate_measurements:
            self.workflow.exploration_pool.invalidate_measurements(
                eid,
                f"Blind Checker invalidated measurements ({verdict.rejection_kind}): {verdict.reason}",
                retire=True,
                pending_analysis_summary=pending.analysis_summary,
                pending_reusable_contributions=pending.reusable_contributions,
                checker_name=checker_name,
                checker_model=checker_model,
            )
        else:
            pool_updates: dict[str, Any] = {
                "status": "retired",
                "branch_stop_reason": f"Blind Checker rejected ({verdict.rejection_kind}): {verdict.reason}",
                "analysis_summary": pending.analysis_summary,
                "checker_name": checker_name,
                "checker_model": checker_model,
            }
            if pending.reusable_contributions is not None:
                pool_updates["reusable_contributions"] = list(pending.reusable_contributions)
            self.workflow.exploration_pool.update(eid, pool_updates)
        append_decision_ledger_entry(
            self.workflow.session_directory,
            candidate_id=eid,
            title=item.name,
            outcome="retired (checker rejection)",
            rationale=verdict.reason,
        )
        self.workflow.record_checker_directional_rejection(eid, verdict.reason)

        autopsy = DeadEndAutopsy(
            attempted_route=f"#{eid} ({item.name}): {item.description}",
            physical_falsification=verdict.reason,
            archived_patch_path=str(patch_path) if patch_path.is_file() else None,
        )
        briefing = self.build_slot_depoisoned_briefing(
            slot,
            reason=verdict.reason,
            latest_autopsy=autopsy,
        )
        await agent.kick_and_respawn(
            KickDirective(
                reason=f"Checker Option-A directional/bloat rejection on #{eid}: {verdict.reason[:180]}",
                sender=checker_name,
                briefing=briefing,
            )
        )
        slot.active_item_id = None
        slot.pending_conclusion = None
        slot.prose_fix_used = False
        slot.feedback = None
        next_step = (
            ExplorerStep.STUDY_PRIMARY
            if self.should_route_slot_to_impasse_study(slot)
            else ExplorerStep.SELECT_DIRECTION
        )
        EXPLORER_STATE_GRAPH.validate_transition(ExplorerStep.BLIND_CHECK, next_step)
        slot.state = next_step
        self.wake_all()

    async def fast_promote_unmodified_baseline(
        self,
        slot: ExplorerSlot,
        item: ExplorationItem,
        *,
        analysis_summary: str,
        reusable_contributions: Sequence[str] | None = None,
    ) -> ExplorerStep:
        """Promote an unmodified `#0` baseline measured by `Experimenter` directly to `mature`."""
        prior_status = item.status
        mature_updates: dict[str, Any] = {
            "status": "mature",
            "adopted_conditions": [],
            "analysis_summary": analysis_summary,
            "checker_name": None,
            "checker_model": None,
        }
        if reusable_contributions is not None:
            mature_updates["reusable_contributions"] = list(reusable_contributions)
        self.workflow.exploration_pool.update(BASELINE_ID, mature_updates)
        append_decision_ledger_entry(
            self.workflow.session_directory,
            candidate_id=BASELINE_ID,
            title=item.name,
            outcome="mature",
            rationale=(
                f"Unmodified baseline `#0` measured with valid metrics by "
                f"`{item.experimenter_name}` and fast-promoted directly without independent "
                f"Checker blind review: {analysis_summary}"
            ),
        )
        self.workflow.checkpoint.baseline_settled = True
        self.workflow.refresh_baseline_profile_calibration()
        promoted_item = self.workflow.exploration_pool.get(BASELINE_ID)
        await self.workflow.promotion_hooks.schedule_or_await(
            promoted_item,
            prior_status=prior_status,
            wait=False,
        )
        if (
            self.workflow.is_resident_coordinator_enabled()
            and not self.workflow.watchdog_sidecar_running
        ):
            self.workflow.emit_coordinator_event(
                kind="checkpoint_review",
                source="baseline-fast-track",
                candidate_id=BASELINE_ID,
                coalesce_key="stage_checkpoint",
                summary=f"Baseline `#0` (`{item.name}`) settled as `mature`: {analysis_summary}",
            )
        slot.active_item_id = None
        slot.pending_conclusion = None
        slot.prose_fix_used = False
        slot.feedback = None
        needs_fallback_calibration = (
            not self.workflow.checkpoint.target_profile_baseline_calibrated
            and self.primary_study_owner_slot in (None, slot.slot_index)
        )
        next_step = (
            ExplorerStep.STUDY_PRIMARY
            if needs_fallback_calibration
            else ExplorerStep.SELECT_DIRECTION
        )
        if next_step == ExplorerStep.STUDY_PRIMARY:
            slot.study_mode = "calibrate_baseline"
            self.primary_study_owner_slot = slot.slot_index
        self.wake_all()
        return next_step

    async def settle_retired_candidate(
        self,
        slot: ExplorerSlot,
        item: ExplorationItem,
        *,
        reason: str,
        continue_as_parent: bool = False,
        reusable_contributions: Sequence[str] | None = None,
        outcome: str = "retired",
        analysis_summary: str | None = None,
    ) -> None:
        """Settle `item` as `retired`, archive its diff, and wake peer Explorer slots."""
        eid = item.exploration_id
        assert eid is not None
        patch_path = self.workflow.exploration_pool.item_file(
            eid, "workspace.patch", name=item.name
        )
        if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
            with suppress(OSError, subprocess.SubprocessError, ValueError):
                await asyncio.to_thread(
                    archive_retired_workspace,
                    Path(item.code_workspace_path),
                    patch_path,
                )
        resolved_summary = (
            analysis_summary.strip()
            if analysis_summary is not None and analysis_summary.strip()
            else reason
        )
        retired_updates: dict[str, Any] = {
            "status": "retired",
            "branch_stop_reason": reason,
            "analysis_summary": resolved_summary,
        }
        if reusable_contributions is not None:
            retired_updates["reusable_contributions"] = list(reusable_contributions)
        self.workflow.exploration_pool.update(eid, retired_updates)
        append_decision_ledger_entry(
            self.workflow.session_directory,
            candidate_id=eid,
            title=item.name,
            outcome=outcome,
            rationale=reason,
        )
        slot.active_item_id = None
        slot.continuation_parent_id = eid if continue_as_parent else None
        slot.pending_conclusion = None
        slot.prose_fix_used = False
        slot.feedback = None
        self.wake_all()

    def should_route_slot_to_impasse_study(
        self,
        slot: ExplorerSlot,
        *,
        newly_settled_item: ExplorationItem | None = None,
    ) -> bool:
        """Claim single-writer `STUDY_PRIMARY` (`restudy_impasse`) when hardware-evaluated frontier advances stalled."""
        if (
            self.workflow.checkpoint.impasse_restudy_pending
            or self.primary_study_owner_slot not in (None, slot.slot_index)
        ):
            return False
        if newly_settled_item is not None and is_zero_hardware_local_retirement(newly_settled_item):
            return False
        impasse_streak = max(
            1,
            int(self.workflow.effective_exploration_policy().impasse_restudy_streak),
        )
        items = self.workflow.exploration_pool.list()
        settled = [
            it
            for it in items
            if it.exploration_id != BASELINE_ID
            and it.status in ("mature", "retired")
            and not is_zero_hardware_local_retirement(it)
        ]
        hardware_settled_delta = (
            len(settled) - self.workflow.checkpoint.last_impasse_restudy_settled_count
        )
        self_retire_escalation = measure_self_retire_escalation(
            items,
            active_explorer_slots=read_active_explorer_slot_count(self.workflow.session_directory),
        )
        net_state = (self.workflow.checkpoint.network_reachability or "").strip().lower()
        closed_door_streak = (
            count_trailing_closed_door_candidates(items) if net_state != "offline" else 0
        )
        if (
            hardware_settled_delta < impasse_streak
            and not self_retire_escalation
            and closed_door_streak < impasse_streak
        ):
            return False
        landmarks = read_reference_landmarks(self.workflow.session_directory)
        stagnant_streak = (
            compute_settled_since_primary_advance(items, landmarks=landmarks)
            if hardware_settled_delta >= impasse_streak
            else 0
        )
        ref_lag = (
            count_settled_candidates_behind_external_reference(
                self.workflow.session_directory,
                items,
            )
            if hardware_settled_delta >= impasse_streak
            else 0
        )
        tail = settled[-impasse_streak:] if hardware_settled_delta >= impasse_streak else []
        if (
            self_retire_escalation
            or closed_door_streak >= impasse_streak
            or stagnant_streak >= impasse_streak
            or ref_lag >= impasse_streak
            or (len(tail) == impasse_streak and all(it.status == "retired" for it in tail))
        ):
            self.workflow.checkpoint.last_impasse_restudy_settled_count = len(settled)
            self.workflow.checkpoint.impasse_restudy_pending = True
            slot.study_mode = "restudy_impasse"
            self.primary_study_owner_slot = slot.slot_index
            if (
                self.workflow.is_resident_coordinator_enabled()
                and not self.workflow.watchdog_sidecar_running
            ):
                impasse_reasons: list[str] = []
                if self_retire_escalation:
                    impasse_reasons.append(f"local self-retire streak (`{self_retire_escalation}`)")
                if closed_door_streak >= impasse_streak:
                    impasse_reasons.append(
                        f"`{closed_door_streak}` consecutive closed-door candidates with zero external primary sources"
                    )
                if stagnant_streak >= impasse_streak:
                    impasse_reasons.append(
                        f"`{stagnant_streak}` consecutive settled candidates without primary advance"
                    )
                if ref_lag >= impasse_streak:
                    impasse_reasons.append(
                        f"`{ref_lag}` settled candidates lagging external reference floors"
                    )
                if len(tail) == impasse_streak and all(it.status == "retired" for it in tail):
                    tail_ids = ", ".join(f"`#{it.exploration_id}`" for it in tail)
                    impasse_reasons.append(
                        f"all `{impasse_streak}` recent settled candidates retired ({tail_ids})"
                    )
                slot_label = (
                    slot.agent.get_full_name()
                    if slot.agent is not None
                    else (slot.saved_agent_name or f"slot-{slot.slot_index}")
                )
                self.workflow.emit_coordinator_event(
                    kind="checkpoint_review",
                    source="explorer-impasse",
                    coalesce_key="impasse_checkpoint",
                    summary=(
                        f"Adverse impasse checkpoint triggered ({'; '.join(impasse_reasons)}); "
                        f"`{slot_label}` routed to `restudy_impasse`. Audit whether shared "
                        "evaluation budgets, hardware concurrency, proxy splits, starting "
                        "baseline floor, or role allocations are blocking progress."
                    ),
                )
            return True
        return False

    def default_reset_origin(self) -> ExplorerStep:
        """Return the baseline-aware clean origin step for an unbound `ExplorerSlot`."""
        if self.workflow.has_baseline_item():
            return ExplorerStep.SELECT_DIRECTION
        if self.workflow.reference_sessions:
            return ExplorerStep.ADOPT_REFERENCE
        return ExplorerStep.PREPARE_BASELINE

    def build_quota_failover_briefing(
        self,
        slot: ExplorerSlot,
        *,
        prior_member: str,
        reason: str,
        record_draft: Path | None = None,
        spec_draft: Path | None = None,
    ) -> Turn1Briefing:
        """Synthesize a `kind='boundary'` `Turn1Briefing` preserving in-flight work across 429 profile failover."""
        base = self.build_slot_depoisoned_briefing(slot, reason=reason)
        facts = list(base.verified_code_and_env_facts)
        active_eid = slot.active_item_id
        if active_eid:
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(active_eid)
                item_dir = self.workflow.exploration_pool.item_directory(active_eid, item.name)
                ws_summary = ""
                if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
                    ws_lines = collect_workspace_numstat_lines(Path(item.code_workspace_path))
                    if ws_lines:
                        ws_summary = "\n" + "\n".join(ws_lines)
                facts.append(
                    VerifiedFact(
                        source=str((item_dir / item.exploration_record_path).resolve()),
                        fact=(
                            f"Preserved in-flight node `#{active_eid}` (`{item.name}`) at step "
                            f"`{slot.state}` (status=`{item.status}`, workspace=`{item.code_workspace_path}`). "
                            f"Previous account profile on `{prior_member}` hit quota exhaustion; "
                            f"continue directly from the existing workspace and drafts without re-starting.{ws_summary}"
                        ),
                    )
                )
        for label, draft_path in (
            ("record_draft.md", record_draft),
            ("spec_draft.md", spec_draft),
        ):
            if draft_path is not None and draft_path.is_file():
                with suppress(OSError):
                    if draft_path.stat().st_size > 0:
                        facts.append(
                            VerifiedFact(
                                source=str(draft_path.resolve()),
                                fact=f"Preserved slot draft `{label}` on disk (`{draft_path.resolve()}`): inspect and continue or refine before submitting.",
                            )
                        )
        stage_goal = (
            f"Resume candidate `#{active_eid}` in `{slot.state}` on the failover account profile, "
            f"inspecting the preserved workspace and slot drafts first before completing the current step."
            if active_eid
            else f"Resume `{slot.state}` cleanly on the failover account profile."
        )
        return Turn1Briefing(
            kind="boundary",
            clarified_stage_goal=stage_goal,
            applicable_principles=base.applicable_principles,
            verified_code_and_env_facts=tuple(facts),
            falsified_dead_ends=base.falsified_dead_ends,
            invariants_and_acceptance=base.invariants_and_acceptance,
        )

    def apply_in_flight_kick_reset(
        self,
        slot: ExplorerSlot,
        kick: AgentKickedTurnError,
    ) -> None:
        """Apply `preserve_node` in-place continuation or retire a poisoned node back to a clean origin."""
        preserve_in_place = False
        if slot.active_item_id == BASELINE_ID:
            preserve_in_place = slot.state in (
                ExplorerStep.IMPLEMENT_AND_PROBE,
                ExplorerStep.CONCLUDE_EXPLORATION,
            )
            if preserve_in_place:
                target = slot.state
                slot.preserve_existing_drafts_once = True
            else:
                target = self.default_reset_origin()
        elif slot.active_item_id:
            eid = slot.active_item_id
            item_alive = False
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(eid)
                item_alive = item.status in (
                    "exploring",
                    "pending_confirmation",
                    "queued_for_experiment",
                    "experimenting",
                )
                if slot.kick_preserve_node and item_alive:
                    if item.status == "pending_confirmation":
                        self.workflow.exploration_pool.update(eid, status="exploring")
                    preserve_in_place = True
                elif item.status in ("exploring", "pending_confirmation"):
                    self.workflow.exploration_pool.update(
                        eid,
                        status="retired",
                        branch_stop_reason=f"Watchdog circuit-breaker respawn: {kick.directive.reason}",
                    )
                    append_decision_ledger_entry(
                        self.workflow.session_directory,
                        candidate_id=eid,
                        title=item.name,
                        outcome="retired (watchdog respawn)",
                        rationale=kick.directive.reason,
                    )
            if preserve_in_place:
                target = (
                    ExplorerStep.CONCLUDE_EXPLORATION
                    if slot.state == ExplorerStep.CONCLUDE_EXPLORATION
                    else ExplorerStep.IMPLEMENT_AND_PROBE
                )
                slot.preserve_existing_drafts_once = True
            else:
                slot.active_item_id = None
                slot.preserve_existing_drafts_once = False
                requested = slot.kick_reset_target
                if requested == ExplorerStep.STUDY_PRIMARY and self.primary_study_owner_slot in (
                    None,
                    slot.slot_index,
                ):
                    target = ExplorerStep.STUDY_PRIMARY
                elif not self.workflow.has_baseline_item():
                    target = (
                        requested
                        if requested
                        in (ExplorerStep.ADOPT_REFERENCE, ExplorerStep.PREPARE_BASELINE)
                        else self.default_reset_origin()
                    )
                else:
                    target = ExplorerStep.SELECT_DIRECTION
        else:
            slot.preserve_existing_drafts_once = False
            requested = slot.kick_reset_target
            if requested == ExplorerStep.STUDY_PRIMARY and self.primary_study_owner_slot in (
                None,
                slot.slot_index,
            ):
                target = ExplorerStep.STUDY_PRIMARY
            elif not self.workflow.has_baseline_item():
                target = (
                    requested
                    if requested in (ExplorerStep.ADOPT_REFERENCE, ExplorerStep.PREPARE_BASELINE)
                    else self.default_reset_origin()
                )
            else:
                target = ExplorerStep.SELECT_DIRECTION

        slot.kick_reset_target = None
        slot.kick_preserve_node = False
        if target == ExplorerStep.STUDY_PRIMARY:
            slot.study_mode = "self_requested"
        EXPLORER_STATE_GRAPH.validate_transition(
            slot.state,
            target,
            trigger="kick_and_respawn",
            is_kick_reset=True,
            preserve_in_place=preserve_in_place,
        )
        slot.state = target
        if not preserve_in_place:
            if self._return_direction(slot):
                self.wake_all(reconsider_parked=False)
            slot.pending_conclusion = None
            slot.prose_fix_used = False
            slot.live_focus = None
            slot.feedback = None

    def _locked_slot_model_family(self, slot: ExplorerSlot) -> str | None:
        """Return the locked model family for `slot` while `slot.active_item_id` is unsettled.

        Enforces the single-node family invariant: an exploration node never switches across
        model families mid-node. When a family remains configured and is temporarily quota-depleted,
        the slot waits for same-family recovery; when the operator explicitly removes that family
        from `Explorer`'s declared quotas (`has_configured_role_family == False`), `run_slot_loop`
        retires the unsettled node deterministically without starting a cross-family LLM turn.
        """
        if slot.active_item_id is None:
            return None
        if slot.agent is not None:
            cfg = slot.agent.agent_runtime.agent_config
            return infer_model_family(cfg.harness, cfg.model)
        if slot.preferred_settings is not None:
            return infer_model_family(slot.preferred_settings[0], slot.preferred_settings[1])
        with suppress(FileNotFoundError):
            bound_item = self.workflow.exploration_pool.get(slot.active_item_id)
            member_lookup = bound_item.explorer_name or slot.saved_agent_name
            saved_harnesses = (
                find_saved_member_harnesses(
                    self.workflow.session_directory,
                    EXPLORERS_WORKGROUP_NAME,
                    member_lookup,
                    include_seat_lineage=True,
                )
                if member_lookup
                else ()
            )
            item_harness = saved_harnesses[0] if saved_harnesses else ""
            if bound_item.explorer_model or item_harness:
                return infer_model_family(item_harness, bound_item.explorer_model)
        if slot.saved_agent_name:
            saved_harnesses = find_saved_member_harnesses(
                self.workflow.session_directory,
                EXPLORERS_WORKGROUP_NAME,
                slot.saved_agent_name,
                include_seat_lineage=True,
            )
            if saved_harnesses:
                return infer_model_family(saved_harnesses[0], None)
            saved_cfg = self.workflow.resolve_saved_member_agent_config(
                ExplorerAgent.role_name,
                slot.saved_agent_name,
            )
            if saved_cfg is not None and (saved_cfg.model or saved_cfg.harness):
                return infer_model_family(saved_cfg.harness, saved_cfg.model)
        return None

    def _slot_effective_model_family(self, slot: ExplorerSlot) -> str | None:
        """Infer the model family currently held or preferred by `slot` (bound or unbound)."""
        if slot.agent is not None:
            cfg = slot.agent.agent_runtime.agent_config
            return infer_model_family(cfg.harness, cfg.model)
        if slot.active_item_id is not None:
            return self._locked_slot_model_family(slot)
        if slot.preferred_settings is not None:
            return infer_model_family(slot.preferred_settings[0], slot.preferred_settings[1])
        if slot.saved_agent_name:
            saved_cfg = self.workflow.resolve_saved_member_agent_config(
                ExplorerAgent.role_name,
                slot.saved_agent_name,
            )
            if saved_cfg is not None and (saved_cfg.model or saved_cfg.harness):
                return infer_model_family(saved_cfg.harness, saved_cfg.model)
        return None

    def _should_yield_seat_to_bound_overflow(self, candidate_slot: ExplorerSlot) -> bool:
        """Return whether `candidate_slot` is among the excess regular slots needed by draining overflow nodes.

        Computes the exact seat budget left after accounting for active non-yielding regular slots
        and draining bound overflow slots (`slot_index >= authorized`, `active_item_id is not None`,
        `state != AWAIT_EXPERIMENT`). Passive `AWAIT_EXPERIMENT` regular slots holding a live agent
        yield first, followed only by the highest-index idle unbound regular slots needed to cover
        the overflow deficit, avoiding thundering-herd self-retirement when 1 overflow node drains.
        """
        authorized = self.workflow.authorized_explorer_slots()
        if candidate_slot.slot_index >= authorized:
            return False
        if (
            self.primary_study_owner_slot == candidate_slot.slot_index
            or self.baseline_claim_owner_slot == candidate_slot.slot_index
        ):
            return False
        is_unbound_regular = candidate_slot.active_item_id is None
        is_passive_await_with_agent = (
            candidate_slot.active_item_id is not None
            and candidate_slot.state == ExplorerStep.AWAIT_EXPERIMENT
            and candidate_slot.agent is not None
        )
        if not (is_unbound_regular or is_passive_await_with_agent):
            return False

        scheduler = self.workflow.agent_scheduler
        draining_overflow: list[tuple[ExplorerSlot, str | None]] = []
        for peer in self.slots:
            if (
                peer.slot_index < authorized
                or peer.active_item_id is None
                or peer.state == ExplorerStep.AWAIT_EXPERIMENT
            ):
                continue
            peer_family = self._locked_slot_model_family(peer)
            if peer_family is not None and (
                not scheduler.has_configured_role_family(ExplorerAgent, peer_family)
                or not scheduler.has_healthy_role_quota(
                    ExplorerAgent,
                    required_family=peer_family,
                )
            ):
                continue
            draining_overflow.append((peer, peer_family))
        if not draining_overflow:
            return False

        family_caps: dict[str, int | None] = {}
        for settings, limit in tuple(scheduler.quotas.get(ExplorerAgent, {}).items()):
            if scheduler.is_pair_exhausted(settings[0], settings[1]):
                continue
            fam = infer_model_family(settings[0], settings[1])
            slot_cap = scheduler.max_role_slots(ExplorerAgent, limit, settings=settings)
            if slot_cap is None:
                family_caps[fam] = None
            elif fam not in family_caps:
                family_caps[fam] = slot_cap
            elif family_caps[fam] is not None:
                family_caps[fam] = int(family_caps[fam] or 0) + slot_cap

        committed_total = len(draining_overflow)
        committed_by_family: Counter[str] = Counter(
            fam for _, fam in draining_overflow if fam is not None
        )
        yieldable_regular: list[ExplorerSlot] = []
        for reg in self.slots:
            if reg.slot_index >= authorized:
                continue
            reg_is_foundation = (
                self.primary_study_owner_slot == reg.slot_index
                or self.baseline_claim_owner_slot == reg.slot_index
            )
            reg_yieldable = not reg_is_foundation and (
                reg.active_item_id is None
                or (reg.state == ExplorerStep.AWAIT_EXPERIMENT and reg.agent is not None)
            )
            if reg_yieldable:
                yieldable_regular.append(reg)
            else:
                committed_total += 1
                if (reg_fam := self._slot_effective_model_family(reg)) is not None:
                    committed_by_family[reg_fam] += 1

        available_total = max(0, authorized - committed_total)
        available_by_family: dict[str, int | None] = {
            fam: (None if cap is None else max(0, cap - committed_by_family[fam]))
            for fam, cap in family_caps.items()
        }
        # Keep active `SELECT_DIRECTION` slots running in ascending index order; passive
        # `AWAIT_EXPERIMENT` holders and highest-index unbound slots fall outside the kept budget.
        ordered_yieldable = sorted(
            yieldable_regular,
            key=lambda s: (0 if s.active_item_id is None else 1, s.slot_index),
        )
        kept_total = 0
        kept_by_family: Counter[str] = Counter()
        for reg in ordered_yieldable:
            reg_fam = self._slot_effective_model_family(reg)
            fam_avail = available_by_family.get(reg_fam) if reg_fam is not None else None
            can_keep = kept_total < available_total and (
                reg_fam is None
                or reg_fam not in available_by_family
                or fam_avail is None
                or kept_by_family[reg_fam] < fam_avail
            )
            if reg is candidate_slot:
                return not can_keep
            if can_keep:
                kept_total += 1
                if reg_fam is not None:
                    kept_by_family[reg_fam] += 1
        return False

    async def _discard_idle_slot_agent(
        self,
        slot: ExplorerSlot,
        *,
        clear_saved_name: bool,
    ) -> bool:
        """Close an idle `slot.agent` and clear stale preferences, waking waiting peers."""
        agent = slot.agent
        if (
            agent is None
            or agent.foreground_turn_lock.locked()
            or agent.agent_runtime.turn_active
            or agent.state in (AgentState.RETIRED, AgentState.FAILED)
        ):
            return False
        await agent.workgroup.discard_member(agent, forget_saved_name=True)
        slot.agent = None
        slot.preferred_settings = None
        slot.preferred_profile = None
        if clear_saved_name:
            slot.saved_agent_name = None
        self.workflow.save_checkpoint()
        self.wake_all(reconsider_parked=False)
        return True

    async def _yield_idle_slot_agent_preserving_identity(self, slot: ExplorerSlot) -> bool:
        """Close `slot.agent` to free a scheduler seat for a draining overflow node without bumping `-2`."""
        agent = slot.agent
        if agent is None:
            return False
        if (
            agent.foreground_turn_lock.locked()
            or agent.agent_runtime.turn_active
            or agent.state in (AgentState.RETIRED, AgentState.FAILED)
        ):
            return False
        cfg = agent.agent_runtime.agent_config
        prior_slot = self.workflow.agent_scheduler.active_agents.get(agent)
        slot.preferred_settings = (
            prior_slot[1]
            if prior_slot is not None
            else (canonical_harness_name(cfg.harness), cfg.model, cfg.effort)
        )
        slot.preferred_profile = (agent.specialty, cfg.skills, cfg.knowledge_bases)
        preserved_name = agent.agent_name
        await agent.workgroup.discard_member(agent, forget_saved_name=False)
        slot.agent = None
        slot.saved_agent_name = preserved_name
        self.workflow.save_checkpoint()
        self.wake_all(reconsider_parked=False)
        return True

    async def _settle_removed_family_slot(
        self,
        slot: ExplorerSlot,
        *,
        locked_family: str,
        record_draft: Path,
        spec_draft: Path,
    ) -> None:
        """Deterministically retire an unsettled node whose locked model family was removed from `Explorer`.

        Preserves the node's original `explorer_name`, `explorer_model`, `workspace.patch`, and any
        completed `measurements` / `artifacts/` without launching a cross-family LLM turn, then
        resets `slot` back to a clean unbound origin so currently configured families can start
        fresh nodes legally.
        """
        eid = slot.active_item_id
        if eid is None:
            return

        prior_model_label: str | None = None
        async with self._slot_lock(slot.slot_index):
            prior_agent = slot.agent
            prior_short_name = (
                prior_agent.agent_name if prior_agent is not None else slot.saved_agent_name
            )
            if prior_agent is not None:
                prior_model_label = (
                    prior_agent.agent_runtime.model_selection()[0]
                    or prior_agent.agent_runtime.agent_config.model
                )
                prior_full = prior_agent.get_full_name()
                await prior_agent.workgroup.discard_member(prior_agent, forget_saved_name=True)
                clear_pending_turn1_briefing(
                    self.workflow.workflow_runtime_directory,
                    prior_full,
                )
                slot.agent = None
            if slot.pending_failover_briefing_member:
                clear_pending_turn1_briefing(
                    self.workflow.workflow_runtime_directory,
                    slot.pending_failover_briefing_member,
                )
                slot.pending_failover_briefing_member = None
            slot.preferred_settings = None
            slot.preferred_profile = None
            if slot.slot_index >= self.workflow.authorized_explorer_slots():
                slot.saved_agent_name = None
            elif prior_short_name and (
                prior_agent is not None
                or bool(
                    find_saved_member_harnesses(
                        self.workflow.session_directory,
                        EXPLORERS_WORKGROUP_NAME,
                        prior_short_name,
                    )
                )
            ):
                group = self.workflow.workgroups.ensure(EXPLORERS_WORKGROUP_NAME)
                slot.saved_agent_name = group.allocate_successor_member_name(prior_short_name)
            else:
                slot.saved_agent_name = prior_short_name

        item: ExplorationItem | None = None
        with suppress(FileNotFoundError):
            item = self.workflow.exploration_pool.get(eid)

        if item is not None:
            if eid == BASELINE_ID:
                if item.status != "mature":
                    has_valid_base_metrics = any(
                        m.status == "valid" and m.value is not None for m in item.measurements
                    )
                    has_no_eval_spec = (
                        not (item.experiment_spec or "").strip() and not item.target_metrics
                    )
                    unmodified_base = await asyncio.to_thread(
                        self.workflow.is_baseline_workspace_unmodified,
                        item,
                    )
                    if unmodified_base and (has_valid_base_metrics or has_no_eval_spec):
                        next_step = await self.fast_promote_unmodified_baseline(
                            slot,
                            item,
                            analysis_summary=(
                                f"Unmodified baseline `#0` settled deterministically by host after "
                                f"model family `{locked_family}` was removed from Explorer allocations."
                            ),
                        )
                        slot.state = next_step
                        record_draft.unlink(missing_ok=True)
                        spec_draft.unlink(missing_ok=True)
                        self.workflow.save_checkpoint()
                        self.workflow.publish_agent_states()
                        return
                    self.workflow.exploration_pool.remove_unsettled_baseline()
                    if self.baseline_claim_owner_slot == slot.slot_index:
                        self.baseline_claim_owner_slot = None
            elif item.status not in ("mature", "retired"):
                recorded_model = item.explorer_model or prior_model_label or locked_family
                preserved_parts: list[str] = ["workspace.patch (if modified)"]
                if item.measurements:
                    preserved_parts.append(f"{len(item.measurements)} recorded measurement(s)")
                artifacts_dir = (
                    self.workflow.exploration_pool.item_directory(eid, item.name)
                    / ARTIFACTS_DIR_NAME
                )
                if artifacts_dir.is_dir():
                    with suppress(OSError):
                        if any(artifacts_dir.iterdir()):
                            preserved_parts.append("raw artifacts/")
                stop_reason = (
                    f"Retired deterministically without cross-family continuation after original "
                    f"model family `{locked_family}` (`{recorded_model}`) was removed from "
                    f"configured Explorer allocations ({', '.join(preserved_parts)} preserved on "
                    "disk for reuse by subsequent branches)."
                )
                pending = slot.pending_conclusion
                await self.settle_retired_candidate(
                    slot,
                    item,
                    reason=stop_reason,
                    reusable_contributions=(
                        pending.reusable_contributions if pending is not None else None
                    ),
                    outcome="retired (model family removed)",
                    analysis_summary=(pending.analysis_summary if pending is not None else None),
                )

        slot.active_item_id = None
        slot.continuation_parent_id = None
        slot.pending_conclusion = None
        slot.prose_fix_used = False
        slot.live_focus = None
        slot.feedback = None
        slot.kick_reset_target = None
        slot.kick_preserve_node = False
        slot.preserve_existing_drafts_once = False
        slot.state = self.default_reset_origin()
        record_draft.unlink(missing_ok=True)
        spec_draft.unlink(missing_ok=True)
        self.workflow.save_checkpoint()
        self.workflow.publish_agent_states()
        self.workflow.request_report_refresh()
        self.wake_all()

    def _session_has_other_live_progress(self, waiting_slot: ExplorerSlot) -> bool:
        """Return whether sibling Explorer families or Experimenter runs can still advance."""
        if self.workflow.agent_scheduler.has_healthy_role_quota(ExplorerAgent):
            for peer in self.slots:
                if peer is waiting_slot:
                    continue
                peer_family = self._locked_slot_model_family(peer)
                if peer_family is None or self.workflow.agent_scheduler.has_healthy_role_quota(
                    ExplorerAgent,
                    required_family=peer_family,
                ):
                    return True
        return bool(self.workflow.experiments.active_leases) or bool(
            self.workflow.experiments.fifo_queue
        )

    async def _retire_slot_agent_if_over_quota(
        self,
        slot: ExplorerSlot,
        *,
        record_draft: Path | None = None,
        spec_draft: Path | None = None,
    ) -> bool:
        """Retire idle over-quota `slot.agent` under `self._slot_lock(slot.slot_index)`, preserving Turn-1 state."""
        agent = slot.agent
        if agent is None or agent.state in (AgentState.RETIRED, AgentState.FAILED):
            return False
        if (
            agent.foreground_turn_lock.locked()
            or agent.agent_runtime.turn_active
            or not self.workflow.agent_scheduler.is_agent_over_quota(agent)
        ):
            return False
        locked_family = self._locked_slot_model_family(slot)
        family_still_configured = locked_family is None or (
            self.workflow.agent_scheduler.has_configured_role_family(ExplorerAgent, locked_family)
        )
        if (
            locked_family is not None
            and family_still_configured
            and not self.workflow.agent_scheduler.has_healthy_role_quota(
                ExplorerAgent,
                required_family=locked_family,
            )
        ):
            return False
        prior_full_name = agent.get_full_name()
        draft_dir = self.workflow.workflow_runtime_directory / "drafts" / f"slot-{slot.slot_index}"
        rec_path = record_draft or (draft_dir / "record_draft.md")
        spc_path = spec_draft or (draft_dir / "spec_draft.md")
        failover_briefing: Turn1Briefing | None = None
        if slot.active_item_id is not None and family_still_configured:
            slot.preserve_existing_drafts_once = True
            failover_briefing = await asyncio.to_thread(
                self.build_quota_failover_briefing,
                slot,
                prior_member=prior_full_name,
                reason="Live backend/model allocation switch",
                record_draft=rec_path,
                spec_draft=spc_path,
            )
        if not await agent.retire_if_over_quota():
            return False
        if failover_briefing is not None:
            write_pending_turn1_briefing(
                self.workflow.workflow_runtime_directory,
                prior_full_name,
                kind="boundary",
                reason=f"Live backend/model switch from {prior_full_name}",
                role=agent.role_name,
                slot_reserved=True,
                briefing=failover_briefing,
            )
            slot.pending_failover_briefing_member = prior_full_name
        slot.agent = None
        slot.preferred_settings = None
        slot.preferred_profile = None
        if family_still_configured or slot.slot_index < self.workflow.authorized_explorer_slots():
            slot.saved_agent_name = agent.workgroup.allocate_successor_member_name(agent.agent_name)
        else:
            slot.saved_agent_name = None
        self.workflow.save_checkpoint()
        return True

    async def _rotate_slot_agent_if_needed(
        self,
        slot: ExplorerSlot,
        agent: ExplorerAgent,
    ) -> bool:
        """Retire a watermark-degraded `ExplorerAgent` into `RETIRED` and advance `slot` onto `explorer-N-2`."""
        reason = check_boundary_rotation_due(agent)
        if reason is None:
            return False
        async with self._slot_lock(slot.slot_index):
            if slot.agent is not agent or agent.state in (AgentState.RETIRED, AgentState.FAILED):
                return False
            cfg = agent.agent_runtime.agent_config
            prior_slot = self.workflow.agent_scheduler.active_agents.get(agent)
            slot.preferred_settings = (
                prior_slot[1]
                if prior_slot is not None
                else (canonical_harness_name(cfg.harness), cfg.model, cfg.effort)
            )
            slot.preferred_profile = (agent.specialty, cfg.skills, cfg.knowledge_bases)
            if slot.active_item_id is not None:
                slot.preserve_existing_drafts_once = True
            successor_name = await retire_agent_onto_successor_seat(agent, reason=reason)
            slot.agent = None
            slot.saved_agent_name = successor_name
            slot.pending_failover_briefing_member = None
            self.workflow.save_checkpoint()
            self.workflow.publish_agent_states()
            return True

    def _resolve_slot_preferred_settings(
        self,
        slot: ExplorerSlot,
    ) -> tuple[
        Any,
        tuple[str, tuple[str, ...]] | tuple[str, tuple[str, ...], tuple[str, ...]] | None,
    ]:
        """Resolve `(preferred_settings, preferred_profile)` across seat rotations and checkpoint resume."""
        pref_settings = slot.preferred_settings
        pref_profile = slot.preferred_profile
        role_quotas = self.workflow.agent_scheduler.quotas.get(ExplorerAgent, {})
        if pref_settings is None and slot.active_item_id:
            with suppress(FileNotFoundError):
                bound_item = self.workflow.exploration_pool.get(slot.active_item_id)
                if bound_item.explorer_model:
                    matched = next(
                        (
                            settings
                            for settings, lim in role_quotas.items()
                            if lim != 0 and settings[1] == bound_item.explorer_model
                        ),
                        None,
                    )
                    if matched is not None:
                        pref_settings = matched
        if (pref_settings is None or pref_profile is None) and slot.saved_agent_name:
            saved_cfg = self.workflow.resolve_saved_member_agent_config(
                ExplorerAgent.role_name,
                slot.saved_agent_name,
            )
            if saved_cfg is not None:
                if pref_settings is None:
                    pref_settings = (
                        canonical_harness_name(saved_cfg.harness),
                        saved_cfg.model,
                        saved_cfg.effort,
                    )
                if pref_profile is None and (
                    saved_cfg.specialty or saved_cfg.skills or saved_cfg.knowledge_bases
                ):
                    pref_profile = (
                        saved_cfg.specialty,
                        saved_cfg.skills,
                        saved_cfg.knowledge_bases,
                    )
        return pref_settings, pref_profile

    async def ensure_slot_agent(
        self,
        slot: ExplorerSlot,
        workspace_id: str,
        *,
        park_idle: bool = False,
    ) -> ExplorerAgent:
        """Ensure one live quota-eligible `ExplorerAgent` bound to `slot`.

        Serialized per-slot via `self._slot_lock(slot.slot_index)` rather than a pool-wide lock so
        a slot awaiting `agent_scheduler.create_agent()` after a downward quota revision never
        blocks peer slots from retiring over-quota agents and releasing scheduler capacity.
        """
        async with self._slot_lock(slot.slot_index):
            group = self.workflow.workgroups.ensure(EXPLORERS_WORKGROUP_NAME)
            await group.reactivate_members(self.workflow)
            existing = slot.agent
            if (
                existing is not None
                and not existing.agent_runtime.closed
                and existing.state not in (AgentState.RETIRED, AgentState.FAILED)
                and not await self._retire_slot_agent_if_over_quota(slot)
            ):
                return existing
            if existing is not None and (
                existing.agent_runtime.closed
                or existing.state in (AgentState.RETIRED, AgentState.FAILED)
            ):
                slot.agent = None
            initial_state = (
                AgentState.WAITING
                if slot.is_waiting_externally
                else (AgentState.SLEEPING if park_idle else None)
            )
            pref_settings, pref_profile = self._resolve_slot_preferred_settings(slot)
            locked_family = self._locked_slot_model_family(slot)
            is_overflow = slot.slot_index >= self.workflow.authorized_explorer_slots()
            if is_overflow and slot.active_item_id is not None:
                self.wake_all(reconsider_parked=False)
            created = await self.workflow.agent_scheduler.create_agent(
                agent_class=ExplorerAgent,
                workgroup=group,
                workflow=self.workflow,
                workspace_id=workspace_id,
                is_entry_agent=False,
                initial_state=initial_state,
                saved_agent_name=slot.saved_agent_name,
                preferred_settings=pref_settings,
                preferred_profile=pref_profile,
                required_family=locked_family,
            )
            if slot.pending_failover_briefing_member:
                rebind_pending_turn1_briefing(
                    self.workflow.workflow_runtime_directory,
                    slot.pending_failover_briefing_member,
                    created.get_full_name(),
                )
                slot.pending_failover_briefing_member = None
            slot.agent = created
            slot.saved_agent_name = created.agent_name
            created.bound_slot = slot
            if slot.active_item_id is not None:
                with suppress(FileNotFoundError):
                    bound_item = self.workflow.exploration_pool.get(slot.active_item_id)
                    if (
                        bound_item.status in ACTIVE_EXPLORATION_STATUSES
                        and bound_item.explorer_name != created.agent_name
                    ):
                        active_model = (
                            created.agent_runtime.model_selection()[0]
                            or created.agent_runtime.agent_config.model
                            or bound_item.explorer_model
                        )
                        self.workflow.exploration_pool.update(
                            slot.active_item_id,
                            explorer_name=created.agent_name,
                            explorer_model=active_model,
                        )
                        self.workflow.request_report_refresh()
            self.workflow.save_checkpoint()
            self.workflow.publish_agent_states()
            if slot.slot_index >= self.workflow.authorized_explorer_slots():
                self.wake_all(reconsider_parked=False)
            return created

    async def rotate_over_quota_idle_agents(self) -> None:
        """Retire all idle over-quota `Explorer` agents first, then spawn eligible replacements.

        Two-pass ordering retires non-eligible excess slots before eligible slots (highest index
        first) so downward quota cuts drop occupancy without needlessly cycling kept low-index
        slots or blocking behind `create_agent()` before peer excess slots release capacity.
        """
        desired = self.desired_active_slots()
        workspace_id = self.workflow.active_pool_workspace_id
        slots_to_replace: list[ExplorerSlot] = []
        retired_any = False

        def is_eligible(slot: ExplorerSlot) -> bool:
            return (
                slot.active_item_id is not None
                or slot.slot_index < desired
                or self.primary_study_owner_slot == slot.slot_index
                or self.baseline_claim_owner_slot == slot.slot_index
            )

        # Pass 1: retire excess slots first, then highest-index eligible over-quota slots.
        ordered_slots = sorted(
            tuple(self.slots),
            key=lambda s: (is_eligible(s), -s.slot_index),
        )
        for slot in ordered_slots:
            agent = slot.agent
            if (
                agent is None
                or agent.agent_runtime.closed
                or agent.state
                in (
                    AgentState.RETIRED,
                    AgentState.FAILED,
                )
            ):
                if agent is not None and agent.agent_runtime.closed:
                    slot.agent = None
                continue
            if not self.workflow.agent_scheduler.is_agent_over_quota(agent):
                continue
            if agent.foreground_turn_lock.locked() or agent.agent_runtime.turn_active:
                continue
            async with self._slot_lock(slot.slot_index):
                if await self._retire_slot_agent_if_over_quota(slot):
                    retired_any = True
                    if workspace_id is not None and is_eligible(slot):
                        slots_to_replace.append(slot)
        if retired_any:
            self._trim_idle_slots(self.workflow.authorized_explorer_slots())
            self.workflow.publish_agent_states()
            self.wake_all(reconsider_parked=False)

        # Pass 2: spawn replacements only for regular eligible slots once over-quota agents are freed;
        # bound overflow slots (`slot_index >= authorized`) acquire a seat asynchronously in `run_slot_loop`.
        if workspace_id is not None:
            authorized = self.workflow.authorized_explorer_slots()
            for slot in sorted(slots_to_replace, key=lambda s: s.slot_index):
                if slot.slot_index >= authorized or self._should_yield_seat_to_bound_overflow(slot):
                    continue
                locked_family = self._locked_slot_model_family(slot)
                if locked_family is not None and not (
                    self.workflow.agent_scheduler.has_configured_role_family(
                        ExplorerAgent,
                        locked_family,
                    )
                ):
                    continue
                if not self.workflow.agent_scheduler.has_healthy_quota(
                    (ExplorerAgent,),
                    required_family=locked_family,
                ):
                    continue
                try:
                    await self.ensure_slot_agent(slot, workspace_id, park_idle=True)
                except AgentQuotaExhaustedError as quota_err:
                    logger.warning(
                        "Deferred idle Explorer replacement on slot #{} until quota recovers: {}",
                        slot.slot_index,
                        quota_err,
                    )

    async def handle_explorer_quota_failover(
        self,
        slot: ExplorerSlot,
        agent: ExplorerAgent,
        error: AgentQuotaExhaustedError,
        *,
        record_draft: Path | None = None,
        spec_draft: Path | None = None,
    ) -> None:
        """Report quota depletion on `agent`; fail over onto backup quota or pause `agent` in place."""
        prior_full_name = agent.get_full_name()

        def preserve_slot_on_pause() -> None:
            if slot.active_item_id is not None:
                slot.preserve_existing_drafts_once = True
            if self.primary_study_owner_slot == slot.slot_index:
                self.primary_study_owner_slot = None
            if self.baseline_claim_owner_slot == slot.slot_index:
                self.baseline_claim_owner_slot = None

        async def handoff_slot_before_replace() -> None:
            if slot.active_item_id is not None:
                slot.preserve_existing_drafts_once = True
                failover_briefing = await asyncio.to_thread(
                    self.build_quota_failover_briefing,
                    slot,
                    prior_member=prior_full_name,
                    reason=str(error),
                    record_draft=record_draft,
                    spec_draft=spec_draft,
                )
                write_pending_turn1_briefing(
                    self.workflow.workflow_runtime_directory,
                    prior_full_name,
                    kind="boundary",
                    reason=f"Quota failover from {prior_full_name}: {error}",
                    role=agent.role_name,
                    slot_reserved=True,
                    briefing=failover_briefing,
                )
                slot.pending_failover_briefing_member = prior_full_name
            slot.agent = None
            slot.saved_agent_name = agent.workgroup.allocate_successor_member_name(agent.agent_name)

        locked_family = self._locked_slot_model_family(slot)
        if not await self.workflow.resolve_quota_exhaustion(
            agent,
            error,
            required_roles=(ExplorerAgent,),
            required_family=locked_family,
            on_pause=preserve_slot_on_pause,
            before_replace=handoff_slot_before_replace,
        ):
            if locked_family is not None and self._session_has_other_live_progress(slot):
                await agent.set_state(AgentState.QUOTA_EXHAUSTED)
                self.workflow.publish_agent_states()
                return
            raise error


def commit_approved_knowledge_note(
    workflow: TaskDefaultWorkflow,
    proposal: KnowledgeNoteProposal,
) -> Path:
    """Atomically write a blind-Checker-approved `KnowledgeNoteProposal` into `<session>/knowledge_base/`."""
    kb_root = workflow.knowledge_base.directory
    kind_dir = (kb_root / proposal.kind).resolve()
    rel_clean = proposal.relative_path.strip().lstrip("/")
    if not rel_clean.endswith(".md"):
        rel_clean = f"{rel_clean}.md"
    article_path = (kind_dir / rel_clean).resolve()
    if not article_path.is_relative_to(kind_dir) or article_path.name == "index.md":
        raise ValueError(f"Invalid knowledge article relative_path: {proposal.relative_path!r}")

    validated_body = proposal.validated_markdown()
    article_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(article_path, validated_body.rstrip() + "\n")

    index_path = kind_dir / "index.md"
    heading = (
        "# Session Domain Knowledge" if proposal.kind == "knowledge" else "# Session Meta-Knowledge"
    )
    bullet = f"- [{proposal.title}]({rel_clean}): {proposal.summary}"
    existing_lines = (
        index_path.read_text(encoding="utf-8").splitlines()
        if index_path.is_file()
        else [heading, "", "## Verified Findings", ""]
    )
    filtered = [line for line in existing_lines if f"]({rel_clean})" not in line]
    if not any(line.startswith("# ") for line in filtered):
        filtered = [heading, "", *filtered]
    filtered.append(bullet)
    write_private_text(index_path, "\n".join(filtered).rstrip() + "\n")
    validate_knowledge_tree(kb_root, source="session")
    workflow.request_report_refresh()
    return article_path


def _select_starting_anchor_entries(
    pool: ExplorationPool,
    pool_items: list[ExplorationItem],
    *,
    continuation_mature: ExplorationItem | None = None,
) -> list[dict[str, str]]:
    """Build a diverse, non-prescriptive menu of verified starting checkouts (leader, distinct approaches, and `#0`)."""
    ranked_mature = rank_mature_frontier_nodes(pool_items, include_baseline=True)
    baseline_item = next(
        (it for it in ranked_mature if it.exploration_id == BASELINE_ID),
        None,
    )
    selected: list[tuple[ExplorationItem, str]] = []
    seen_ids: set[str] = set()
    seen_families: set[str] = set()

    def add_anchor(item: ExplorationItem, role: str) -> None:
        eid = item.exploration_id
        if not eid or eid in seen_ids:
            return
        seen_ids.add(eid)
        if item.mechanism_family:
            seen_families.add(item.mechanism_family.lower())
        selected.append((item, role))

    if continuation_mature is not None:
        add_anchor(continuation_mature, "direct continuation from your previous turn")

    non_base_ranked = [it for it in ranked_mature if it.exploration_id != BASELINE_ID]
    if non_base_ranked:
        top = non_base_ranked[0]
        top_role = (
            "current score leader" if top.adopted_conditions else "verified mature stepping stone"
        )
        add_anchor(top, top_role)

    for candidate in non_base_ranked[1:]:
        if len(selected) >= 3:
            break
        fam_key = candidate.mechanism_family.lower() if candidate.mechanism_family else ""
        if fam_key and fam_key not in seen_families:
            role = (
                "mature anchor from another approach"
                if candidate.adopted_conditions
                else "stepping stone from another approach"
            )
            add_anchor(candidate, role)
    index_by_id = {
        it.exploration_id: idx for idx, it in enumerate(pool_items) if it.exploration_id is not None
    }
    newest_stepping_stones = sorted(
        (cand for cand in non_base_ranked[1:] if not cand.adopted_conditions),
        key=lambda cand: item_settlement_order_key(
            index_by_id.get(cand.exploration_id or "", 0),
            cand,
        ),
        reverse=True,
    )
    for candidate in newest_stepping_stones:
        if len(selected) >= 3:
            break
        add_anchor(candidate, "stepping-stone foundation")

    if baseline_item is not None:
        add_anchor(baseline_item, "clean baseline root")

    entries: list[dict[str, str]] = []
    for item, role in selected:
        assert item.exploration_id is not None
        pdir = pool.item_directory(item.exploration_id, item.name)
        patch_file = pdir / "workspace.patch"
        if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
            checkout_display = item.code_workspace_path
        elif patch_file.is_file():
            checkout_display = f"archived snapshot (diff at {patch_file}; auto-restored on branch)"
        else:
            checkout_display = "archived git snapshot (auto-restored on branch)"
        entries.append(
            {
                "exploration_id": item.exploration_id,
                "name": item.name,
                "role": role,
                "mechanism_family": item.mechanism_family,
                "reusable_contributions": "; ".join(item.reusable_contributions),
                "code_workspace_path": checkout_display,
                "record_path": str(pdir / item.exploration_record_path),
            }
        )
    return entries


def _collect_peer_slot_activities(
    slots: list[ExplorerSlot],
    pool_items: list[ExplorationItem],
    *,
    viewer_slot_index: int,
) -> list[str]:
    """Summarize active peer Explorer slots' in-flight nodes, parent sets, skills, or live focuses."""
    items_by_id = {it.exploration_id: it for it in pool_items if it.exploration_id is not None}
    activities: list[str] = []
    for peer in slots:
        if peer.slot_index == viewer_slot_index:
            continue
        label = (
            peer.agent.agent_name
            if peer.agent is not None
            else (peer.saved_agent_name or f"explorer-{peer.slot_index + 1}")
        )
        skills_tag = ""
        if peer.agent is not None:
            peer_cfg = peer.agent.agent_runtime.agent_config
            if peer_cfg.skills:
                mounted = [s.slug for s in peer.agent.mounted_skills()]
                if mounted:
                    skills_tag += f", skills: {', '.join(mounted)}"
            if peer_cfg.knowledge_bases:
                mounted_kbs = [kb.slug for kb in peer.agent.mounted_knowledge_bases()]
                if mounted_kbs:
                    skills_tag += f", knowledge_bases: {', '.join(mounted_kbs)}"
        if peer.active_item_id and peer.active_item_id in items_by_id:
            active_it = items_by_id[peer.active_item_id]
            fam_txt = (
                f", family `{active_it.mechanism_family}`" if active_it.mechanism_family else ""
            )
            unique_parents = list(dict.fromkeys(active_it.parent_exploration_ids))
            parents_txt = ", ".join(f"#{pid}" for pid in unique_parents) or "root"
            merge_tag = " [multi-parent merge]" if len(unique_parents) > 1 else ""
            activities.append(
                f"`{label}` on `#{peer.active_item_id}` ({active_it.name}{fam_txt}, "
                f"parents: {parents_txt}{merge_tag}, step `{peer.state}`{skills_tag})"
            )
        elif peer.live_focus:
            activities.append(f"`{label}` selecting direction{skills_tag}: {peer.live_focus}")
    return activities


def read_bounded_excerpt(path: Path, *, max_chars: int) -> str:
    """Read non-empty lines from `path` up to `max_chars` without breaking mid-line."""
    if not path.is_file():
        return ""
    with suppress(OSError):
        lines = [
            line.rstrip()
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip()
        ]
        if not lines:
            return ""
        collected: list[str] = []
        used = 0
        for line in lines:
            if used + len(line) + 1 > max_chars:
                break
            collected.append(line)
            used += len(line) + 1
        return "\n".join(collected)
    return ""

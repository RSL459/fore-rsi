# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Centralized declarative multi-branch small-step state graphs and dynamic elastic slot scaling.

All legal cognitive steps, single-purpose Jinja2 templates, mandatory MCP exit tools, and outgoing
transitions for `Explorer` and `Experimenter` live in `EXPLORER_STATE_GRAPH` and
`EXPERIMENTER_STATE_GRAPH` below so the entire workflow control topology is readable in one screen.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from forersi.workflow_runtimes.state_graph import StateGraph, StepSpec

from .checkpoint import EvaluationMode, NextAction, TargetProfileStudyMode

if TYPE_CHECKING:
    from .tools import ExplorerAgent

__all__ = [
    "EXPERIMENTER_STATE_GRAPH",
    "EXPLORER_STATE_GRAPH",
    "ActiveExperimentLease",
    "ExperimenterStep",
    "ExplorerSlot",
    "ExplorerStep",
    "PendingConclusionSubmission",
    "compute_desired_active_explorers",
]


class ExplorerStep(StrEnum):
    """Explicit small-step cognitive states for each autonomous `ExplorerSlot`."""

    STUDY_PRIMARY = "study_primary"
    ADOPT_REFERENCE = "adopt_reference"
    PREPARE_BASELINE = "prepare_baseline"
    SELECT_DIRECTION = "select_direction"
    IMPLEMENT_AND_PROBE = "implement_and_probe"
    AWAIT_EXPERIMENT = "await_experiment"
    CONCLUDE_EXPLORATION = "conclude_exploration"
    BLIND_CHECK = "blind_check"

    @property
    def is_external_wait(self) -> bool:
        """Return `True` for zero-token passive waits on `Experimenter` or blind `Checker`."""
        return self in (ExplorerStep.AWAIT_EXPERIMENT, ExplorerStep.BLIND_CHECK)


class ExperimenterStep(StrEnum):
    """Explicit small-step cognitive states for each `Experimenter` worker."""

    STUDY_ENVIRONMENT = "study_environment"
    AWAIT_QUEUE = "await_queue"
    RUN_EXPERIMENT = "run_experiment"
    CHECK_EXPERIMENTS = "check_experiments"


EXPLORER_STATE_GRAPH: StateGraph[ExplorerStep] = StateGraph(
    "task-default/explorer",
    (
        StepSpec(
            state=ExplorerStep.STUDY_PRIMARY,
            purpose="Study primary codebase and external open-source SOTA/papers; single-writer update of shared/target_profile.md.",
            template="explorer/study_framework.j2",
            exit_tools=frozenset({"complete_primary_study"}),
            allowed_next=frozenset(
                {
                    ExplorerStep.STUDY_PRIMARY,
                    ExplorerStep.ADOPT_REFERENCE,
                    ExplorerStep.PREPARE_BASELINE,
                    ExplorerStep.SELECT_DIRECTION,
                }
            ),
        ),
        StepSpec(
            state=ExplorerStep.ADOPT_REFERENCE,
            purpose="Evaluate attached --reference sessions and adopt compatible verified frontier nodes or decline cleanly.",
            template="explorer/prepare_baseline.j2",
            exit_tools=frozenset({"submit_reference_adoption", "submit_exploration_item"}),
            allowed_next=frozenset(
                {
                    ExplorerStep.STUDY_PRIMARY,
                    ExplorerStep.PREPARE_BASELINE,
                    ExplorerStep.AWAIT_EXPERIMENT,
                    ExplorerStep.CONCLUDE_EXPLORATION,
                    ExplorerStep.SELECT_DIRECTION,
                }
            ),
        ),
        StepSpec(
            state=ExplorerStep.PREPARE_BASELINE,
            purpose="Establish unedited #0 baseline checkout and fast evaluation specification.",
            template="explorer/prepare_baseline.j2",
            exit_tools=frozenset({"submit_exploration_item", "submit_reference_adoption"}),
            allowed_next=frozenset(
                {
                    ExplorerStep.STUDY_PRIMARY,
                    ExplorerStep.PREPARE_BASELINE,
                    ExplorerStep.AWAIT_EXPERIMENT,
                    ExplorerStep.CONCLUDE_EXPLORATION,
                    ExplorerStep.SELECT_DIRECTION,
                }
            ),
        ),
        StepSpec(
            state=ExplorerStep.SELECT_DIRECTION,
            purpose="Autonomously route into primary study or register one causally attributable hypothesis, paradigm pivot, stepping stone, or synthesis node #k.",
            template="explorer/select_direction.j2",
            exit_tools=frozenset(
                {
                    "submit_exploration_item",
                    "request_primary_study",
                    "report_no_viable_direction",
                }
            ),
            allowed_next=frozenset(
                {
                    ExplorerStep.STUDY_PRIMARY,
                    ExplorerStep.IMPLEMENT_AND_PROBE,
                    ExplorerStep.SELECT_DIRECTION,
                }
            ),
        ),
        StepSpec(
            state=ExplorerStep.IMPLEMENT_AND_PROBE,
            purpose="Implement the candidate hypothesis cleanly on the chosen workspace base and verify via a <5-15s local capability probe before queueing.",
            template="explorer/exploration.j2",
            exit_tools=frozenset({"submit_exploration_update"}),
            allowed_next=frozenset(
                {
                    ExplorerStep.STUDY_PRIMARY,
                    ExplorerStep.AWAIT_EXPERIMENT,
                    ExplorerStep.CONCLUDE_EXPLORATION,
                    ExplorerStep.SELECT_DIRECTION,
                }
            ),
        ),
        StepSpec(
            state=ExplorerStep.AWAIT_EXPERIMENT,
            purpose="Zero-token host wait until Experimenter publishes ExperimentReport.",
            template=None,
            exit_tools=frozenset(),
            allowed_next=frozenset(
                {
                    ExplorerStep.CONCLUDE_EXPLORATION,
                    ExplorerStep.IMPLEMENT_AND_PROBE,
                    ExplorerStep.SELECT_DIRECTION,
                }
            ),
        ),
        StepSpec(
            state=ExplorerStep.CONCLUDE_EXPLORATION,
            purpose="Reconcile pre-run predictions against raw artifacts and choose upgrade, promotion, or retirement.",
            template="explorer/conclude_exploration.j2",
            exit_tools=frozenset({"submit_next_action"}),
            allowed_next=frozenset(
                {
                    ExplorerStep.IMPLEMENT_AND_PROBE,
                    ExplorerStep.AWAIT_EXPERIMENT,
                    ExplorerStep.BLIND_CHECK,
                    ExplorerStep.SELECT_DIRECTION,
                    ExplorerStep.STUDY_PRIMARY,
                }
            ),
        ),
        StepSpec(
            state=ExplorerStep.BLIND_CHECK,
            purpose="Fresh cross-family blind Checker verification of code, parity, stop condition, and optional KnowledgeNote.",
            template=None,
            exit_tools=frozenset(),
            allowed_next=frozenset(
                {
                    ExplorerStep.STUDY_PRIMARY,
                    ExplorerStep.SELECT_DIRECTION,
                    ExplorerStep.CONCLUDE_EXPLORATION,
                }
            ),
        ),
    ),
    reset_origins=frozenset({ExplorerStep.STUDY_PRIMARY, ExplorerStep.SELECT_DIRECTION}),
)


EXPERIMENTER_STATE_GRAPH: StateGraph[ExperimenterStep] = StateGraph(
    "task-default/experimenter",
    (
        StepSpec(
            state=ExperimenterStep.STUDY_ENVIRONMENT,
            purpose="Survey execution hosts/units, verify locks and caches, and write shared/experiment_runbook.md.",
            template="experimenter/study_framework.j2",
            exit_tools=frozenset({"complete_environment_study"}),
            allowed_next=frozenset({ExperimenterStep.AWAIT_QUEUE}),
        ),
        StepSpec(
            state=ExperimenterStep.AWAIT_QUEUE,
            purpose="Zero-token host wait until a queued candidate and free hardware unit are available.",
            template=None,
            exit_tools=frozenset(),
            allowed_next=frozenset(
                {
                    ExperimenterStep.STUDY_ENVIRONMENT,
                    ExperimenterStep.RUN_EXPERIMENT,
                    ExperimenterStep.CHECK_EXPERIMENTS,
                }
            ),
        ),
        StepSpec(
            state=ExperimenterStep.RUN_EXPERIMENT,
            purpose="Claim queued experiment(s) onto free hardware units, run isolated benchmarks, and publish ExperimentReport.",
            template="experimenter/run_experiment.j2",
            exit_tools=frozenset(
                {
                    "submit_experiment_report",
                    "track_experiment",
                    "return_queued_experiment",
                    "release_interrupted_lease",
                }
            ),
            allowed_next=frozenset(
                {
                    ExperimenterStep.AWAIT_QUEUE,
                    ExperimenterStep.CHECK_EXPERIMENTS,
                }
            ),
        ),
        StepSpec(
            state=ExperimenterStep.CHECK_EXPERIMENTS,
            purpose="Monitor detached background experiment PIDs, settle due ExperimentReports, and zero-gap claim/launch queued waves.",
            template="experimenter/check_experiments.j2",
            exit_tools=frozenset(
                {
                    "submit_experiment_report",
                    "track_experiment",
                    "return_queued_experiment",
                    "release_interrupted_lease",
                }
            ),
            allowed_next=frozenset(
                {
                    ExperimenterStep.AWAIT_QUEUE,
                    ExperimenterStep.RUN_EXPERIMENT,
                    ExperimenterStep.CHECK_EXPERIMENTS,
                }
            ),
        ),
    ),
    reset_origins=frozenset({ExperimenterStep.AWAIT_QUEUE, ExperimenterStep.STUDY_ENVIRONMENT}),
)


@dataclass(frozen=True, slots=True)
class PendingConclusionSubmission:
    """Typed conclusion payload captured during `CONCLUDE_EXPLORATION` for `BLIND_CHECK`."""

    exploration_id: str
    action: NextAction
    analysis_summary: str
    adopted_conditions: tuple[str, ...]
    publish: bool
    knowledge_note: Any = None
    working_mode_reflection: str = ""
    reusable_contributions: tuple[str, ...] | None = None


@dataclass(slots=True)
class ExplorerSlot:
    """Single natural state owner for one concurrent `Explorer` worker slot."""

    slot_index: int
    saved_agent_name: str | None = None
    agent: ExplorerAgent | None = None
    state: ExplorerStep = ExplorerStep.SELECT_DIRECTION
    study_mode: TargetProfileStudyMode | None = None
    active_item_id: str | None = None
    continuation_parent_id: str | None = None
    suggested_direction: str | None = None
    live_focus: str | None = None
    feedback: str | None = None
    prose_fix_used: bool = False
    no_viable_direction_parked: bool = False
    kick_reset_target: ExplorerStep | None = None
    kick_preserve_node: bool = False
    preserve_existing_drafts_once: bool = False
    pending_failover_briefing_member: str | None = None
    preferred_settings: Any = None
    preferred_profile: (
        tuple[str, tuple[str, ...]] | tuple[str, tuple[str, ...], tuple[str, ...]] | None
    ) = None
    pending_conclusion: PendingConclusionSubmission | None = None
    latest_working_mode_reflection: str = ""

    def is_waiting_externally_at(self, step: ExplorerStep | None = None) -> bool:
        """Return `True` when bound to an in-flight candidate at an external wait `step`."""
        active_step = self.state if step is None else step
        return self.active_item_id is not None and active_step.is_external_wait

    @property
    def is_waiting_externally(self) -> bool:
        """Return `True` when bound to an in-flight candidate in `AWAIT_EXPERIMENT` or `BLIND_CHECK`."""
        return self.is_waiting_externally_at()

    @staticmethod
    def is_checkpoint_waiting_externally(step_state: str, item_id: str | None) -> bool:
        """Return `True` when a serialized `(step_state, item_id)` checkpoint row is waiting externally."""
        if item_id is None:
            return False
        try:
            return ExplorerStep(step_state).is_external_wait
        except ValueError:
            return False


@dataclass(slots=True)
class ActiveExperimentLease:
    """Single active, detached, or interrupted hardware-unit lease owned by one `Experimenter`."""

    item_id: str
    owner: str
    units: tuple[str, ...]
    evaluation_mode: EvaluationMode = "full"
    pid: int | None = None
    note: str = ""
    cleanup_command: str = ""
    interrupted: bool = False
    last_cleanup_status: str = ""
    check_after_seconds: float = 15.0
    due_at_monotonic: float = 0.0
    started_at_monotonic: float | None = None
    started_at_epoch: float | None = None
    experiment_commands: tuple[str, ...] = ()
    estimated_seconds: int | None = None
    shared_pipeline: bool = False
    # The host description can change or disappear while this run is active.
    unit_descriptions: dict[str, str] = field(default_factory=dict)

    def elapsed_seconds(
        self,
        *,
        now_monotonic: float | None = None,
        now_epoch: float | None = None,
    ) -> int:
        """Return non-negative rounded wall-clock seconds elapsed since this lease was claimed."""
        span = self._raw_elapsed_seconds(now_monotonic=now_monotonic, now_epoch=now_epoch)
        return round(span) if span is not None else 0

    def measured_duration_seconds(
        self,
        *,
        now_monotonic: float | None = None,
        now_epoch: float | None = None,
    ) -> int | None:
        """Return measured integer wall-clock duration (`>= 1` when positive), or `None` if unrecorded."""
        span = self._raw_elapsed_seconds(now_monotonic=now_monotonic, now_epoch=now_epoch)
        if span is None:
            return None
        return max(1, round(span)) if span > 0.0 else 0

    def _raw_elapsed_seconds(
        self,
        *,
        now_monotonic: float | None = None,
        now_epoch: float | None = None,
    ) -> float | None:
        """Compute raw non-negative elapsed seconds from monotonic clock or persisted epoch fallback."""
        if self.started_at_monotonic is not None:
            current_mono = time.monotonic() if now_monotonic is None else now_monotonic
            return max(0.0, current_mono - self.started_at_monotonic)
        if self.started_at_epoch is not None and self.started_at_epoch > 0.0:
            current_epoch = time.time() if now_epoch is None else now_epoch
            return max(0.0, current_epoch - self.started_at_epoch)
        return None


def compute_desired_active_explorers(
    *,
    authorized_max_slots: int,
    foundation_ready: bool,
    primary_study_in_progress: bool,
    suggested_orthogonal_tracks: int,
    requested_directions_count: int,
    total_experiment_units: int,
    in_flight_bound_slots: int,
    parallel_cold_start_baseline: bool = False,
    mid_run_study_slots: int = 0,
    base_role_quota: int | None = None,
    passive_waiting_slots: int = 0,
    elastic_slots: bool = False,
) -> int:
    """Compute the live desired active `Explorer` slot count (`1..authorized_max_slots`).

    Scaling rules (`Effectiveness x Efficiency / Cost`):
      1. Respect user ceiling: never exceed `authorized_max_slots` (`>= 1`).
      2. Foundation bring-up: on multi-slot cold starts (`parallel_cold_start_baseline=True`),
         overlap `STUDY_PRIMARY` and `#0` bring-up without freezing CPU exploration slots behind
         `#0`'s hardware evaluation once `#0` is registered and `target_profile.md` is available.
         Mid-run single-writer restudy (`mid_run_study_slots`) never freezes healthy peer slots.
      3. Explicit base quota floor & per-allocation opt-in elastic expansion: honor the user's
         explicit `base_role_quota` floor (`quota_floor`) up to `base_cap` so multi-seat base
         allocations (even on 1 shared cluster unit with `suggested_orthogonal_tracks=1`) run all
         configured base seats without dropping to `unit_cap + 1`, while capping active coding
         target at `base_cap` and adding `passive_waiting_slots` (`AWAIT_EXPERIMENT` /
         `BLIND_CHECK` from elastic allocations only) strictly when `elastic_slots=True` so
         non-elastic sessions never bloat beyond `base_role_quota`.
    """
    cap = max(1, int(authorized_max_slots))
    quota_floor = max(0, int(base_role_quota)) if base_role_quota is not None else 0
    if not elastic_slots and base_role_quota is not None:
        cap = min(cap, max(1, quota_floor))
    if cap == 1:
        return 1
    base_cap = min(cap, max(1, quota_floor)) if quota_floor > 0 else cap
    unit_cap = max(1, int(total_experiment_units))
    default_parallel = min(base_cap, max(2, unit_cap + 1, quota_floor))
    if not foundation_ready or primary_study_in_progress:
        floor_slots = default_parallel if parallel_cold_start_baseline else 1
        study_headroom = 1 if (parallel_cold_start_baseline and primary_study_in_progress) else 0
        return min(cap, max(floor_slots, int(in_flight_bound_slots) + study_headroom))

    study_extra = max(0, int(mid_run_study_slots))
    passive_waiting = (
        max(0, min(int(in_flight_bound_slots), int(passive_waiting_slots))) if elastic_slots else 0
    )
    ai_tracks = (
        max(default_parallel, int(suggested_orthogonal_tracks))
        if suggested_orthogonal_tracks > 0
        else default_parallel
    )
    active_coding_target = min(base_cap, max(ai_tracks, int(requested_directions_count)))
    return min(
        cap,
        max(
            1,
            active_coding_target + passive_waiting + study_extra,
            int(in_flight_bound_slots) + study_extra,
        ),
    )

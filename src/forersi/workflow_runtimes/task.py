# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Versioned task declarations, monotonic time/token/cost budgets, and latched stop decisions.

`Task` is the single runtime owner of `<session>/runtime/task/revision_<N>.json`,
`<session>/runtime/task/elapsed.json`, and `<session>/runtime/task/stop.json`. The
Coordinator publishes revisions via `publish_task()`, subflows subscribe to updates via
`wait_for_revision()`, and workflow supervision awaits the terminal deadline, token/cost
budget cap, or Checker-confirmed stop condition via `wait_for_stop()`.
"""

import asyncio
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from subprocess import CalledProcessError
from time import monotonic, time
from typing import TYPE_CHECKING, Annotated

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, PositiveInt

from forersi.agent_runtimes import canonical_harness_name, get_agent_runtime_class
from forersi.agent_runtimes.pricing import (
    pricing_slug_candidates,
    resolve_model_pricing,
)
from forersi.agent_runtimes.usage import (
    SessionUsageSummary,
    TokenUsage,
    format_token_count,
    format_usd,
    normalize_harness_usage_map,
    read_saved_session_usage,
)
from forersi.config import AgentConfig, WorkflowConfig
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.task_state import (
    DEFAULT_IMPASSE_RESTUDY_STREAK,
    DEFAULT_MAX_INFLIGHT_SYNTHESES,
    DEFAULT_MIN_NON_MERGE_NODES_BETWEEN_SYNTHESES,
    REFERENCE_LANDMARKS_FILENAME,
    TASK_DIR_NAME,
    TASK_ELAPSED_FILENAME,
    TASK_STOP_FILENAME,
    ExplorationCadencePolicy,
    HarnessBudgetSpec,
    MetricDirection,
    ReferenceLandmark,
    ReferenceLandmarkKind,
    TaskBudgets,
    TaskStop,
    compute_cost_budget_remaining,
    merge_harness_budget_spec,
    normalize_budget_harness_key,
    parse_task_budgets,
    read_reference_landmarks,
    read_task_budgets,
    read_task_stop,
    resolve_exploration_cadence_policy,
    write_discovered_landmarks,
)
from forersi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow

DEFAULT_WATCHDOG_INTERVAL_SECONDS = 1800

__all__ = [
    "DEFAULT_IMPASSE_RESTUDY_STREAK",
    "DEFAULT_MAX_INFLIGHT_SYNTHESES",
    "DEFAULT_MIN_NON_MERGE_NODES_BETWEEN_SYNTHESES",
    "REFERENCE_LANDMARKS_FILENAME",
    "TASK_DIR_NAME",
    "TASK_ELAPSED_FILENAME",
    "TASK_STOP_FILENAME",
    "ActiveClockWindow",
    "AgentTeam",
    "ExperimentResources",
    "ExplorationCadencePolicy",
    "HarnessBudget",
    "HarnessBudgetSpec",
    "MetricDirection",
    "ReferenceBenchmark",
    "ReferenceLandmark",
    "ReferenceLandmarkKind",
    "Resource",
    "Task",
    "TaskBudgets",
    "TaskConstraints",
    "TaskRevision",
    "TaskStop",
    "TaskSubmission",
    "check_team_backends_ready",
    "find_unpriced_budget_models",
    "parse_task_budgets",
    "read_reference_landmarks",
    "read_task_active_windows",
    "read_task_budgets",
    "read_task_stop",
    "resolve_exploration_cadence_policy",
    "write_discovered_landmarks",
]


@dataclass(frozen=True, slots=True)
class ActiveClockWindow:
    """One contiguous active-clock interval `[start_elapsed, end_elapsed]` paired with wall epochs."""

    start_elapsed: float
    end_elapsed: float
    wall_start: float
    wall_end: float


class ExperimentResources(BaseModel):
    """Total measurement budget and independently assignable resource units shared by Experimenters."""

    model_config = ConfigDict(extra="allow", strict=True)
    units: dict[RequiredText, RequiredText] = Field(
        default_factory=dict,
        description=(
            "Map each independently assignable resource to its scope, using one stable ID per unit across the team. "
            "Derive units from the authorized capacity, not from team size. For fixed devices use device slots; "
            "for a shared pool with an explicit concurrency limit use permits for that many concurrent allocations. "
            "A permit is not a physical lease. Keep availability checks and shared limits in the budget. "
            "If no independent units are known, the team shares one exclusive allocation."
        ),
    )


class Resource(BaseModel):
    """Declared resource budgets for deployment and the complete experiment set."""

    deployment_resources: dict[str, object]
    experiment_resources: ExperimentResources


class HarnessBudget(BaseModel):
    """Optional per-harness LLM token and USD caps."""

    model_config = ConfigDict(extra="forbid", strict=True)

    token_budget: PositiveInt | None = Field(
        default=None,
        description="Optional cumulative token limit for this harness; hitting it fails over to remaining healthy harnesses.",
    )
    cost_budget: Annotated[FiniteFloat, Field(strict=True, gt=0)] | None = Field(
        default=None,
        description="Optional cumulative USD limit for this harness; hitting it fails over to remaining healthy harnesses.",
    )


class TaskConstraints(BaseModel):
    """Task constraints, resource budgets, whole-task stop conditions, and time/token/cost budgets."""

    common_constraints: dict[str, object]
    resources: Resource
    stop_conditions: list[RequiredText] = Field(
        description=(
            "User-declared conditions that end the whole task once confirmed with evidence. "
            "Do not include branch-local finish criteria or time, token, or cost budgets."
        )
    )
    time_budget: Annotated[FiniteFloat, Field(strict=True, gt=0)] | None = Field(
        default=None,
        description=(
            "Total elapsed seconds from the first accepted task. Revisions do not restart the clock. "
            "Use null for no deadline."
        ),
    )
    token_budget: PositiveInt | None = Field(
        default=None,
        description=(
            "Maximum cumulative LLM tokens (input + output across all roles, deduplicated across forks) "
            "for the entire session. Revisions do not reset prior usage. Use null for no token limit."
        ),
    )
    cost_budget: Annotated[FiniteFloat, Field(strict=True, gt=0)] | None = Field(
        default=None,
        description=(
            "Maximum cumulative estimated LLM cost in USD across all roles for the entire session "
            "(use 80.0 as the default single-session USD budget when the user did not specify a "
            "different figure and active models are priced; use null when models are unpriced or "
            "the user requested no USD cap). Revisions do not reset prior spend."
        ),
    )
    harness_budgets: dict[RequiredText, HarnessBudget] = Field(
        default_factory=dict,
        description=(
            "Optional per-harness token/cost caps and total-cost inclusion flags keyed by harness name "
            "('agy' / 'antigravity', 'codex', 'claude', 'pi')."
        ),
    )
    auto_resume_on_quota_reset: Annotated[bool, Field(strict=True)] | None = Field(
        default=None,
        description=(
            "Optional override controlling whether the session automatically resumes from checkpoint "
            "after a rolling provider/model quota window resets (defaults to workflow config "
            "`--auto-resume-on-quota-reset`, `false` when omitted or null so reset quota is never "
            "consumed unexpectedly)."
        ),
    )
    max_inflight_syntheses: Annotated[int, Field(strict=True, ge=0)] = Field(
        default=DEFAULT_MAX_INFLIGHT_SYNTHESES,
        description=(
            "Maximum concurrent in-flight multi-parent synthesis nodes across the exploration tree "
            "(defaults to `2`; set to `0` to temporarily pause multi-parent merges while concentrating "
            "slots on single-anchor structural breakthroughs, or raise to `3`-`4` when multiple "
            "orthogonal `mature` wins land together or during a final synthesis sprint)."
        ),
    )
    min_non_merge_nodes_between_syntheses: Annotated[int, Field(strict=True, ge=0)] = Field(
        default=DEFAULT_MIN_NON_MERGE_NODES_BETWEEN_SYNTHESES,
        description=(
            "Minimum non-merge exploration nodes required between consecutive multi-parent synthesis "
            "nodes (defaults to `3`, i.e., `> 2` non-merge nodes; lower to `0` or `1` when banking "
            "orthogonal breakthroughs rapidly, or raise after a trunk merge to keep fresh mechanism "
            "injection ahead of patchwork re-merging)."
        ),
    )
    impasse_restudy_streak: Annotated[int, Field(strict=True, ge=1)] = Field(
        default=DEFAULT_IMPASSE_RESTUDY_STREAK,
        description=(
            "Consecutive hardware-settled non-advancing candidates (or closed-door zero-external-source "
            "streak) that route one `Explorer` slot into single-writer `STUDY_PRIMARY` (`restudy_impasse`; "
            "defaults to `3`; raise once `SharedCache` already holds comprehensive full texts and cloned "
            "source repositories so slots are not interrupted mechanically)."
        ),
    )

    def normalized_harness_budgets(self) -> dict[str, HarnessBudgetSpec]:
        """Return `{canonical_harness: HarnessBudgetSpec}`, conservatively merging colliding aliases."""
        merged: dict[str, HarnessBudgetSpec] = {}
        for raw_harness, spec in self.harness_budgets.items():
            if spec.token_budget is None and spec.cost_budget is None:
                continue
            harness_key = normalize_budget_harness_key(raw_harness)
            merged[harness_key] = merge_harness_budget_spec(
                merged.get(harness_key),
                HarnessBudgetSpec(
                    token_budget=spec.token_budget,
                    cost_budget=float(spec.cost_budget) if spec.cost_budget is not None else None,
                ),
            )
        return merged


class AgentTeam(BaseModel):
    """Role model/quota allocations, auto-compaction trigger policy, Watchdog cadence, and team guidance."""

    roles: dict[RequiredText, list[AgentAllocation]]
    auto_compact_tokens: Annotated[int, Field(strict=True, ge=100_000)] | None = Field(
        default=None,
        description=(
            "Context-usage token threshold at which earlier conversation history begins "
            "auto-compacting per team member (defaults to 512000 when omitted or null; models "
            "with smaller physical windows compact near their own physical limit)."
        ),
    )
    watchdog_interval_seconds: PositiveInt | None = Field(
        default=DEFAULT_WATCHDOG_INTERVAL_SECONDS,
        description=(
            "Seconds between Watchdog progress reviews (defaults to 1800 when Watchdog is enabled; "
            "use null only when Watchdog is disabled or paused with quota 0)."
        ),
    )
    elastic_slots: Annotated[bool, Field(strict=True)] | None = Field(
        default=None,
        description=(
            "Default across team roles for whether members passively awaiting queued or running "
            "downstream work may open elastic slots up to `2 * quota` (per-role `AgentAllocation.elastic_slots` "
            "overrides this; defaults to workflow config `--elastic-slots`, `false` when omitted or null)."
        ),
    )
    team_comments: list[str]

    @property
    def effective_auto_compact_tokens(self) -> int:
        """Return `auto_compact_tokens` or `AgentConfig.AUTO_COMPACT_TOKENS` (`512_000`)."""
        return (
            self.auto_compact_tokens
            if self.auto_compact_tokens is not None
            else AgentConfig.AUTO_COMPACT_TOKENS
        )


class ReferenceBenchmark(BaseModel):
    """External reference system, competing baseline, leaderboard target, or theoretical bound."""

    model_config = ConfigDict(extra="forbid", strict=True)

    condition: RequiredText = Field(
        default="default",
        description="Evaluation condition matching `ExperimentMetricResult.condition` (e.g., 'kaggle_full', 'c16').",
    )
    metric: RequiredText = Field(
        description="Metric name matching `ExperimentMetricResult.metric` (e.g., 'overall_score', 'throughput')."
    )
    label: RequiredText = Field(
        description="Concise display label for the external system or landmark (e.g., 'vLLM', 'o1-0912', '1st Place')."
    )
    value: FiniteFloat = Field(
        description="Published or measured external reference value in the same unit as `#0` (never a stop cap)."
    )
    unit: str = Field(
        default="",
        description="Optional measurement unit matching `ExperimentMetricResult.unit`.",
    )
    direction: MetricDirection | None = Field(
        default=None,
        description="Optional optimization direction ('higher' or 'lower') when known.",
    )
    kind: ReferenceLandmarkKind = Field(
        default="leaderboard_target",
        description=(
            "Reference anchor tier: 'oss_floor' (reproducible or adaptable open-source baseline), "
            "'official_reference' (official starter or golden reference), 'leaderboard_target' "
            "(external record, SOTA, or delivery target), or 'theoretical_bound' (physical/math bound)."
        ),
    )
    source_ref: str = Field(
        default="",
        description="Optional primary source path, cloned repo directory (e.g. 'cache/repos/...'), or citation.",
    )
    reproducible_in_env: bool | None = Field(
        default=None,
        description="Whether this anchor is directly reproducible or adaptable in the current session environment.",
    )


class TaskSubmission(BaseModel):
    """Complete structured task declaration submitted by the Coordinator via `submit_task`."""

    # Pydantic validation policy; this is not part of the submitted task payload.
    model_config = ConfigDict(extra="forbid", strict=True)

    goal: RequiredText = Field(description="What the task should achieve.")
    constraints: TaskConstraints
    agent_team: AgentTeam
    environment_variables: dict[RequiredText, str] = Field(
        description="Environment variable names and values required by the task."
    )
    reference_benchmarks: list[ReferenceBenchmark] = Field(
        default_factory=list,
        description=(
            "Optional external reference systems, competing baselines, or leaderboard landmarks "
            "plotted on progress charts for comparison context (never treated as a stop cap)."
        ),
    )
    extra_knowledge_bases: list[str] = Field(
        default_factory=list,
        description=(
            "Optional additional knowledge package names, category folders, or paths from "
            "`local/knowledge/` or `knowledge/` to snapshot and mount dynamically onto "
            "the session."
        ),
    )
    task_comments: list[str]


@dataclass(frozen=True)
class TaskRevision:
    """Immutable snapshot of one accepted task submission and its persisted JSON file path."""

    revision_number: int
    revision_file_path: Path
    task_submission: TaskSubmission


class Task:
    """Own task revision history, monotonic time/token/cost budgets, and stop latching for one session.

    Task lifecycle:
        publish_task() [revision 1 starts monotonic clock]
            --> wait_for_revision() wakes workflow & revision-relay listeners
            --> publish_task() [revision N updates goal/quotas/budgets without resetting usage or clock]
            --> confirm_stop_condition() OR deadline/token_budget/cost_budget reached
                --> record_stop() (`runtime/task/stop.json`)
            --> close_submissions() --> all `wait_for_revision()` / `wait_for_stop()` callers settle
    """

    def __init__(self, session_directory: Path, *, auto_start_clock: bool = True) -> None:
        """Load any saved task revisions, stop latch, cumulative usage, and elapsed runtime."""
        self.session_directory = session_directory
        self.directory = session_directory / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME
        self.task_revisions: list[TaskRevision] = []
        self.changed = asyncio.Event()
        self.submissions_closed = False
        self.base_elapsed_seconds = 0.0
        self.used_tokens = 0
        self.used_priced_tokens = 0
        self.used_unpriced_tokens = 0
        self.used_cost_usd = 0.0
        self.by_harness_usage: dict[str, TokenUsage] = {}
        self.active_windows: list[ActiveClockWindow] = []
        self.active_window_start_elapsed: float | None = None
        self.active_window_wall_start: float | None = None
        self.active_since: float | None = None
        self.auto_start_clock = auto_start_clock
        self.recorded_stop: TaskStop | None = None
        self.load_persisted_state()

    # ------------------------------------------------------------------
    # Core lifecycle operations: publication, observation, and stop latch
    # ------------------------------------------------------------------

    def publish_task(
        self,
        task_submission: TaskSubmission,
        *,
        allow_clear_stop: bool = False,
    ) -> TaskRevision:
        """Validate intake state, persist a new revision if changed, and wake revision observers.

        Called by the Coordinator's `submit_task` MCP tool inside `role_quota_update`.

        Publication flow:
            [intake closed]                              --> raise ValueError
            [time/token/cost budget already exhausted]   --> raise ValueError with accumulated usage
            [task stopped & !allow_clear]                --> raise ValueError
            [identical to current & live]                --> return `current_task` (idempotent replay)
            [first, modified, or unstopped]              --> clear `runtime/task/stop.json` if needed
                                                         --> write `runtime/task/revision_<N>.json`
                                                         --> start active clock (when `auto_start_clock`)
                                                         --> append revision & wake observers
        """
        if self.submissions_closed:
            raise ValueError("This workflow is no longer accepting task submissions.")
        had_stop = self.recorded_stop is not None
        if not allow_clear_stop and (reason := self.stop_reason) is not None:
            raise ValueError(reason)
        budget = task_submission.constraints.time_budget
        elapsed = self.elapsed_seconds
        if budget is not None and elapsed >= budget:
            raise ValueError(
                f"Active runtime has already reached {elapsed:.1f}s; increase "
                f"constraints.time_budget above {elapsed:.1f} or set it to null to continue."
            )
        token_budget = task_submission.constraints.token_budget
        if token_budget is not None and self.used_tokens >= token_budget:
            raise ValueError(
                f"Session token usage has already reached {self.used_tokens:,} tokens; increase "
                f"constraints.token_budget above {self.used_tokens} or set it to null to continue."
            )
        cost_budget = task_submission.constraints.cost_budget
        if cost_budget is not None and self.used_cost_usd >= cost_budget:
            bound = format_usd_bound(self.used_cost_usd)
            raise ValueError(
                f"Session estimated cost has already reached ${bound}; increase "
                f"constraints.cost_budget above {bound} or set it to null to continue."
            )
        current = self.current_task
        if current is not None and not had_stop and current.task_submission == task_submission:
            return current
        if had_stop:
            self.clear_stop()
        revision = self.write_task_revision(len(self.task_revisions) + 1, task_submission)
        self.task_revisions.append(revision)
        if self.auto_start_clock:
            self.start_clock()
        self.flush_elapsed()
        self.notify_observers()
        return revision

    def update_runtime_preferences(
        self,
        *,
        auto_resume_on_quota_reset: bool | None = None,
        elastic_slots: bool | None = None,
        max_inflight_syntheses: int | None = None,
        min_non_merge_nodes_between_syntheses: int | None = None,
        impasse_restudy_streak: int | None = None,
    ) -> TaskRevision | None:
        """Persist updated runtime preferences or cadence policy without clearing stops or starting clocks."""
        self.reload_external_revisions()
        current = self.current_task
        if current is None or self.submissions_closed:
            return current
        constraint_updates: dict[str, object] = {}
        current_constraints = current.task_submission.constraints
        if (
            auto_resume_on_quota_reset is not None
            and current_constraints.auto_resume_on_quota_reset != auto_resume_on_quota_reset
        ):
            constraint_updates["auto_resume_on_quota_reset"] = auto_resume_on_quota_reset
        if max_inflight_syntheses is not None:
            clean_max = int(max_inflight_syntheses)
            if clean_max < 0:
                raise ValueError("`max_inflight_syntheses` must be >= 0.")
            if current_constraints.max_inflight_syntheses != clean_max:
                constraint_updates["max_inflight_syntheses"] = clean_max
        if min_non_merge_nodes_between_syntheses is not None:
            clean_gap = int(min_non_merge_nodes_between_syntheses)
            if clean_gap < 0:
                raise ValueError("`min_non_merge_nodes_between_syntheses` must be >= 0.")
            if current_constraints.min_non_merge_nodes_between_syntheses != clean_gap:
                constraint_updates["min_non_merge_nodes_between_syntheses"] = clean_gap
        if impasse_restudy_streak is not None:
            clean_streak = int(impasse_restudy_streak)
            if clean_streak < 1:
                raise ValueError("`impasse_restudy_streak` must be >= 1.")
            if current_constraints.impasse_restudy_streak != clean_streak:
                constraint_updates["impasse_restudy_streak"] = clean_streak

        updates: dict[str, object] = {}
        if constraint_updates:
            updates["constraints"] = current_constraints.model_copy(update=constraint_updates)
        if (
            elastic_slots is not None
            and current.task_submission.agent_team.elastic_slots != elastic_slots
        ):
            updates["agent_team"] = current.task_submission.agent_team.model_copy(
                update={"elastic_slots": elastic_slots}
            )
        if not updates:
            return current
        revision = self.write_task_revision(
            len(self.task_revisions) + 1,
            current.task_submission.model_copy(update=updates),
        )
        self.task_revisions.append(revision)
        self.notify_observers()
        return revision

    async def wait_for_revision(self, after: TaskRevision | None = None) -> TaskRevision | None:
        """Wait for a revision newer than `after`, returning `None` once intake closes or stop latches.

        Called by `TaskDefaultWorkflow.run_workflow` for initial task acceptance and by
        `TaskDefaultWorkflow.relay_task_revisions` for subsequent live edits.
        """
        while not self.submissions_closed and not self.should_stop:
            revision = self.current_task
            if revision is not None and revision is not after:
                return revision
            await self.changed.wait()
        return None

    async def wait_for_stop(self) -> TaskStop | None:
        """Block until a stop condition is confirmed, `time_budget` elapses, or intake closes.

        Supervised by `TaskDefaultWorkflow.run_workflow` alongside exploration execution:
            [loop while intake is open and `stop_decision` is None]
                +-- `time_budget` set  --> wait on `self.changed` up to remaining deadline
                +-- `time_budget` null --> wait indefinitely on `self.changed`
                +-- woken by revision  --> recompute deadline from updated `time_budget`
                +-- woken by stop / timeout --> `stop_decision` latches `TaskStop` --> return
                +-- `close_submissions()`   --> return `self.stop_decision` (`None` if completed)
        """
        while not self.submissions_closed and (stop := self.stop_decision) is None:
            changed = self.changed
            deadline = self.deadline
            try:
                async with asyncio.timeout(
                    None if deadline is None else max(0, deadline - monotonic())
                ):
                    await changed.wait()
            except TimeoutError:
                pass  # Re-evaluate `stop_decision` against the latest revision's deadline.
        return stop if not self.submissions_closed else self.stop_decision

    def confirm_stop_condition(self, revision: TaskRevision, condition: str, reason: str) -> bool:
        """Latch a Checker-verified stop condition if `revision` is still current and not yet stopped.

        Called by `CheckerAgent.apply_task_stop` after the reviewing branch writes its
        item outcome to `ExplorationPool`. Returns True iff this call latched the stop.
        """
        if (
            self.should_stop
            or revision is not self.current_task
            or condition not in revision.task_submission.constraints.stop_conditions
            or not reason.strip()
        ):
            return False
        self.record_stop(
            TaskStop(
                "condition",
                f"Confirmed task stop condition: {condition}",
                revision.revision_number,
                reason,
            )
        )
        return True

    def record_operator_stop(self, reason: str) -> TaskStop:
        """Latch an explicit user-requested whole-task stop routed via the Coordinator or UI `Terminate`."""
        cleaned = reason.strip()
        if not cleaned:
            raise ValueError("A non-empty stop reason is required.")
        if self.recorded_stop is not None and not self.recorded_stop.is_budget_limit:
            return self.recorded_stop
        revision_number = self.current_task.revision_number if self.current_task is not None else 0
        stop = TaskStop("operator", f"Stopped by user request: {cleaned}", revision_number)
        self.record_stop(stop)
        return stop

    def sync_usage(
        self,
        *,
        total_tokens: int,
        cost_usd: float,
        by_harness: Mapping[str, TokenUsage] | None = None,
        priced_tokens: int = 0,
        unpriced_tokens: int = 0,
    ) -> None:
        """Sync cumulative session token count, USD spend, and per-harness usage without latching stop."""
        self.used_tokens = max(self.used_tokens, int(total_tokens))
        self.used_cost_usd = max(self.used_cost_usd, float(cost_usd))
        if by_harness is not None:
            merged: dict[str, TokenUsage] = dict(self.by_harness_usage)
            for harness_key, harness_usage in normalize_harness_usage_map(by_harness).items():
                prior = merged.get(harness_key)
                merged[harness_key] = (
                    harness_usage if prior is None else prior.merge_max(harness_usage)
                )
            self.by_harness_usage = merged
        harness_priced = sum(
            harness_usage.priced_tokens for harness_usage in self.by_harness_usage.values()
        )
        harness_unpriced = sum(
            harness_usage.unpriced_tokens for harness_usage in self.by_harness_usage.values()
        )
        self.used_priced_tokens = min(
            self.used_tokens,
            max(self.used_priced_tokens, int(priced_tokens), harness_priced),
        )
        self.used_unpriced_tokens = min(
            max(self.used_unpriced_tokens, int(unpriced_tokens), harness_unpriced),
            max(0, self.used_tokens - self.used_priced_tokens),
        )

    def record_usage(
        self,
        *,
        total_tokens: int,
        cost_usd: float,
        by_harness: Mapping[str, TokenUsage] | None = None,
        priced_tokens: int = 0,
        unpriced_tokens: int = 0,
    ) -> TaskStop | None:
        """Update cumulative session token/USD usage and latch a `budget` stop if exceeded.

        Called on the event loop thread by `TaskDefaultWorkflow.on_usage_updated` after each settled
        turn or live report refresh so `wait_for_stop()` wakes immediately when a cap is reached.
        """
        self.sync_usage(
            total_tokens=total_tokens,
            cost_usd=cost_usd,
            by_harness=by_harness,
            priced_tokens=priced_tokens,
            unpriced_tokens=unpriced_tokens,
        )
        return self.stop_decision

    def exhausted_harness_budgets(self) -> dict[str, str]:
        """Return `{canonical_harness: reason}` for harnesses exceeding their per-harness cap."""
        revision = self.current_task
        if revision is None or not revision.task_submission.constraints.harness_budgets:
            return {}
        out: dict[str, str] = {}
        for (
            harness_key,
            spec,
        ) in revision.task_submission.constraints.normalized_harness_budgets().items():
            usage = self.by_harness_usage.get(harness_key)
            if usage is None:
                continue
            if spec.cost_budget is not None and usage.cost_usd >= spec.cost_budget:
                out[harness_key] = (
                    f"{harness_key} cost budget reached "
                    f"({format_usd(usage.cost_usd)} / {format_usd(spec.cost_budget)})"
                )
            elif spec.token_budget is not None and usage.total_tokens >= spec.token_budget:
                out[harness_key] = (
                    f"{harness_key} token budget reached "
                    f"({format_token_count(usage.total_tokens)} / {format_token_count(spec.token_budget)} tokens)"
                )
        return out

    def reload_external_revisions(self) -> TaskRevision | None:
        """Load any new `revision_<N>.json` written externally by TUI controls and wake observers."""
        next_num = len(self.task_revisions) + 1
        loaded: TaskRevision | None = None
        while (path := self.directory / f"revision_{next_num}.json").is_file():
            try:
                submission = load_persisted_task_submission(path)
            except (OSError, ValueError):
                break
            loaded = TaskRevision(next_num, path, submission)
            self.task_revisions.append(loaded)
            next_num += 1
        if loaded is None:
            return None
        if self.recorded_stop is not None and not (self.directory / TASK_STOP_FILENAME).is_file():
            self.recorded_stop = None
        elif self.recorded_stop is not None and self.recorded_stop.is_budget_limit:
            c = loaded.task_submission.constraints
            time_ok = c.time_budget is None or self.elapsed_seconds < c.time_budget
            tok_ok = c.token_budget is None or self.used_tokens < c.token_budget
            cost_ok = c.cost_budget is None or self.used_cost_usd < c.cost_budget
            if time_ok and tok_ok and cost_ok:
                self.clear_stop()
        if self.auto_start_clock and self.recorded_stop is None:
            self.start_clock()
        self.notify_observers()
        return loaded

    def close_submissions(self) -> None:
        """Pause the active clock, close task intake, and wake pending `wait_for_revision` callers."""
        self.pause_clock()
        if not self.submissions_closed:
            self.submissions_closed = True
            self.notify_observers()

    def open_clock_window(self) -> None:
        """Begin a new live monotonic active-clock window anchored to current wall time."""
        if self.active_since is None:
            self.active_since = monotonic()
            self.active_window_start_elapsed = self.base_elapsed_seconds
            self.active_window_wall_start = time()

    def start_clock(self) -> None:
        """Start or resume accumulating active runtime seconds once a task revision is active."""
        self.auto_start_clock = True
        if (
            self.current_task is not None
            and self.recorded_stop is None
            and self.active_since is None
        ):
            self.open_clock_window()
            self.flush_elapsed()

    def pause_clock(self) -> None:
        """Freeze `base_elapsed_seconds`, close the active clock window, and persist `elapsed.json`."""
        if self.active_since is not None:
            now_elapsed = self.elapsed_seconds
            now_wall = time()
            win_start = (
                self.active_window_start_elapsed
                if self.active_window_start_elapsed is not None
                else self.base_elapsed_seconds
            )
            wall_start = (
                self.active_window_wall_start
                if self.active_window_wall_start is not None
                else max(0.0, now_wall - max(0.0, now_elapsed - win_start))
            )
            if now_elapsed > win_start:
                self.active_windows.append(
                    ActiveClockWindow(
                        start_elapsed=round(win_start, 3),
                        end_elapsed=round(now_elapsed, 3),
                        wall_start=round(wall_start, 3),
                        wall_end=round(max(wall_start, now_wall), 3),
                    )
                )
            self.base_elapsed_seconds = now_elapsed
            self.active_since = None
            self.active_window_start_elapsed = None
            self.active_window_wall_start = None
        self.flush_elapsed()

    def flush_elapsed(self) -> None:
        """Persist total accumulated active seconds and `active_windows` to `elapsed.json`."""
        if not self.task_revisions or not self.directory.is_dir():
            return
        now_elapsed = round(self.elapsed_seconds, 3)
        windows_out = list(self.active_windows)
        if (
            self.active_since is not None
            and self.active_window_start_elapsed is not None
            and self.active_window_wall_start is not None
        ):
            now_wall = round(max(self.active_window_wall_start, time()), 3)
            windows_out.append(
                ActiveClockWindow(
                    start_elapsed=round(self.active_window_start_elapsed, 3),
                    end_elapsed=max(round(self.active_window_start_elapsed, 3), now_elapsed),
                    wall_start=round(self.active_window_wall_start, 3),
                    wall_end=now_wall,
                )
            )
        payload: dict[str, object] = {"elapsed_seconds": now_elapsed}
        if windows_out:
            payload["active_windows"] = [asdict(w) for w in windows_out]
        write_private_text(
            self.directory / TASK_ELAPSED_FILENAME,
            json.dumps(payload, indent=2) + "\n",
        )

    def clear_stop(self) -> None:
        """Clear a latched `TaskStop` and remove `runtime/task/stop.json` when resuming with an updated task."""
        self.recorded_stop = None
        (self.directory / TASK_STOP_FILENAME).unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # Current revision and deadline/stop inspection properties
    # ------------------------------------------------------------------

    @property
    def elapsed_seconds(self) -> float:
        """Return total active runtime seconds accumulated across runs for this session."""
        if self.active_since is None:
            return self.base_elapsed_seconds
        return self.base_elapsed_seconds + max(0.0, monotonic() - self.active_since)

    @property
    def current_task(self) -> TaskRevision | None:
        """Return the latest accepted `TaskRevision`, or `None` before the first submission."""
        return self.task_revisions[-1] if self.task_revisions else None

    @property
    def deadline(self) -> float | None:
        """Return the monotonic deadline for the active revision's remaining `time_budget`, or `None`."""
        revision = self.current_task
        if (
            revision is None
            or self.active_since is None
            or (budget := revision.task_submission.constraints.time_budget) is None
        ):
            return None
        return monotonic() + (budget - self.elapsed_seconds)

    def effective_usage_snapshot(
        self,
        summary: SessionUsageSummary | None = None,
    ) -> tuple[TokenUsage, dict[str, TokenUsage], bool]:
        """Return `(effective_total, effective_by_harness, partial_cost)` merged monotonically with `summary`."""
        effective_by_harness: dict[str, TokenUsage] = dict(self.by_harness_usage)
        if summary is not None:
            for harness_key, harness_usage in normalize_harness_usage_map(
                summary.by_harness
            ).items():
                prior = effective_by_harness.get(harness_key)
                effective_by_harness[harness_key] = (
                    harness_usage if prior is None else prior.merge_max(harness_usage)
                )
        summary_total = summary.total if summary is not None else None
        used_tokens = max(
            summary_total.total_tokens if summary_total is not None else 0,
            self.used_tokens,
        )
        harness_priced = sum(
            harness_usage.priced_tokens for harness_usage in effective_by_harness.values()
        )
        harness_unpriced = sum(
            harness_usage.unpriced_tokens for harness_usage in effective_by_harness.values()
        )
        used_priced = min(
            used_tokens,
            max(
                summary_total.priced_tokens if summary_total is not None else 0,
                self.used_priced_tokens,
                harness_priced,
            ),
        )
        used_unpriced = min(
            max(
                summary_total.unpriced_tokens if summary_total is not None else 0,
                self.used_unpriced_tokens,
                harness_unpriced,
            ),
            max(0, used_tokens - used_priced),
        )
        used_cost_usd = max(
            summary_total.cost_usd if summary_total is not None and summary_total.has_cost else 0.0,
            self.used_cost_usd,
        )
        effective_total = TokenUsage(
            turns=summary_total.turns if summary_total is not None else 0,
            input_tokens=used_tokens,
            cost_usd=used_cost_usd,
            priced_tokens=used_priced,
            unpriced_tokens=used_unpriced,
        )
        partial_cost = (
            bool(summary and summary.unpriced_models)
            or used_unpriced > 0
            or any(
                harness_usage.unpriced_tokens > 0 for harness_usage in effective_by_harness.values()
            )
        )
        return effective_total, effective_by_harness, partial_cost

    def budget_status(self) -> dict[str, object] | None:
        """Return live elapsed and remaining time, token, and USD budget telemetry when configured.

        Consumed by strategic oversight roles (`sidecar-watchdog` `AuditorAgent`) using raw numeric
        seconds/tokens/USD fields; returns `None` before revision 1 is published or without budget caps.
        """
        revision = self.current_task
        if revision is None:
            return None
        constraints = revision.task_submission.constraints
        effective_total, effective_by_harness, partial_cost = self.effective_usage_snapshot()
        has_cost = effective_total.has_cost or any(
            harness_usage.has_cost for harness_usage in effective_by_harness.values()
        )
        status: dict[str, object] = {}
        if (time_budget := constraints.time_budget) is not None:
            elapsed = self.elapsed_seconds
            status["elapsed_seconds"] = round(elapsed)
            status["time_budget_seconds"] = round(time_budget)
            status["remaining_seconds"] = round(max(0.0, time_budget - elapsed))
        if constraints.token_budget is not None:
            status["used_tokens"] = effective_total.total_tokens
            status["token_budget"] = constraints.token_budget
            status["remaining_tokens"] = max(
                0, constraints.token_budget - effective_total.total_tokens
            )
        if constraints.cost_budget is not None:
            cost_remaining = compute_cost_budget_remaining(
                float(constraints.cost_budget),
                used_tokens=effective_total.total_tokens,
                used_cost_usd=effective_total.cost_usd,
                has_cost=has_cost,
                partial_cost=partial_cost,
            )
            status["cost_budget_usd"] = round(cost_remaining.budget_usd, 2)
            if cost_remaining.used_usd is not None and cost_remaining.remaining_usd is not None:
                status["used_cost_usd"] = round(cost_remaining.used_usd, 2)
                status["remaining_cost_usd"] = round(cost_remaining.remaining_usd, 2)
                if cost_remaining.partial:
                    status["partial_cost"] = True
        normalized_harnesses = constraints.normalized_harness_budgets()
        if normalized_harnesses:
            harness_status: dict[str, dict[str, object]] = {}
            for harness_key, spec in normalized_harnesses.items():
                harness_usage = effective_by_harness.get(harness_key)
                harness_entry: dict[str, object] = {}
                if spec.token_budget is not None:
                    harness_used_tokens = (
                        harness_usage.total_tokens if harness_usage is not None else 0
                    )
                    harness_entry["used_tokens"] = harness_used_tokens
                    harness_entry["token_budget"] = spec.token_budget
                    harness_entry["remaining_tokens"] = max(
                        0, spec.token_budget - harness_used_tokens
                    )
                if spec.cost_budget is not None:
                    harness_cost = compute_cost_budget_remaining(
                        spec.cost_budget,
                        used_tokens=harness_usage.total_tokens if harness_usage is not None else 0,
                        used_cost_usd=harness_usage.cost_usd if harness_usage is not None else 0.0,
                        has_cost=harness_usage is not None and harness_usage.has_cost,
                        partial_cost=harness_usage is not None
                        and harness_usage.unpriced_tokens > 0,
                    )
                    harness_entry["cost_budget_usd"] = round(harness_cost.budget_usd, 2)
                    if harness_cost.used_usd is not None and harness_cost.remaining_usd is not None:
                        harness_entry["used_cost_usd"] = round(harness_cost.used_usd, 2)
                        harness_entry["remaining_cost_usd"] = round(harness_cost.remaining_usd, 2)
                        if harness_cost.partial:
                            harness_entry["partial_cost"] = True
                if harness_entry:
                    harness_status[harness_key] = harness_entry
            if harness_status:
                status["harness_budgets"] = harness_status
        return status or None

    @property
    def stop_decision(self) -> TaskStop | None:
        """Return the latched `TaskStop`, recording a `deadline` or `budget` stop first if reached."""
        if (
            self.recorded_stop is None
            and self.active_since is not None
            and (revision := self.current_task) is not None
        ):
            constraints = revision.task_submission.constraints
            if (deadline := self.deadline) is not None and monotonic() >= deadline:
                budget = constraints.time_budget
                assert budget is not None
                self.record_stop(
                    TaskStop(
                        "deadline",
                        f"Task time budget exhausted ({budget:g} seconds).",
                        revision.revision_number,
                    )
                )
            elif (
                constraints.cost_budget is not None
                and self.used_cost_usd >= constraints.cost_budget
            ):
                self.record_stop(
                    TaskStop(
                        "budget",
                        (
                            "Task cost budget exhausted "
                            f"({format_usd(self.used_cost_usd)} / {format_usd(constraints.cost_budget)})."
                        ),
                        revision.revision_number,
                    )
                )
            elif (
                constraints.token_budget is not None
                and self.used_tokens >= constraints.token_budget
            ):
                self.record_stop(
                    TaskStop(
                        "budget",
                        (
                            "Task token budget exhausted "
                            f"({format_token_count(self.used_tokens)} / {format_token_count(constraints.token_budget)} tokens)."
                        ),
                        revision.revision_number,
                    )
                )
        return self.recorded_stop

    @property
    def should_stop(self) -> bool:
        """Return True once a deadline or confirmed stop condition prohibits admitting new work."""
        return self.stop_decision is not None

    @property
    def stop_reason(self) -> str | None:
        """Return the human-readable stop reason if the task has stopped, or `None` otherwise."""
        stop = self.stop_decision
        return stop.reason if stop is not None else None

    # ------------------------------------------------------------------
    # State notification and file persistence helpers
    # ------------------------------------------------------------------

    def load_persisted_state(self) -> None:
        """Populate revisions, `recorded_stop`, cumulative usage, and `base_elapsed_seconds` from disk."""
        revision_number = 1
        while (path := self.directory / f"revision_{revision_number}.json").is_file():
            submission = load_persisted_task_submission(path)
            self.task_revisions.append(TaskRevision(revision_number, path, submission))
            revision_number += 1
        self.recorded_stop = read_task_stop(self.session_directory)
        saved_usage = read_saved_session_usage(self.session_directory)
        if saved_usage is not None:
            self.sync_usage(
                total_tokens=saved_usage.total.total_tokens,
                cost_usd=saved_usage.total.cost_usd,
                by_harness=saved_usage.by_harness,
                priced_tokens=saved_usage.total.priced_tokens,
                unpriced_tokens=saved_usage.total.unpriced_tokens,
            )
        elapsed_path = self.directory / TASK_ELAPSED_FILENAME
        if elapsed_path.is_file():
            data = json.loads(elapsed_path.read_text(encoding="utf-8"))
            elapsed = data.get("elapsed_seconds", 0.0)
            if isinstance(elapsed, (int, float)) and elapsed > 0:
                self.base_elapsed_seconds = float(elapsed)
            self.active_windows = parse_active_clock_windows(data.get("active_windows"))
        if self.auto_start_clock and self.task_revisions and self.recorded_stop is None:
            self.open_clock_window()

    def record_stop(self, stop: TaskStop) -> None:
        """Latch `stop`, pause the active clock, wake observers, and persist `runtime/task/stop.json`."""
        self.recorded_stop = stop
        self.pause_clock()
        self.notify_observers()
        if not self.session_directory.is_dir():
            return
        write_private_text(
            self.directory / TASK_STOP_FILENAME, json.dumps(asdict(stop), indent=2) + "\n"
        )

    def notify_observers(self) -> None:
        """Signal all coroutines awaiting `self.changed` and replace the event for future transitions."""
        self.changed.set()
        self.changed = asyncio.Event()

    def write_task_revision(
        self, revision_number: int, task_submission: TaskSubmission
    ) -> TaskRevision:
        """Write `<session>/runtime/task/revision_<revision_number>.json` and return its descriptor."""
        destination = self.directory / f"revision_{revision_number}.json"
        write_private_text(destination, task_submission.model_dump_json(indent=2) + "\n")
        return TaskRevision(
            revision_number=revision_number,
            revision_file_path=destination,
            task_submission=task_submission,
        )


async def check_team_backends_ready(
    workflow: "BaseWorkflow",
    roles: Mapping[str, Sequence[AgentAllocation]] | None = None,
) -> str | None:
    """Install any missing team CLIs and verify non-interactive credentials, returning a blocker or `None`."""
    if roles is None:
        task_store = getattr(workflow, "task", None)
        revision = task_store.current_task if isinstance(task_store, Task) else None
        if revision is None:
            return None
        raw_roles = revision.task_submission.agent_team.roles
        effective_fn = getattr(workflow, "effective_team_roles", None)
        roles = effective_fn(raw_roles) if callable(effective_fn) else raw_roles
    default_harness = canonical_harness_name(workflow.default_agent_config.harness)
    distinct_targets = list(
        dict.fromkeys(
            (
                canonical_harness_name(allocation.harness)
                if allocation.harness is not None
                else default_harness,
                allocation.model,
            )
            for role_name, allocations in roles.items()
            if role_name != "Coordinator" and any(item.quota != 0 for item in allocations)
            for allocation in allocations
        )
    )
    installed_harnesses: set[str] = set()
    for target_harness, model in distinct_targets:
        runtime_class = get_agent_runtime_class(target_harness)
        if target_harness not in installed_harnesses:
            try:
                await runtime_class.ensure_installed()
            except (OSError, CalledProcessError, RuntimeError) as error:
                return f"could not install or locate {target_harness!r} CLI: {error}"
            installed_harnesses.add(target_harness)
        if not await runtime_class.can_open_standby(
            model=model,
            session_dir=workflow.session_directory,
        ):
            workflow.set_harness_auth_required(runtime_class.harness_name, True)
            return (
                f"{target_harness!r} credentials (or workspace trust) are missing for model {model!r}. "
                f"Authenticate {target_harness!r} in a shell or select an authenticated backend/model."
            )
        workflow.set_harness_auth_required(runtime_class.harness_name, False)
    return None


def find_unpriced_budget_models(
    workflow: "BaseWorkflow",
    roles: Mapping[str, Sequence[AgentAllocation]],
    usage_summary: SessionUsageSummary,
) -> tuple[str, ...]:
    """Return distinct active or standby-fallback models lacking USD pricing rules for `cost_budget`."""
    priced_slugs = {
        slug
        for model_name, usage in usage_summary.by_model.items()
        if usage.unpriced_tokens == 0 and usage.has_cost
        for slug in pricing_slug_candidates(model_name)
    }
    unpriced: list[str] = list(usage_summary.unpriced_models)
    seen_slugs = {slug for name in unpriced for slug in pricing_slug_candidates(name)}
    candidates: list[str] = []
    if workflow.config.entry_model:
        candidates.append(workflow.config.entry_model)
    for role_name, allocations in roles.items():
        if role_name != "Coordinator" and any(item.quota != 0 for item in allocations):
            for allocation in allocations:
                candidates.append(allocation.model)
    for model_name in candidates:
        slugs = pricing_slug_candidates(model_name)
        if (
            model_name not in unpriced
            and not (slugs and any(slug in priced_slugs or slug in seen_slugs for slug in slugs))
            and resolve_model_pricing(model_name) is None
        ):
            unpriced.append(model_name)
            seen_slugs.update(slugs)
    return tuple(unpriced)


def load_persisted_task_submission(path: Path) -> TaskSubmission:
    """Load `revision_<N>.json` from disk, migrating pre-`auto_compact_tokens` saved revisions."""
    raw_text = path.read_text(encoding="utf-8")
    raw = json.loads(raw_text)
    if (
        isinstance(raw, dict)
        and isinstance(team := raw.get("agent_team"), dict)
        and ("context_window_tokens" in team or "auto_compact_percent" in team)
    ):
        updated_team = dict(team)
        legacy_window = updated_team.pop("context_window_tokens", None)
        legacy_pct = updated_team.pop("auto_compact_percent", None)
        if "auto_compact_tokens" not in updated_team and (
            isinstance(legacy_window, int) and not isinstance(legacy_window, bool)
        ):
            pct = (
                legacy_pct
                if isinstance(legacy_pct, int)
                and not isinstance(legacy_pct, bool)
                and 10 <= legacy_pct <= 100
                else 100
            )
            updated_team["auto_compact_tokens"] = max(100_000, legacy_window * pct // 100)
        raw_text = json.dumps({**raw, "agent_team": updated_team})
    return TaskSubmission.model_validate_json(raw_text)


def parse_active_clock_windows(raw: object) -> list[ActiveClockWindow]:
    """Parse persisted `active_windows` from `elapsed.json`, ignoring malformed rows."""
    if not isinstance(raw, list):
        return []
    windows: list[ActiveClockWindow] = []
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        se = entry.get("start_elapsed")
        ee = entry.get("end_elapsed")
        ws = entry.get("wall_start")
        we = entry.get("wall_end")
        if (
            isinstance(se, int | float)
            and isinstance(ee, int | float)
            and isinstance(ws, int | float)
            and isinstance(we, int | float)
            and float(ee) >= float(se) >= 0.0
            and float(we) >= float(ws)
        ):
            windows.append(
                ActiveClockWindow(
                    start_elapsed=float(se),
                    end_elapsed=float(ee),
                    wall_start=float(ws),
                    wall_end=float(we),
                )
            )
    return windows


def read_task_active_windows(
    session_directory: Path,
) -> tuple[float | None, tuple[ActiveClockWindow, ...]]:
    """Read `(elapsed_seconds, active_windows)` read-only from `<session>/runtime/task/elapsed.json`."""
    elapsed_path = (
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME / TASK_ELAPSED_FILENAME
    )
    if not elapsed_path.is_file():
        return (None, ())
    try:
        data = json.loads(elapsed_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return (None, ())
    if not isinstance(data, Mapping):
        return (None, ())
    raw_elapsed = data.get("elapsed_seconds")
    elapsed = (
        float(raw_elapsed)
        if isinstance(raw_elapsed, int | float) and not isinstance(raw_elapsed, bool)
        else None
    )
    return (elapsed, tuple(parse_active_clock_windows(data.get("active_windows"))))


def format_usd_bound(amount: float) -> str:
    """Format `amount` without rounding down so values strictly above the text exceed `amount`."""
    for decimals in (2, 4, 6):
        rounded = round(amount, decimals)
        if rounded >= amount:
            return f"{rounded:.{decimals}f}"
    return f"{amount:.6g}"

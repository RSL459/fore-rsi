# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only background session snapshot polling and incremental mtime/SQLite caches for `WorkProgressApp`."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from forersi.agent_runtimes.usage import (
    SessionUsageSummary,
    collect_session_usage,
    read_fast_initial_session_usage,
)
from forersi.config import UiLanguage, WorkflowConfig
from forersi.reporting import (
    ComparisonKey,
    MeasuredBaseline,
    Observation,
    comparable_groups,
    comparison_baseline,
    group_measurements,
)
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationPool,
    SessionProgress,
)
from forersi.workflow_runtimes.knowledge_base import (
    KNOWLEDGE_KIND,
    META_KNOWLEDGE_KIND,
    KnowledgeBase,
    KnowledgeEntry,
    discover_persisted_session_knowledge_roots,
)
from forersi.workflow_runtimes.quota_recovery import read_saved_paused_at_epoch
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.shared_docs import SharedDocEntry, SharedDocs
from forersi.workflow_runtimes.subworkflows import discover_session_subworkflows
from forersi.workflow_runtimes.task import Task
from forersi.workflow_runtimes.task_state import (
    TASK_DIR_NAME,
    TaskBudgets,
    TaskStop,
    parse_task_budgets,
    read_task_stop,
)
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

from .i18n import PauseDiagnostic, summarize_pause_reason
from .resource_status import (
    InnerExperimentPulse,
    ResourceTelemetrySnapshot,
    read_inner_experiment_pulse,
    read_resource_telemetry,
)
from .subworkflow_sessions import (
    ChildSessionStatsCache,
    InnerSessionSummary,
    NodeInnerSession,
    file_stat_signature,
    read_json_file_dict,
    resolve_node_inner_sessions,
    summarize_inner_sessions,
)
from .team_snapshot import AgentTeamSnapshot, build_agent_team_snapshot
from .work_progress_runtime import installed_ui_package_mtime_ns, progress_runtime_stamp_path

__all__ = [
    "OffViewBudgetContext",
    "SessionPollCache",
    "SessionViewSnapshot",
    "extract_goal_from_report_markdown",
    "load_off_view_budget_context",
]


@dataclass(frozen=True, slots=True)
class SessionViewSnapshot:
    """Immutable read-only projection of a viewed session and its enclosing root session."""

    pool_changed: bool
    items: tuple[ExplorationItem, ...]
    session_progress: SessionProgress
    baselines: dict[ComparisonKey, MeasuredBaseline]
    comparable_groups: dict[ComparisonKey, list[Observation]]
    report_paths: tuple[Path, ...]
    task_goal: str
    task_budgets: TaskBudgets
    task_stop: TaskStop | None
    workflow_name: str
    supports_progress_charts: bool
    workflow_state: WorkflowState | None
    standby_live: bool
    stop_reason: str | None
    workflow_signature: tuple[int, int] | None
    has_task_report: bool
    usage_summary: SessionUsageSummary
    knowledge_entries: tuple[KnowledgeEntry, ...]
    meta_knowledge_entries: tuple[KnowledgeEntry, ...]
    shared_entries: tuple[SharedDocEntry, ...]
    team_snapshot: AgentTeamSnapshot
    node_inner_sessions: dict[str, tuple[NodeInnerSession, ...]]
    root_inner_sessions: tuple[InnerSessionSummary, ...]
    root_workflow_state: WorkflowState | None
    root_standby_live: bool
    root_stop_reason: str | None
    root_task_stop: TaskStop | None
    root_workflow_signature: tuple[int, int] | None
    root_stopping_mode: Literal["pause", "finish"] | None
    resource_telemetry: ResourceTelemetrySnapshot
    inner_experiment_pulse: InnerExperimentPulse | None
    archive_stamp_sig: tuple[int, int] | None
    ui_package_mtime_ns: int

    def data_signature(self) -> tuple[object, ...]:
        """Return the structural tuple controlling full `WorkProgressApp.redraw()` passes."""
        return (
            self.task_goal,
            self.task_budgets,
            self.task_stop,
            self.workflow_name,
            self.supports_progress_charts,
            self.workflow_state,
            self.standby_live,
            self.stop_reason,
            self.report_paths,
            self.has_task_report,
            self.usage_summary.total,
            self.usage_summary.experiment_seconds,
            self.usage_summary.experiment_unit_seconds,
            self.knowledge_entries,
            self.meta_knowledge_entries,
            self.shared_entries,
            self.team_snapshot,
            self.node_inner_sessions,
            self.resource_telemetry,
            self.inner_experiment_pulse,
        )


@dataclass(frozen=True, slots=True)
class OffViewBudgetContext:
    """Read-only usage and pause state loaded off-thread for an unviewed `BudgetHarnessModal` target."""

    usage_summary: SessionUsageSummary
    workflow_state: WorkflowState | None
    pause_diag: PauseDiagnostic | None


class SessionPollCache:
    """Single-worker incremental disk/SQLite poll cache producing immutable `SessionViewSnapshot`s.

    Isolates all synchronous SQLite queries, JSON parsing, usage aggregation, and directory scans
    inside `asyncio.to_thread` so the Textual UI event loop never blocks or races on shared fields.
    """

    def __init__(self, session_directory: Path) -> None:
        """Bind read-only session stores to `session_directory`."""
        resolved = session_directory.resolve()
        self.root_session_directory = resolved
        self.session_directory = resolved
        self.pool_changes_lock = threading.Lock()
        self.pool_changes_closed = False
        self.inner_stats_cache: ChildSessionStatsCache = {}
        self.reload_poll_tick = 0
        self.cached_ui_package_mtime_ns = installed_ui_package_mtime_ns()
        self.bind_session_stores(resolved)

    def bind_session_stores(self, target_dir: Path) -> None:
        """Initialize read-only stores and per-session incremental caches for `target_dir`."""
        self.session_directory = target_dir.resolve()
        self.task_report_path = self.session_directory / "report.md"
        self.task_dir = self.session_directory / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME
        self.checkpoint_path = (
            self.session_directory
            / WorkflowConfig.RUNTIME_DIR_NAME
            / "workflow"
            / "checkpoint.json"
        )
        self.agent_states_path = (
            self.session_directory / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
        )
        self.pool = ExplorationPool(self.session_directory, read_only=True)
        self.pool_changes = self.pool.changes()
        self.pool_changes_closed = False
        self.watchdog_reports = WatchdogReports(
            resolve_watchdog_reports_directory(self.session_directory)
        )
        self.knowledge_base = KnowledgeBase(self.session_directory)
        self.shared_docs = SharedDocs(self.session_directory)
        self.items: list[ExplorationItem] = []
        self.session_progress = SessionProgress()
        self.baselines: dict[ComparisonKey, MeasuredBaseline] = {}
        self.comparable_groups: dict[ComparisonKey, list[Observation]] = {}
        self.last_raw_state: str | None = "__uninitialized__"
        self.task_goal = ""
        self.task_budgets = TaskBudgets()
        self.task_goal_sig: tuple[Path, int, int] | None = None
        self.team_state_sig: object = None
        self.team_snapshot = AgentTeamSnapshot()
        self.usage_poll_tick = 0
        self.live_usage_synced = False
        self.usage_summary = SessionUsageSummary()

    def rebind(self, target_dir: Path) -> None:
        """Close the previous SQLite change generator and re-point stores to `target_dir`."""
        self.close()
        self.bind_session_stores(target_dir)

    def close(self) -> None:
        """Close `self.pool_changes` thread-safely once any in-flight `poll()` completes."""
        with self.pool_changes_lock:
            if not self.pool_changes_closed:
                self.pool_changes_closed = True
                self.pool_changes.close()

    def invalidate_task_metadata(self) -> None:
        """Force the next `poll()` to re-read `revision_<N>.json` task budgets and goal."""
        self.task_goal_sig = None

    def poll(
        self,
        *,
        is_root_view: bool,
        entry_archive_path: Path | None,
    ) -> SessionViewSnapshot:
        """Read incremental session updates on a worker thread and return an immutable snapshot."""
        workflow = WorkflowRunner.read_workflow_session(self.session_directory)
        raw_state = None if workflow is None else str(workflow.get("state", WorkflowState.UNKNOWN))
        state_changed = raw_state != self.last_raw_state
        self.last_raw_state = raw_state

        with self.pool_changes_lock:
            pool_changed = (
                False if self.pool_changes_closed else bool(next(self.pool_changes, False))
            )
        if pool_changed or state_changed:
            self.items, self.session_progress = self.pool.read_progress()
            baseline_index, groups = group_measurements(self.items)
            self.comparable_groups = comparable_groups(self.items, groups)
            self.baselines = {
                key: baseline
                for key, observations in groups.items()
                if (baseline := comparison_baseline(observations, baseline_index)) is not None
            }

        raw_ckpt = read_json_file_dict(self.checkpoint_path)
        resolved_watchdog_dir = resolve_watchdog_reports_directory(
            self.session_directory,
            raw_ckpt,
        )
        if resolved_watchdog_dir / "watchdog" != self.watchdog_reports.directory:
            self.watchdog_reports = WatchdogReports(resolved_watchdog_dir)
        report_paths = tuple(self.watchdog_reports.list())
        task_goal, task_budgets = self.read_task_metadata()
        task_stop = read_task_stop(self.session_directory)
        has_task_report = self.task_report_path.is_file()
        self.knowledge_base.builtin_roots = discover_persisted_session_knowledge_roots(
            self.session_directory
        )
        knowledge_entries = tuple(self.knowledge_base.list_all(KNOWLEDGE_KIND))
        meta_knowledge_entries = tuple(self.knowledge_base.list_all(META_KNOWLEDGE_KIND))
        shared_entries = tuple(self.shared_docs.list_entries())
        team_snapshot = self.read_team_snapshot(report_paths, raw_ckpt=raw_ckpt)

        discovered_subs = discover_session_subworkflows(self.session_directory)
        node_inner_sessions = resolve_node_inner_sessions(
            self.session_directory,
            self.items,
            raw_ckpt,
            stats_cache=self.inner_stats_cache,
            discovered_subworkflows=discovered_subs,
        )
        workflow_signature = file_stat_signature(
            WorkflowRunner.runtime_directory(self.session_directory)
            / WorkflowConfig.SESSION_RECORD_NAME
        )
        if is_root_view:
            root_workflow = workflow
            root_task_stop = task_stop
            root_workflow_signature = workflow_signature
            root_inner_sessions = summarize_inner_sessions(
                self.session_directory,
                self.items,
                raw_ckpt,
                node_inner_sessions,
                stats_cache=self.inner_stats_cache,
                discovered_subworkflows=discovered_subs,
            )
            inner_experiment_pulse = read_inner_experiment_pulse(self.session_directory)
        else:
            root_workflow = WorkflowRunner.read_workflow_session(self.root_session_directory)
            root_task_stop = read_task_stop(self.root_session_directory)
            root_workflow_signature = file_stat_signature(
                WorkflowRunner.runtime_directory(self.root_session_directory)
                / WorkflowConfig.SESSION_RECORD_NAME
            )
            root_ckpt = read_json_file_dict(
                self.root_session_directory
                / WorkflowConfig.RUNTIME_DIR_NAME
                / "workflow"
                / "checkpoint.json"
            )
            root_items: list[ExplorationItem] = []
            if (self.root_session_directory / "explorations" / "lineage.sqlite3").is_file():
                try:
                    root_items = ExplorationPool(self.root_session_directory, read_only=True).list()
                except (OSError, sqlite3.Error, ValueError):
                    root_items = []
            root_subs = discover_session_subworkflows(self.root_session_directory)
            root_node_sessions = resolve_node_inner_sessions(
                self.root_session_directory,
                root_items,
                root_ckpt,
                stats_cache=self.inner_stats_cache,
                discovered_subworkflows=root_subs,
            )
            root_inner_sessions = summarize_inner_sessions(
                self.root_session_directory,
                root_items,
                root_ckpt,
                root_node_sessions,
                stats_cache=self.inner_stats_cache,
                discovered_subworkflows=root_subs,
            )
            inner_experiment_pulse = None

        usage = self.poll_usage_summary(
            raw_state=raw_state,
            pool_changed=pool_changed,
            state_changed=state_changed,
        )
        resource_telemetry = read_resource_telemetry(self.session_directory, self.items)

        workflow_name, supports_charts, workflow_state, standby_live, stop_reason = (
            parse_workflow_record(
                workflow,
                fallback_charts=bool(self.items and not report_paths),
            )
        )
        _, _, root_workflow_state, root_standby_live, root_stop_reason = parse_workflow_record(
            root_workflow,
            fallback_charts=False,
        )
        root_stopping_mode = resolve_running_stopping_mode(
            root_workflow,
            root_workflow_state=root_workflow_state,
            root_session_directory=self.root_session_directory,
        )

        archive_stamp_sig = (
            file_stat_signature(progress_runtime_stamp_path(entry_archive_path))
            if entry_archive_path is not None
            else None
        )
        self.reload_poll_tick += 1
        if self.reload_poll_tick % 3 == 0:
            self.cached_ui_package_mtime_ns = installed_ui_package_mtime_ns()

        return SessionViewSnapshot(
            pool_changed=pool_changed,
            items=tuple(self.items),
            session_progress=self.session_progress,
            baselines=dict(self.baselines),
            comparable_groups={k: list(v) for k, v in self.comparable_groups.items()},
            report_paths=report_paths,
            task_goal=task_goal,
            task_budgets=task_budgets,
            task_stop=task_stop,
            workflow_name=workflow_name,
            supports_progress_charts=supports_charts,
            workflow_state=workflow_state,
            standby_live=standby_live,
            stop_reason=stop_reason,
            workflow_signature=workflow_signature,
            has_task_report=has_task_report,
            usage_summary=usage,
            knowledge_entries=knowledge_entries,
            meta_knowledge_entries=meta_knowledge_entries,
            shared_entries=shared_entries,
            team_snapshot=team_snapshot,
            node_inner_sessions=node_inner_sessions,
            root_inner_sessions=root_inner_sessions,
            root_workflow_state=root_workflow_state,
            root_standby_live=root_standby_live,
            root_stop_reason=root_stop_reason,
            root_task_stop=root_task_stop,
            root_workflow_signature=root_workflow_signature,
            root_stopping_mode=root_stopping_mode,
            resource_telemetry=resource_telemetry,
            inner_experiment_pulse=inner_experiment_pulse,
            archive_stamp_sig=archive_stamp_sig,
            ui_package_mtime_ns=self.cached_ui_package_mtime_ns,
        )

    def poll_usage_summary(
        self,
        *,
        raw_state: str | None,
        pool_changed: bool,
        state_changed: bool,
    ) -> SessionUsageSummary:
        """Read initial fast `usage.json` on tick 0 and refresh live transcripts on bounded cadence."""
        tick = self.usage_poll_tick
        self.usage_poll_tick += 1
        usage: SessionUsageSummary | None = None
        if tick == 0:
            usage = read_fast_initial_session_usage(self.session_directory, items=self.items)
        if usage is None:
            is_running = raw_state == WorkflowState.RUNNING.value
            scan_usage = (
                not self.live_usage_synced
                or pool_changed
                or state_changed
                or (is_running and tick % 3 == 0)
            )
            if scan_usage:
                usage = collect_session_usage(self.session_directory, items=self.items)
                self.live_usage_synced = True
            else:
                usage = self.usage_summary
        self.usage_summary = usage
        return usage

    def read_team_snapshot(
        self,
        report_paths: tuple[Path, ...],
        *,
        raw_ckpt: Mapping[str, object] | None = None,
    ) -> AgentTeamSnapshot:
        """Read `runtime/agent_states.json` + `checkpoint.json` + pool into `AgentTeamSnapshot`."""
        states_sig = file_stat_signature(self.agent_states_path)
        ckpt_sig = file_stat_signature(self.checkpoint_path)
        report_names = tuple(p.name for p in report_paths)
        items_sig = tuple(
            (
                it.exploration_id,
                it.status,
                it.workgroup_name,
                it.explorer_name,
                it.explorer_model,
                it.checker_name,
                it.checker_model,
                it.experimenter_name,
                it.experimenter_model,
            )
            for it in self.items
        )
        slots_sig = self.session_progress.explorer_slots
        combined_sig = (states_sig, ckpt_sig, report_names, items_sig, slots_sig)
        if combined_sig == self.team_state_sig:
            return self.team_snapshot
        raw_states = read_json_file_dict(self.agent_states_path) if states_sig is not None else None
        if raw_ckpt is None and ckpt_sig is not None:
            raw_ckpt = read_json_file_dict(self.checkpoint_path)
        self.team_state_sig = combined_sig
        self.team_snapshot = build_agent_team_snapshot(
            raw_states,
            raw_ckpt,
            items=self.items,
            explorer_slots=slots_sig,
            watchdog_review_count=len(report_paths),
            report_names=report_names,
        )
        return self.team_snapshot

    def read_task_metadata(self) -> tuple[str, TaskBudgets]:
        """Read the latest accepted task goal and budgets from `revision_<N>.json` or `report.md`."""
        revision_number = 1
        latest_revision: Path | None = None
        while (candidate := self.task_dir / f"revision_{revision_number}.json").is_file():
            latest_revision = candidate
            revision_number += 1
        if latest_revision is not None:
            sig = file_stat_signature(latest_revision)
            if sig is not None and (latest_revision, *sig) == self.task_goal_sig:
                return (self.task_goal, self.task_budgets)
            payload = read_json_file_dict(latest_revision)
            if payload is None:
                return (self.task_goal, self.task_budgets)
            self.task_goal = str(payload.get("goal") or "").strip()
            self.task_budgets = parse_task_budgets(payload)
            if sig is not None:
                self.task_goal_sig = (latest_revision, *sig)
            return (self.task_goal, self.task_budgets)

        sig = file_stat_signature(self.task_report_path)
        if sig is None:
            self.task_goal_sig = None
            self.task_goal = ""
            self.task_budgets = TaskBudgets()
            return ("", TaskBudgets())
        if (self.task_report_path, *sig) == self.task_goal_sig:
            return (self.task_goal, self.task_budgets)
        try:
            report_text = self.task_report_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return (self.task_goal, self.task_budgets)
        self.task_goal_sig = (self.task_report_path, *sig)
        self.task_goal = extract_goal_from_report_markdown(report_text)
        self.task_budgets = TaskBudgets()
        return (self.task_goal, self.task_budgets)


def load_off_view_budget_context(
    target_dir: Path,
    *,
    language: UiLanguage,
    auto_resume_enabled: bool,
) -> OffViewBudgetContext:
    """Load usage, workflow state, and pause diagnosis off-thread for `BudgetHarnessModal`."""
    usage_summary = collect_session_usage(target_dir)
    workflow_record = WorkflowRunner.read_workflow_session(target_dir) or {}
    raw_state = str(workflow_record.get("state") or "")
    workflow_state = (
        WorkflowState(raw_state) if raw_state in {s.value for s in WorkflowState} else None
    )
    task_stop = Task(target_dir, auto_start_clock=False).recorded_stop
    pause_diag = summarize_pause_reason(
        state_value=workflow_state.value if workflow_state is not None else None,
        stop_reason=cast("str | None", workflow_record.get("stop_reason")),
        task_stop_cause=task_stop.cause if task_stop is not None else None,
        task_stop_reason=task_stop.reason if task_stop is not None else None,
        language=language,
        paused_at_epoch=read_saved_paused_at_epoch(target_dir),
        auto_resume_enabled=auto_resume_enabled,
        session_directory=target_dir,
    )
    return OffViewBudgetContext(
        usage_summary=usage_summary,
        workflow_state=workflow_state,
        pause_diag=pause_diag,
    )


def parse_workflow_record(
    workflow: Mapping[str, object] | None,
    *,
    fallback_charts: bool,
) -> tuple[str, bool, WorkflowState | None, bool, str | None]:
    """Extract `(workflow_name, supports_charts, state, standby_live, stop_reason)` from `workflow.json`."""
    if workflow is None:
        return ("", fallback_charts, None, False, None)
    workflow_name = str(workflow.get("workflow_name") or "")
    raw_chart_support = workflow.get("supports_progress_charts")
    if isinstance(raw_chart_support, bool):
        supports_charts = raw_chart_support
    else:
        supports_charts = bool(
            workflow_name
            and not workflow_name.startswith("sidecar-")
            and workflow_name != "forersi-maintain"
        )
    raw_state = str(workflow.get("state", WorkflowState.UNKNOWN))
    valid_states = {s.value for s in WorkflowState}
    state = WorkflowState(raw_state) if raw_state in valid_states else WorkflowState.UNKNOWN
    standby_live = bool(workflow.get("standby_live"))
    stop_reason = str(workflow["stop_reason"]) if workflow.get("stop_reason") else None
    return (workflow_name, supports_charts, state, standby_live, stop_reason)


def resolve_running_stopping_mode(
    workflow: Mapping[str, object] | None,
    *,
    root_workflow_state: WorkflowState | None,
    root_session_directory: Path,
) -> Literal["pause", "finish"] | None:
    """Return active shutdown mode (`'pause'` or `'finish'`) while `root_workflow_state` is `RUNNING`."""
    if root_workflow_state != WorkflowState.RUNNING:
        return None
    if workflow is not None:
        raw_mode = workflow.get("stopping_mode")
        if raw_mode == "finish":
            return "finish"
        if raw_mode == "pause":
            return "pause"
    stop_file = WorkflowRunner.stop_request_path(root_session_directory)
    if stop_file.is_file():
        try:
            payload = stop_file.read_text(encoding="utf-8", errors="replace").strip().lower()
        except OSError:
            return "pause"
        return "finish" if payload == "finish" else "pause"
    return None


def resolve_watchdog_reports_directory(
    session_dir: Path,
    raw_ckpt: Mapping[str, object] | None = None,
) -> Path:
    """Resolve the session directory owning `watchdog/published.json` for root and `sidecar-watchdog` views."""
    resolved = session_dir.resolve()
    if (resolved / "watchdog" / "published.json").is_file():
        return resolved
    if raw_ckpt is not None:
        raw_target = raw_ckpt.get("target_session")
        if isinstance(raw_target, str) and raw_target.strip():
            target_path = Path(raw_target.strip()).expanduser()
            if (target_path / "watchdog" / "published.json").is_file():
                return target_path.resolve()
    if resolved.parent.name == "subworkflows" and resolved.name.startswith("sidecar-watchdog"):
        parent_session = resolved.parent.parent
        if (parent_session / "watchdog" / "published.json").is_file():
            return parent_session
    return resolved


def extract_goal_from_report_markdown(markdown_text: str) -> str:
    """Extract the `## Goal` / `## 优化目标` section body from a standalone `report.md`."""
    in_goal = False
    collected: list[str] = []
    for line in markdown_text.splitlines():
        stripped = line.strip()
        if stripped in ("## Goal", "## 优化目标"):
            in_goal = True
            continue
        if in_goal:
            if stripped.startswith("## "):
                break
            collected.append(line)
    return "\n".join(collected).strip()

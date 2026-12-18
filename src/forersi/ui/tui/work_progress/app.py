# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Two-pane Textual viewer for the exploration graph, Watchdog reviews, cost/usage, and knowledge."""

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import ClassVar, Literal, cast

from loguru import logger
from rich.style import Style
from rich.text import Text
from rich.theme import Theme
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.dom import DOMNode
from textual.screen import ModalScreen
from textual.widgets import Button, Static, Tab, Tabs

from forersi.agent_runtimes.quota_monitor import QuotaMonitor
from forersi.agent_runtimes.usage import (
    SessionUsageSummary,
    collect_session_usage,
    format_token_count,
    format_usd,
    read_fast_initial_session_usage,
)
from forersi.config import (
    UiLanguage,
    WorkflowConfig,
    read_ui_language,
    ui_language_path,
)
from forersi.reporting import (
    ComparisonKey,
    MeasuredBaseline,
    Observation,
    comparable_groups,
    comparison_baseline,
    group_measurements,
)
from forersi.ui.tui.tui_runner import inside_forersi_pane
from forersi.utils.paths import write_private_text
from forersi.utils.terminal import (
    call_terminal_rpc,
    report_terminal_metadata,
    run_terminal,
)
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationPool,
    SessionProgress,
    format_seconds,
)
from forersi.workflow_runtimes.knowledge_base import (
    KNOWLEDGE_KIND,
    META_KNOWLEDGE_KIND,
    KnowledgeBase,
    KnowledgeEntry,
)
from forersi.workflow_runtimes.quota_recovery import (
    is_quota_auto_resume_enabled,
    quota_auto_resume_due_signature,
    read_saved_paused_at_epoch,
    spawn_detached_session_resume,
    toggle_quota_auto_resume,
)
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.shared_docs import SharedDocEntry, SharedDocs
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

from .agent_team_graph import (
    AgentTeamGraph,
    AgentTeamSnapshot,
    build_agent_team_snapshot,
)
from .brand_logo import EmptyBrandState
from .budget_modal import BudgetHarnessModal, BudgetModalOutcome
from .charts_view import ProgressChartsView, client_ssh_active, hide_charts_overlay
from .details import SESSION_TABS, ProgressDetails
from .exploration_graph import (
    HORIZONTAL_WHEEL_CELLS,
    CanvasPanScrollView,
    ExplorationGraph,
    GraphNode,
    nodes_equal,
)
from .i18n import (
    ACTIVE_STATUSES,
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_LAVENDER,
    COLOR_SKY,
    STATUS_STYLES,
    DisplayStatus,
    PauseDiagnostic,
    summarize_pause_reason,
    translate,
)
from .pause_recovery import (
    ACTIONABLE_PAUSE_KINDS,
    PauseAlertResolution,
    PauseAlertTarget,
    build_pause_bar_spec,
    extend_paused_session_budget,
    format_global_alert_metadata,
    resolve_pause_alert_targets,
    resolve_sidebar_budget_attention,
)
from .scrollbar import install_thin_scrollbar
from .subworkflow_sessions import (
    ChildSessionStatsCache,
    InnerSessionPaneRegistry,
    InnerSessionSummary,
    NodeInnerSession,
    file_stat_signature,
    format_inner_session_catalog_token,
    resolve_node_inner_sessions,
    summarize_inner_sessions,
)
from .work_progress_runtime import installed_ui_package_mtime_ns

__all__ = [
    "WorkProgressApp",
]

MAX_SELECTION_REFRESH_DEFER_SECONDS = 10.0


MARKDOWN_CONSOLE_THEME = Theme(
    {
        "markdown.code": f"bold {COLOR_SKY}",
        "markdown.code_block": "none",
        "markdown.h1": f"bold {COLOR_BLUE}",
        "markdown.h2": f"bold {COLOR_BLUE}",
        "markdown.h3": "bold",
        "markdown.h4": "bold dim",
        "markdown.block_quote": "dim",
        "markdown.link": COLOR_BLUE,
        "markdown.link_url": f"underline {COLOR_BLUE}",
        "markdown.item.bullet": "dim",
        "markdown.item.number": COLOR_BLUE,
        "markdown.hr": "dim",
        "markdown.table.border": "dim",
        "markdown.table.header": "bold",
    }
)


class WorkProgressApp(App[str | None], inherit_bindings=False):
    """Render the upper exploration/team graph and lower session/node detail tabs.

    Launched inside the `Work progress` terminal pane by `work_progress_runner.run_embedded_page()`.
    Opens `ExplorationPool` in read-only SQLite mode, polls incremental updates every 1 second via
    `refresh_items()`, displays a right-aligned live cost/usage badge in `#masthead`, syncs the
    shared UI language preference (`~/.config/forersi/ui-language`) toggled from the terminal
    sidebar, and forwards mouse text selections to the system clipboard.
    """

    ENABLE_COMMAND_PALETTE = False
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "return_parent_session", show=False),
        Binding("backspace", "return_parent_session", show=False),
        Binding("b", "open_budget_settings", show=False),
        Binding("r", "resume_viewed_session", show=False),
        Binding("1", "switch_upper_view('exploration')", show=False),
        Binding("2", "switch_upper_view('team')", show=False),
        Binding("3", "switch_upper_view('charts')", show=False),
        Binding("o", "open_detail_tab('overview-tab')", show=False),
        Binding("c", "open_detail_tab('cost-tab')", show=False),
        Binding("m", "open_detail_tab('shared-tab')", show=False),
        Binding("k", "open_detail_tab('knowledge-tab')", show=False),
        Binding("h,left_square_bracket", "pan_graph_horizontal(-16)", show=False),
        Binding("l,right_square_bracket", "pan_graph_horizontal(16)", show=False),
        Binding("H", "pan_graph_horizontal(-40)", show=False),
        Binding("L", "pan_graph_horizontal(40)", show=False),
    ]

    CSS = """
    Screen { background: $background; color: $text; }
    Screen > .screen--selection { background: #dbeafe; color: #1e3a8a; }
    Screen * {
        scrollbar-size: 1 1;
        scrollbar-background: $background;
        scrollbar-background-hover: $background;
        scrollbar-background-active: $background;
        scrollbar-color: $text-muted;
        scrollbar-color-hover: #2f6fed;
        scrollbar-color-active: #2f6fed;
        link-style: none;
        link-background: transparent;
        link-background-hover: transparent;
        link-color-hover: #2f6fed;
        link-style-hover: underline;
    }
    Tooltip, Tooltip:ansi, Toast, Toast:ansi {
        background: $background;
        color: $text;
        border: round $text-muted;
        padding: 0 1;
    }
    ToastRack, ToastRack:ansi {
        background: transparent;
    }
    #masthead { height: 2; padding: 0 2; }
    #graph-tabs { height: 2; width: auto; }
    #graph-tabs > #tabs-scroll,
    #graph-tabs #tabs-list-bar,
    #graph-tabs #tabs-list { width: auto; min-width: 0; }
    #graph-tabs Underline { width: 100%; }
    #session-status { width: 1fr; height: 1; padding: 0 1; content-align: right top; text-wrap: nowrap; text-overflow: ellipsis; }
    #session-cost { width: auto; height: 1; padding: 0 0 0 1; text-wrap: nowrap; }
    #toggle-details,
    #toggle-details:hover,
    #toggle-details.-active,
    #toggle-details:focus,
    #graph-zoom > Button,
    #graph-zoom > Button:hover,
    #graph-zoom > Button:focus,
    #graph-zoom > Button.-active,
    #graph-zoom > Button:disabled {
        height: 1;
        border: none !important;
        background: $background !important;
        tint: transparent;
        text-style: none;
    }
    #graph-zoom { width: auto; height: 1; padding: 0 1; }
    #toggle-details, #graph-zoom > Button { width: 3; min-width: 3; padding: 0; color: $text-muted; }
    #graph-zoom > #graph-zoom-reset { width: 6; min-width: 6; }
    #toggle-details:hover, #graph-zoom > Button:hover {
        background: #eff6ff !important;
        color: #1d4ed8 !important;
    }
    #pause-bar {
        height: 1;
        margin: 0 2 1 2;
        padding: 0 1;
        background: #fffbeb;
        color: #78350f;
        align-vertical: middle;
    }
    #pause-bar.-fault {
        background: #fff1f2;
        color: #881337;
    }
    #pause-bar.-ready {
        background: #ecfdf5;
        color: #065f46;
    }
    #pause-bar-text {
        width: 1fr;
        min-width: 0;
        height: 1;
        color: #78350f;
        content-align: left middle;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    #pause-bar.-fault > #pause-bar-text {
        color: #881337;
    }
    #pause-bar.-ready > #pause-bar-text {
        color: #065f46;
    }
    #pause-bar > Button,
    #pause-bar > Button:hover,
    #pause-bar > Button:focus,
    #pause-bar > Button.-active {
        height: 1;
        min-height: 1;
        margin-left: 1;
        padding: 0 1;
        border: none !important;
        tint: transparent;
    }
    #pause-btn-primary {
        background: #2563eb !important;
        color: #ffffff !important;
        text-style: bold;
    }
    #pause-btn-primary:hover,
    #pause-btn-primary:focus,
    #pause-btn-primary.-active {
        background: #1d4ed8 !important;
        color: #ffffff !important;
    }
    .pause-secondary-btn {
        background: #f1f5f9 !important;
        color: #334155 !important;
    }
    .pause-secondary-btn:hover,
    .pause-secondary-btn:focus,
    .pause-secondary-btn.-active {
        background: #dbeafe !important;
        color: #1d4ed8 !important;
        text-style: bold;
    }
    #progress-panels { height: 1fr; }
    #graphs { height: 1fr; padding: 0 2; overflow: hidden; }
    #details { height: 1fr; }
    #empty { height: 1fr; width: 1fr; content-align: left middle; color: $text-muted; }
    #panel-divider { height: 1; }
    #resize-handle { height: 1; width: 1fr; color: $text-muted; }
    #resize-handle:hover, #resize-handle.-dragging { color: #2f6fed; }
    #divider-end { height: 1; width: 1; color: $text-muted; }
    #detail-bar { height: 2; padding: 0 2; }
    #detail-tabs { height: 2; width: 1fr; }
    #detail-switcher { height: 1fr; }
    .detail-pane { height: 1fr; padding: 1 2; }
    Tab { height: 1; padding: 0 1; background: $background; }
    Tab:hover { color: #2f6fed; background: $background; }
    Tab.-active, #detail-tabs:focus .-active, #graph-tabs:focus .-active {
        color: #2f6fed;
        background: $background;
        text-style: bold;
    }
    #detail-tabs .underline--bar, #detail-tabs:focus .underline--bar,
    #graph-tabs .underline--bar, #graph-tabs:focus .underline--bar {
        color: #2f6fed;
        background: $background;
    }
    """

    def __init__(self, session_directory: Path) -> None:
        """Bind read-only pool, Watchdog, report, and language readers for `session_directory`."""
        install_thin_scrollbar()
        super().__init__(ansi_color=True if not os.environ.get("TEXTUAL_THEME") else None)
        if not os.environ.get("TEXTUAL_THEME"):
            self.theme = "ansi-dark"
        self.animation_level = "none"
        self.console.push_theme(MARKDOWN_CONSOLE_THEME)
        self.session_directory = session_directory.resolve()
        self.root_session_directory = self.session_directory
        self.quota_monitor = QuotaMonitor(include_pi=True)
        self.view_stack: list[tuple[Path, str | None]] = []
        self.root_inner_sessions: tuple[InnerSessionSummary, ...] = ()
        self.inner_stats_cache: ChildSessionStatsCache = {}
        self.inner_panes = InnerSessionPaneRegistry()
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
        self.team_state_sig: object = None
        self.team_snapshot = AgentTeamSnapshot()
        self.node_inner_sessions: dict[str, tuple[NodeInnerSession, ...]] = {}
        self.reference_model_cache: dict[str, str] = {}
        self.usage_poll_tick = 0
        self.live_usage_synced = False
        self.active_graph_mode: Literal["exploration", "team", "charts"] = "exploration"
        self.user_selected_graph_tab = False
        self.graph_tabs_ready = False
        self.entry_archive_path = (
            Path(sys.argv[0]).resolve() if sys.argv and sys.argv[0].endswith(".pyz") else None
        )
        self.entry_archive_sig = file_stat_signature(self.entry_archive_path)
        self.ui_package_mtime_ns = installed_ui_package_mtime_ns()
        self.pool = ExplorationPool(self.session_directory, read_only=True)
        self.pool_changes = self.pool.changes()
        self.pool_changes_lock = threading.Lock()
        self.pool_changes_closed = False
        self.refresh_lock = asyncio.Lock()
        self.refresh_pending = False
        self.session_progress = SessionProgress()
        self.task_goal: str = ""
        self.task_budgets = TaskBudgets()
        self.task_goal_sig: tuple[Path, int, int] | None = None
        self.task_stop: TaskStop | None = None
        self.workflow_name: str = ""
        self.workflow_state: WorkflowState | None = None
        self.stop_reason: str | None = None
        self.standby_live = False
        self.root_task_stop: TaskStop | None = None
        self.root_workflow_state: WorkflowState | None = None
        self.root_stop_reason: str | None = None
        self.root_standby_live = False
        self.last_workflow_sig: tuple[int, int] | None = None
        self.last_root_workflow_sig: tuple[int, int] | None = None
        self.last_pause_masthead: str = ""
        self.auto_resumed_quota_sigs: set[tuple[int, int]] = set()
        self.auto_resumed_child_quota_sigs: set[tuple[str, tuple[int, int]]] = set()
        self.last_pause_toast_at = 0.0
        self.resuming_session = False
        self.stopping_mode: Literal["pause", "finish"] | None = None
        self.published_controls: tuple[bool, bool, bool, str, str, str, str, str, str] | None = None
        self.has_task_report = False
        self.usage_summary = SessionUsageSummary()
        self.watchdog_reports = WatchdogReports(self.session_directory)
        self.report_paths: list[Path] = []
        self.knowledge_base = KnowledgeBase(self.session_directory)
        self.knowledge_entries: list[KnowledgeEntry] = []
        self.meta_knowledge_entries: list[KnowledgeEntry] = []
        self.shared_docs = SharedDocs(self.session_directory)
        self.shared_entries: list[SharedDocEntry] = []
        self.language_path = ui_language_path()
        self.language_mtime_ns: int | None = None
        self.language = self.poll_language_file()
        self.items: list[ExplorationItem] = []
        self.baselines: dict[ComparisonKey, MeasuredBaseline] = {}
        self.comparable_groups: dict[ComparisonKey, list[Observation]] = {}
        self.selected: GraphNode | None = None
        self.details_visible = True
        self.split_ratio = 0.42
        self.applied_split_key: tuple[int, bool, int] | None = None
        self.resizing_split = False
        self.initial_redraw_done = False
        self.pointer_down_offset: tuple[int, int] | None = None
        self.pointer_button_down = False
        self.pointer_down_at = 0.0
        self.pointer_dragged = False
        self.last_mouseup_was_drag = False
        self.deferred_refresh_after_drag = False
        self.viewer_active = True
        self.ssh_pty_viewer_active = client_ssh_active(self.root_session_directory)
        self.presence_poll_tick = 0
        self._disable_tooltips = True

    def _set_pointer_shape(self, shape: str) -> None:
        """Skip OSC 22 pointer-shape PTY writes not forwarded to host terminals."""
        _ = shape

    # -------------------------------------------------------------------------
    # App composition, lifecycle, polling (`refresh_items`), and node selection
    # -------------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        """Assemble the top tab/status masthead, upper graph/chart pane, divider, and lower tabs."""
        with Horizontal(id="masthead"):
            self.charts_tab = Tab(self.tr("Progress charts"), id="charts-graph-tab")
            graph_tabs = Tabs(
                Tab(self.tr("Exploration graph"), id="exploration-graph-tab"),
                Tab(self.tr("Agent team"), id="team-graph-tab"),
                self.charts_tab,
                id="graph-tabs",
            )
            graph_tabs.can_focus = False
            yield graph_tabs
            status = Static(id="session-status", markup=False)
            status.auto_links = False
            yield status
            cost_badge = Static(id="session-cost", markup=False)
            cost_badge.auto_links = False
            cost_badge.display = False
            yield cost_badge
        pause_bar = Horizontal(id="pause-bar")
        pause_bar.display = False
        with pause_bar:
            pause_txt = Static(id="pause-bar-text", markup=False)
            pause_txt.auto_links = False
            yield pause_txt
            primary_btn = Button("▶ 恢复运行", id="pause-btn-primary")
            primary_btn.can_focus = False
            yield primary_btn
            auto_btn = Button(
                "○ 自动续跑",
                id="pause-btn-autoresume",
                classes="pause-secondary-btn",
            )
            auto_btn.can_focus = False
            yield auto_btn
            cfg_btn = Button(
                "账号与模型",
                id="pause-btn-settings",
                classes="pause-secondary-btn",
            )
            cfg_btn.can_focus = False
            yield cfg_btn
        with ProgressPanels(id="progress-panels"):
            with Vertical(id="graphs"):
                yield EmptyBrandState(self.tr("No explorations to display"), id="empty")
                exploration_graph = ExplorationGraph()
                exploration_graph.display = False
                yield exploration_graph
                team_graph = AgentTeamGraph()
                team_graph.display = False
                yield team_graph
                charts_view = ProgressChartsView()
                charts_view.display = False
                self.charts_view = charts_view
                yield charts_view
            with Horizontal(id="panel-divider"):
                yield ProgressDivider()
                with Horizontal(id="graph-zoom"):
                    for btn_label, btn_id, btn_action in (
                        ("−", "graph-zoom-out", "app.zoom_graph(-1)"),
                        ("100%", "graph-zoom-reset", "app.zoom_graph(0)"),
                        ("+", "graph-zoom-in", "app.zoom_graph(1)"),
                    ):
                        zoom_btn = Button(btn_label, id=btn_id, action=btn_action)
                        zoom_btn.can_focus = False
                        yield zoom_btn
                toggle_btn = Button("─▼─", id="toggle-details")
                toggle_btn.can_focus = False
                yield toggle_btn
                yield Static("┤", id="divider-end")
            yield ProgressDetails()

    async def on_mount(self) -> None:
        """Load the initial session snapshot, focus the graph, and start state/language timers."""
        self.quota_monitor.start(self.root_session_directory)
        self.graph = self.query_one(ExplorationGraph)
        self.team_graph = self.query_one(AgentTeamGraph)
        self.charts_view = self.query_one(ProgressChartsView)
        self.details = self.query_one(ProgressDetails)
        if inside_forersi_pane():
            hide_charts_overlay(self.root_session_directory, force=True)
        await self.sync_terminal_client_presence()
        await self.refresh_items()
        if not self.initial_redraw_done:
            self.redraw()
        if self.graph.display:
            self.graph.focus()
        self.set_interval(1.0, self.refresh_items)
        self.set_interval(0.4, self.poll_ui_controls)
        self.call_after_refresh(self.mark_graph_tabs_ready)
        self.call_after_refresh(self.apply_split)
        self.call_after_refresh(self.graph.center_initial_viewport)

    @property
    def is_root_view(self) -> bool:
        """Return `True` when inspecting the outer session rather than a nested inner session."""
        return not self.view_stack

    def rebind_session_directory(self, target_dir: Path) -> None:
        """Re-point read-only session stores to `target_dir` for instant nested-session switching."""
        self.close_pool_changes()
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
        self.watchdog_reports = WatchdogReports(self.session_directory)
        self.knowledge_base = KnowledgeBase(self.session_directory)
        self.shared_docs = SharedDocs(self.session_directory)
        self.team_state_sig = None
        self.team_snapshot = AgentTeamSnapshot()
        self.node_inner_sessions = {}
        self.reference_model_cache.clear()
        self.usage_poll_tick = 0
        self.live_usage_synced = False
        self.session_progress = SessionProgress()
        self.task_goal = ""
        self.task_budgets = TaskBudgets()
        self.task_goal_sig = None
        self.task_stop = None
        self.workflow_name = ""
        self.workflow_state = None
        self.stop_reason = None
        self.standby_live = False
        self.last_workflow_sig = None
        self.last_pause_masthead = ""
        self.published_controls = None
        self.has_task_report = False
        self.usage_summary = SessionUsageSummary()
        self.report_paths = []
        self.knowledge_entries = []
        self.meta_knowledge_entries = []
        self.shared_entries = []
        self.items = []
        self.baselines = {}
        self.comparable_groups = {}
        self.selected = None
        self.user_selected_graph_tab = False
        self.active_graph_mode = "exploration"
        if hasattr(self, "graph"):
            self.graph.initial_viewport_centered = False
        if hasattr(self, "charts_view"):
            self.charts_view.reset_for_session()
        self.details.reset_node_state()

    def resolve_inner_target_directory(self, session_name: str) -> tuple[Path, str | None] | None:
        """Resolve a verified subworkflow or inner session directory and its parent node ID by name."""
        cleaned = session_name.strip()
        if not cleaned:
            return None
        for entry in self.root_inner_sessions:
            if entry.name == cleaned and entry.directory.is_dir():
                return (entry.directory, entry.primary_node_id)
        sub_root = (self.session_directory / WorkflowConfig.SUBWORKFLOWS_DIR_NAME).resolve()
        for ns_cid, ns_list in self.node_inner_sessions.items():
            for ns in ns_list:
                if ns.name == cleaned:
                    if ns.directory is not None and ns.directory.is_dir():
                        return (ns.directory.resolve(), ns_cid)
                    for base in (sub_root, self.session_directory.parent):
                        candidate = (base / cleaned).resolve()
                        if candidate.is_dir() and candidate != self.session_directory:
                            return (candidate, ns_cid)
        nested_direct = (sub_root / cleaned).resolve()
        if nested_direct.is_dir() and nested_direct != self.session_directory:
            return (nested_direct, None)
        return None

    async def action_open_inner_session(
        self,
        session_name: str,
        from_node_id: str = "",
    ) -> None:
        """Drill down into subordinate task session `session_name` inside the same viewer pane."""
        resolved = self.resolve_inner_target_directory(session_name)
        if resolved is None:
            return
        target_dir, fallback_node_id = resolved
        if target_dir == self.session_directory:
            return
        return_node = (
            from_node_id.strip()
            or (
                self.selected.exploration_id if isinstance(self.selected, ExplorationItem) else None
            )
            or fallback_node_id
        )
        async with self.refresh_lock:
            self.view_stack.append((self.session_directory, return_node))
            self.rebind_session_directory(target_dir)
            await self.poll_session_state()
        self.redraw()
        if self.graph.display:
            self.graph.focus()

    async def action_return_parent_session(self) -> None:
        """Pop back up to the enclosing outer RSI workflow session and re-select the parent node."""
        if not self.view_stack:
            return
        async with self.refresh_lock:
            parent_dir, return_node_id = self.view_stack.pop()
            self.rebind_session_directory(parent_dir)
            await self.poll_session_state()
        target_item = (
            next((it for it in self.items if it.exploration_id == return_node_id), None)
            if return_node_id
            else None
        )
        self.redraw(selection=target_item)
        if self.graph.display:
            self.graph.focus()

    async def watch_sidebar_view_request(self) -> None:
        """Handle left-sidebar `.view-request` clicks switching between root RSI and inner sessions."""
        request = self.root_session_directory / WorkflowConfig.RUNTIME_DIR_NAME / ".view-request"
        if not request.is_file():
            return
        try:
            payload = request.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            payload = ""
        finally:
            request.unlink(missing_ok=True)
        if not payload:
            return
        if payload == "reload":
            self.exit("reload")
            return
        if payload == "open_budget":
            if isinstance(self.screen, BudgetHarnessModal):
                self.screen.dismiss(None)
            else:
                resolution = self.resolve_pause_alerts()
                target = resolution.active_bar_target or resolution.global_alert_target
                self.action_open_budget_settings(
                    target.session_directory if target is not None else None
                )
            return
        if payload == "resume_alert":
            await self.execute_pause_recovery(self.resolve_pause_alerts().global_alert_target)
            return
        if isinstance(self.screen, ModalScreen):
            self.screen.dismiss(None)
        if payload == "root":
            if not self.view_stack:
                return
            _, root_node_id = self.view_stack[0]
            async with self.refresh_lock:
                self.view_stack.clear()
                self.rebind_session_directory(self.root_session_directory)
                await self.poll_session_state()
            target_item = (
                next((it for it in self.items if it.exploration_id == root_node_id), None)
                if root_node_id
                else None
            )
            self.redraw(selection=target_item)
            return
        if payload.startswith("inner:"):
            inner_name = payload.removeprefix("inner:").strip()
            resolved = self.resolve_inner_target_directory(inner_name)
            if resolved is None:
                return
            target_dir, primary_node_id = resolved
            if target_dir == self.session_directory:
                return
            root_return_node = (
                self.view_stack[0][1]
                if self.view_stack
                else (
                    primary_node_id
                    or (
                        self.selected.exploration_id
                        if isinstance(self.selected, ExplorationItem)
                        else None
                    )
                )
            )
            async with self.refresh_lock:
                self.view_stack = [(self.root_session_directory, root_return_node)]
                self.rebind_session_directory(target_dir)
                await self.poll_session_state()
            self.redraw()

    def mark_graph_tabs_ready(self) -> None:
        """Enable user click tracking on `#graph-tabs` once Textual's initial mount settles."""
        self.graph_tabs_ready = True

    async def on_unmount(self) -> None:
        """Clear Kitty chart overlays and close the read-only SQLite change generator."""
        self.refresh_pending = False
        await self.quota_monitor.close()
        force_hide = inside_forersi_pane()
        if hasattr(self, "charts_view"):
            self.charts_view.hide_overlay(force=force_hide)
        else:
            hide_charts_overlay(self.root_session_directory, force=force_hide)
        async with self.refresh_lock:
            await asyncio.to_thread(self.close_pool_changes)

    def close_pool_changes(self) -> None:
        """Close `self.pool_changes` once any worker thread still inside `poll_disk_snapshot` finishes."""
        with self.pool_changes_lock:
            if not self.pool_changes_closed:
                self.pool_changes_closed = True
                self.pool_changes.close()

    def poll_language_file(self) -> UiLanguage:
        """Read `self.language_path` only when its `st_mtime_ns` changed on disk."""
        try:
            mtime_ns: int | None = self.language_path.stat().st_mtime_ns
        except OSError:
            mtime_ns = None
        if mtime_ns == self.language_mtime_ns and hasattr(self, "language"):
            return self.language
        self.language_mtime_ns = mtime_ns
        return read_ui_language(self.language_path)

    def set_viewer_active(self, active: bool) -> None:
        """Resume 14.3 FPS animations immediately when viewed; pause to 0 FPS when detached/hidden."""
        if active == self.viewer_active:
            return
        self.viewer_active = active
        if hasattr(self, "graph"):
            self.graph.sync_animation_timer()
        if hasattr(self, "team_graph"):
            self.team_graph.sync_animation_timer()

    def on_app_focus(self, _event: events.AppFocus) -> None:
        """Resume smooth animations the instant the user focuses or switches to `Work progress`."""
        self.set_viewer_active(True)

    def on_app_blur(self, _event: events.AppBlur) -> None:
        """Pause background animations and release any active drag latches when focus leaves."""
        self.release_stale_pointer_drag()
        if hasattr(self, "graph"):
            self.graph.cancel_active_pan()
        if hasattr(self, "team_graph"):
            self.team_graph.cancel_active_pan()
        self.set_viewer_active(False)

    async def sync_terminal_client_presence(self) -> None:
        """Query `herdr.sock` keepalive RPC to pause 14.3 FPS timers on detached background servers."""
        herdr_pane = os.environ.get("HERDR_PANE_ID")
        if not herdr_pane or not inside_forersi_pane():
            return
        herdr_session = os.environ.get("HERDR_SESSION") or self.root_session_directory.name
        with suppress(Exception):
            res = await call_terminal_rpc(herdr_session, "session.snapshot")
            if isinstance(res, dict) and isinstance(snap := res.get("snapshot"), dict):
                clients = snap.get("attached_clients")
                attached = int(clients) > 0 if isinstance(clients, int) else True
                viewed = snap.get("viewed_pane_ids")
                pane_visible = (not isinstance(viewed, list)) or (herdr_pane in viewed)
                self.set_viewer_active(attached and pane_visible)

    async def poll_ui_controls(self) -> None:
        """Coalesce language sync, SSH client mode, and sidebar request-file checks into one tick."""
        self.sync_language()
        ssh_now = client_ssh_active(self.root_session_directory)
        if ssh_now != self.ssh_pty_viewer_active:
            self.ssh_pty_viewer_active = ssh_now
            if hasattr(self, "graph"):
                self.graph.sync_animation_timer()
            if hasattr(self, "team_graph"):
                self.team_graph.sync_animation_timer()
            if self.charts_view.display:
                self.charts_view.refresh()
        await self.watch_sidebar_view_request()
        await self.watch_sidebar_resume_request()
        await self.watch_sidebar_stop_request()

    def sync_language(self) -> None:
        """Apply sidebar language switches within 1 second without re-reading unchanged files."""
        language = self.poll_language_file()
        if language != self.language:
            self.apply_language(language)

    def release_stale_pointer_drag(self) -> None:
        """Clear unclosed mouse-drag latches when `MouseUp` occurred outside the viewer pane."""
        self.pointer_button_down = False
        self.pointer_dragged = False
        self.pointer_down_offset = None
        self.pointer_down_at = 0.0
        if getattr(self.screen, "_selecting", False):
            self.screen._selecting = False  # type: ignore[attr-defined]
        self.end_split_drag()
        if self.deferred_refresh_after_drag:
            self.deferred_refresh_after_drag = False
            self.call_later(self.refresh_items)

    def check_runtime_reload(self) -> bool:
        """Exit with `'reload'` immediately when the `.pyz` archive or UI package upgraded on disk."""
        if self.entry_archive_path is not None:
            archive_sig = file_stat_signature(self.entry_archive_path)
            if archive_sig is not None and archive_sig != self.entry_archive_sig:
                self.exit("reload")
                return True
        current_pkg_mtime = installed_ui_package_mtime_ns()
        if self.ui_package_mtime_ns and current_pkg_mtime > self.ui_package_mtime_ns:
            self.exit("reload")
            return True
        return False

    async def on_event(self, event: events.Event) -> None:
        """Track mouse drag vs stationary click so drag-selecting clickable text never fires `@click`."""
        if isinstance(event, events.MouseDown):
            self.pointer_down_offset = (event.screen_x, event.screen_y)
            self.pointer_button_down = True
            self.pointer_down_at = time.monotonic()
            self.pointer_dragged = False
            self.last_mouseup_was_drag = False
        elif isinstance(event, events.MouseMove):
            if event.button != 0:
                self.pointer_button_down = True
                self.pointer_down_at = time.monotonic()
                if self.pointer_down_offset is not None and (
                    abs(event.screen_x - self.pointer_down_offset[0]) >= 2
                    or abs(event.screen_y - self.pointer_down_offset[1]) >= 1
                ):
                    self.pointer_dragged = True
            elif self.pointer_button_down or bool(getattr(self.screen, "_selecting", False)):
                self.release_stale_pointer_drag()
        elif isinstance(event, events.AppBlur):
            if self.pointer_button_down or bool(getattr(self.screen, "_selecting", False)):
                self.release_stale_pointer_drag()
        elif isinstance(event, events.MouseUp):
            down_offset = self.pointer_down_offset
            was_drag = self.pointer_dragged
            self.pointer_button_down = False
            self.pointer_down_at = 0.0
            self.last_mouseup_was_drag = was_drag
            self.pointer_dragged = False
            self.pointer_down_offset = None
            if was_drag:
                self._mouse_down_widget = None
            elif (
                down_offset is not None
                and (event.screen_x, event.screen_y) != down_offset
                and self.screen.selections
            ):
                self.screen.clear_selection()
            try:
                await super().on_event(event)
            finally:
                if self.deferred_refresh_after_drag:
                    self.deferred_refresh_after_drag = False
                    self.call_later(self.refresh_items)
            return
        await super().on_event(event)

    async def _broker_event(
        self,
        event_name: str,
        event: events.Event,
        default_namespace: DOMNode,
    ) -> bool:
        """Suppress `@click` actions when the user dragged to select text rather than clicking in place."""
        if event_name == "click" and self.last_mouseup_was_drag:
            self.last_mouseup_was_drag = False
            return False
        return await super()._broker_event(event_name, event, default_namespace)

    @on(events.TextSelected)
    def copy_selected_text(self) -> None:
        """Copy mouse-selected text to the clipboard via OSC 52 (forwarded by Herdr to OS clipboard)."""
        if selected := self.screen.get_selected_text():
            self.copy_to_clipboard(selected)

    async def refresh_items(self) -> None:
        """Serialize and coalesce incremental session polls across the 1-second timer and manual wakes."""
        if self.check_runtime_reload():
            return
        if self.initial_redraw_done and (
            self.pointer_button_down or bool(getattr(self.screen, "_selecting", False))
        ):
            if (
                self.pointer_down_at > 0.0
                and (time.monotonic() - self.pointer_down_at) <= MAX_SELECTION_REFRESH_DEFER_SECONDS
            ):
                self.deferred_refresh_after_drag = True
                return
            self.release_stale_pointer_drag()
        if self.refresh_lock.locked():
            self.refresh_pending = True
            return
        async with self.refresh_lock:
            while True:
                self.refresh_pending = False
                await self.poll_session_state()
                if not self.refresh_pending:
                    break

    async def poll_session_state(self) -> None:
        """Poll language, SQLite pool revisions, task goal, Watchdog reports, and workflow state."""
        if self.check_runtime_reload():
            return

        self.sync_language()

        snapshot_task = asyncio.create_task(asyncio.to_thread(self.poll_disk_snapshot))
        # Invariant: Keep `refresh_lock` held until the worker thread finishes touching `pool_changes`
        # and snapshot fields, even if Textual cancels an interval timer task during shutdown.
        try:
            (
                changed,
                paths,
                task_goal,
                task_budgets,
                task_stop,
                workflow,
                has_report,
                usage,
                knowledge_entries,
                meta_knowledge_entries,
                shared_entries,
                team_snapshot,
                node_inner_sessions,
                inner_summaries,
                root_workflow,
                root_task_stop,
            ) = await asyncio.shield(snapshot_task)
        except asyncio.CancelledError:
            await asyncio.gather(snapshot_task, return_exceptions=True)
            raise
        if self.pool_changes_closed or not self.query("#session-status"):
            return
        workflow_name = str(workflow.get("workflow_name") or "") if workflow is not None else ""
        state = (
            None
            if workflow is None
            else WorkflowState(str(workflow.get("state", WorkflowState.UNKNOWN)))
        )
        standby_live = bool(workflow.get("standby_live")) if workflow is not None else False
        stop_reason = (
            str(workflow["stop_reason"])
            if workflow is not None and workflow.get("stop_reason")
            else None
        )
        # A manual quota refresh may finish after Textual tears down the last screen.
        if not self.screen_stack:
            return
        if isinstance(self.screen, BudgetHarnessModal) and self.screen.is_mounted:
            modal = self.screen
            if (
                modal.session_directory == self.session_directory
                and usage is not self.usage_summary
            ):
                modal.usage_summary = usage
            modal.refresh_subscription_quota()
        clock_changed = round(usage.active_seconds or 0.0) != round(
            self.usage_summary.active_seconds or 0.0
        )
        if (
            task_goal,
            task_budgets,
            task_stop,
            workflow_name,
            state,
            standby_live,
            stop_reason,
            paths,
            has_report,
            usage.total,
            usage.experiment_seconds,
            usage.experiment_unit_seconds,
            knowledge_entries,
            meta_knowledge_entries,
            shared_entries,
            team_snapshot,
            node_inner_sessions,
        ) != (
            self.task_goal,
            self.task_budgets,
            self.task_stop,
            self.workflow_name,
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
        ):
            (
                self.task_goal,
                self.task_budgets,
                self.task_stop,
                self.workflow_name,
                self.workflow_state,
                self.standby_live,
                self.stop_reason,
                self.report_paths,
                self.has_task_report,
                self.usage_summary,
                self.knowledge_entries,
                self.meta_knowledge_entries,
                self.shared_entries,
                self.team_snapshot,
                self.node_inner_sessions,
            ) = (
                task_goal,
                task_budgets,
                task_stop,
                workflow_name,
                state,
                standby_live,
                stop_reason,
                paths,
                has_report,
                usage,
                knowledge_entries,
                meta_knowledge_entries,
                shared_entries,
                team_snapshot,
                node_inner_sessions,
            )
            changed = True
        else:
            self.usage_summary = usage

        root_state = (
            None
            if root_workflow is None
            else WorkflowState(str(root_workflow.get("state", WorkflowState.UNKNOWN)))
        )
        root_standby_live = (
            bool(root_workflow.get("standby_live")) if root_workflow is not None else False
        )
        root_stop_reason = (
            str(root_workflow["stop_reason"])
            if root_workflow is not None and root_workflow.get("stop_reason")
            else None
        )
        prev_state = self.workflow_state
        prev_wf_sig = self.last_workflow_sig
        current_workflow_signature = file_stat_signature(
            WorkflowRunner.runtime_directory(self.session_directory)
            / WorkflowConfig.SESSION_RECORD_NAME
        )
        root_wf_sig = (
            current_workflow_signature
            if self.is_root_view
            else file_stat_signature(
                WorkflowRunner.runtime_directory(self.root_session_directory)
                / WorkflowConfig.SESSION_RECORD_NAME
            )
        )
        self.last_workflow_sig = current_workflow_signature
        self.last_root_workflow_sig = root_wf_sig
        self.root_workflow_state = root_state
        self.root_standby_live = root_standby_live
        self.root_stop_reason = root_stop_reason
        self.root_task_stop = root_task_stop

        pause_diag = self.current_pause_diagnostic()
        current_masthead = pause_diag.short_masthead if pause_diag is not None else ""
        if current_masthead != self.last_pause_masthead:
            self.last_pause_masthead = current_masthead
            changed = True
        if (
            pause_diag is not None
            and pause_diag.kind in ("quota", "auth", "budget", "deadline")
            and prev_wf_sig is not None
            and current_workflow_signature != prev_wf_sig
            and (prev_state == WorkflowState.RUNNING or not standby_live)
            and (time.monotonic() - self.last_pause_toast_at) > 3.5
        ):
            self.last_pause_toast_at = time.monotonic()
            self.notify(pause_diag.toast, severity="warning", timeout=8.0)

        root_diag = self.root_pause_diagnostic()
        if (
            root_diag is not None
            and root_diag.auto_resume_ready
            and root_wf_sig is not None
            and root_wf_sig not in self.auto_resumed_quota_sigs
            and self.can_resume_session
            and not self.resuming_session
            and self.stopping_mode is None
            and inside_forersi_pane()
        ):
            self.auto_resumed_quota_sigs.add(root_wf_sig)
            self.call_later(lambda: asyncio.create_task(self.action_resume_session()))

        if (
            self.stopping_mode == "pause" and self.root_workflow_state != WorkflowState.RUNNING
        ) or (
            self.stopping_mode == "finish"
            and (
                (self.root_task_stop is not None and not self.root_task_stop.is_budget_limit)
                or self.root_workflow_state == WorkflowState.COMPLETED
            )
        ):
            self.stopping_mode = None
            changed = True

        if inner_summaries != self.root_inner_sessions:
            self.root_inner_sessions = inner_summaries
            if self.is_root_view:
                changed = True

        if (
            self.stopping_mode is None
            and inside_forersi_pane()
            and self.root_inner_sessions
            and self.root_workflow_state in (WorkflowState.RUNNING, WorkflowState.STOPPED)
        ):
            subwf_root = (
                self.root_session_directory / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
            ).resolve()
            root_auto_resume = is_quota_auto_resume_enabled(self.root_session_directory)
            for child in self.root_inner_sessions:
                if child.live or child.state != WorkflowState.STOPPED.value:
                    continue
                child_dir = child.directory.resolve()
                if child_dir.parent == subwf_root:
                    continue
                due_sig = quota_auto_resume_due_signature(
                    child_dir,
                    fallback_enabled=root_auto_resume,
                )
                if (
                    due_sig is not None
                    and (child.name, due_sig) not in self.auto_resumed_child_quota_sigs
                ):
                    self.auto_resumed_child_quota_sigs.add((child.name, due_sig))
                    spawn_detached_session_resume(child.name, child_dir.parent)

        if self.charts_view.inline_charts_available() != self.charts_tab.display:
            changed = True

        if changed or (self.selected is None and (self.items or self.report_paths)):
            self.redraw()
        elif clock_changed:
            self.update_cost_badge()
            if self.details_visible and self.details.tab == "cost-tab":
                self.details.show_selection()
        await self.sync_sidebar_resume_metadata()
        self.presence_poll_tick += 1
        if self.presence_poll_tick >= 3:
            self.presence_poll_tick = 0
            await self.sync_terminal_client_presence()
        if self.root_inner_sessions or self.inner_panes.has_mounted_panes:
            await self.sync_inner_session_sidebar_panes()
        if self.details_visible:
            await self.details.refresh_file()

    def poll_disk_snapshot(
        self,
    ) -> tuple[
        bool,
        list[Path],
        str,
        TaskBudgets,
        TaskStop | None,
        dict[str, object] | None,
        bool,
        SessionUsageSummary,
        list[KnowledgeEntry],
        list[KnowledgeEntry],
        list[SharedDocEntry],
        AgentTeamSnapshot,
        dict[str, tuple[NodeInnerSession, ...]],
        tuple[InnerSessionSummary, ...],
        dict[str, object] | None,
        TaskStop | None,
    ]:
        """Execute all synchronous session disk reads inside a single background thread."""
        workflow = WorkflowRunner.read_workflow_session(self.session_directory)
        raw_state = None if workflow is None else str(workflow.get("state", WorkflowState.UNKNOWN))
        state_changed = raw_state != (
            None if self.workflow_state is None else self.workflow_state.value
        )
        with self.pool_changes_lock:
            changed = False if self.pool_changes_closed else bool(next(self.pool_changes, False))
        if changed or state_changed:
            self.items, self.session_progress = self.pool.read_progress()
            baseline_index, groups = group_measurements(self.items)
            self.comparable_groups = comparable_groups(self.items, groups)
            self.baselines = {
                key: baseline
                for key, observations in groups.items()
                if (baseline := comparison_baseline(observations, baseline_index)) is not None
            }

        paths = self.watchdog_reports.list()
        task_goal, task_budgets = self.read_task_metadata()
        task_stop = read_task_stop(self.session_directory)
        has_report = self.task_report_path.is_file()
        knowledge_entries = self.knowledge_base.list_session(KNOWLEDGE_KIND)
        meta_knowledge_entries = self.knowledge_base.list_session(META_KNOWLEDGE_KIND)
        shared_entries = self.shared_docs.list_entries()
        raw_ckpt = self.read_raw_checkpoint()
        team_snapshot = self.read_team_snapshot(paths, raw_ckpt=raw_ckpt)
        from forersi.workflow_runtimes.subworkflows import discover_session_subworkflows

        discovered_subs = discover_session_subworkflows(self.session_directory)
        node_inner_sessions = resolve_node_inner_sessions(
            self.session_directory,
            self.items,
            raw_ckpt,
            stats_cache=self.inner_stats_cache,
            discovered_subworkflows=discovered_subs,
        )
        if self.is_root_view:
            root_workflow = workflow
            root_task_stop = task_stop
            inner_summaries = summarize_inner_sessions(
                self.session_directory,
                self.items,
                raw_ckpt,
                node_inner_sessions,
                stats_cache=self.inner_stats_cache,
                discovered_subworkflows=discovered_subs,
            )
        else:
            root_workflow = WorkflowRunner.read_workflow_session(self.root_session_directory)
            root_task_stop = read_task_stop(self.root_session_directory)
            root_ckpt_file = (
                self.root_session_directory
                / WorkflowConfig.RUNTIME_DIR_NAME
                / "workflow"
                / "checkpoint.json"
            )
            root_ckpt: dict[str, object] | None = None
            if root_ckpt_file.is_file():
                try:
                    parsed_rc = json.loads(root_ckpt_file.read_text(encoding="utf-8"))
                    if isinstance(parsed_rc, dict):
                        root_ckpt = parsed_rc
                except (OSError, UnicodeError, json.JSONDecodeError):
                    root_ckpt = None
            root_items: list[ExplorationItem] = []
            if (self.root_session_directory / "explorations" / "lineage.sqlite3").is_file():
                try:
                    root_items = ExplorationPool(self.root_session_directory, read_only=True).list()
                except Exception:
                    root_items = []
            root_subs = discover_session_subworkflows(self.root_session_directory)
            root_node_sessions = resolve_node_inner_sessions(
                self.root_session_directory,
                root_items,
                root_ckpt,
                stats_cache=self.inner_stats_cache,
                discovered_subworkflows=root_subs,
            )
            inner_summaries = summarize_inner_sessions(
                self.root_session_directory,
                root_items,
                root_ckpt,
                root_node_sessions,
                stats_cache=self.inner_stats_cache,
                discovered_subworkflows=root_subs,
            )

        tick = self.usage_poll_tick
        self.usage_poll_tick += 1
        usage: SessionUsageSummary | None = None
        if tick == 0:
            usage = read_fast_initial_session_usage(self.session_directory, items=self.items)
        if usage is None:
            is_running = raw_state == WorkflowState.RUNNING.value
            scan_usage = (
                not self.live_usage_synced
                or changed
                or state_changed
                or (is_running and tick % 3 == 0)
            )
            if scan_usage:
                usage = collect_session_usage(self.session_directory, items=self.items)
                self.live_usage_synced = True
            else:
                usage = self.usage_summary
        return (
            changed,
            paths,
            task_goal,
            task_budgets,
            task_stop,
            workflow,
            has_report,
            usage,
            knowledge_entries,
            meta_knowledge_entries,
            shared_entries,
            team_snapshot,
            node_inner_sessions,
            inner_summaries,
            root_workflow,
            root_task_stop,
        )

    def read_raw_checkpoint(self) -> dict[str, object] | None:
        """Read `runtime/workflow/checkpoint.json` when present and valid JSON."""
        if not self.checkpoint_path.is_file():
            return None
        try:
            parsed = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return None
        return parsed if isinstance(parsed, dict) else None

    def read_team_snapshot(
        self,
        report_paths: list[Path],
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
        raw_states = None
        if states_sig is not None:
            try:
                raw_states = json.loads(self.agent_states_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                raw_states = None
        if raw_ckpt is None and ckpt_sig is not None:
            raw_ckpt = self.read_raw_checkpoint()
        self.team_state_sig = combined_sig
        return build_agent_team_snapshot(
            raw_states,
            raw_ckpt,
            items=self.items,
            explorer_slots=slots_sig,
            watchdog_review_count=len(report_paths),
            report_names=report_names,
        )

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
            try:
                payload = json.loads(latest_revision.read_text(encoding="utf-8"))
                goal = (
                    str(payload.get("goal") or "").strip() if isinstance(payload, Mapping) else ""
                )
                budgets = (
                    parse_task_budgets(payload) if isinstance(payload, Mapping) else TaskBudgets()
                )
                if sig is not None:
                    self.task_goal_sig = (latest_revision, *sig)
                return (goal, budgets)
            except (OSError, UnicodeError, json.JSONDecodeError):
                return (self.task_goal, self.task_budgets)

        sig = file_stat_signature(self.task_report_path)
        if sig is None:
            self.task_goal_sig = None
            return ("", TaskBudgets())
        if (self.task_report_path, *sig) == self.task_goal_sig:
            return (self.task_goal, self.task_budgets)
        try:
            report_text = self.task_report_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return (self.task_goal, self.task_budgets)
        self.task_goal_sig = (self.task_report_path, *sig)
        return (extract_goal_from_report_markdown(report_text), TaskBudgets())

    def redraw(self, selection: GraphNode | None = None, *, node_clicked: bool = False) -> None:
        """Re-render the single-row top bar, exploration/Watchdog graph, and lower detail tabs."""
        self.initial_redraw_done = True
        self.show_session_status()
        visible = list(self.items)
        if selection is None:
            selection = self.selected
        if isinstance(selection, Path) and selection in self.report_paths:
            pass
        else:
            old_id = selection.exploration_id if isinstance(selection, ExplorationItem) else None
            selection = next((item for item in visible if item.exploration_id == old_id), None)
            if selection is None:
                selection = visible[0] if visible else next(iter(self.report_paths), None)
        if not nodes_equal(selection, self.selected):
            self.details.reset_node_state()
        self.selected = selection
        has_graph_nodes = bool(visible or self.report_paths)
        has_team_nodes = bool(
            self.team_snapshot.members or self.team_snapshot.pending_explorer_slots > 0
        )
        has_chart_nodes = self.charts_view.inline_charts_available()
        self.charts_tab.display = has_chart_nodes
        if not self.user_selected_graph_tab or (
            self.active_graph_mode == "charts" and not has_chart_nodes
        ):
            self.active_graph_mode = (
                "team" if (not has_graph_nodes and has_team_nodes) else "exploration"
            )
        target_graph_tab = {
            "exploration": "exploration-graph-tab",
            "team": "team-graph-tab",
            "charts": "charts-graph-tab",
        }[self.active_graph_mode]
        graph_tabs = self.query_one("#graph-tabs", Tabs)
        if graph_tabs.active != target_graph_tab:
            with graph_tabs.prevent(Tabs.TabActivated):
                graph_tabs.active = target_graph_tab

        if self.active_graph_mode == "team":
            self.team_graph.show_team(
                self.team_snapshot,
                live=self.show_live_progress,
                completed=self.workflow_state == WorkflowState.COMPLETED,
            )
        elif self.active_graph_mode == "charts":
            self.charts_view.refresh()
        else:
            self.graph.show_items(self.items, selection, frozenset(), self.report_paths)
        self.sync_tab_labels()
        self.sync_upper_graph_visibility(
            has_graph_nodes=has_graph_nodes,
            has_team_nodes=has_team_nodes,
            has_chart_nodes=has_chart_nodes,
        )
        self.details.sync_tabs_for_selection(node_clicked=node_clicked)
        self.apply_split()
        if (
            not self.graph.initial_viewport_centered
            and self.graph.display
            and self.graph.node_regions
        ):
            self.call_after_refresh(self.graph.center_initial_viewport)
        self.details.show_selection()

    def sync_upper_graph_visibility(
        self,
        *,
        has_graph_nodes: bool,
        has_team_nodes: bool,
        has_chart_nodes: bool = False,
    ) -> None:
        """Toggle visibility and animations across `ExplorationGraph`, `AgentTeamGraph`, `ProgressChartsView`, and `#empty`."""
        empty = self.query_one("#empty", EmptyBrandState)
        if self.active_graph_mode == "team":
            self.graph.display = False
            self.charts_view.display = False
            self.charts_view.hide_overlay()
            self.team_graph.display = has_team_nodes
            empty.display = not has_team_nodes
            if not has_team_nodes:
                empty.set_message(self.tr("No team members to display"))
        elif self.active_graph_mode == "charts":
            self.graph.display = False
            self.team_graph.display = False
            self.charts_view.display = has_chart_nodes
            empty.display = not has_chart_nodes
            if not has_chart_nodes:
                self.charts_view.hide_overlay()
                empty.set_message(self.tr("No measured metrics to plot yet"))
        else:
            self.team_graph.display = False
            self.charts_view.display = False
            self.charts_view.hide_overlay()
            self.graph.display = has_graph_nodes
            empty.display = not has_graph_nodes
            if not has_graph_nodes:
                empty.set_message(self.empty_message())
        self.graph.sync_animation_timer()
        self.team_graph.sync_animation_timer()
        self.sync_graph_zoom_controls()

    def action_zoom_graph(self, step: int) -> None:
        """Rescale the exploration graph and retain the selected node."""
        if not self.graph.display:
            return
        self.graph.focus()
        if self.graph.change_zoom(step):
            self.redraw()
            self.graph.call_after_refresh(self.graph.reveal_selection)

    def sync_graph_zoom_controls(self) -> None:
        """Show the current scale and disable controls at the limits of the zoom range."""
        self.query_one("#graph-zoom").display = self.graph.display
        zoom_out = self.query_one("#graph-zoom-out", Button)
        zoom_reset = self.query_one("#graph-zoom-reset", Button)
        zoom_in = self.query_one("#graph-zoom-in", Button)
        zoom_out.disabled = self.graph.zoom_percent == self.graph.ZOOM_LEVELS[0]
        zoom_in.disabled = self.graph.zoom_percent == self.graph.ZOOM_LEVELS[-1]
        zoom_reset.label = f"{self.graph.zoom_percent}%"
        zoom_out.tooltip = self.tr("Zoom out (-)")
        zoom_reset.tooltip = self.tr("Reset zoom (0)")
        zoom_in.tooltip = self.tr("Zoom in (+)")

    @on(Tabs.TabActivated, "#graph-tabs")
    def on_graph_tab_activated(self, event: Tabs.TabActivated) -> None:
        """Switch upper canvas across `Exploration graph`, `Agent team`, and `Progress charts`."""
        event.stop()
        if not self.graph_tabs_ready or event.tab.id is None:
            return
        self.user_selected_graph_tab = True
        if event.tab.id == "team-graph-tab":
            self.active_graph_mode = "team"
        elif event.tab.id == "charts-graph-tab":
            self.active_graph_mode = "charts"
        else:
            self.active_graph_mode = "exploration"
        self.show_session_status()
        if self.active_graph_mode == "team":
            self.team_graph.show_team(
                self.team_snapshot,
                live=self.show_live_progress,
                completed=self.workflow_state == WorkflowState.COMPLETED,
            )
        elif self.active_graph_mode == "charts":
            self.charts_view.refresh()
        else:
            self.graph.show_items(self.items, self.selected, frozenset(), self.report_paths)
        has_graph_nodes = bool(self.items or self.report_paths)
        has_team_nodes = bool(
            self.team_snapshot.members or self.team_snapshot.pending_explorer_slots > 0
        )
        has_chart_nodes = self.charts_view.inline_charts_available()
        self.charts_tab.display = has_chart_nodes
        if self.active_graph_mode == "charts" and not has_chart_nodes:
            self.active_graph_mode = (
                "team" if (not has_graph_nodes and has_team_nodes) else "exploration"
            )
            self.graph.show_items(self.items, self.selected, frozenset(), self.report_paths)
        self.sync_upper_graph_visibility(
            has_graph_nodes=has_graph_nodes,
            has_team_nodes=has_team_nodes,
            has_chart_nodes=has_chart_nodes,
        )
        self.apply_split()

    def action_switch_upper_view(self, mode: str) -> None:
        """Switch the upper canvas via `1` (`Exploration graph`), `2` (`Agent team`), or `3` (`Charts`)."""
        tab_map = {
            "exploration": "exploration-graph-tab",
            "team": "team-graph-tab",
            "charts": "charts-graph-tab",
        }
        target_id = tab_map.get(mode)
        if not target_id:
            return
        if mode == "charts" and not self.charts_tab.display:
            return
        tabs = self.query_one("#graph-tabs", Tabs)
        tabs.active = target_id

    async def action_activate_team_member(
        self,
        workgroup: str,
        agent: str,
        fallback_item_id: str = "",
    ) -> None:
        """Focus `(workgroup, agent)`'s live or dormant terminal pane when clicked in `Agent team`."""
        from forersi.utils.terminal import (
            call_terminal_rpc,
            terminal_session_snapshot,
        )

        term_session = os.environ.get("HERDR_SESSION") or self.root_session_directory.name
        viewed_inner = "" if self.is_root_view else self.session_directory.name
        snapshot = await terminal_session_snapshot(term_session)
        if isinstance(snapshot, Mapping):
            panes = snapshot.get("panes")
            if isinstance(panes, list):
                for raw_pane in panes:
                    if not isinstance(raw_pane, Mapping):
                        continue
                    pane_id = str(raw_pane.get("pane_id") or "").strip()
                    raw_tokens = raw_pane.get("tokens")
                    if not pane_id or not isinstance(raw_tokens, list):
                        continue
                    tok_map = {
                        str(pair[0]): str(pair[1])
                        for pair in raw_tokens
                        if isinstance(pair, (list, tuple)) and len(pair) == 2
                    }
                    if (
                        tok_map.get("forersi_group") == workgroup
                        and tok_map.get("forersi_member") == agent
                        and tok_map.get("forersi_inner_session", "") == viewed_inner
                    ):
                        focused = await call_terminal_rpc(
                            term_session, "pane.focus", {"pane_id": pane_id}
                        )
                        if focused is None:
                            with suppress(OSError, subprocess.CalledProcessError):
                                await run_terminal(
                                    ["pane", "focus", pane_id],
                                    term_session,
                                    capture_output=True,
                                )
                        return
        if fallback_item_id:
            await self.action_jump_to_node(fallback_item_id, "proposal-tab")

    def action_select_chart_metric(self, index: int) -> None:
        """Select metric pill `index` inside `ProgressChartsView`."""
        self.charts_view.select_metric_index(index)

    def action_cycle_chart_metric(self, delta: int) -> None:
        """Step through available metric series inside `ProgressChartsView`."""
        self.charts_view.cycle_metric(delta)

    def action_set_chart_axis(self, axis: str) -> None:
        """Switch X-axis mode (`'time'`, `'step'`, `'cost'`, `'calls'`, `'tokens'`, `'compute'`)."""
        self.charts_view.set_axis_mode(axis)

    def action_set_chart_kind(self, kind: str) -> None:
        """Switch active chart view between `'milestones'` and `'search'`."""
        self.charts_view.set_chart_kind(kind)
        if self.details_visible and self.details.tab == "overview-tab":
            self.details.show_selection()

    async def action_open_chart_png(self, kind: str) -> None:
        """Open the active `milestones` or `search` PNG chart in the OS image viewer."""
        await self.charts_view.open_chart_png(kind)

    async def action_open_metric_chart_png(
        self,
        condition: str,
        metric: str,
        unit: str,
        direction: str,
        kind: str = "",
    ) -> None:
        """Open a metric's PNG chart (`self.charts_view.chart_kind` by default) in the OS viewer."""
        resolved_kind = kind or self.charts_view.chart_kind
        await self.charts_view.open_chart_png(
            resolved_kind,
            key=(condition, metric, unit, direction),
        )

    async def select_node(self, selection: GraphNode) -> None:
        """Select a graph node in O(1) without recomputing DAG layout or recomposing footer keys."""
        node_changed = not nodes_equal(selection, self.selected)
        leaving_session_tab = self.details.tab in SESSION_TABS
        if node_changed:
            self.details.reset_node_state()
        self.selected = selection
        self.graph.update_selection(selection)
        self.details.sync_tabs_for_selection(node_clicked=True)
        self.apply_split()
        self.details.show_selection()
        if node_changed or leaving_session_tab:
            self.details.scroll_active_home()
        if not self.details_visible:
            await self.action_toggle_details()
        else:
            await self.details.refresh_file()

    async def on_exploration_graph_selected(self, event: ExplorationGraph.Selected) -> None:
        """Handle mouse click or arrow-key selection emitted by `ExplorationGraph`."""
        await self.select_node(event.item)

    def action_toggle_record(self) -> None:
        """Expand or collapse the node's design & iteration log (`record.md`) inside `Proposal`."""
        self.details.record_expanded = not self.details.record_expanded
        self.details.show_selection()

    def action_toggle_spec(self) -> None:
        """Expand or collapse the experiment-request section inside `ProgressDetails`."""
        self.details.spec_expanded = not self.details.spec_expanded
        self.details.show_selection()

    def action_toggle_commands(self) -> None:
        """Expand or collapse the Experimenter's executed commands inside `ProgressDetails`."""
        self.details.commands_expanded = not self.details.commands_expanded
        self.details.show_selection()

    def action_toggle_controls(self) -> None:
        """Expand or collapse measured parent control baselines inside `ProgressDetails`."""
        self.details.controls_expanded = not self.details.controls_expanded
        self.details.show_selection()

    async def action_toggle_knowledge_entry(self, entry_key: str) -> None:
        """Expand or collapse one session knowledge or meta-knowledge article inside `ProgressDetails`."""
        if entry_key in self.details.expanded_knowledge_keys:
            self.details.expanded_knowledge_keys.remove(entry_key)
            self.details.show_selection()
            return
        self.details.expanded_knowledge_keys.add(entry_key)
        await self.details.refresh_file()
        self.details.show_selection()

    async def action_toggle_shared_entry(self, entry_key: str) -> None:
        """Expand or collapse one shared profile, runbook, or benchmark script inside `ProgressDetails`."""
        entry = next((e for e in self.shared_entries if e.key == entry_key), None)
        currently_open = (
            self.details.is_shared_entry_expanded(entry)
            if entry is not None
            else (entry_key in self.details.expanded_shared_keys)
        )
        self.details.toggled_shared_keys.add(entry_key)
        if currently_open:
            self.details.expanded_shared_keys.discard(entry_key)
            self.details.show_selection()
            return
        self.details.expanded_shared_keys.add(entry_key)
        await self.details.refresh_file()
        self.details.show_selection()

    def action_toggle_members(self) -> None:
        """Expand or collapse per-member token/cost breakdown rows inside `Cost & usage`."""
        self.details.members_expanded = not self.details.members_expanded
        self.details.show_selection()

    def action_toggle_goal(self) -> None:
        """Expand or collapse long task goal descriptions inside `Overview`."""
        self.details.goal_expanded = not self.details.goal_expanded
        self.details.show_selection()

    def action_toggle_experiment_result(self) -> None:
        """Expand or collapse lengthy Markdown experiment notes inside `Experiments`."""
        self.details.result_expanded = not self.details.result_expanded
        self.details.show_selection()

    def action_toggle_section(self, section_key: str, default_expanded: bool = True) -> None:
        """Expand or collapse any major or nested section (`Message space`, `Cost`, `Overview`, etc.)."""
        self.details.toggle_section(section_key, default=default_expanded)
        self.details.show_selection()

    async def action_jump_to_node(
        self,
        exploration_id: str,
        target_tab: str = "proposal-tab",
    ) -> None:
        """Select `exploration_id` in the DAG and open `target_tab` when clicked from `Overview`."""
        target = next(
            (item for item in self.items if item.exploration_id == exploration_id),
            None,
        )
        if target is None:
            return
        if target.exploration_id is not None and self.active_graph_mode != "exploration":
            self.user_selected_graph_tab = True
            self.active_graph_mode = "exploration"
            self.redraw(target, node_clicked=True)
        self.details.node_tab = target_tab
        await self.select_node(target)

    async def action_open_detail_tab(self, tab_id: str) -> None:
        """Open a session-wide detail tab (`shared-tab`, `knowledge-tab`, `cost-tab`, `overview-tab`)."""
        self.details.tab = tab_id
        self.details.pinned_session_tab = True
        self.apply_split()
        if not self.details_visible:
            await self.action_toggle_details()
        else:
            await self.details.refresh_file()
        self.details.show_selection()

    def action_open_budget_settings(self, target_dir: Path | None = None) -> None:
        """Open the zero-LLM modal for editing subscriptions, sign-in, per-backend caps, and role models."""
        if isinstance(self.screen, BudgetHarnessModal):
            return
        active_target = (target_dir or self.session_directory).resolve()
        if active_target == self.session_directory:
            target_usage = self.usage_summary
            target_state = self.workflow_state
            target_diag = self.current_pause_diagnostic()
            target_notices = self.team_snapshot.quota_notices
        else:
            target_usage = collect_session_usage(active_target)
            workflow_record = WorkflowRunner.read_workflow_session(active_target) or {}
            raw_state = str(workflow_record.get("state") or "")
            target_state = (
                WorkflowState(raw_state) if raw_state in {s.value for s in WorkflowState} else None
            )
            task_stop = Task(active_target, auto_start_clock=False).recorded_stop
            target_diag = summarize_pause_reason(
                state_value=target_state.value if target_state is not None else None,
                stop_reason=cast("str | None", workflow_record.get("stop_reason")),
                task_stop_cause=task_stop.cause if task_stop is not None else None,
                task_stop_reason=task_stop.reason if task_stop is not None else None,
                language=self.language,
                paused_at_epoch=read_saved_paused_at_epoch(active_target),
                auto_resume_enabled=is_quota_auto_resume_enabled(active_target),
            )
            target_notices = ()
        modal = BudgetHarnessModal(
            session_directory=active_target,
            root_session_directory=self.root_session_directory,
            child_session_directories=[s.directory for s in self.root_inner_sessions],
            output_dir=self.root_session_directory.parent,
            language=self.language,
            usage_summary=target_usage,
            quota_monitor=self.quota_monitor,
            workflow_state=target_state,
            pause_diag=target_diag,
            quota_notices=target_notices,
        )
        self.push_screen(modal, self.on_budget_modal_closed)

    @on(Button.Pressed, "#btn-refresh-auth")
    async def refresh_budget_accounts(self) -> None:
        """Refresh accounts and quota in the budget panel even while the session is paused."""
        modal = self.screen
        if not isinstance(modal, BudgetHarnessModal):
            return
        self.quota_monitor.refresh()
        modal.refresh_subscription_quota()
        if modal.session_directory == self.session_directory:
            self.live_usage_synced = False
            await self.refresh_items()
        else:
            modal.usage_summary = await asyncio.to_thread(
                collect_session_usage, modal.session_directory
            )
        if self.screen_stack and modal is self.screen and modal.is_mounted:
            modal.refresh_subscription_quota()
            await modal.refresh_account_statuses()

    async def on_budget_modal_closed(self, outcome: BudgetModalOutcome | None) -> None:
        """Refresh budgets immediately after saving and optionally resume, switch session, or notify login."""
        if outcome is None:
            return
        if outcome.switch_session_dir is not None:
            self.call_later(self.action_open_budget_settings, outcome.switch_session_dir)
            return
        if not outcome.saved:
            if outcome.message:
                self.notify(outcome.message, timeout=7.0)
            return
        self.task_goal_sig = None
        await self.refresh_items()
        if outcome.resume_requested:
            if outcome.message:
                self.notify(outcome.message)
            await self.resume_target_session(outcome.target_session_dir or self.session_directory)
        elif outcome.message:
            self.notify(outcome.message)

    async def execute_pause_recovery(self, target: PauseAlertTarget | None) -> None:
        """Execute 1-click primary recovery (`resume`, `+2h`, `+budget`, or `auth`) for `target`."""
        if target is None:
            await self.action_resume_viewed_session()
            return
        target_directory = target.session_directory.resolve()
        if target.diagnostic.kind == "auth":
            self.action_open_budget_settings(target_directory)
            return
        if target.diagnostic.kind in ("deadline", "budget"):
            error_message = await extend_paused_session_budget(
                target_directory,
                diagnostic_kind=target.diagnostic.kind,
                viewed_directory=self.session_directory,
                viewed_usage=self.usage_summary,
            )
            if error_message is not None:
                self.notify(error_message, severity="error", timeout=6.0)
                return
        await self.resume_target_session(target_directory)

    @on(Button.Pressed, "#pause-btn-primary")
    async def handle_pause_bar_primary(self) -> None:
        """Execute the 1-click primary recovery action from `#pause-bar`."""
        await self.execute_pause_recovery(self.resolve_pause_alerts().active_bar_target)

    @on(Button.Pressed, "#pause-btn-autoresume")
    async def handle_pause_bar_autoresume(self) -> None:
        """Toggle `auto_resume_on_quota_reset` in 1 click directly on `#pause-bar`."""
        target = self.resolve_pause_alerts().active_bar_target
        target_directory = (
            target.session_directory.resolve()
            if target is not None
            else self.session_directory.resolve()
        )
        toggle_quota_auto_resume(target_directory)
        self.show_session_status()

    @on(Button.Pressed, "#pause-btn-settings")
    def handle_pause_bar_settings(self) -> None:
        """Open `BudgetHarnessModal` from `#pause-bar` focused on the alerting session."""
        target = self.resolve_pause_alerts().active_bar_target
        self.action_open_budget_settings(target.session_directory if target is not None else None)

    async def resume_target_session(self, target_dir: Path) -> None:
        """Resume `target_dir`, dispatching root interactively and child sessions detached or over SSH."""
        resolved_target = target_dir.resolve()
        if resolved_target == self.root_session_directory.resolve():
            await self.action_resume_session()
            return
        child_record = WorkflowRunner.read_workflow_session(resolved_target)
        if child_record is not None and child_record.get("state") == WorkflowState.RUNNING.value:
            return
        self.notify(self.tr("Resuming workflow…"))
        self.last_pause_toast_at = 0.0
        if child_record is not None and (
            child_record.get("remote_ssh_target") or child_record.get("standby_live")
        ):
            write_private_text(WorkflowRunner.resume_request_path(resolved_target), "resume\n")
        else:
            await asyncio.to_thread(
                spawn_detached_session_resume,
                resolved_target.name,
                resolved_target.parent,
            )
        self.set_timer(0.8, self.refresh_items)

    async def action_resume_viewed_session(self) -> None:
        """Resume either the root interactive session or the currently viewed detached inner session."""
        await self.resume_target_session(self.session_directory)

    def current_pause_diagnostic(self) -> PauseDiagnostic | None:
        """Return localized pause/stop diagnosis for the currently viewed session."""
        paused_at = read_saved_paused_at_epoch(self.session_directory)
        if paused_at is None and self.last_workflow_sig is not None:
            paused_at = self.last_workflow_sig[0] / 1_000_000_000.0
        return summarize_pause_reason(
            state_value=self.workflow_state.value if self.workflow_state is not None else None,
            stop_reason=self.stop_reason,
            task_stop_cause=self.task_stop.cause if self.task_stop is not None else None,
            task_stop_reason=self.task_stop.reason if self.task_stop is not None else None,
            language=self.language,
            paused_at_epoch=paused_at,
            auto_resume_enabled=is_quota_auto_resume_enabled(self.session_directory),
        )

    def root_pause_diagnostic(self) -> PauseDiagnostic | None:
        """Return localized pause/stop diagnosis for the root session controlling the left sidebar."""
        stop = self.effective_root_task_stop
        root_state = self.effective_root_workflow_state
        reason = self.stop_reason if self.is_root_view else self.root_stop_reason
        signature = self.last_workflow_sig if self.is_root_view else self.last_root_workflow_sig
        paused_at = read_saved_paused_at_epoch(self.root_session_directory)
        if paused_at is None and signature is not None:
            paused_at = signature[0] / 1_000_000_000.0
        return summarize_pause_reason(
            state_value=root_state.value if root_state is not None else None,
            stop_reason=reason,
            task_stop_cause=stop.cause if stop is not None else None,
            task_stop_reason=stop.reason if stop is not None else None,
            language=self.language,
            paused_at_epoch=paused_at,
            auto_resume_enabled=is_quota_auto_resume_enabled(self.root_session_directory),
        )

    def resolve_pause_alerts(self) -> PauseAlertResolution:
        """Resolve active-view `#pause-bar`, cross-page global alert, and child pause targets."""
        root_live = (
            self.effective_root_workflow_state in (None, WorkflowState.RUNNING)
            and self.effective_root_task_stop is None
        )
        return resolve_pause_alert_targets(
            viewed_directory=self.session_directory,
            root_directory=self.root_session_directory,
            is_root_view=self.is_root_view,
            viewed_live=self.show_live_progress,
            root_live=root_live,
            viewed_diagnostic=self.current_pause_diagnostic(),
            root_diagnostic=self.root_pause_diagnostic(),
            inner_sessions=self.root_inner_sessions,
            language=self.language,
        )

    async def action_show_cost(self) -> None:
        """Open the session-wide `Cost & usage` tab (`C` shortcut or `#session-cost` click)."""
        await self.action_open_detail_tab("cost-tab")

    # -------------------------------------------------------------------------
    # Single-row status + filter masthead, blocker diagnostics, and filtering
    # -------------------------------------------------------------------------

    @property
    def show_live_progress(self) -> bool:
        """Return `True` while the workflow is still running without a recorded `TaskStop`."""
        return self.task_stop is None and self.workflow_state in (None, WorkflowState.RUNNING)

    @property
    def effective_root_workflow_state(self) -> WorkflowState | None:
        """Return active root `WorkflowState`, reading directly from `workflow_state` on root view."""
        return self.workflow_state if self.is_root_view else self.root_workflow_state

    @property
    def effective_root_task_stop(self) -> TaskStop | None:
        """Return active root `TaskStop`, reading directly from `task_stop` on root view."""
        return self.task_stop if self.is_root_view else self.root_task_stop

    @property
    def can_resume_session(self) -> bool:
        """Return `True` whenever the root session is stopped, completed, failed, or interrupted."""
        return self.effective_root_workflow_state in {
            WorkflowState.STOPPED,
            WorkflowState.COMPLETED,
            WorkflowState.FAILED,
            WorkflowState.INTERRUPTED,
        }

    @property
    def can_pause_session(self) -> bool:
        """Return `True` while a live root workflow is actively running and can be paused."""
        return (
            self.effective_root_workflow_state == WorkflowState.RUNNING
            and self.effective_root_task_stop is None
        )

    @property
    def can_finish_session(self) -> bool:
        """Return `True` when the root task has not been finalized (`condition`/`operator`/`completed`)."""
        stop = self.effective_root_task_stop
        return (stop is None or stop.is_budget_limit) and self.effective_root_workflow_state in {
            WorkflowState.RUNNING,
            WorkflowState.STOPPED,
            WorkflowState.FAILED,
            WorkflowState.INTERRUPTED,
        }

    def sidebar_workflow_status(self) -> str:
        """Return the canonical root workflow lifecycle token displayed in the left terminal sidebar."""
        state = self.effective_root_workflow_state
        if state == WorkflowState.RUNNING and self.effective_root_task_stop is None:
            return "running"
        if (diag := self.root_pause_diagnostic()) is not None:
            return diag.sidebar_token
        if state == WorkflowState.STOPPED:
            return "paused"
        if state == WorkflowState.COMPLETED:
            return "completed"
        if state == WorkflowState.FAILED:
            return "failed"
        if state == WorkflowState.INTERRUPTED:
            return "interrupted"
        return ""

    def sidebar_budget_attention(
        self,
        resolution: PauseAlertResolution | None = None,
    ) -> str:
        """Return sidebar attention tag (`'auth'`, `'ready'`, `'action'`, or `''`) for `账号与预算`."""
        resolved = self.resolve_pause_alerts() if resolution is None else resolution
        return resolve_sidebar_budget_attention(
            root_diag=self.root_pause_diagnostic(),
            current_diag=self.current_pause_diagnostic(),
            child_diag=resolved.child_target.diagnostic
            if resolved.child_target is not None
            else None,
            quota_notices=self.team_snapshot.quota_notices,
        )

    async def sync_sidebar_resume_metadata(self) -> None:
        """Publish root workflow status, cross-page global alerts, nested catalog, and control tokens."""
        can_resume = (
            self.can_resume_session and not self.resuming_session and self.stopping_mode is None
        )
        can_pause = self.can_pause_session and self.stopping_mode is None
        can_finish = (
            self.can_finish_session and not self.resuming_session and self.stopping_mode is None
        )
        workflow_status = self.sidebar_workflow_status()
        pause_resolution = self.resolve_pause_alerts()
        budget_attention = self.sidebar_budget_attention(pause_resolution)
        alert_kind, alert_text = format_global_alert_metadata(
            pause_resolution.global_alert_target,
            language=self.language,
        )
        viewed_inner = "" if self.is_root_view else self.session_directory.name
        catalog = format_inner_session_catalog_token(self.root_inner_sessions)
        controls = (
            can_resume,
            can_pause,
            can_finish,
            workflow_status,
            budget_attention,
            alert_kind,
            alert_text,
            viewed_inner,
            catalog,
        )
        if controls == self.published_controls:
            return
        herdr_session = os.environ.get("HERDR_SESSION") or self.root_session_directory.name
        herdr_pane = os.environ.get("HERDR_PANE_ID")
        if not herdr_pane or not inside_forersi_pane():
            return
        try:
            await report_terminal_metadata(
                herdr_session,
                "pane",
                herdr_pane,
                {
                    "forersi_view": "progress",
                    "forersi_session_dir": str(self.root_session_directory),
                    "forersi_root_session_dir": str(self.root_session_directory),
                    "forersi_viewed_inner_session": viewed_inner,
                    "forersi_inner_catalog": catalog,
                    "forersi_workflow_status": workflow_status,
                    "forersi_budget_attention": budget_attention,
                    "forersi_alert_kind": alert_kind,
                    "forersi_alert_text": alert_text,
                    "forersi_can_resume": "1" if can_resume else "0",
                    "forersi_can_pause": "1" if can_pause else "0",
                    "forersi_can_finish": "1" if can_finish else "0",
                },
            )
            self.published_controls = controls
        except (OSError, subprocess.CalledProcessError) as error:
            logger.debug("Skipping sidebar resume metadata sync: {}", error)

    async def sync_inner_session_sidebar_panes(self) -> None:
        """Mount or refresh zero-PTY dormant member panes for subordinate sessions."""
        await self.inner_panes.sync(
            root_session_directory=self.root_session_directory,
            inner_sessions=self.root_inner_sessions,
            language=self.language,
            entry_archive_path=self.entry_archive_path,
        )

    async def watch_sidebar_resume_request(self) -> None:
        """Fulfill sidebar `resume.request` triggers when no standby workflow host is alive."""
        if not self.can_resume_session or self.root_standby_live or self.resuming_session:
            return
        request = WorkflowRunner.resume_request_path(self.root_session_directory)
        if not request.is_file():
            return
        request.unlink(missing_ok=True)
        await self.action_resume_session()

    async def watch_sidebar_stop_request(self) -> None:
        """Fulfill sidebar `finish` triggers on paused sessions when no workflow host is alive."""
        if (
            self.root_standby_live
            or self.root_workflow_state == WorkflowState.RUNNING
            or self.stopping_mode is not None
        ):
            return
        request = WorkflowRunner.stop_request_path(self.root_session_directory)
        if not request.is_file():
            return
        try:
            mode = request.read_text(encoding="utf-8", errors="replace").strip().lower()
        except OSError:
            mode = ""
        finally:
            request.unlink(missing_ok=True)
        if mode == "finish" and self.can_finish_session:
            await self.execute_terminate_session()

    async def execute_terminate_session(self) -> None:
        """Execute confirmed task termination requested from the left terminal sidebar."""
        self.stopping_mode = "finish"
        await self.sync_sidebar_resume_metadata()
        self.notify(self.tr("Terminating task…"))
        try:
            if self.root_workflow_state == WorkflowState.RUNNING or self.root_standby_live:
                write_private_text(
                    WorkflowRunner.stop_request_path(self.root_session_directory), "finish\n"
                )
            else:
                from forersi.workflow_runtimes.base_workflow import BaseWorkflow
                from forersi.workflow_runtimes.loader import load_workflow_class

                saved_record = WorkflowRunner.read_workflow_session(self.root_session_directory)
                wf_spec = str(
                    (saved_record or {}).get("workflow_spec")
                    or (saved_record or {}).get("workflow_name")
                    or WorkflowConfig.DEFAULT_WORKFLOW_NAME
                )
                try:
                    wf_cls: type[BaseWorkflow] = load_workflow_class(wf_spec)
                except Exception:
                    wf_cls = BaseWorkflow
                await asyncio.to_thread(
                    wf_cls.finalize_paused_session_stop,
                    self.root_session_directory,
                    "Stopped from UI",
                )
            self.set_timer(0.3, self.refresh_items)
        except Exception as exc:
            self.stopping_mode = None
            await self.sync_sidebar_resume_metadata()
            self.notify(str(exc), severity="error")

    async def action_resume_session(self) -> None:
        """Trigger workflow resumption requested from the left terminal sidebar."""
        if not self.can_resume_session or self.resuming_session or self.stopping_mode is not None:
            return
        self.resuming_session = True
        await self.sync_sidebar_resume_metadata()
        self.notify(self.tr("Resuming workflow…"))
        try:
            if self.root_standby_live:
                write_private_text(
                    WorkflowRunner.resume_request_path(self.root_session_directory), "resume\n"
                )
                self.set_timer(0.3, self.refresh_items)
                return

            from forersi.cli.parser import parse_args
            from forersi.sessions.host import start_interactive_host
            from forersi.sessions.manager import session_startup

            session_name = self.root_session_directory.name
            workspace_id = os.environ.get("HERDR_WORKSPACE_ID") or "w1"
            output_dir = self.root_session_directory.parent
            host_args = ["--session", session_name, "--output-dir", str(output_dir)]
            config = parse_args(["resume", *host_args])
            config.output_dir = output_dir
            record = WorkflowRunner.session_record_path(output_dir, session_name)
            with session_startup(session_name):
                current = WorkflowRunner.read_workflow_session(self.root_session_directory)
                if current is not None and current.get("state") == WorkflowState.RUNNING.value:
                    self.set_timer(0.1, self.refresh_items)
                    return
                if current is not None and current.get("standby_live"):
                    write_private_text(
                        WorkflowRunner.resume_request_path(self.root_session_directory), "resume\n"
                    )
                    self.set_timer(0.3, self.refresh_items)
                    return
                await start_interactive_host(
                    config,
                    record,
                    workspace_id,
                    host_args,
                    mode="resume",
                )
            self.set_timer(0.3, self.refresh_items)
        except Exception as exc:
            self.notify(str(exc), severity="error")
        finally:
            self.resuming_session = False
            await self.sync_sidebar_resume_metadata()

    def update_pause_action_bar(
        self,
        pause_diag: PauseDiagnostic | None = None,
    ) -> bool:
        """Show or hide `#pause-bar` with co-located 1-click recovery buttons on root and inner views."""
        pause_bar = self.query_one("#pause-bar", Horizontal)
        if pause_diag is not None:
            target = (
                PauseAlertTarget(self.session_directory, pause_diag, is_delegated=False)
                if pause_diag.kind in ACTIONABLE_PAUSE_KINDS
                else None
            )
        else:
            target = self.resolve_pause_alerts().active_bar_target
        if target is None:
            pause_bar.display = False
            return False

        spec = build_pause_bar_spec(
            target,
            viewed_directory=self.session_directory,
            viewed_budgets=self.task_budgets,
            viewed_usage=self.usage_summary,
            language=self.language,
        )
        pause_bar.set_class(spec.is_fault, "-fault")
        pause_bar.set_class(spec.is_ready, "-ready")
        message = Text(no_wrap=True)
        message.append(f"{spec.glyph} {spec.headline}", style=f"bold {spec.accent_color}")
        if spec.detail:
            message.append(spec.detail, style=spec.detail_color)
        self.query_one("#pause-bar-text", Static).update(message)

        primary_button = self.query_one("#pause-btn-primary", Button)
        primary_button.label = spec.primary_label
        autoresume_button = self.query_one("#pause-btn-autoresume", Button)
        if spec.autoresume_label is not None:
            autoresume_button.label = spec.autoresume_label
            autoresume_button.display = True
        else:
            autoresume_button.display = False
        settings_button = self.query_one("#pause-btn-settings", Button)
        if spec.settings_label is not None:
            settings_button.label = spec.settings_label
            settings_button.display = True
        else:
            settings_button.display = False
        pause_bar.display = True
        return True

    def show_session_status(self) -> None:
        """Render concise live notices in `#session-status` and paused actions in `#pause-bar`."""
        status = self.query_one("#session-status", Static)
        segments: list[Text] = []
        details: list[str] = []
        self.update_pause_action_bar()

        if self.show_live_progress and self.team_snapshot.quota_notices:
            qn = self.team_snapshot.quota_notices[0]
            h_badge = "agy" if qn.harness == "antigravity" else qn.harness
            eta = f" ({qn.reset_hint})" if qn.reset_hint else ""
            if qn.active_fallbacks:
                fb_short = ", ".join(qn.active_fallbacks[:2])
                q_txt = (
                    f"⚡ {h_badge} 额度已满{eta} → {fb_short} 接力中"
                    if self.language == "zh"
                    else f"⚡ {h_badge} quota reached{eta} → {fb_short} active"
                )
            else:
                q_txt = (
                    f"! {h_badge} 部分额度已满{eta}"
                    if self.language == "zh"
                    else f"! {h_badge} partial quota reached{eta}"
                )
            q_seg = Text(no_wrap=True)
            q_seg.append(
                q_txt,
                style=Style(
                    color=COLOR_AMBER,
                    bold=True,
                    meta={"@click": "app.open_budget_settings"},
                ),
            )
            segments.append(q_seg)
            details.append(q_txt)

        if self.show_live_progress and self.team_snapshot.auth_required_harnesses:
            harnesses_text = ", ".join(self.team_snapshot.auth_required_harnesses)
            auth_label = self.tr("Sign in required ({harnesses})").format(harnesses=harnesses_text)
            segments.append(Text(f"! {auth_label}", style=f"bold {COLOR_AMBER}"))
            details.append(auth_label)

        if self.show_live_progress and self.session_progress.experiment_blocker:
            title = self.tr("Experiment team blocked")
            reason = " ".join(self.session_progress.experiment_blocker.split())
            short_reason = reason if len(reason) <= 44 else f"{reason[:41]}..."
            segments.append(Text.assemble((title + ": ", f"bold {COLOR_LAVENDER}"), short_reason))
            details.append(f"{title}: {self.session_progress.experiment_blocker}")

        line = Text(no_wrap=True)
        for index, part in enumerate(segments):
            if index:
                line.append("  ·  ", style="dim")
            line.append_text(part)
        status.update(line)
        status.tooltip = Text("\n\n".join(details)) if details else None
        self.update_cost_badge()

    def update_cost_badge(self) -> None:
        """Render a clean, minimal clickable `#session-cost` pill in `#masthead`."""
        badge_widget = self.query_one("#session-cost", Static)
        tot = self.usage_summary.total
        budgets = self.task_budgets
        has_token_or_cost_cap = budgets.cost_budget is not None or budgets.token_budget is not None
        if (
            tot.total_tokens <= 0
            and self.usage_summary.experiment_seconds <= 0
            and not has_token_or_cost_cap
        ):
            badge_widget.display = False
            return
        badge_widget.display = True
        click = {"@click": "app.show_cost"}
        badge = Text(no_wrap=True)
        if tot.has_cost or budgets.cost_budget is not None:
            cost_str = format_usd(tot.cost_usd, partial=bool(self.usage_summary.unpriced_models))
            badge.append(cost_str, Style(color=COLOR_GREEN, bold=True, meta=click))
            if budgets.cost_budget is not None:
                badge.append(
                    f" / {format_usd(budgets.cost_budget)}",
                    Style(dim=True, meta=click),
                )
        elif tot.total_tokens > 0 or budgets.token_budget is not None:
            tok_text = format_token_count(tot.total_tokens)
            if budgets.token_budget is not None:
                tok_text = f"{tok_text} / {format_token_count(budgets.token_budget)}"
            badge.append(
                self.tr("{tokens} tok").format(tokens=tok_text),
                Style(color=COLOR_SKY, bold=True, meta=click),
            )
        else:
            badge.append(
                f"{self.tr('Experiment compute')} {format_seconds(self.usage_summary.experiment_seconds)}",
                Style(color=COLOR_AMBER, meta=click),
            )
        badge_widget.update(badge)

        tooltip_lines = [self.tr("Click for cost & usage details")]
        if self.usage_summary.by_role:
            role_parts = ", ".join(
                f"{role} {format_token_count(u.total_tokens)}"
                + (
                    f" ({format_usd(u.cost_usd, partial=u.unpriced_tokens > 0)})"
                    if u.has_cost
                    else ""
                )
                for role, u in self.usage_summary.by_role.items()
            )
            tooltip_lines.append(role_parts)
        badge_widget.tooltip = Text("\n".join(tooltip_lines))

    def status_phase_label(self, status: DisplayStatus) -> str:
        """Return localized phase badge text uniformly across task workflows and meta-workflows."""
        return self.tr(STATUS_STYLES[status][0])

    def display_status(self, item: ExplorationItem) -> DisplayStatus:
        """Return the item phase used for filtering, ordering, and choosing its visual style."""
        return "blocked" if self.item_blocker(item) else item.status

    def inactive_exploration_label(
        self,
        status: DisplayStatus | None,
        item: ExplorationItem | None = None,
    ) -> str | None:
        """Return the current lifecycle label for a saved in-flight phase, if it is no longer active."""
        if status not in ACTIVE_STATUSES and status != "queued_for_experiment":
            return None
        if (
            (item is not None and item.branch_stop_reason)
            or self.workflow_state == WorkflowState.COMPLETED
            or (self.task_stop is not None and not self.task_stop.is_budget_limit)
        ):
            return self.tr("Stopped")
        return None if self.show_live_progress else self.tr("Paused")

    def exploration_status_label(
        self,
        status: DisplayStatus,
        item: ExplorationItem | None = None,
    ) -> str:
        """Label the saved phase and qualify it when an item or session is inactive."""
        phase = self.status_phase_label(status)
        if lifecycle := self.inactive_exploration_label(status, item):
            return self.tr("{phase} ({state})").format(phase=phase, state=lifecycle)
        return phase

    def item_blocker(self, item: ExplorationItem) -> str | None:
        """Return a localized explanation when `item` has unconfirmed cleanup or failed allocation."""
        if item.cleanup_pending:
            next_step = (
                "Verify cleanup and notify the Coordinator."
                if self.show_live_progress and not item.branch_stop_reason
                else "Check that jobs stopped and resources were released."
            )
            return f"{self.tr('Experiment cleanup is unconfirmed.')} {self.tr(next_step)}"
        if (
            item.status == "queued_for_experiment"
            and self.show_live_progress
            and item.exploration_id in self.session_progress.blocked_experiments
        ):
            return self.tr(
                "Resource allocation failed. Ask the Coordinator to resubmit the task to retry."
            )
        return None

    # -------------------------------------------------------------------------
    # Panel split sizing, detail collapse/expand, and bilingual localization
    # -------------------------------------------------------------------------

    def begin_split_drag(self) -> None:
        """Suspend Kitty PNG placements while dragging `ProgressDivider` so resizing stays lag-free."""
        if self.resizing_split:
            return
        self.resizing_split = True
        if hasattr(self, "charts_view"):
            self.charts_view.hide_overlay()
            if self.charts_view.display:
                self.charts_view.refresh()

    def end_split_drag(self) -> None:
        """Restore post-layout Kitty PNG placement once `ProgressDivider` drag finishes."""
        was_resizing = self.resizing_split
        self.resizing_split = False
        with suppress(Exception):
            divider = self.query_one(ProgressDivider)
            if divider.dragging:
                divider.dragging = False
                divider.remove_class("-dragging")
                divider.release_mouse()
                divider.refresh()
        if was_resizing:
            self.call_after_refresh(self.sync_charts_after_split)

    def sync_charts_after_split(self) -> None:
        """Re-render and publish clamped Kitty PNG coordinates after Textual commits split geometry."""
        if not self.resizing_split and hasattr(self, "charts_view") and self.charts_view.display:
            self.charts_view.refresh()

    def apply_split(self) -> None:
        """Partition vertical height between `#graphs` and `#details`, skipping redundant updates."""
        panels = self.query_one("#progress-panels")
        show_details = self.details_visible
        available = max(0, panels.content_size.height - 1)
        if not available:
            return
        if show_details:
            minimum = min(4, available // 2)
            upper = max(minimum, min(available - minimum, round(available * self.split_ratio)))
        else:
            upper = available
        split_key = (available, show_details, upper)
        self.query_one("#panel-divider").display = True
        details = self.query_one("#details")
        details.display = show_details
        if split_key == self.applied_split_key:
            return
        self.applied_split_key = split_key
        graphs = self.query_one("#graphs")
        graphs.styles.height = upper
        if show_details:
            details.styles.height = available - upper
        if not self.resizing_split and hasattr(self, "charts_view") and self.charts_view.display:
            self.call_after_refresh(self.sync_charts_after_split)

    def resize_panels(self, screen_y: int) -> None:
        """Recompute `self.split_ratio` from a mouse-drag `screen_y` coordinate on `ProgressDivider`."""
        if not self.details_visible:
            return
        panels = self.query_one("#progress-panels")
        available = max(1, panels.content_size.height - 1)
        minimum = min(6, available // 2)
        upper = max(minimum, min(available - minimum, screen_y - panels.content_region.y))
        if self.applied_split_key == (available, self.details_visible, upper):
            return
        self.split_ratio = upper / available
        self.apply_split()

    @on(Button.Pressed, "#toggle-details")
    async def action_toggle_details(self) -> None:
        """Collapse or expand the lower `#details` pane via the divider button."""
        self.details_visible = not self.details_visible
        button = self.query_one("#toggle-details", Button)
        button.label = "─▼─" if self.details_visible else "─▲─"
        self.query_one("#divider-end", Static).update("┤" if self.details_visible else "┘")
        self.query_one(ProgressDivider).disabled = not self.details_visible
        self.apply_split()
        if self.details_visible:
            await self.details.refresh_file()
        else:
            self.graph.focus()

    def sync_tab_labels(self) -> None:
        """Synchronize tab labels for `self.language`."""
        for tab_id, label in (
            ("exploration-graph-tab", "Exploration graph"),
            ("team-graph-tab", "Agent team"),
            ("charts-graph-tab", "Progress charts"),
            ("overview-tab", "Overview"),
            ("cost-tab", "Cost & usage"),
            ("shared-tab", "Message space"),
            ("knowledge-tab", "Task knowledge"),
            ("proposal-tab", "Proposal"),
            ("experiment", "Experiments"),
            ("watchdog-tab", "Watchdog report"),
        ):
            self.query_one(f"#{tab_id}", Tab).label = self.tr(label)

    def apply_language(self, language: UiLanguage) -> None:
        """Update all static headings and tab titles to `language`."""
        self.language = language
        self.sync_tab_labels()
        self.redraw()

    def empty_message(self) -> str:
        """Return the localized placeholder for an empty exploration graph or overview."""
        if self.show_live_progress and not self.items:
            if (slots := self.session_progress.explorer_slots) is not None:
                active, quota = slots
                if quota == 0:
                    return self.tr(
                        "New explorations are paused." if active else "Exploration is paused."
                    )
                return self.tr("Waiting for baseline #0 to be registered…")
            if not self.task_goal and not self.has_task_report:
                return self.tr("Waiting for task submission…")
        return self.tr("No explorations to display")

    def tr(self, text: str) -> str:
        """Translate UI label `text` into `self.language`."""
        return translate(text, self.language)

    def active_pan_canvas(self) -> CanvasPanScrollView | None:
        """Return the currently visible upper `CanvasPanScrollView` (`ExplorationGraph` or `AgentTeamGraph`)."""
        if self.active_graph_mode == "team" and self.team_graph.display:
            return self.team_graph
        if self.graph.display:
            return self.graph
        return None

    def pan_active_graph_horizontal(self, delta_x: int) -> bool:
        """Pan the active upper graph canvas horizontally by `delta_x` cells when overflow exists."""
        canvas = self.active_pan_canvas()
        return canvas.pan_horizontal_by(delta_x) if canvas is not None else False

    def action_pan_graph_horizontal(self, delta_x: int) -> None:
        """Pan the active upper graph horizontally from anywhere in `Work progress` via `h`/`l` or `[`/`]`."""
        self.pan_active_graph_horizontal(delta_x)

    def is_pointer_over_upper_graphs(self, event: events.MouseEvent) -> bool:
        """Return `True` only when the mouse/trackpad event originated inside the upper `#graphs` pane."""
        if len(self.screen_stack) > 1:
            return False
        with suppress(Exception):
            graphs = self.query_one("#graphs")
            return graphs.display and graphs.region.contains(event.screen_x, event.screen_y)
        return False

    def on_mouse_scroll_left(self, event: events.MouseScrollLeft) -> None:
        """Route horizontal trackpad scroll-left inside `#graphs` to the active upper graph."""
        if self.is_pointer_over_upper_graphs(event) and self.pan_active_graph_horizontal(
            -HORIZONTAL_WHEEL_CELLS
        ):
            event.prevent_default()
            event.stop()

    def on_mouse_scroll_right(self, event: events.MouseScrollRight) -> None:
        """Route horizontal trackpad scroll-right inside `#graphs` to the active upper graph."""
        if self.is_pointer_over_upper_graphs(event) and self.pan_active_graph_horizontal(
            HORIZONTAL_WHEEL_CELLS
        ):
            event.prevent_default()
            event.stop()

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        """Route `Shift`/`Ctrl`/`Option` + wheel-up inside `#graphs` to horizontal pan."""
        if (
            self.is_pointer_over_upper_graphs(event)
            and (event.shift or event.ctrl or event.meta)
            and self.pan_active_graph_horizontal(-HORIZONTAL_WHEEL_CELLS)
        ):
            event.prevent_default()
            event.stop()

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        """Route `Shift`/`Ctrl`/`Option` + wheel-down inside `#graphs` to horizontal pan."""
        if (
            self.is_pointer_over_upper_graphs(event)
            and (event.shift or event.ctrl or event.meta)
            and self.pan_active_graph_horizontal(HORIZONTAL_WHEEL_CELLS)
        ):
            event.prevent_default()
            event.stop()


class ProgressDivider(Static):
    """Draggable horizontal `─` rule separating `#graphs` and `#details`."""

    ALLOW_SELECT = False

    def __init__(self) -> None:
        """Initialize the divider handle in its non-dragging state."""
        super().__init__(id="resize-handle")
        self.dragging = False
        self.hovered = False

    @property
    def progress_app(self) -> WorkProgressApp:
        """Return the owning `WorkProgressApp` instance."""
        return cast("WorkProgressApp", self.app)

    def render(self) -> Text:
        """Fill the divider width with horizontal box-drawing characters (`━` when hovered/dragging)."""
        glyph = "━" if (self.hovered or self.dragging) and not self.disabled else "─"
        return Text(glyph * self.size.width)

    def on_enter(self) -> None:
        """Highlight with a bold rule as soon as the pointer enters the divider row."""
        if not self.hovered:
            self.hovered = True
            self.refresh()

    def on_leave(self) -> None:
        """Restore the resting hairline rule when the pointer leaves and is not dragging."""
        if self.hovered:
            self.hovered = False
            self.refresh()

    def on_mouse_down(self, event: events.MouseDown) -> None:
        """Begin mouse-capture resizing when left-clicked."""
        if event.button == 1 and not self.disabled:
            self.dragging = True
            self.add_class("-dragging")
            self.progress_app.begin_split_drag()
            self.capture_mouse()
            self.refresh()
            event.stop()

    def on_mouse_move(self, event: events.MouseMove) -> None:
        """Update panel heights continuously while dragging."""
        if self.dragging:
            self.progress_app.resize_panels(event.screen_offset.y)
            event.stop()

    def on_mouse_up(self, event: events.MouseUp) -> None:
        """Commit the final split position and release mouse capture."""
        if self.dragging:
            self.dragging = False
            self.remove_class("-dragging")
            self.progress_app.resize_panels(event.screen_offset.y)
            self.release_mouse()
            self.progress_app.end_split_drag()
            self.refresh()
            event.stop()

    def on_mouse_release(self, _event: events.MouseRelease) -> None:
        """Clear drag styling cleanly if mouse capture is released externally."""
        if self.dragging:
            self.dragging = False
            self.remove_class("-dragging")
            self.progress_app.end_split_drag()
            self.refresh()


class ProgressPanels(Vertical):
    """Vertical split container reapplying `WorkProgressApp.apply_split()` on terminal resize."""

    def on_resize(self) -> None:
        """Recompute upper-graph and lower-detail heights whenever the pane dimensions change."""
        cast("WorkProgressApp", self.app).apply_split()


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

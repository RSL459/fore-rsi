# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Lower detail pane controller, file-preview caches, and shared/knowledge views."""

from __future__ import annotations

import asyncio
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, cast

from rich.console import Group, RenderableType
from rich.markdown import Markdown
from rich.segment import Segment
from rich.style import Style
from rich.syntax import Syntax
from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import ContentSwitcher, Tab, Tabs

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.knowledge_base import HTML_COMMENT_RE

from .cost_tab import render_cost_view
from .detail_widgets import (
    PROSE_MAX_WIDTH,
    TABLE_MAX_WIDTH,
    CleanMarkdown,
    DisclosureBody,
    MaxWidthBlock,
    ProseText,
    SelectableBody,
    clean_inline_latex,
    format_inline_code_title,
    normalize_prose_markdown,
    read_companion_preview,
    read_document,
    section_heading,
    split_markdown_h2_sections,
    strip_markdown_inline,
    summarize_lead_text,
)
from .i18n import COLOR_BLUE, localize_knowledge_category, localize_workgroup_name
from .node_tabs import render_experiments_view, render_proposal_view
from .overview_tab import OVERVIEW_NOTE_CELLS, render_overview_view

if TYPE_CHECKING:
    from forersi.workflow_runtimes.knowledge_base import KnowledgeEntry
    from forersi.workflow_runtimes.shared_docs import SharedDocEntry

    from .app import WorkProgressApp

__all__ = [
    "SESSION_TABS",
    "ProgressDetails",
]

SESSION_TABS = ("overview-tab", "cost-tab", "shared-tab", "knowledge-tab")
TAB_PANES: dict[str, tuple[str, str]] = {
    "overview-tab": ("overview-pane", "overview-body"),
    "cost-tab": ("cost-pane", "cost-body"),
    "shared-tab": ("shared-pane", "shared-body"),
    "knowledge-tab": ("knowledge-pane", "knowledge-body"),
    "proposal-tab": ("proposal-pane", "proposal-body"),
    "experiment": ("experiment-pane", "experiment-body"),
    "watchdog-tab": ("watchdog-pane", "watchdog-body"),
}


class ProgressDetails(Vertical):
    """Render session-wide tabs (`Overview`, `Cost & usage`, `Knowledge`) and selected node details.

    Owned by `WorkProgressApp`. Keeps `#detail-bar` strictly static (left-aligned tabs only),
    switches pre-mounted `ContentSwitcher` panes in O(1), and delegates `Overview`, `Cost & usage`,
    and node `Proposal`/`Experiments` rendering to focused view modules.
    """

    def __init__(self) -> None:
        """Initialize tab state, progressive-disclosure toggles, and per-pane render caches."""
        super().__init__(id="details")
        self.tab = "overview-tab"
        self.node_tab = "proposal-tab"
        self.pinned_session_tab = True
        self.goal_expanded = False
        self.record_expanded = False
        self.spec_expanded = False
        self.commands_expanded = False
        self.controls_expanded = False
        self.result_expanded = False
        self.section_states: dict[str, bool] = {}
        self.expanded_knowledge_keys: set[str] = set()
        self.expanded_shared_keys: set[str] = set()
        self.toggled_shared_keys: set[str] = set()
        self.file_cache: dict[Path, tuple[int, int, str, RenderableType | None]] = {}
        self.markdown_cache: dict[str, Markdown] = {}
        self.disclosed_lines_cache: dict[tuple[object, ...], list[list[Segment]]] = {}
        self.pane_signatures: dict[str, object] = {}
        self.last_resize_width: int = -1
        self.read_error = ""

    @property
    def app(self) -> WorkProgressApp:
        """Return the owning `WorkProgressApp` instance."""
        return cast("WorkProgressApp", super().app)

    def compose(self) -> ComposeResult:
        """Mount the static left-aligned tab strip above pre-mounted `ContentSwitcher` panes."""
        with Horizontal(id="detail-bar"):
            tabs = Tabs(
                Tab(self.app.tr("Overview"), id="overview-tab"),
                Tab(self.app.tr("Cost & usage"), id="cost-tab"),
                Tab(self.app.tr("Message space"), id="shared-tab"),
                Tab(self.app.tr("Task knowledge"), id="knowledge-tab"),
                Tab(self.app.tr("Proposal"), id="proposal-tab"),
                Tab(self.app.tr("Experiments"), id="experiment"),
                Tab(self.app.tr("Watchdog report"), id="watchdog-tab"),
                id="detail-tabs",
            )
            tabs.can_focus = False
            yield tabs
        with ContentSwitcher(initial="overview-pane", id="detail-switcher"):
            for pane_id, body_id in TAB_PANES.values():
                pane = DetailScroll(id=pane_id, classes="detail-pane")
                pane.can_focus = False
                with pane:
                    yield SelectableBody(id=body_id)

    # ------------------------------------------------------------------
    # Tab synchronization, selection dispatch, and tab events
    # ------------------------------------------------------------------

    def reset_node_state(self) -> None:
        """Collapse node-scoped disclosures and clear file errors when switching graph nodes."""
        self.record_expanded = False
        self.spec_expanded = False
        self.commands_expanded = False
        self.controls_expanded = False
        self.result_expanded = False
        for key in [k for k in self.section_states if k.startswith("node:")]:
            self.section_states.pop(key, None)
        self.read_error = ""

    @property
    def members_expanded(self) -> bool:
        """Return whether the `Cost & usage -> Members` table is expanded."""
        return self.section_states.get("cost:by_member", False)

    @members_expanded.setter
    def members_expanded(self, value: bool) -> None:
        """Update the unified `cost:by_member` section expansion flag."""
        self.section_states["cost:by_member"] = bool(value)

    def is_section_expanded(self, section_key: str, *, default: bool = True) -> bool:
        """Return whether `section_key` is currently expanded (`default` when untouched)."""
        return self.section_states.get(section_key, default)

    def toggle_section(self, section_key: str, *, default: bool = True) -> None:
        """Flip the expanded/collapsed state of `section_key`."""
        self.section_states[section_key] = not self.section_states.get(section_key, default)

    def scroll_active_home(self) -> None:
        """Reset scroll position of the currently active tab pane without animation."""
        pane_id, _ = TAB_PANES.get(self.tab, ("overview-pane", "overview-body"))
        self.query_one(f"#{pane_id}", VerticalScroll).scroll_home(animate=False)

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        """Keep unhandled scroll-up ticks over `#detail-bar` inside `#details`."""
        event.stop()

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        """Keep unhandled scroll-down ticks over `#detail-bar` inside `#details`."""
        event.stop()

    def on_mouse_scroll_left(self, event: events.MouseScrollLeft) -> None:
        """Keep horizontal trackpad ticks over `#details` isolated from `#graphs`."""
        event.stop()

    def on_mouse_scroll_right(self, event: events.MouseScrollRight) -> None:
        """Keep horizontal trackpad ticks over `#details` isolated from `#graphs`."""
        event.stop()

    def update_pane_if_changed(
        self,
        pane_id: str,
        body_id: str,
        signature: object,
        content: RenderableType,
    ) -> None:
        """Update `#<body_id>` only when `signature` differs from its last rendered value."""
        if self.pane_signatures.get(pane_id) == signature:
            return
        self.pane_signatures[pane_id] = signature
        self.query_one(f"#{body_id}", SelectableBody).set_renderable(content)

    def sync_tabs_for_selection(self, *, node_clicked: bool = False) -> None:
        """Update visible tabs and active tab selection to match `self.app.selected`."""
        selected = self.app.selected
        is_watchdog = isinstance(selected, Path)
        has_item = isinstance(selected, ExplorationItem)
        has_shared = bool(self.app.shared_entries)
        has_knowledge = bool(self.app.knowledge_entries or self.app.meta_knowledge_entries)

        self.query_one("#overview-tab", Tab).display = True
        self.query_one("#cost-tab", Tab).display = True
        self.query_one("#shared-tab", Tab).display = has_shared
        self.query_one("#knowledge-tab", Tab).display = has_knowledge
        self.query_one("#proposal-tab", Tab).display = has_item
        self.query_one("#experiment", Tab).display = has_item
        self.query_one("#watchdog-tab", Tab).display = is_watchdog

        if node_clicked:
            if is_watchdog:
                self.pinned_session_tab = False
                self.tab = "watchdog-tab"
            elif has_item:
                self.pinned_session_tab = False
                self.tab = self.node_tab
            else:
                self.pinned_session_tab = True
                self.tab = "overview-tab"
        elif self.pinned_session_tab and (
            self.tab == "cost-tab"
            or (self.tab == "shared-tab" and has_shared)
            or (self.tab == "knowledge-tab" and has_knowledge)
        ):
            pass
        elif (not is_watchdog and not has_item) or (
            self.pinned_session_tab
            and (bool(self.app.task_goal) or self.app.has_task_report or not has_item)
        ):
            if (
                self.tab not in ("overview-tab", "cost-tab")
                and not (self.tab == "shared-tab" and has_shared)
                and not (self.tab == "knowledge-tab" and has_knowledge)
            ):
                self.tab = "overview-tab"
        elif is_watchdog:
            self.tab = "watchdog-tab"
        else:
            self.tab = self.node_tab

        tabs = self.query_one("#detail-tabs", Tabs)
        if tabs.active != self.tab:
            with tabs.prevent(Tabs.TabActivated):
                tabs.active = self.tab

    def on_resize(self, event: events.Resize) -> None:
        """Reflow responsive `Overview` and `Experiments` tables only when the pane width changes."""
        if event.size.width <= 0 or event.size.width == self.last_resize_width:
            return
        self.last_resize_width = event.size.width
        if self.is_mounted and self.tab in ("overview-tab", "experiment"):
            self.show_selection()

    def available_content_width(self) -> int:
        """Return usable inner character width of `ProgressDetails` for adaptive table layout."""
        raw_width = self.size.width or self.app.size.width or TABLE_MAX_WIDTH
        return max(72, raw_width - 4)

    def show_selection(self) -> None:
        """Switch `#detail-switcher` to the active tab and refresh its body only if changed."""
        self.sync_tabs_for_selection()
        selected = self.app.selected
        lang = self.app.language
        pane_id, body_id = TAB_PANES[self.tab]
        switcher = self.query_one("#detail-switcher", ContentSwitcher)
        if switcher.current != pane_id:
            switcher.current = pane_id

        section_sig = tuple(sorted(self.section_states.items()))
        charts_view = getattr(self.app, "charts_view", None)
        active_chart_kind = getattr(charts_view, "chart_kind", "milestones")
        pdiag = self.app.current_pause_diagnostic()
        pause_sig = (pdiag.short_masthead, pdiag.quota_reset_due) if pdiag is not None else None

        # Mode 1a: Leftmost session-wide `Overview` (concise goal, highlights, metrics, branches).
        if self.tab == "overview-tab":
            baseline_sig = tuple(
                (key, base.value, base.source.exploration_id)
                for key, base in sorted(self.app.baselines.items())
            )
            avail_width = self.available_content_width()
            sig = (
                lang,
                avail_width,
                self.app.task_goal,
                self.goal_expanded,
                self.app.workflow_state,
                self.app.stop_reason,
                self.app.task_stop,
                pause_sig,
                self.app.has_task_report,
                self.app.session_progress,
                self.app.team_snapshot.members,
                tuple(self.app.items),
                self.app.root_inner_sessions,
                baseline_sig,
                active_chart_kind,
                section_sig,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(pane_id, body_id, sig, render_overview_view(self))
            return

        # Mode 1b: Session-wide `Cost & usage` breakdown (`<session>/runtime/usage.json`).
        if self.tab == "cost-tab":
            usage = self.app.usage_summary
            hb_sig = tuple(sorted(self.app.task_budgets.harness_budgets.items()))
            sig = (
                lang,
                usage.total,
                tuple(usage.by_harness.items()),
                self.app.team_snapshot.quota_notices,
                self.app.task_budgets.time_budget,
                self.app.task_budgets.token_budget,
                self.app.task_budgets.cost_budget,
                hb_sig,
                self.app.workflow_state,
                self.app.stop_reason,
                pause_sig,
                usage.experiment_seconds,
                usage.experiment_unit_seconds,
                round(usage.active_seconds or 0.0),
                len(usage.members),
                tuple(usage.by_node.items()),
                usage.unpriced_models,
                self.app.task_budgets,
                self.members_expanded,
                section_sig,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(pane_id, body_id, sig, render_cost_view(self, usage))
            return

        # Mode 1c: Session-wide `Message space` (`<session>/shared/`).
        if self.tab == "shared-tab":
            expanded_sigs = tuple(
                (entry.key, self.file_cache.get(entry.path, (0, 0))[0])
                for entry in self.app.shared_entries
                if self.is_shared_entry_expanded(entry)
            )
            sig = (
                lang,
                tuple(self.app.shared_entries),
                frozenset(self.expanded_shared_keys),
                frozenset(self.toggled_shared_keys),
                expanded_sigs,
                section_sig,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(pane_id, body_id, sig, self.render_shared_view())
            return

        # Mode 1d: Session-wide `Knowledge` & `Meta-knowledge` (`<session>/knowledge_base/`).
        if self.tab == "knowledge-tab":
            expanded_sigs = tuple(
                (
                    key,
                    self.file_cache.get(entry.path, (0, 0))[0],
                    tuple(
                        (asset, self.file_cache.get(asset, (0, 0))[0])
                        for asset in entry.list_asset_files()
                    ),
                )
                for entry in (*self.app.knowledge_entries, *self.app.meta_knowledge_entries)
                if (key := f"{entry.kind}/{entry.relative_path}") in self.expanded_knowledge_keys
            )
            sig = (
                lang,
                tuple(self.app.knowledge_entries),
                tuple(self.app.meta_knowledge_entries),
                frozenset(self.expanded_knowledge_keys),
                expanded_sigs,
                section_sig,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(pane_id, body_id, sig, self.render_knowledge_view())
            return

        # Mode 2: Watchdog Markdown review selected from `ExplorationGraph`.
        if isinstance(selected, Path):
            number = (
                self.app.report_paths.index(selected) + 1
                if selected in self.app.report_paths
                else 1
            )
            cached = self.file_cache.get(selected)
            sig = (
                lang,
                selected,
                number,
                cached[:2] if cached else None,
                self.read_error,
                section_sig,
            )
            if self.pane_signatures.get(pane_id) == sig:
                return
            stamp_subtitle = ""
            try:
                stamp_subtitle = datetime.fromtimestamp(selected.stat().st_mtime).strftime(
                    "%m-%d %H:%M"
                )
            except OSError:
                stamp_subtitle = ""
            header = section_heading(
                f"{self.app.tr('Watchdog report')} #{number}",
                stamp_subtitle,
            )
            if self.read_error:
                review_body: RenderableType = Text(
                    f"{self.app.tr('Cannot read file')}: {self.read_error}"
                )
            elif cached is not None and cached[3] is not None:
                review_body = self.render_watchdog_markdown_sections(
                    number=number,
                    raw_text=cached[2],
                    fallback_markdown=cached[3],
                )
            else:
                review_body = Text(f"  {self.app.tr('Loading report…')}", style="dim")
            self.update_pane_if_changed(pane_id, body_id, sig, Group(header, Text(""), review_body))
            return

        # Mode 3: Exploration node (`Proposal` or `Experiments` tab).
        if not isinstance(selected, ExplorationItem):
            self.update_pane_if_changed(pane_id, body_id, (lang, None), Text(""))
            return
        item = selected

        status_label = self.app.exploration_status_label(self.app.display_status(item), item)
        blocker = self.app.item_blocker(item)
        if self.tab == "experiment":
            baseline_sig = tuple(
                (key, base.value, base.source.exploration_id)
                for key, base in self.app.baselines.items()
            )
            parent_id_set = set(item.parent_exploration_ids) | {BASELINE_ID}
            parent_items_sig = tuple(
                it for it in self.app.items if it.exploration_id in parent_id_set
            )
            sig = (
                lang,
                self.available_content_width(),
                item,
                status_label,
                baseline_sig,
                parent_items_sig,
                self.app.usage_summary.by_node.get(item.exploration_id)
                if item.exploration_id is not None
                else None,
                self.app.node_inner_sessions.get(item.exploration_id or "", ()),
                self.spec_expanded,
                self.commands_expanded,
                self.controls_expanded,
                self.result_expanded,
                section_sig,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(
                    pane_id, body_id, sig, render_experiments_view(self, item)
                )
            return

        record_path = self.item_record_path(item)
        record_cached = self.file_cache.get(record_path) if record_path is not None else None
        sig = (
            lang,
            item,
            status_label,
            blocker,
            self.app.team_snapshot.members,
            self.app.usage_summary.by_node.get(item.exploration_id)
            if item.exploration_id is not None
            else None,
            self.app.node_inner_sessions.get(item.exploration_id or "", ()),
            self.record_expanded,
            self.spec_expanded,
            self.commands_expanded,
            record_cached[:2] if record_cached else None,
            section_sig,
        )
        if self.pane_signatures.get(pane_id) != sig:
            self.update_pane_if_changed(pane_id, body_id, sig, render_proposal_view(self, item))

    @on(Tabs.TabActivated, "#detail-tabs")
    async def on_tabs_tab_activated(self, event: Tabs.TabActivated) -> None:
        """Switch active tab in O(1), remember node tab preference, and load uncached files."""
        if event.tab.id is None:
            return
        self.tab = event.tab.id
        self.pinned_session_tab = self.tab in SESSION_TABS
        if self.tab in ("proposal-tab", "experiment"):
            self.node_tab = self.tab
        self.read_error = ""
        self.show_selection()
        await self.refresh_file()

    # ------------------------------------------------------------------
    # `Message space` (`shared/`) and `Task knowledge` (`knowledge_base/`)
    # ------------------------------------------------------------------

    def render_knowledge_view(self) -> RenderableType:
        """Render expandable session `knowledge` and `meta-knowledge` entries."""
        knowledge_entries: list[KnowledgeEntry] = self.app.knowledge_entries
        meta_entries: list[KnowledgeEntry] = self.app.meta_knowledge_entries
        if not knowledge_entries and not meta_entries:
            return Text(self.app.tr("No knowledge entries yet"), style="dim")

        parts: list[RenderableType] = []
        sections = (
            ("kb:knowledge", "Domain knowledge", knowledge_entries),
            ("kb:meta", "Meta-knowledge", meta_entries),
        )
        for sec_key, label_key, entries in sections:
            if not entries:
                continue
            if parts:
                parts.append(Text(""))
            sec_heading, sec_expanded = self.collapsible_section_heading(
                self.app.tr(label_key),
                section_key=sec_key,
                subtitle=str(len(entries)),
            )
            parts.append(sec_heading)
            if not sec_expanded:
                continue

            by_category: dict[str, list[KnowledgeEntry]] = defaultdict(list)
            for entry in entries:
                cat_label = localize_knowledge_category(entry.category_title, self.app.language)
                by_category[cat_label].append(entry)
            use_category_groups = len(by_category) >= 2 and len(entries) >= 4
            if use_category_groups:
                for cat_idx, (cat_title, cat_entries) in enumerate(by_category.items()):
                    if cat_idx > 0:
                        parts.append(Text(""))
                    cat_heading, cat_expanded = self.collapsible_section_heading(
                        cat_title,
                        section_key=f"{sec_key}:cat:{cat_title}",
                        subtitle=str(len(cat_entries)),
                        indent="  ",
                    )
                    parts.append(cat_heading)
                    if cat_expanded:
                        self.append_knowledge_entry_rows(
                            parts,
                            cat_entries,
                            indent="    ",
                            show_category_badge=False,
                        )
            else:
                self.append_knowledge_entry_rows(
                    parts,
                    entries,
                    indent="  ",
                    show_category_badge=True,
                )
        return Group(*parts)

    def append_knowledge_entry_rows(
        self,
        parts: list[RenderableType],
        entries: list[KnowledgeEntry],
        *,
        indent: str,
        show_category_badge: bool,
    ) -> None:
        """Append expandable knowledge article headers and previews/bodies onto `parts`."""
        for idx, entry in enumerate(entries):
            if idx > 0:
                parts.append(Text(""))
            entry_key = f"{entry.kind}/{entry.relative_path}"
            expanded = entry_key in self.expanded_knowledge_keys
            assets = entry.list_asset_files()
            files_tag = self.app.tr("+{count} files").format(count=len(assets)) if assets else ""
            if show_category_badge:
                cat_label = localize_knowledge_category(entry.category_title, self.app.language)
                badge = f"{cat_label} · {files_tag}" if files_tag else cat_label
            else:
                badge = files_tag
            parts.append(
                self.collapsible_header(
                    entry.title,
                    expanded=expanded,
                    action=f"app.toggle_knowledge_entry({entry_key!r})",
                    badge=badge,
                    indent=indent,
                )
            )
            if expanded:
                body = self.render_disclosed_document(
                    entry.path, fallback=entry.summary, title=entry.title
                )
                doc_sig = self.file_cache.get(entry.path, (0, 0))[:2]
                if not assets:
                    parts.append(
                        DisclosureBody(
                            body,
                            max_width=PROSE_MAX_WIDTH,
                            cache_key=("kb", entry_key, doc_sig, self.app.language),
                            cache_store=self.disclosed_lines_cache,
                        )
                    )
                else:
                    expanded_blocks: list[RenderableType] = [
                        MaxWidthBlock(body, max_width=PROSE_MAX_WIDTH)
                    ]
                    assets_root = entry.assets_directory.resolve()
                    expanded_blocks.append(Text(""))
                    expanded_blocks.append(
                        Text(
                            self.app.tr("Companion files ({count})").format(count=len(assets)),
                            style="bold",
                        )
                    )
                    asset_sigs: list[tuple[str, int, int]] = []
                    for asset in assets:
                        rel_asset = asset.relative_to(assets_root).as_posix()
                        expanded_blocks.append(Text(f"• {rel_asset}", style="cyan"))
                        cached_asset = self.file_cache.get(asset)
                        if cached_asset is not None and cached_asset[3] is not None:
                            asset_sigs.append((rel_asset, cached_asset[0], cached_asset[1]))
                            expanded_blocks.append(
                                MaxWidthBlock(cached_asset[3], max_width=TABLE_MAX_WIDTH)
                            )
                    parts.append(
                        DisclosureBody(
                            Group(*expanded_blocks),
                            cache_key=(
                                "kb_assets",
                                entry_key,
                                doc_sig,
                                tuple(asset_sigs),
                                self.app.language,
                            ),
                            cache_store=self.disclosed_lines_cache,
                        )
                    )
            elif entry.summary:
                cleaned_summary = strip_markdown_inline(entry.summary)
                snippet, _ = summarize_lead_text(cleaned_summary, OVERVIEW_NOTE_CELLS)
                parts.append(
                    MaxWidthBlock(
                        ProseText(snippet, style="dim"),
                        max_width=PROSE_MAX_WIDTH,
                        indent=f"{indent}  ",
                    )
                )

    def is_shared_entry_expanded(self, entry: SharedDocEntry) -> bool:
        """Return whether `entry` is expanded (`shared/messages/global.md` opens by default)."""
        if entry.key in self.toggled_shared_keys:
            return entry.key in self.expanded_shared_keys
        if entry.key in self.expanded_shared_keys:
            return True
        return entry.key == "shared/messages/global.md" and entry.message_count > 0

    def render_shared_view(self) -> RenderableType:
        """Render expandable cross-workgroup messages and files from `<session>/shared/`."""
        entries: list[SharedDocEntry] = self.app.shared_entries
        if not entries:
            return Text(self.app.tr("No messages in message space yet"), style="dim")

        by_group: dict[str, list[SharedDocEntry]] = defaultdict(list)
        for entry in entries:
            by_group[entry.group].append(entry)

        def shared_group_rank(group_key: str) -> tuple[int, str]:
            if group_key == "messages (global)":
                return (0, "")
            if group_key.startswith("workgroup:"):
                return (1, group_key)
            if group_key == "messages (direct)":
                return (2, "")
            if group_key == "":
                return (3, "")
            return (4, group_key)

        folder_label_keys = {
            "benchmarks": "Shared benchmarks",
            "profiles": "Shared profiles",
            "tools": "Shared tools",
            "sim": "Shared simulators",
            "scripts": "Shared scripts",
            "fixtures": "Shared fixtures",
        }
        group_order = sorted(by_group, key=shared_group_rank)
        parts: list[RenderableType] = []
        for group in group_order:
            group_entries = by_group[group]
            if not group_entries:
                continue
            if parts:
                parts.append(Text(""))
            count = len(group_entries)
            if group == "":
                heading = self.app.tr("Global shared")
            elif group == "messages (global)":
                heading = self.app.tr("Global messages")
            elif group.startswith("workgroup:"):
                wg_name = localize_workgroup_name(
                    group.removeprefix("workgroup:"), self.app.language
                )
                heading = self.app.tr("Workgroup · {name}").format(name=wg_name)
            elif group == "messages (direct)":
                heading = self.app.tr("Direct messages")
            elif folder_key := folder_label_keys.get(group):
                heading = self.app.tr(folder_key)
            elif self.app.language == "zh":
                heading = self.app.tr("Shared module · {name}").format(name=group)
            else:
                heading = group
            group_heading, group_expanded = self.collapsible_section_heading(
                heading,
                section_key=f"shared:group:{group or 'global'}",
                subtitle=str(count),
            )
            parts.append(group_heading)
            if not group_expanded:
                continue
            for idx, entry in enumerate(group_entries):
                if idx > 0:
                    parts.append(Text(""))
                expanded = self.is_shared_entry_expanded(entry)
                display_title = format_shared_entry_title(self, entry)
                parts.append(
                    self.collapsible_header(
                        display_title,
                        expanded=expanded,
                        action=f"app.toggle_shared_entry({entry.key!r})",
                        badge=format_shared_entry_badge(self, entry),
                        indent="  ",
                    )
                )
                if expanded:
                    if entry.is_message_channel:
                        body = self.render_disclosed_message_channel(
                            entry.path,
                            fallback=self.app.tr("Loading report…"),
                        )
                    else:
                        body = self.render_disclosed_document(
                            entry.path,
                            fallback=self.app.tr("Loading report…"),
                            title=entry.title if entry.is_markdown else None,
                        )
                    max_w = PROSE_MAX_WIDTH if entry.is_markdown else TABLE_MAX_WIDTH
                    file_sig = self.file_cache.get(entry.path, (0, 0))[:2]
                    cache_k = (
                        ("shared", entry.key, file_sig, self.app.language)
                        if file_sig != (0, 0)
                        else None
                    )
                    parts.append(
                        DisclosureBody(
                            body,
                            max_width=max_w,
                            cache_key=cache_k,
                            cache_store=self.disclosed_lines_cache,
                        )
                    )
                elif entry.summary:
                    cleaned_summary = strip_markdown_inline(entry.summary)
                    snippet, _ = summarize_lead_text(cleaned_summary, OVERVIEW_NOTE_CELLS)
                    parts.append(
                        MaxWidthBlock(
                            ProseText(snippet, style="dim"),
                            max_width=PROSE_MAX_WIDTH,
                            indent="    ",
                        )
                    )
        return Group(*parts)

    def render_disclosed_message_channel(self, path: Path, *, fallback: str) -> RenderableType:
        """Format an expanded message channel newest-first with localized `sender → target · time` headers."""
        cached = self.file_cache.get(path)
        raw_source = cached[2] if (cached is not None and cached[3] is not None) else ""
        if not raw_source:
            try:
                if path.is_file() and path.stat().st_size <= 256 * 1024:
                    raw_source = read_document(path, path.parent)
            except (OSError, UnicodeError):
                raw_source = ""
        if not raw_source.strip():
            return Text(fallback, style="dim")
        source = raw_source.lstrip("\ufeff").strip()
        lines = source.splitlines()
        if lines and lines[0].lstrip().startswith("# "):
            source = "\n".join(lines[1:]).strip()

        matches = list(CHANNEL_MESSAGE_HEADING_RE.finditer(source))
        if not matches:
            return self.cached_markdown(source) if source else Text(fallback, style="dim")

        lang = self.app.language
        formatted_messages: list[str] = []
        total = len(matches)
        for idx, match in enumerate(matches):
            stamp = match.group(2).strip()
            sender = format_message_endpoint(match.group(3).strip(), lang, self.app.tr)
            target = format_message_endpoint(match.group(4).strip(), lang, self.app.tr)
            body_start = match.end()
            body_end = matches[idx + 1].start() if idx + 1 < total else len(source)
            body = source[body_start:body_end].strip()
            header = f"#### {sender} → {target}  ·  {stamp}"
            formatted_messages.append(f"{header}\n\n{body}" if body else header)

        formatted_messages.reverse()
        combined = "\n\n---\n\n".join(formatted_messages).strip()
        return self.cached_markdown(combined) if combined else Text(fallback, style="dim")

    def render_disclosed_document(
        self, path: Path, *, fallback: str, title: str | None
    ) -> RenderableType:
        """Render a cached preview, omitting a leading Markdown heading that repeats the title."""
        cached = self.file_cache.get(path)
        if cached is None or cached[3] is None:
            return Text(fallback, style="dim")
        if title is None:
            return cached[3]

        source = cached[2].lstrip("\ufeff").lstrip()
        while comment := HTML_COMMENT_RE.match(source):
            source = source[comment.end() :].lstrip()
        heading, _, body = source.partition("\n")
        prefix = re.match(r"#{1,6}[ \t]+", heading)
        if prefix and HTML_COMMENT_RE.sub("", heading[prefix.end() :]).strip() == title:
            stripped_body = body.strip()
            return (
                self.cached_markdown(stripped_body)
                if stripped_body
                else Text(fallback, style="dim")
            )
        return cached[3]

    def render_watchdog_markdown_sections(
        self,
        *,
        number: int,
        raw_text: str,
        fallback_markdown: RenderableType,
    ) -> RenderableType:
        """Render a Watchdog review with collapsible `##` sections when 2+ sections exist."""
        preamble, h2_sections = split_markdown_h2_sections(raw_text)
        if len(h2_sections) < 2:
            return MaxWidthBlock(fallback_markdown, max_width=PROSE_MAX_WIDTH, indent="  ")
        blocks: list[RenderableType] = []
        if preamble:
            lead_lines = preamble.splitlines()
            if lead_lines and re.match(r"^#[ \t]+", lead_lines[0].strip()):
                preamble = "\n".join(lead_lines[1:]).strip()
            if preamble:
                blocks.append(
                    MaxWidthBlock(
                        self.cached_markdown(preamble),
                        max_width=PROSE_MAX_WIDTH,
                        indent="  ",
                    )
                )
        for idx, (sec_title, sec_body) in enumerate(h2_sections):
            if blocks:
                blocks.append(Text(""))
            sec_heading, sec_expanded = self.collapsible_section_heading(
                sec_title,
                section_key=f"watchdog:{number}:{idx}",
                indent="  ",
            )
            blocks.append(sec_heading)
            if sec_expanded and sec_body:
                blocks.append(
                    DisclosureBody(
                        MaxWidthBlock(self.cached_markdown(sec_body), max_width=PROSE_MAX_WIDTH)
                    )
                )
        return Group(*blocks)

    # ------------------------------------------------------------------
    # Shared disclosure header and Markdown file-caching helpers
    # ------------------------------------------------------------------

    def collapsible_section_heading(
        self,
        title: str,
        *,
        section_key: str,
        subtitle: str = "",
        default_expanded: bool = True,
        indent: str = "",
        action: str | None = None,
    ) -> tuple[Text, bool]:
        """Build a clickable `▍ ▾/▸ Title   subtitle` major section header and return `(heading, expanded)`."""
        expanded = self.is_section_expanded(section_key, default=default_expanded)
        resolved_action = (
            action
            if action is not None
            else f"app.toggle_section({section_key!r}, {default_expanded!r})"
        )
        icon = "▾" if expanded else "▸"
        clean_title = clean_inline_latex(title.replace("`", ""))
        heading = Text(indent)
        if not indent:
            heading.append(
                "▍ ",
                style=Style(color=COLOR_BLUE, bold=True, meta={"@click": resolved_action}),
            )
            heading.append(
                f"{icon} ",
                style=Style(color=COLOR_BLUE, meta={"@click": resolved_action}),
            )
            heading.append(
                clean_title,
                style=Style(bold=True, meta={"@click": resolved_action}),
            )
        else:
            heading.append(
                f"{icon} {clean_title}",
                style=Style(
                    color=COLOR_BLUE,
                    bold=expanded,
                    meta={"@click": resolved_action},
                ),
            )
        if subtitle:
            heading.append(f"   {subtitle}", style="dim")
        return heading, expanded

    def collapsible_header(
        self,
        title: str,
        *,
        expanded: bool,
        action: str,
        badge: str = "",
        indent: str = "",
    ) -> Text:
        """Build a clean minimal `▸/▾ Title  badge` clickable disclosure header."""
        link_style = Style(color=COLOR_BLUE, bold=expanded, meta={"@click": action})
        code_style = Style(color=COLOR_BLUE, bold=True, meta={"@click": action})
        icon = "▾" if expanded else "▸"
        header = Text(indent)
        header.append(f"{icon} ", style=link_style)
        header.append_text(
            format_inline_code_title(title, base_style=link_style, code_style=code_style)
        )
        if badge:
            header.append(f"  {badge}", style="dim")
        return header

    def item_record_path(self, item: ExplorationItem) -> Path | None:
        """Return `<session>/explorations/<id>-<name>/record.md` for `item`, or `None`."""
        if item.exploration_id is None:
            return None
        return self.app.pool.exploration_record_path(item.exploration_id, name=item.name)

    def cached_markdown(self, source: str) -> Markdown:
        """Return a cached `CleanMarkdown` instance for `source`, bounding cache size."""
        normalized = normalize_prose_markdown(source)
        cached = self.markdown_cache.get(normalized)
        if cached is not None:
            return cached
        if len(self.markdown_cache) >= 64:
            self.markdown_cache.clear()
        rendered = CleanMarkdown(normalized)
        self.markdown_cache[normalized] = rendered
        return rendered

    async def cache_markdown_file(
        self,
        path: Path,
        root: Path | None,
        *,
        allow_binary: bool = False,
    ) -> tuple[bool, str]:
        """Update `self.file_cache[path]` when `(mtime_ns, size)` changes, returning `(changed, error)`."""
        try:
            stat = path.stat()
            signature = (stat.st_mtime_ns, stat.st_size)
        except OSError:
            removed = self.file_cache.pop(path, None) is not None
            return (removed, "")

        cached = self.file_cache.get(path)
        if cached is not None and cached[:2] == signature:
            return (False, "")

        try:
            if allow_binary:
                text, is_binary = await asyncio.to_thread(read_companion_preview, path, root)
                if is_binary:
                    rendered_doc: RenderableType | None = CleanMarkdown(
                        f"*({stat.st_size:,} bytes binary file)*"
                    )
                    self.file_cache[path] = (signature[0], signature[1], "", rendered_doc)
                    return (True, "")
            else:
                text = await asyncio.to_thread(read_document, path, root)
            stripped = text.strip()
            if not stripped:
                rendered_doc = None
            elif path.suffix.lower() in (".md", ".markdown"):
                rendered_doc = CleanMarkdown(stripped)
            else:
                lexer = {
                    ".py": "python",
                    ".j2": "jinja",
                    ".jinja": "jinja",
                    ".jinja2": "jinja",
                    ".sh": "bash",
                    ".bash": "bash",
                    ".cu": "cpp",
                    ".cuh": "cpp",
                    ".cpp": "cpp",
                    ".cc": "cpp",
                    ".c": "c",
                    ".h": "c",
                    ".hpp": "cpp",
                    ".rs": "rust",
                    ".sql": "sql",
                    ".patch": "diff",
                    ".diff": "diff",
                    ".json": "json",
                    ".toml": "toml",
                    ".yaml": "yaml",
                    ".yml": "yaml",
                }.get(path.suffix.lower(), "text")
                code_lines = stripped.splitlines()
                max_preview_lines = 240
                if len(code_lines) > max_preview_lines:
                    omitted = len(code_lines) - max_preview_lines
                    preview_text = (
                        "\n".join(code_lines[:max_preview_lines])
                        + f"\n\n# … ({omitted} more lines in {path.name})"
                    )
                else:
                    preview_text = stripped
                rendered_doc = Syntax(
                    preview_text,
                    lexer,
                    theme="ansi_light",
                    word_wrap=True,
                    background_color="default",
                )
            self.file_cache[path] = (signature[0], signature[1], text, rendered_doc)
            return (True, "")
        except (OSError, UnicodeError) as exc:
            self.file_cache.pop(path, None)
            return (True, str(exc))

    async def refresh_file(self) -> None:
        """Load expanded shared/knowledge/record entries or Watchdog Markdown when changed."""
        if self.tab == "shared-tab":
            await self.refresh_expanded_shared_files()
            return
        if self.tab == "knowledge-tab":
            await self.refresh_expanded_knowledge_files()
            return
        selected = self.app.selected
        if self.tab == "proposal-tab" and isinstance(selected, ExplorationItem):
            record_path = self.item_record_path(selected)
            if record_path is not None:
                changed, _ = await self.cache_markdown_file(
                    record_path, self.app.pool.directory.resolve()
                )
                if changed and self.app.selected == selected and self.tab == "proposal-tab":
                    self.show_selection()
            return
        if not isinstance(selected, Path):
            return

        changed, error = await self.cache_markdown_file(
            selected, self.app.watchdog_reports.directory
        )
        if self.app.selected != selected:
            return
        if changed or error != self.read_error:
            self.read_error = error
            self.show_selection()

    async def refresh_expanded_shared_files(self) -> None:
        """Load and cache any expanded `Message space` documents or files when changed."""
        updated = False
        for entry in self.app.shared_entries:
            if not self.is_shared_entry_expanded(entry):
                continue
            changed, _ = await self.cache_markdown_file(entry.path, entry.root)
            updated = updated or changed
        if updated and self.tab == "shared-tab":
            self.show_selection()

    async def refresh_expanded_knowledge_files(self) -> None:
        """Load and cache any expanded session knowledge Markdown and companion files when changed."""
        all_entries = (*self.app.knowledge_entries, *self.app.meta_knowledge_entries)
        updated = False
        for entry in all_entries:
            entry_key = f"{entry.kind}/{entry.relative_path}"
            if entry_key not in self.expanded_knowledge_keys:
                continue
            entry_root = entry.path.parent.parent.resolve()
            changed, _ = await self.cache_markdown_file(entry.path, entry_root)
            updated = updated or changed
            for asset in entry.list_asset_files():
                asset_changed, _ = await self.cache_markdown_file(
                    asset, entry_root, allow_binary=True
                )
                updated = updated or asset_changed
        if updated and self.tab == "knowledge-tab":
            self.show_selection()


class DetailScroll(VerticalScroll):
    """Vertical detail scroller keeping trackpad scroll ticks strictly isolated inside `#details`."""

    def on_mouse_scroll_left(self, event: events.MouseScrollLeft) -> None:
        """Absorb diagonal horizontal trackpad ticks inside `#details` so `#graphs` never jitters."""
        event.stop()

    def on_mouse_scroll_right(self, event: events.MouseScrollRight) -> None:
        """Absorb diagonal horizontal trackpad ticks inside `#details` so `#graphs` never jitters."""
        event.stop()


CHANNEL_MESSAGE_HEADING_RE = re.compile(
    r"^###\s+\[([0-9]{4}-([0-9]{2}-[0-9]{2}\s+[0-9]{2}:[0-9]{2})(?::[0-9]{2})?)\]\s+`?([^`\n]+?)`?\s*->\s*`?([^`\n]+?)`?\s*$",
    flags=re.MULTILINE,
)

SHARED_FILE_KIND_LABELS: dict[str, str] = {
    ".md": "Doc",
    ".markdown": "Doc",
    ".py": "Python",
    ".c": "C",
    ".cc": "C++",
    ".cpp": "C++",
    ".cxx": "C++",
    ".h": "C/C++",
    ".hpp": "C++",
    ".cu": "CUDA",
    ".cuh": "CUDA",
    ".rs": "Rust",
    ".sh": "Shell",
    ".bash": "Shell",
    ".zsh": "Shell",
    ".sql": "SQL",
    ".lua": "Lua",
    ".json": "Config",
    ".toml": "Config",
    ".yaml": "Config",
    ".yml": "Config",
    ".csv": "Data",
}


def format_message_endpoint(raw: str, language: str, tr: object) -> str:
    """Format `watchdogs/watchdog-1`, `workgroup:explorers`, or `global` into a clean human label."""
    translate_fn = tr if callable(tr) else (lambda s: s)
    cleaned = raw.strip()
    if cleaned == "global":
        return str(translate_fn("Team broadcast"))
    if cleaned.startswith("workgroup:"):
        wg = cleaned.removeprefix("workgroup:").strip()
        return localize_workgroup_name(wg, "zh" if language == "zh" else "en")
    if cleaned.startswith("member:"):
        cleaned = cleaned.removeprefix("member:").strip()
    if "/" in cleaned:
        wg, agent = cleaned.split("/", 1)
        wg_label = localize_workgroup_name(wg, "zh" if language == "zh" else "en")
        return f"{wg_label} / `{agent}`"
    return f"`{cleaned}`" if cleaned else "—"


def format_shared_entry_title(details: ProgressDetails, entry: SharedDocEntry) -> str:
    """Format a localized, non-repetitive title for `Message space` channels and shared files."""
    app = details.app
    if not entry.is_message_channel:
        return entry.title
    if entry.scope == "global":
        return app.tr("Team broadcast")
    if entry.scope == "workgroup":
        return app.tr("Group channel")
    if "/" in entry.audience:
        wg, agent = entry.audience.split("/", 1)
        return f"{localize_workgroup_name(wg, app.language)} / {agent}"
    return entry.audience


def format_shared_entry_badge(details: ProgressDetails, entry: SharedDocEntry) -> str:
    """Build a concise `Message space` metadata badge with file-type tags and message timestamps."""
    app = details.app
    size_part = entry.badge.rpartition(" · ")[2].strip() or entry.badge
    bits: list[str] = []
    if entry.is_message_channel:
        if entry.message_count > 0:
            bits.append(app.tr("{count} msgs").format(count=entry.message_count))
        if entry.latest_timestamp:
            bits.append(app.tr("latest {time}").format(time=entry.latest_timestamp))
    else:
        if kind_key := SHARED_FILE_KIND_LABELS.get(entry.path.suffix.lower()):
            bits.append(app.tr(kind_key))
        if entry.scope == "member" or (
            entry.scope == "workgroup" and not entry.group.startswith("workgroup:")
        ):
            bits.append(entry.audience)
        if entry.title != entry.path.name:
            bits.append(entry.key)
    if size_part:
        bits.append(size_part)
    return " · ".join(bits)

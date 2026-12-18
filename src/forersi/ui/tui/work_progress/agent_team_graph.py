# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-agnostic 3-zone Agent Team topology canvas with pre-baked O(1) comet animations.

`AgentTeamGraph` lays out any built-in workflow, evolved workflow, or custom meta-workflow from
live `runtime/agent_states.json`, `ExplorationPool`, `WatchdogReports`, and `checkpoint.json`
without hardcoding workflow-specific role topologies:
- Column 0 (`Control` / `Control & oversight`): `global` entry agent(s) plus auxiliary oversight or
  review sub-pools when three or more non-global pools are active.
- Column 1: primary upstream role pool (for example `explorers`, `supervisors`, or custom pools).
- Bus (`x=77..83`): orthogonal collaboration wires connecting Column 1 and Column 2 whenever two
  pools share an active `#ID` node or publish an `active_links` handoff via `team_graph_metadata()`.
- Column 2: partner/downstream role pool (for example `experimenters`, `checkers`, or custom pools)
  with live utilization, hardware leases, and `pool_queues` badges.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from rich.text import Text
from textual import events
from textual.geometry import Offset, Region, Size
from textual.strip import Strip
from textual.timer import Timer

from forersi.agent_runtimes.usage_store import infer_role_name

from .exploration_graph import (
    ANIMATION_INTERVAL_SECONDS,
    ARROWHEAD,
    BOX_LINE_GLYPHS,
    BRIDGE_CROSS_GLYPH,
    LINE_DOWN,
    LINE_LEFT,
    LINE_RIGHT,
    LINE_UP,
    BakedCometBox,
    CanvasPanScrollView,
    CanvasSurfaceProxy,
    bake_comet_box,
    node_midpoint,
)
from .i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_LAVENDER,
    COLOR_ROSE,
    COLOR_SKY,
    format_model_effort_badge,
)
from .resource_status import read_resource_telemetry

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem

__all__ = [
    "AgentMemberSnapshot",
    "AgentTeamGraph",
    "AgentTeamSnapshot",
    "build_agent_team_snapshot",
]

TEAM_PAD_X = 2
TEAM_PAD_Y = 0
HEADER_ROWS = 1

CTRL_X = TEAM_PAD_X
CTRL_WIDTH = 32
WG_X = CTRL_X + CTRL_WIDTH + 3
WG_WIDTH = 40
BUS_X0 = WG_X + WG_WIDTH
BUS_WIDTH = 7
EXP_X = BUS_X0 + BUS_WIDTH
EXP_WIDTH = 34

TEAM_CARD_HEIGHT = 4
PENDING_BOX_HEIGHT = 3
TEAM_ROW_GAP = 1

REPORT_STEM_RE = re.compile(r"^(.+)-review-\d+\.md$")
AUTO_WORKGROUP_RE = re.compile(r"^workgroup-\d+$")


@dataclass(frozen=True, slots=True)
class AgentMemberSnapshot:
    """Immutable view of one live or checkpointed workflow agent for `AgentTeamGraph`."""

    workgroup: str
    agent: str
    role: str
    state: str
    step: str | None = None
    model: str | None = None
    effort: str | None = None
    item_ids: tuple[str, ...] = ()
    slot_stage: str | None = None
    leased_units: tuple[str, ...] = ()
    monitoring_gpu: bool = False
    active_subagents: int = 0
    max_subagents: int | None = None

    @property
    def item_id(self) -> str | None:
        """Return the primary active `#ID` node for single-item callers, or `None`."""
        return self.item_ids[0] if self.item_ids else None


@dataclass(frozen=True, slots=True)
class QuotaNoticeSnapshot:
    """Live partial or full harness/model quota depletion and active failover target summary."""

    harness: str
    whole_harness: bool = False
    models: tuple[str, ...] = ()
    reset_hint: str | None = None
    active_fallbacks: tuple[str, ...] = ()
    reason: str = ""


@dataclass(frozen=True, slots=True)
class AgentTeamSnapshot:
    """Workflow-neutral team topology snapshot combining `agent_states.json`, checkpoint, and pool."""

    members: tuple[AgentMemberSnapshot, ...] = ()
    pending_explorer_slots: int = 0
    explorer_slots: tuple[int, int | str] | None = None
    queued_experiment_ids: tuple[str, ...] = ()
    pending_conclusion_ids: tuple[str, ...] = ()
    experiment_authors: tuple[tuple[str, str], ...] = ()
    authored_workgroups: tuple[str, ...] = ()
    watchdog_review_count: int = 0
    reports_by_agent: tuple[tuple[str, int], ...] = ()
    control_pools: tuple[str, ...] = ()
    pool_queues: tuple[tuple[str, tuple[str, ...]], ...] = ()
    active_links: tuple[tuple[str, str], ...] = ()
    auth_required_harnesses: tuple[str, ...] = ()
    quota_notices: tuple[QuotaNoticeSnapshot, ...] = ()


@dataclass(slots=True)
class TeamPlacedCard:
    """Positioned team card holding its pre-baked static or animated `BakedCometBox`."""

    x: int
    y: int
    width: int
    height: int
    working: bool
    baked: BakedCometBox
    member: AgentMemberSnapshot | None = None
    painted_tick: int | None = field(default=None, repr=False)


class AgentTeamGraph(CanvasPanScrollView):
    """Virtualized multi-pool canvas rendering any workflow or meta-workflow team topology.

    Uses `ScrollView` line virtualization (`render_line`), cached per-row `Strip`s, pre-baked
    `BakedCometBox` frames, and viewport culling so animation ticks run in O(visible_rows).
    """

    DEFAULT_CSS = """
    AgentTeamGraph { height: 1fr; }
    """

    def __init__(self) -> None:
        """Initialize empty canvas buffers, Strip cache, and paused animation timer."""
        super().__init__()
        self.canvas_surface = CanvasSurfaceProxy(self)
        self.canvas_width = 0
        self.canvas_height = 0
        self.header_row: Text | None = None
        self.box_lines: dict[tuple[int, int], tuple[int, Text]] = {}
        self.edge_h_cells: dict[tuple[int, int], int] = {}
        self.edge_v_cells: dict[tuple[int, int], int] = {}
        self.arrows_right: set[tuple[int, int]] = set()
        self.cards: list[TeamPlacedCard] = []
        self.active_nodes: list[TeamPlacedCard] = []
        self.member_regions: dict[Region, AgentMemberSnapshot] = {}
        self.canvas_rows: list[Text] = []
        self.row_strips: list[Strip | None] = []
        self.anim_tick = 0
        self.anim_timer: Timer | None = None
        self.snapshot: AgentTeamSnapshot = AgentTeamSnapshot()

    def on_mount(self) -> None:
        """Create the paused animation timer resumed only while active cards are visible."""
        super().on_mount()
        self.anim_timer = self.set_interval(
            ANIMATION_INTERVAL_SECONDS, self.advance_animation, pause=True
        )
        self.sync_animation_timer()

    def show_team(
        self,
        snapshot: AgentTeamSnapshot,
        *,
        live: bool,
        completed: bool = False,
    ) -> None:
        """Partition pools data-driven into columns, bake cards, route collaboration wires, and flush."""
        old_size = (self.canvas_width, self.canvas_height)
        self.box_lines = {}
        self.edge_h_cells = {}
        self.edge_v_cells = {}
        self.arrows_right = set()
        self.cards = []
        self.active_nodes = []
        self.member_regions = {}
        self.header_row = None

        if not snapshot.members and snapshot.pending_explorer_slots <= 0:
            self.canvas_width = 0
            self.canvas_height = 0
            self.canvas_rows = []
            self.sync_animation_timer()
            self.flush_canvas(layout_changed=old_size != (0, 0))
            return

        global_members, non_global_groups = partition_team_workgroups(
            snapshot.members,
            include_pending_explorers=(live and snapshot.pending_explorer_slots > 0),
        )
        col0_aux_groups, stage_columns = layout_pool_columns(
            non_global_groups,
            control_pools=frozenset(snapshot.control_pools),
            active_links=snapshot.active_links,
        )

        author_by_item = dict(snapshot.experiment_authors)
        reports_by_agent = dict(snapshot.reports_by_agent)
        pool_queues_map: dict[str, tuple[str, ...]] = dict(snapshot.pool_queues)
        if snapshot.queued_experiment_ids:
            prefixed_exp = tuple(f"#{qid}" for qid in snapshot.queued_experiment_ids)
            existing_q = pool_queues_map.get("experimenters", ())
            pool_queues_map["experimenters"] = tuple(dict.fromkeys((*existing_q, *prefixed_exp)))

        ctrl_title_key = "Control & oversight" if col0_aux_groups else "Control"
        cards_top_y = TEAM_PAD_Y + HEADER_ROWS

        # Column 0: `global` entry agents + oversight/review sub-pools (`watchdogs`, `checkers`, or `control_pools`).
        ctrl_y = cards_top_y
        for entry_member in global_members:
            card = self.build_singleton_card(
                entry_member,
                x=CTRL_X,
                y=ctrl_y,
                width=CTRL_WIDTH,
                live=live,
                completed=completed,
                review_count=reports_by_agent.get(entry_member.agent, 0),
            )
            self.place_card(card)
            ctrl_y += card.height + TEAM_ROW_GAP

        for aux_wg, aux_members in col0_aux_groups:
            busy_aux = count_working_members(aux_members, live=live, completed=completed)
            aux_title = self.format_pool_name(aux_wg, aux_members)
            aux_hdr = Text(
                f"{aux_title} {busy_aux}/{len(aux_members)}",
                style="bold dim",
                no_wrap=True,
            )
            aux_hdr.truncate(CTRL_WIDTH, overflow="ellipsis", pad=True)
            self.box_lines[CTRL_X, ctrl_y] = (CTRL_WIDTH, aux_hdr)
            ctrl_y += 1
            for aux_member in aux_members:
                fallback_reviews = (
                    snapshot.watchdog_review_count
                    if (aux_wg == "watchdogs" and len(aux_members) == 1)
                    else 0
                )
                aux_card = self.build_aux_pool_card(
                    aux_member,
                    x=CTRL_X,
                    y=ctrl_y,
                    width=CTRL_WIDTH,
                    live=live,
                    completed=completed,
                    review_count=reports_by_agent.get(aux_member.agent, fallback_reviews),
                )
                self.place_card(aux_card)
                ctrl_y += aux_card.height + TEAM_ROW_GAP

        # Columns 1..M: Dynamic horizontal role pools separated by `BUS_WIDTH` wire buses.
        stage_headers: list[Text] = []
        prev_wg: str | None = None
        prev_bus_x0 = 0
        prev_mid_by_agent: dict[str, int] = {}
        prev_mid_by_item: dict[str, list[int]] = {}
        prev_all_mids: list[int] = []
        prev_has_working = False
        cur_col_x = WG_X

        for stage_idx, (col_wg, col_members) in enumerate(stage_columns):
            col_w = WG_WIDTH if stage_idx == 0 else EXP_WIDTH
            col_y = cards_top_y
            col_busy = 0
            cur_mid_by_agent: dict[str, int] = {}
            cur_mid_by_item: dict[str, list[int]] = {}
            cur_all_mids: list[int] = []
            cur_active_mids: list[int] = []
            bus_links: list[tuple[int, int]] = []
            seen_pairs: set[tuple[int, int]] = set()

            for member in col_members:
                card, tracked_ids = self.build_column_member_card(
                    member,
                    x=cur_col_x,
                    y=col_y,
                    width=col_w,
                    live=live,
                    completed=completed,
                    queued_experiment_ids=snapshot.queued_experiment_ids,
                    review_count=reports_by_agent.get(member.agent, 0),
                )
                if card.working:
                    col_busy += 1
                self.place_card(card)
                mid_y = node_midpoint(col_y, card.height)
                cur_all_mids.append(mid_y)
                if card.working or tracked_ids:
                    cur_active_mids.append(mid_y)
                cur_mid_by_agent[member.agent] = mid_y
                for tid in tracked_ids:
                    cur_mid_by_item.setdefault(tid, []).append(mid_y)

                if stage_idx > 0 and live and tracked_ids:
                    for eid in tracked_ids:
                        src_mids = prev_mid_by_item.get(eid)
                        if (
                            not src_mids
                            and (author := author_by_item.get(eid))
                            and (author_mid := prev_mid_by_agent.get(author)) is not None
                        ):
                            src_mids = [author_mid]
                        for src_mid in src_mids or ():
                            pair = (src_mid, mid_y)
                            if pair not in seen_pairs:
                                seen_pairs.add(pair)
                                bus_links.append(pair)
                col_y += card.height + TEAM_ROW_GAP

            if col_wg == "explorers" and live and snapshot.pending_explorer_slots > 0:
                self.paint_pending_slots_box(
                    cur_col_x, col_y, col_w, snapshot.pending_explorer_slots
                )
                col_y += PENDING_BOX_HEIGHT + TEAM_ROW_GAP

            if (
                stage_idx > 0
                and live
                and not bus_links
                and prev_wg is not None
                and prev_all_mids
                and cur_all_mids
                and (cur_active_mids or prev_has_working)
                and (
                    (prev_wg, col_wg) in snapshot.active_links
                    or (col_wg, prev_wg) in snapshot.active_links
                )
            ):
                for dst_mid in cur_active_mids or cur_all_mids[:1]:
                    pair = (prev_all_mids[0], dst_mid)
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        bus_links.append(pair)

            if stage_idx > 0 and bus_links:
                usable_tracks = max(1, BUS_WIDTH - 3)
                arrow_x = cur_col_x - 2
                for link_idx, (src_y, dst_y) in enumerate(bus_links):
                    pivot_x = prev_bus_x0 + 1 + (link_idx % usable_tracks)
                    self.arrows_right.add((arrow_x, dst_y))
                    route_bus_wire(
                        self.edge_h_cells,
                        self.edge_v_cells,
                        (prev_bus_x0, src_y),
                        (arrow_x - 1, dst_y),
                        pivot_x,
                    )

            stage_headers.append(
                self.format_pool_column_header(
                    col_wg,
                    col_members,
                    busy_count=col_busy,
                    width=col_w,
                    explorer_slots=snapshot.explorer_slots if col_wg == "explorers" else None,
                    ready_conclusion_ids=(
                        snapshot.pending_conclusion_ids if (live and col_wg == "explorers") else ()
                    ),
                    queued_tokens=pool_queues_map.get(col_wg, ()) if live else (),
                )
            )
            prev_wg = col_wg
            prev_bus_x0 = cur_col_x + col_w
            prev_mid_by_agent = cur_mid_by_agent
            prev_mid_by_item = cur_mid_by_item
            prev_all_mids = cur_all_mids
            prev_has_working = col_busy > 0
            cur_col_x = prev_bus_x0 + BUS_WIDTH

        self.header_row = self.build_zone_header_row(
            ctrl_title_key=ctrl_title_key,
            stage_headers=stage_headers,
        )

        max_right = max(
            (x + w for (x, _), (w, _) in self.box_lines.items()),
            default=0,
        )
        if self.header_row is not None:
            max_right = max(max_right, self.header_row.cell_len)
        max_bottom = max((y + 1 for _, y in self.box_lines), default=0)
        self.canvas_width = (max_right + TEAM_PAD_X) if max_right else 0
        self.canvas_height = max_bottom
        self.canvas_rows = [self.build_canvas_row(y) for y in range(self.canvas_height)]
        self.sync_animation_timer()
        self.flush_canvas(layout_changed=(self.canvas_width, self.canvas_height) != old_size)

    def format_pool_name(
        self,
        workgroup: str,
        members: Sequence[AgentMemberSnapshot],
    ) -> str:
        """Derive a clean localized pool title for any built-in or custom workgroup/role."""
        builtin_titles = {
            "explorers": "Exploration pool",
            "experimenters": "Experiment pool",
            "checkers": "Review pool",
            "watchdogs": "Oversight pool",
        }
        if key := builtin_titles.get(workgroup):
            return self.app.tr(key)
        role_raw = (
            members[0].role
            if members and members[0].role
            else infer_role_name(workgroup.rstrip("s"), {})
        )
        role_label = self.app.tr(role_raw)
        if self.app.language == "zh":
            sep = " " if role_label.isascii() else ""
            return f"{role_label}{sep}池"
        return f"{role_label} pool"

    def format_pool_column_header(
        self,
        workgroup: str,
        members: Sequence[AgentMemberSnapshot],
        *,
        busy_count: int,
        width: int,
        explorer_slots: tuple[int, int | str] | None,
        ready_conclusion_ids: tuple[str, ...],
        queued_tokens: tuple[str, ...],
    ) -> Text:
        """Build a column header cell showing pool title, active utilization, and queued items."""
        pool_name = self.format_pool_name(workgroup, members)
        if explorer_slots is not None:
            active_s, quota_s = explorer_slots
            quota_txt = "∞" if quota_s == "unlimited" else str(quota_s)
            base_title = f"{pool_name} {active_s}/{quota_txt}"
        elif members:
            base_title = f"{pool_name} {busy_count}/{len(members)}"
        else:
            base_title = pool_name

        cell = Text(base_title, style="bold dim", no_wrap=True)
        if ready_conclusion_ids:
            r_str = ", ".join(f"#{rid}" for rid in ready_conclusion_ids[:2])
            if len(ready_conclusion_ids) > 2:
                r_str += "…"
            cell.append(f" · {self.app.tr('To conclude')} {r_str}", style=COLOR_SKY)
        if queued_tokens:
            q_str = ", ".join(str(tok) for tok in queued_tokens[:2])
            if len(queued_tokens) > 2:
                q_str += "…"
            cell.append(f" · {self.app.tr('Queued')} {q_str}", style=COLOR_AMBER)
        if workgroup == "experimenters":
            res_snap = read_resource_telemetry(self.app.session_directory, self.app.items)
            if res_snap.configured_count > 0:
                slot_txt = (
                    self.app.tr("Slots {busy}/{online} ({total})").format(
                        busy=res_snap.in_use_count,
                        online=res_snap.online_count,
                        total=res_snap.configured_count,
                    )
                    if res_snap.configured_count != res_snap.online_count
                    else self.app.tr("Slots {busy}/{online}").format(
                        busy=res_snap.in_use_count,
                        online=res_snap.online_count,
                    )
                )
                slot_style = COLOR_GREEN if res_snap.in_use_count > 0 else "dim"
                cell.append(f" · {slot_txt}", style=slot_style)
        cell.truncate(width, overflow="ellipsis", pad=True)
        return cell

    def build_zone_header_row(
        self,
        *,
        ctrl_title_key: str,
        stage_headers: Sequence[Text],
    ) -> Text:
        """Render row 0 titling Column 0 and all `1..M` stage pool columns."""
        row = Text(" " * CTRL_X, no_wrap=True)

        ctrl_cell = Text(self.app.tr(ctrl_title_key), style="bold dim", no_wrap=True)
        ctrl_cell.truncate(CTRL_WIDTH, overflow="ellipsis", pad=True)
        row.append_text(ctrl_cell)
        row.append(" " * max(1, WG_X - CTRL_X - CTRL_WIDTH))

        for idx, stage_hdr in enumerate(stage_headers):
            if idx > 0:
                row.append(" " * BUS_WIDTH)
            row.append_text(stage_hdr)
        return row

    def build_column_member_card(
        self,
        member: AgentMemberSnapshot,
        *,
        x: int,
        y: int,
        width: int,
        live: bool,
        completed: bool,
        queued_experiment_ids: tuple[str, ...],
        review_count: int = 0,
    ) -> tuple[TeamPlacedCard, tuple[str, ...]]:
        """Build a Column 1/2 member card driven by member capabilities rather than hardcoded roles."""
        if member.leased_units or member.monitoring_gpu or member.workgroup == "experimenters":
            card = self.build_experimenter_card(
                member,
                x=x,
                y=y,
                width=width,
                live=live,
                completed=completed,
            )
            return card, member.item_ids

        card, tracked = self.build_pool_worker_card(
            member,
            x=x,
            y=y,
            width=width,
            live=live,
            completed=completed,
            queued_ids=queued_experiment_ids,
            review_count=review_count,
        )
        return card, tracked

    def build_singleton_card(
        self,
        member: AgentMemberSnapshot,
        *,
        x: int,
        y: int,
        width: int,
        live: bool,
        completed: bool,
        review_count: int = 0,
    ) -> TeamPlacedCard:
        """Build a four-row entry or oversight card with its model in the border."""
        eff_state = effective_member_state(member.state, live=live, completed=completed)
        working = live and eff_state in ("running", "queued")
        auth_needed = eff_state == "auth_required"
        is_entry = member.workgroup == "global"
        color = (
            COLOR_ROSE
            if eff_state == "failed"
            else (
                COLOR_AMBER
                if auth_needed
                else (COLOR_LAVENDER if is_entry else (COLOR_SKY if working else "default"))
            )
        )
        muted = eff_state in ("paused", "sleeping", "retired") and not working
        model_tag = format_member_model(member, max_cells=max(8, width - 5))

        name_line = padded_box_line(
            Text(member.agent, style="dim" if muted else "bold", no_wrap=True),
            width=width,
        )
        status_text = self.describe_member_activity(member, eff_state)
        if review_count > 0 and not working and not auth_needed:
            reviews_note = self.app.tr("{count} reviews").format(count=review_count)
            status_text = f"{status_text} · {reviews_note}"

        base_glyph = "✕" if eff_state == "failed" else ("!" if auth_needed else "○")
        status_style = (
            "dim"
            if muted
            else (
                f"bold {color}"
                if (working or auth_needed) and color != "default"
                else (color if color != "default" else "")
            )
        )

        def build_interior(spinner: str | None) -> list[Text]:
            glyph = spinner if (spinner is not None and working) else base_glyph
            s_row = padded_box_line(
                Text(f"{glyph} {status_text}", style=status_style, no_wrap=True),
                width=width,
            )
            return [name_line, s_row]

        baked = bake_comet_box(
            width=width,
            height=TEAM_CARD_HEIGHT,
            color=color,
            selected=False,
            muted=muted,
            working=working,
            interior_builder=build_interior,
            header_left="",
            header_right=f"{model_tag} ↗" if model_tag else "↗",
            header_right_style="dim",
        )
        return TeamPlacedCard(
            x=x,
            y=y,
            width=width,
            height=TEAM_CARD_HEIGHT,
            working=working,
            baked=baked,
            member=member,
        )

    def build_aux_pool_card(
        self,
        member: AgentMemberSnapshot,
        *,
        x: int,
        y: int,
        width: int,
        live: bool,
        completed: bool,
        review_count: int = 0,
    ) -> TeamPlacedCard:
        """Build a 4-row member card inside a Column 0 auxiliary sub-pool (`Oversight` / `Review`)."""
        eff_state = effective_member_state(member.state, live=live, completed=completed)
        working = live and eff_state in ("running", "queued")
        auth_needed = eff_state == "auth_required"
        active_color = COLOR_SKY if member.workgroup == "watchdogs" else COLOR_AMBER
        color = (
            COLOR_ROSE
            if eff_state == "failed"
            else (COLOR_AMBER if auth_needed else (active_color if working else "default"))
        )
        muted = eff_state in ("paused", "sleeping") and not working
        item_badge = " ".join(f"#{eid}" for eid in member.item_ids) if working else ""
        model_tag = format_member_model(member, max_cells=max(8, width - 5))

        top_line = format_left_right_box_line(
            left=Text(member.agent, style="dim" if muted else "bold", no_wrap=True),
            right=Text(item_badge, style=f"bold {active_color}", no_wrap=True),
            width=width,
        )
        status_text = self.describe_member_activity(member, eff_state)
        if review_count > 0 and not working and not auth_needed:
            reviews_note = self.app.tr("{count} reviews").format(count=review_count)
            status_text = f"{status_text} · {reviews_note}"
        base_glyph = "✕" if eff_state == "failed" else ("!" if auth_needed else "○")
        status_style = (
            "dim"
            if muted
            else (
                f"bold {COLOR_AMBER}"
                if auth_needed
                else (f"bold {active_color}" if working else "")
            )
        )

        def build_interior(spinner: str | None) -> list[Text]:
            glyph = spinner if (spinner is not None and working) else base_glyph
            s_row = padded_box_line(
                Text(f"{glyph} {status_text}", style=status_style, no_wrap=True),
                width=width,
            )
            return [top_line, s_row]

        baked = bake_comet_box(
            width=width,
            height=TEAM_CARD_HEIGHT,
            color=color,
            selected=False,
            muted=muted,
            working=working,
            interior_builder=build_interior,
            header_left="",
            header_right=f"{model_tag} ↗" if model_tag else "↗",
            header_right_style="dim",
        )
        return TeamPlacedCard(
            x=x,
            y=y,
            width=width,
            height=TEAM_CARD_HEIGHT,
            working=working,
            baked=baked,
            member=member,
        )

    def build_pool_worker_card(
        self,
        member: AgentMemberSnapshot,
        *,
        x: int,
        y: int,
        width: int,
        live: bool,
        completed: bool,
        queued_ids: tuple[str, ...],
        review_count: int = 0,
    ) -> tuple[TeamPlacedCard, tuple[str, ...]]:
        """Build a general pool worker card showing model, `#ID` badge, step, and optional review count."""
        ex_state = effective_member_state(member.state, live=live, completed=completed)
        working = live and ex_state in ("running", "queued")

        item_id = member.item_id
        stage = member.slot_stage
        awaiting_exp = live and stage == "await_experiment" and item_id is not None
        is_queued = awaiting_exp and item_id in queued_ids

        if ex_state == "failed":
            color, muted = COLOR_ROSE, False
        elif ex_state == "auth_required":
            color, muted = COLOR_AMBER, False
        elif working:
            color, muted = COLOR_BLUE, False
        elif is_queued:
            color, muted = COLOR_AMBER, False
        elif awaiting_exp:
            color, muted = COLOR_SKY, False
        elif ex_state == "ready" and live:
            color, muted = "default", False
        else:
            color, muted = "default", True

        item_badge = " ".join(f"#{eid}" for eid in member.item_ids[:2]) if member.item_ids else ""
        badge_style = (
            COLOR_SKY
            if awaiting_exp and not is_queued
            else (COLOR_AMBER if is_queued else ("dim" if muted else f"bold {COLOR_BLUE}"))
        )

        ex_label = self.describe_member_activity(member, ex_state, queued_ids=queued_ids)
        if review_count > 0 and not working and not awaiting_exp:
            reviews_note = self.app.tr("{count} reviews").format(count=review_count)
            ex_label = f"{ex_label} · {reviews_note}"
        ex_model_tag = format_member_model(member, max_cells=max(8, width - 5))

        top_line = format_left_right_box_line(
            left=Text(
                member.agent,
                style="bold" if working else ("dim" if (muted and not awaiting_exp) else ""),
                no_wrap=True,
            ),
            right=Text(item_badge, style=badge_style, no_wrap=True),
            width=width,
        )
        base_ex_glyph = (
            "✕" if ex_state == "failed" else ("!" if ex_state == "auth_required" else "○")
        )
        ex_status_style = (
            f"bold {COLOR_AMBER}"
            if ex_state == "auth_required"
            else (
                f"bold {COLOR_BLUE}"
                if working
                else (COLOR_SKY if awaiting_exp else ("dim" if muted else ""))
            )
        )

        def build_interior(spinner: str | None) -> list[Text]:
            glyph = spinner if (spinner is not None and working) else base_ex_glyph
            s_row = padded_box_line(
                Text(f"{glyph} {ex_label}", style=ex_status_style, no_wrap=True),
                width=width,
            )
            return [top_line, s_row]

        baked = bake_comet_box(
            width=width,
            height=TEAM_CARD_HEIGHT,
            color=color,
            selected=False,
            muted=muted,
            working=working,
            interior_builder=build_interior,
            header_left="",
            header_right=f"{ex_model_tag} ↗" if ex_model_tag else "↗",
            header_right_style="dim",
        )
        wire_ids = (
            member.item_ids
            if (working or awaiting_exp or (member.workgroup != "explorers" and member.item_ids))
            else ()
        )
        return (
            TeamPlacedCard(
                x=x,
                y=y,
                width=width,
                height=TEAM_CARD_HEIGHT,
                working=working,
                baked=baked,
                member=member,
            ),
            wire_ids,
        )

    def build_experimenter_card(
        self,
        member: AgentMemberSnapshot,
        *,
        x: int,
        y: int,
        width: int,
        live: bool,
        completed: bool,
    ) -> TeamPlacedCard:
        """Build a resource-leasing worker card showing model, compute leases, and active `#ID` runs."""
        eff_state = effective_member_state(member.state, live=live, completed=completed)
        active_ids = member.item_ids
        turn_active = live and eff_state in ("running", "queued")
        gpu_active = live and member.monitoring_gpu and bool(active_ids)
        working = turn_active or gpu_active

        if eff_state == "failed":
            color, muted = COLOR_ROSE, False
        elif eff_state == "auth_required":
            color, muted = COLOR_AMBER, False
        elif working or member.leased_units:
            color, muted = COLOR_SKY, False
        elif eff_state == "ready" and live:
            color, muted = COLOR_GREEN, False
        else:
            color, muted = "default", True

        item_badge = " ".join(f"#{eid}" for eid in active_ids)
        units_str = ", ".join(member.leased_units)
        model_tag = format_member_model(member, max_cells=max(8, width - 5))
        right_chip = Text(no_wrap=True)
        if units_str and item_badge:
            right_chip.append(units_str, style="dim" if muted else COLOR_SKY)
            right_chip.append(" · ", style="dim")
            right_chip.append(item_badge, style="dim" if muted else f"bold {COLOR_SKY}")
        elif item_badge:
            right_chip.append(item_badge, style="dim" if muted else f"bold {COLOR_SKY}")
        elif units_str:
            right_chip.append(units_str, style="dim" if muted else COLOR_SKY)

        top_line = format_left_right_box_line(
            left=Text(member.agent, style="dim" if muted else "bold", no_wrap=True),
            right=right_chip,
            width=width,
        )
        status_text = self.describe_member_activity(member, eff_state)
        base_glyph = (
            "✕" if eff_state == "failed" else ("!" if eff_state == "auth_required" else "○")
        )
        status_style = (
            "dim"
            if muted
            else (
                f"bold {COLOR_AMBER}"
                if eff_state == "auth_required"
                else (
                    f"bold {COLOR_SKY}"
                    if working
                    else (COLOR_GREEN if color == COLOR_GREEN else "")
                )
            )
        )

        def build_interior(spinner: str | None) -> list[Text]:
            glyph = spinner if (spinner is not None and working) else base_glyph
            s_row = padded_box_line(
                Text(f"{glyph} {status_text}", style=status_style, no_wrap=True),
                width=width,
            )
            return [top_line, s_row]

        baked = bake_comet_box(
            width=width,
            height=TEAM_CARD_HEIGHT,
            color=color,
            selected=False,
            muted=muted,
            working=working,
            interior_builder=build_interior,
            header_left="",
            header_right=f"{model_tag} ↗" if model_tag else "↗",
            header_right_style="dim",
        )
        return TeamPlacedCard(
            x=x,
            y=y,
            width=width,
            height=TEAM_CARD_HEIGHT,
            working=working,
            baked=baked,
            member=member,
        )

    def paint_pending_slots_box(self, x: int, y: int, width: int, count: int) -> None:
        """Render a compact 3-row dashed card for pending explorer pool slots."""
        title = self.app.tr("Pending explorers (×{count})").format(count=count)
        sub = self.app.tr("Starts once baseline #0 is registered")
        lbl = f"┄ {title} "
        fill = max(0, width - 2 - Text(lbl).cell_len)
        top = Text("╭" + lbl + ("┄" * fill) + "╮", style="dim", no_wrap=True)
        mid = Text.assemble(
            ("┆", "dim"),
            padded_box_line(Text(f"◌ {sub}", style="dim", no_wrap=True), width=width),
            ("┆", "dim"),
        )
        bot = Text("╰" + "┄" * (width - 2) + "╯", style="dim", no_wrap=True)
        for idx, line in enumerate((top, mid, bot)):
            self.box_lines[x, y + idx] = (width, line)

    def place_card(self, card: TeamPlacedCard) -> None:
        """Register `card` and rasterize its pre-baked lines into `self.box_lines`."""
        self.cards.append(card)
        if card.working:
            self.active_nodes.append(card)
        if card.member is not None:
            self.member_regions[Region(card.x, card.y, card.width, card.height)] = card.member
        self.paint_card(card)

    async def on_click(self, event: events.Click) -> None:
        """Focus the clicked team member's terminal pane (or jump to its active node)."""
        if self.pan_suppress_click:
            self.pan_suppress_click = False
            return
        point = Offset(
            event.x + int(self.scroll_offset.x),
            event.y + int(self.scroll_offset.y) - self.vertical_pad_offset(),
        )
        for region, member in self.member_regions.items():
            if region.contains_point(point):
                fallback_item = member.item_ids[0] if member.item_ids else ""
                await self.app.action_activate_team_member(
                    member.workgroup,
                    member.agent,
                    fallback_item,
                )
                return

    def paint_card(self, card: TeamPlacedCard) -> None:
        """Write `card`'s O(1) pre-baked lines for `self.anim_tick` into `self.box_lines`."""
        tick = self.anim_tick if card.working else None
        card.painted_tick = tick
        for offset, line in enumerate(card.baked.frame(tick)):
            self.box_lines[card.x, card.y + offset] = (card.width, line)

    def localize_group_badge(self, workgroup: str, role: str | None = None) -> str:
        """Return a localized or humanized card border badge for any built-in or custom workgroup."""
        clean_wg = (
            f"{role.lower()}s" if (AUTO_WORKGROUP_RE.match(workgroup) and role) else workgroup
        )
        if self.app.language != "zh":
            return clean_wg
        builtin_zh = {
            "global": "全局",
            "watchdogs": "巡检池",
            "supervisors": "监督池",
            "explorers": "探索池",
            "checkers": "审查池",
            "experimenters": "实验池",
        }
        if zh := builtin_zh.get(workgroup):
            return zh
        role_raw = role or infer_role_name(clean_wg.rstrip("s"), {})
        tr_role = self.app.tr(role_raw)
        if tr_role != role_raw:
            return f"{tr_role}池"
        return clean_wg

    def describe_member_activity(
        self,
        member: AgentMemberSnapshot,
        eff_state: str,
        *,
        queued_ids: tuple[str, ...] = (),
    ) -> str:
        """Translate `(role, eff_state, step, slot_stage, item_ids)` into a concise status label."""
        step = member.step or ""
        active_ids = member.item_ids
        item_tag = ", ".join(f"#{eid}" for eid in active_ids) if active_ids else ""
        if eff_state == "running":
            step_map = {
                "parse_task": self.app.tr("Parsing task…"),
                "handle_team_inbox": self.app.tr("Handling escalation…"),
                "resume_guidance": self.app.tr("Confirming resume plan…"),
                "study_framework": (
                    self.app.tr("Preparing cluster & runbook…")
                    if member.workgroup == "experimenters"
                    else (
                        self.app.tr("Auditing codebase & eval rules…")
                        if member.workgroup == "watchdogs"
                        else self.app.tr("Studying framework…")
                    )
                ),
                "prepare_baseline": self.app.tr("Preparing #0 baseline…"),
                "check_reference_adoption": self.app.tr("Reviewing reference adoption…"),
                "select_direction": self.app.tr("Selecting direction…"),
                "exploration": (
                    self.app.tr("Implementing {item}…").format(item=item_tag)
                    if item_tag
                    else self.app.tr("Implementing…")
                ),
                "run_experiment": (
                    self.app.tr("Running {item}…").format(item=item_tag)
                    if item_tag
                    else self.app.tr("Running experiment…")
                ),
                "check_experiments": self.app.tr("Checking running experiments…"),
                "conclude_exploration": (
                    self.app.tr("Concluding {item}…").format(item=item_tag)
                    if item_tag
                    else self.app.tr("Analyzing results…")
                ),
                "check_publication": (
                    self.app.tr("Auditing {item} publication…").format(item=item_tag)
                    if item_tag
                    else self.app.tr("Auditing publication batch…")
                ),
                "check_workflow": (
                    self.app.tr("Auditing {item} publication…").format(item=item_tag)
                    if item_tag
                    else self.app.tr("Auditing workflow…")
                ),
                "review_workflow": self.app.tr("Cross-branch review…"),
                "supervise_workflow": (
                    self.app.tr("Supervising {item}…").format(item=item_tag)
                    if item_tag
                    else self.app.tr("Supervising inner run…")
                ),
            }
            label = step_map.get(step) or (
                humanize_custom_step(step, item_tag) if step else self.app.tr("Running…")
            )
            if member.active_subagents > 0:
                sub_note = (
                    self.app.tr("sub {active}/{limit}").format(
                        active=member.active_subagents,
                        limit=member.max_subagents,
                    )
                    if member.max_subagents is not None and member.max_subagents > 0
                    else self.app.tr("sub {active}").format(active=member.active_subagents)
                )
                return f"{label} · {sub_note}"
            return label

        if eff_state == "auth_required":
            if member.workgroup == "global" and self.snapshot.auth_required_harnesses:
                return self.app.tr("Sign in required ({harnesses})").format(
                    harnesses=", ".join(self.snapshot.auth_required_harnesses)
                )
            return self.app.tr("Sign in required")

        if eff_state != "paused":
            if member.slot_stage == "await_experiment" and item_tag:
                if member.item_id in queued_ids:
                    return self.app.tr("Queued {item} for experiment").format(item=item_tag)
                return self.app.tr("Waiting on {item} experiment").format(item=item_tag)
            if (
                member.leased_units or member.monitoring_gpu or member.workgroup == "experimenters"
            ) and item_tag:
                if member.monitoring_gpu:
                    return self.app.tr("Running {item}…").format(item=item_tag)
                return self.app.tr("Monitoring {item}").format(item=item_tag)

        state_labels = {
            "ready": "Ready",
            "queued": "Queued",
            "auth_required": "Sign in required",
            "sleeping": "Idle",
            "paused": "Paused",
            "retired": "Finished",
            "failed": "Failed",
        }
        return self.app.tr(state_labels.get(eff_state, eff_state.capitalize()))

    # ------------------------------------------------------------------
    # Virtualized ScrollView rendering & viewport-culled 11 FPS animation
    # ------------------------------------------------------------------

    def sync_animation_timer(self) -> None:
        """Run the 14.3 FPS animation timer only while viewed locally by an active terminal client."""
        if self.anim_timer is None:
            return
        if (
            self.active_nodes
            and self.display
            and getattr(self.app, "viewer_active", True)
            and not getattr(self.app, "ssh_pty_viewer_active", False)
        ):
            self.anim_timer.resume()
        else:
            self.anim_timer.pause()

    def vertical_pad_offset(self) -> int:
        """Keep top header anchored cleanly with a 0 or centered offset on tall viewports."""
        view_h = self.scrollable_content_region.height
        if view_h > self.canvas_height + 1 and self.canvas_height > 0:
            return min(1, (view_h - self.canvas_height) // 2)
        return 0

    def visible_doc_range(self) -> tuple[int, int]:
        """Return `[doc_top, doc_bottom)` currently visible inside the scroll viewport."""
        view_h = max(1, self.scrollable_content_region.height or self.size.height)
        v_pad = self.vertical_pad_offset()
        doc_top = max(0, int(self.scroll_offset.y) - v_pad)
        doc_bottom = min(self.canvas_height, doc_top + view_h + 1)
        return doc_top, doc_bottom

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        """Sync any newly scrolled-into-view active cards to `self.anim_tick` before drawing."""
        if self.active_nodes and round(old_value) != round(new_value):
            doc_top, doc_bottom = self.visible_doc_range()
            for card in self.active_nodes:
                if (
                    card.working
                    and card.painted_tick != self.anim_tick
                    and card.y + card.height > doc_top
                    and card.y < doc_bottom
                ):
                    self.paint_card(card)
                    for row_y in range(
                        max(0, card.y), min(len(self.canvas_rows), card.y + card.height)
                    ):
                        self.canvas_rows[row_y] = self.build_canvas_row(row_y)
                        if row_y < len(self.row_strips):
                            self.row_strips[row_y] = None
        super().watch_scroll_y(old_value, new_value)

    def advance_animation(self) -> None:
        """Advance pre-baked comets and spinners ONLY on cards overlapping the visible viewport."""
        if (
            not self.active_nodes
            or not self.display
            or not getattr(self.app, "viewer_active", True)
            or getattr(self.app, "ssh_pty_viewer_active", False)
        ):
            if self.anim_timer is not None:
                self.anim_timer.pause()
            return
        if not self.is_mounted or not self.is_on_screen:
            return
        if not self.app.show_live_progress:
            for card in self.active_nodes:
                card.working = False
                self.paint_card(card)
                for row_y in range(
                    max(0, card.y), min(len(self.canvas_rows), card.y + card.height)
                ):
                    self.canvas_rows[row_y] = self.build_canvas_row(row_y)
                    if row_y < len(self.row_strips):
                        self.row_strips[row_y] = None
            self.active_nodes.clear()
            self.sync_animation_timer()
            self.refresh()
            return

        self.anim_tick += 1
        doc_top, doc_bottom = self.visible_doc_range()
        dirty_min: int | None = None
        dirty_max = -1
        for card in self.active_nodes:
            if card.y + card.height <= doc_top or card.y >= doc_bottom:
                continue
            self.paint_card(card)
            r0 = max(doc_top, card.y)
            r1 = min(doc_bottom, card.y + card.height)
            for row_y in range(r0, r1):
                if 0 <= row_y < len(self.canvas_rows):
                    self.canvas_rows[row_y] = self.build_canvas_row(row_y)
                    if row_y < len(self.row_strips):
                        self.row_strips[row_y] = None
            if dirty_min is None or r0 < dirty_min:
                dirty_min = r0
            dirty_max = max(dirty_max, r1)
        if dirty_min is not None and dirty_max > dirty_min:
            v_pad = self.vertical_pad_offset()
            screen_y = dirty_min + v_pad - int(self.scroll_offset.y)
            self.refresh(Region(0, max(0, screen_y), self.size.width, dirty_max - dirty_min))

    def render_line(self, y: int) -> Strip:
        """Render visible viewport row `y` from cached `Strip`s in O(1)."""
        view_w = self.scrollable_content_region.width
        if view_w <= 0 or not self.canvas_rows:
            return Strip.blank(max(0, view_w), self.rich_style)
        scroll_x, scroll_y = self.scroll_offset
        doc_y = scroll_y + y - self.vertical_pad_offset()
        if doc_y < 0 or doc_y >= self.canvas_height:
            return Strip.blank(view_w, self.rich_style)
        strip = self.row_strips[doc_y]
        if strip is None:
            segments = list(self.canvas_rows[doc_y].render(self.app.console))
            strip = Strip(segments, self.canvas_width)
            self.row_strips[doc_y] = strip
        cropped = strip.crop(scroll_x, scroll_x + view_w)
        if cropped.cell_length < view_w:
            cropped = cropped.extend_cell_length(view_w, self.rich_style)
        return cropped.apply_style(self.rich_style)

    def build_canvas_row(self, y: int) -> Text:
        """Compose horizontal canvas row `y` across zone headers, boxes, and live `#ID` wires."""
        if y == TEAM_PAD_Y and self.header_row is not None:
            hdr = self.header_row.copy()
            hdr.truncate(self.canvas_width, overflow="ellipsis", pad=True)
            return hdr
        row = Text(no_wrap=True)
        run_chars: list[str] = []
        run_style: str | None = None
        x = 0
        while x < self.canvas_width:
            box_entry = self.box_lines.get((x, y))
            if box_entry is not None:
                box_w, box_line = box_entry
                if run_chars:
                    row.append("".join(run_chars), style=run_style)
                    run_chars.clear()
                    run_style = None
                row.append_text(box_line)
                x += box_w
                continue
            if (x, y) in self.arrows_right:
                char, style = ARROWHEAD, f"bold {COLOR_SKY}"
            else:
                h_mask = self.edge_h_cells.get((x, y), 0)
                v_mask = self.edge_v_cells.get((x, y), 0)
                if h_mask == (LINE_LEFT | LINE_RIGHT) and v_mask == (LINE_UP | LINE_DOWN):
                    char, style = BRIDGE_CROSS_GLYPH, COLOR_SKY
                elif mask := (h_mask | v_mask):
                    char, style = BOX_LINE_GLYPHS.get(mask, " "), COLOR_SKY
                else:
                    char, style = " ", None
            if style != run_style and run_chars:
                row.append("".join(run_chars), style=run_style)
                run_chars.clear()
            run_style = style
            run_chars.append(char)
            x += 1
        if run_chars:
            row.append("".join(run_chars), style=run_style)
        return row

    def flush_canvas(self, *, layout_changed: bool) -> None:
        """Reset cached `Strip`s and update `virtual_size` when canvas dimensions change."""
        self.row_strips = [None] * len(self.canvas_rows)
        if layout_changed or self.virtual_size != Size(self.canvas_width, self.canvas_height):
            self.virtual_size = Size(self.canvas_width, self.canvas_height)
        self.refresh()


def partition_team_workgroups(
    members: Sequence[AgentMemberSnapshot],
    *,
    include_pending_explorers: bool,
) -> tuple[list[AgentMemberSnapshot], list[tuple[str, list[AgentMemberSnapshot]]]]:
    """Group `members` into `global` entry members and ordered non-global workgroup pools."""
    global_members = sorted(
        (m for m in members if m.workgroup == "global"),
        key=lambda m: member_number_key(m.agent),
    )
    grouped: dict[str, list[AgentMemberSnapshot]] = {}
    for member in members:
        if member.workgroup == "global":
            continue
        grouped.setdefault(member.workgroup, []).append(member)

    if not grouped and not include_pending_explorers and len({m.role for m in global_members}) > 1:
        entry_role = global_members[0].role
        kept_global = [m for m in global_members if m.role == entry_role]
        for member in global_members:
            if member.role != entry_role:
                grouped.setdefault(f"{member.role.lower()}s", []).append(member)
        global_members = kept_global

    if include_pending_explorers and "explorers" not in grouped:
        grouped["explorers"] = []

    non_global_groups = [
        (wg, sorted(wg_members, key=lambda m: member_number_key(m.agent)))
        for wg, wg_members in grouped.items()
    ]
    return global_members, non_global_groups


def layout_pool_columns(
    non_global_groups: Sequence[tuple[str, list[AgentMemberSnapshot]]],
    *,
    control_pools: frozenset[str],
    active_links: Sequence[tuple[str, str]],
) -> tuple[
    list[tuple[str, list[AgentMemberSnapshot]]],
    list[tuple[str, list[AgentMemberSnapshot]]],
]:
    """Partition workgroups into Column 0 control sub-pools and `1..M` horizontal stage columns.

    When three or more non-global pools exist, oversight/gatekeeper pools (`watchdogs`, `checkers`,
    or explicit `control_pools` from `team_graph_metadata()`) stack compactly under Column 0 while
    all remaining role pools lay out left-to-right across `1..M` columns ordered by collaboration
    links (`active_links` or `explorers -> experimenters`).
    """
    if not non_global_groups:
        return [], []

    default_ctrl = control_pools | (
        {"watchdogs", "checkers"} if len(non_global_groups) >= 3 else set()
    )
    aux_groups = [(wg, ms) for wg, ms in non_global_groups if wg in default_ctrl]
    stage_raw = [(wg, ms) for wg, ms in non_global_groups if wg not in default_ctrl]
    if not stage_raw:
        return [], list(non_global_groups)

    by_name = dict(stage_raw)
    ordered_names: list[str] = []
    if "explorers" in by_name:
        ordered_names.append("explorers")
    for src, dst in active_links:
        if src in by_name and src not in ordered_names:
            ordered_names.append(src)
        if dst in by_name and dst not in ordered_names:
            ordered_names.append(dst)
    for wg, _ in stage_raw:
        if wg != "experimenters" and wg not in ordered_names:
            ordered_names.append(wg)
    if "experimenters" in by_name and "experimenters" not in ordered_names:
        ordered_names.append("experimenters")

    return aux_groups, [(wg, by_name[wg]) for wg in ordered_names]


def count_working_members(
    members: Sequence[AgentMemberSnapshot],
    *,
    live: bool,
    completed: bool,
) -> int:
    """Count actively running or queued members in `members`."""
    if not live:
        return 0
    return sum(
        1
        for m in members
        if effective_member_state(m.state, live=live, completed=completed) in ("running", "queued")
        or (m.monitoring_gpu and bool(m.item_ids))
    )


def humanize_custom_step(step: str, item_tag: str) -> str:
    """Format an arbitrary custom workflow step identifier (`synthesize_code` -> `Synthesize code…`)."""
    words = step.strip().replace("-", "_").split("_")
    cleaned = " ".join(w for w in words if w).capitalize() or "Running"
    return f"{cleaned} {item_tag}…" if item_tag else f"{cleaned}…"


def build_agent_team_snapshot(
    raw_states: Mapping[str, Any] | None,
    raw_checkpoint: Mapping[str, Any] | None,
    *,
    items: Sequence["ExplorationItem"] = (),
    explorer_slots: tuple[int, int | str] | None = None,
    watchdog_review_count: int = 0,
    report_names: Sequence[str] = (),
) -> AgentTeamSnapshot:
    """Merge live `agent_states.json`, `checkpoint.json`, reports, and pool items generically."""
    slot_meta: dict[str, tuple[str | None, str | None]] = {}
    experimenter_items: dict[str, list[str]] = {}
    experimenter_units: dict[str, list[str]] = {}
    pending_conclusion_ids: list[str] = []
    pending_slots = 0
    saved_members: dict[tuple[str, str], tuple[str, str]] = {}
    checkpoint_agent_items: dict[str, str] = {}
    pool_queues: dict[str, list[str]] = {}
    active_links: list[tuple[str, str]] = []
    control_pools: list[str] = []

    if isinstance(raw_states, Mapping):
        if isinstance(raw_ctrl := raw_states.get("control_pools"), list):
            for wg_item in raw_ctrl:
                if (
                    isinstance(wg_item, str)
                    and wg_item.strip()
                    and wg_item.strip() not in control_pools
                ):
                    control_pools.append(wg_item.strip())
        if isinstance(raw_pq := raw_states.get("pool_queues"), Mapping):
            for wg_key, q_list in raw_pq.items():
                if isinstance(wg_key, str) and isinstance(q_list, list):
                    tokens = [str(x).strip() for x in q_list if str(x).strip()]
                    if tokens:
                        pool_queues[wg_key] = tokens
        if isinstance(raw_links := raw_states.get("active_links"), list):
            for link in raw_links:
                if isinstance(link, Mapping):
                    src = str(link.get("from_workgroup") or "").strip()
                    dst = str(link.get("to_workgroup") or "").strip()
                    if src and dst and (src, dst) not in active_links:
                        active_links.append((src, dst))

    observing_cid: str | None = None
    if isinstance(raw_checkpoint, Mapping):
        if obs_raw := raw_checkpoint.get("observing_candidate_id"):
            observing_cid = str(obs_raw)
        for ck_key, ck_val in raw_checkpoint.items():
            if ck_key.endswith("_name") and isinstance(ck_val, str) and ck_val.strip():
                role_stem = ck_key.removesuffix("_name")
                ag_name = ck_val.strip()
                wg_name = "global" if role_stem == "coordinator" else f"{role_stem}s"
                role_title = infer_role_name(role_stem, {})
                saved_members[wg_name, ag_name] = (role_title, "paused")
                if observing_cid and role_stem == "supervisor":
                    checkpoint_agent_items.setdefault(ag_name, observing_cid)
            elif ck_key.endswith("_pool_agents"):
                role_stem = ck_key.removesuffix("_pool_agents")
                wg_name = f"{role_stem}s"
                role_title = infer_role_name(role_stem, {})
                names = (
                    list(ck_val.keys())
                    if isinstance(ck_val, Mapping)
                    else (ck_val if isinstance(ck_val, list) else [])
                )
                for raw_ag in names:
                    if raw_ag and str(raw_ag).strip():
                        saved_members[wg_name, str(raw_ag).strip()] = (role_title, "paused")
            elif ck_key.endswith("_orders") and isinstance(ck_val, list):
                for order in ck_val:
                    if not isinstance(order, Mapping):
                        continue
                    oid = str(order.get("order_id") or "").strip()
                    ostatus = str(order.get("status") or "")
                    target_wg = infer_order_workgroup(order, saved_members)
                    if ostatus in ("pending", "rework_requested") and oid and target_wg:
                        bucket = pool_queues.setdefault(target_wg, [])
                        if oid not in bucket:
                            bucket.append(oid)
                    elif ostatus == "in_progress":
                        ocid = str(order.get("candidate_id") or "").strip()
                        for field_k, field_v in order.items():
                            if (
                                field_k.startswith("assigned_")
                                and isinstance(field_v, str)
                                and field_v.strip()
                                and ocid
                            ):
                                checkpoint_agent_items[field_v.strip()] = ocid

        if isinstance(expl_slots := raw_checkpoint.get("explorer_pool_slots"), list):
            for entry in expl_slots:
                if not isinstance(entry, Mapping):
                    continue
                ex = str(entry.get("explorer_name") or "")
                awaiting_id = (
                    str(entry["awaiting_experiment_id"])
                    if entry.get("awaiting_experiment_id") is not None
                    else None
                )
                stage = (
                    "await_experiment"
                    if awaiting_id is not None
                    else (str(entry.get("stage") or "") or None)
                )
                item_id = (
                    awaiting_id
                    if awaiting_id is not None
                    else (str(entry["item_id"]) if entry.get("item_id") is not None else None)
                )
                if ex:
                    slot_meta[ex] = (stage, item_id)
                    saved_members["explorers", ex] = ("Explorer", "paused")
        if isinstance(ready_list := raw_checkpoint.get("pending_conclusion_items"), list):
            for raw_id in ready_list:
                if raw_id is not None and str(raw_id) and str(raw_id) not in pending_conclusion_ids:
                    pending_conclusion_ids.append(str(raw_id))
        if isinstance(deferred_pubs := raw_checkpoint.get("pending_baseline_publications"), list):
            for raw_pub in deferred_pubs:
                if isinstance(raw_pub, Mapping):
                    pub_id = raw_pub.get("item_id")
                    if pub_id is not None and str(pub_id) and str(pub_id) not in pending_conclusion_ids:
                        pending_conclusion_ids.append(str(pub_id))
        if isinstance(runs := raw_checkpoint.get("interrupted_runs"), Mapping):
            for item_id_key, run_val in runs.items():
                if not isinstance(run_val, Mapping):
                    continue
                owner = str(run_val.get("owner") or "")
                agent_name = owner.rpartition("/")[2] or owner
                if not agent_name:
                    continue
                eid_str = str(item_id_key)
                id_bucket = experimenter_items.setdefault(agent_name, [])
                if eid_str not in id_bucket:
                    id_bucket.append(eid_str)
                raw_units = run_val.get("units")
                if isinstance(raw_units, list):
                    unit_bucket = experimenter_units.setdefault(agent_name, [])
                    for u in raw_units:
                        if u and str(u) not in unit_bucket:
                            unit_bucket.append(str(u))

    queued_ids: list[str] = []
    experiment_authors: dict[str, str] = {}
    authored_workgroups: list[str] = []
    checker_active_items: dict[str, tuple[int, str]] = {}
    for item in items:
        eid = item.exploration_id
        if eid is None:
            continue
        if item.workgroup_name and item.workgroup_name not in authored_workgroups:
            authored_workgroups.append(item.workgroup_name)
        if item.explorer_name:
            experiment_authors[eid] = item.explorer_name
        if item.status == "queued_for_experiment":
            queued_ids.append(eid)
            if (
                eid == "0"
                and item.explorer_name
                and slot_meta.get(item.explorer_name, (None, None))[1] is None
            ):
                slot_meta[item.explorer_name] = ("await_experiment", eid)
        elif item.status == "experimenting":
            if item.experimenter_name:
                id_bucket = experimenter_items.setdefault(item.experimenter_name, [])
                if eid not in id_bucket:
                    id_bucket.append(eid)
            if (
                eid == "0"
                and item.explorer_name
                and slot_meta.get(item.explorer_name, (None, None))[1] is None
            ):
                slot_meta[item.explorer_name] = ("await_experiment", eid)
        elif item.checker_name and item.status in ("exploring", "mature"):
            cand = (int(eid) if eid.isdecimal() else -1, eid)
            prior = checker_active_items.get(item.checker_name)
            if prior is None or cand > prior:
                checker_active_items[item.checker_name] = cand

    reports_by_agent: dict[str, int] = {}
    for fname in report_names:
        if match := REPORT_STEM_RE.match(fname):
            ag_stem = match.group(1)
            reports_by_agent[ag_stem] = reports_by_agent.get(ag_stem, 0) + 1

    def resolve_exp_leases(agent_name: str) -> tuple[tuple[str, ...], tuple[str, ...], bool]:
        ids = tuple(
            sorted(
                experimenter_items.get(agent_name, ()),
                key=lambda k: (0, int(k)) if k.isdecimal() else (1, k),
            )
        )
        units = tuple(experimenter_units.get(agent_name, ()))
        return (ids, units, bool(ids))

    members: list[AgentMemberSnapshot] = []
    seen: set[tuple[str, str]] = set()
    auth_harnesses: set[str] = set()
    quota_notices: list[QuotaNoticeSnapshot] = []
    if isinstance(raw_states, Mapping):
        if isinstance(raw_states.get("auth_required_harnesses"), list):
            for raw_h in raw_states["auth_required_harnesses"]:
                if isinstance(raw_h, str) and raw_h.strip():
                    auth_harnesses.add(raw_h.strip())
        if isinstance(raw_states.get("quota_notices"), list):
            for raw_qn in raw_states["quota_notices"]:
                if isinstance(raw_qn, Mapping) and raw_qn.get("harness"):
                    raw_models = raw_qn.get("models")
                    raw_fb = raw_qn.get("active_fallbacks")
                    quota_notices.append(
                        QuotaNoticeSnapshot(
                            harness=str(raw_qn["harness"]).strip(),
                            whole_harness=bool(raw_qn.get("whole_harness")),
                            models=(
                                tuple(str(m) for m in raw_models if m)
                                if isinstance(raw_models, list)
                                else ()
                            ),
                            reset_hint=(
                                str(raw_qn["reset_hint"]).strip()
                                if raw_qn.get("reset_hint")
                                else None
                            ),
                            active_fallbacks=(
                                tuple(str(f) for f in raw_fb if f)
                                if isinstance(raw_fb, list)
                                else ()
                            ),
                            reason=str(raw_qn.get("reason") or ""),
                        )
                    )
    raw_list: Sequence[Any] = (
        raw_states.get("members", ())
        if isinstance(raw_states, Mapping) and isinstance(raw_states.get("members"), list)
        else ()
    )
    for raw in raw_list:
        if not isinstance(raw, Mapping):
            continue
        wg = str(raw.get("workgroup") or "")
        ag = str(raw.get("agent") or "")
        role = str(raw.get("role") or "")
        state = str(raw.get("state") or "ready")
        if (
            state == "auth_required"
            and isinstance(raw.get("harness"), str)
            and raw["harness"].strip()
        ):
            auth_harnesses.add(raw["harness"].strip())
        if not wg or not ag or not role:
            continue
        seen.add((wg, ag))
        stage, slot_item_id = slot_meta.get(ag, (None, None))
        exp_item_ids, units, monitoring_gpu = resolve_exp_leases(ag)
        step_name = str(raw["step"]) if raw.get("step") else None
        raw_ids = raw.get("item_ids")
        live_item_ids = (
            tuple(str(nid) for nid in raw_ids if nid is not None and str(nid))
            if isinstance(raw_ids, list)
            else ()
        )
        if wg == "experimenters" or units:
            member_item_ids = exp_item_ids or live_item_ids
        elif wg == "checkers":
            if state not in ("running", "queued") or step_name == "check_reference_adoption":
                member_item_ids = ()
            elif live_item_ids:
                member_item_ids = live_item_ids
            else:
                ck_match = checker_active_items.get(ag)
                member_item_ids = (ck_match[1],) if ck_match is not None else ()
        else:
            fallback_cid = slot_item_id or checkpoint_agent_items.get(ag)
            member_item_ids = (
                live_item_ids
                or exp_item_ids
                or ((fallback_cid,) if fallback_cid is not None else ())
            )
        is_resource_pool = wg == "experimenters" or bool(units)
        if state == "ready" and wg != "global" and role != "Coordinator" and step_name:
            state = "running"
        members.append(
            AgentMemberSnapshot(
                workgroup=wg,
                agent=ag,
                role=role,
                state=state,
                step=step_name,
                model=str(raw["model"]) if raw.get("model") else None,
                effort=str(raw["effort"]) if raw.get("effort") else None,
                item_ids=member_item_ids,
                slot_stage=stage,
                leased_units=units if is_resource_pool else (),
                monitoring_gpu=monitoring_gpu if is_resource_pool else False,
                active_subagents=(
                    max(0, int(raw["active_subagents"]))
                    if isinstance(raw.get("active_subagents"), int)
                    else 0
                ),
                max_subagents=(
                    int(raw["max_subagents"]) if isinstance(raw.get("max_subagents"), int) else None
                ),
            )
        )

    if saved_members:
        live_default = "sleeping" if members else None
        wg_uniform_models: dict[str, tuple[str | None, str | None]] = {}
        by_wg_models: dict[str, set[tuple[str | None, str | None]]] = {}
        for existing in members:
            if existing.model:
                by_wg_models.setdefault(existing.workgroup, set()).add(
                    (existing.model, existing.effort)
                )
        for wg_key, pairs in by_wg_models.items():
            if len(pairs) == 1:
                wg_uniform_models[wg_key] = next(iter(pairs))
        for (wg, ag), (role, fallback_state) in saved_members.items():
            if (wg, ag) in seen:
                continue
            stage, slot_item_id = slot_meta.get(ag, (None, None))
            exp_item_ids, units, monitoring_gpu = resolve_exp_leases(ag)
            fallback_cid = slot_item_id or checkpoint_agent_items.get(ag)
            saved_item_ids = exp_item_ids or ((fallback_cid,) if fallback_cid is not None else ())
            is_resource_pool = wg == "experimenters" or bool(units)
            inherited_model, inherited_effort = wg_uniform_models.get(wg, (None, None))
            members.append(
                AgentMemberSnapshot(
                    workgroup=wg,
                    agent=ag,
                    role=role,
                    state=live_default or fallback_state,
                    model=inherited_model,
                    effort=inherited_effort,
                    item_ids=saved_item_ids,
                    slot_stage=stage,
                    leased_units=units if is_resource_pool else (),
                    monitoring_gpu=monitoring_gpu if is_resource_pool else False,
                )
            )

    if explorer_slots is not None and isinstance(explorer_slots[1], int):
        active_explorers = {
            m.agent for m in members if m.workgroup == "explorers" and m.state != "retired"
        }
        pending_slots = max(0, explorer_slots[1] - len(active_explorers))

    return AgentTeamSnapshot(
        members=tuple(members),
        pending_explorer_slots=pending_slots,
        explorer_slots=explorer_slots,
        queued_experiment_ids=tuple(queued_ids),
        pending_conclusion_ids=tuple(pending_conclusion_ids),
        experiment_authors=tuple(experiment_authors.items()),
        authored_workgroups=tuple(authored_workgroups),
        watchdog_review_count=watchdog_review_count,
        reports_by_agent=tuple(reports_by_agent.items()),
        control_pools=tuple(control_pools),
        pool_queues=tuple((wg, tuple(qs)) for wg, qs in pool_queues.items() if qs),
        active_links=tuple(active_links),
        auth_required_harnesses=tuple(sorted(auth_harnesses)),
        quota_notices=tuple(quota_notices),
    )


def infer_order_workgroup(
    order: Mapping[str, Any],
    saved_members: Mapping[tuple[str, str], tuple[str, str]],
) -> str | None:
    """Infer which workgroup owns a checkpointed `*_orders` entry without hardcoded role names."""
    for field_key in order:
        if field_key.startswith("assigned_"):
            role_stem = field_key.removeprefix("assigned_")
            if role_stem:
                return f"{role_stem}s"
    non_global = [wg for wg, _ in saved_members if wg not in ("global", "supervisors", "watchdogs")]
    return non_global[0] if non_global else None


def effective_member_state(raw_state: str, *, live: bool, completed: bool) -> str:
    """Prevent non-running sessions from showing resident members as `retired` (`Finished`)."""
    if live:
        return raw_state
    if raw_state == "failed":
        return "failed"
    if completed and raw_state == "retired":
        return "retired"
    return "paused"


def format_member_model(
    member: AgentMemberSnapshot,
    *,
    max_cells: int | None = None,
) -> str:
    """Format `model · effort` cleanly without duplicate embedded effort tokens."""
    return format_model_effort_badge(member.model, member.effort, max_cells=max_cells)


def padded_box_line(content: Text, *, width: int) -> Text:
    """Truncate or right-pad `content` to `width - 4` inner cells with 1-space inner margins."""
    inner_w = max(4, width - 4)
    fitted = content.copy()
    fitted.no_wrap = True
    fitted.truncate(inner_w, overflow="ellipsis", pad=True)
    return Text.assemble(" ", fitted, " ")


def format_left_right_box_line(*, left: Text, right: Text, width: int) -> Text:
    """Pair `left` and right-aligned `right` inside `width - 4` inner cells."""
    inner_w = max(8, width - 4)
    if not right.plain:
        return padded_box_line(left, width=width)
    l_copy = left.copy()
    r_copy = right.copy()
    if l_copy.cell_len + r_copy.cell_len + 2 > inner_w:
        max_right = max(4, inner_w - min(l_copy.cell_len, max(8, inner_w // 2)) - 2)
        if r_copy.cell_len > max_right:
            r_copy.truncate(max_right, overflow="ellipsis")
        max_left = max(6, inner_w - r_copy.cell_len - 2)
        if l_copy.cell_len > max_left:
            l_copy.truncate(max_left, overflow="ellipsis")
    gap = max(2, inner_w - l_copy.cell_len - r_copy.cell_len)
    return padded_box_line(Text.assemble(l_copy, " " * gap, r_copy), width=width)


def member_number_key(name: str) -> tuple[int, str]:
    """Sort `explorer-2` / `experimenter-2` numerically by trailing `-<N>` suffix."""
    head, sep, tail = name.rpartition("-")
    if sep and tail.isdecimal():
        return (int(tail), head)
    return (0, name)


def route_bus_wire(
    h_cells: dict[tuple[int, int], int],
    v_cells: dict[tuple[int, int], int],
    start: tuple[int, int],
    end: tuple[int, int],
    pivot_x: int,
) -> None:
    """Route a crossing-aware orthogonal connector across the Column 1 -> Column 2 bus."""
    x0, y0 = start
    x1, y1 = end
    if x1 < x0:
        return
    if y0 == y1:
        for x in range(x0, x1 + 1):
            h_cells[x, y0] = h_cells.get((x, y0), 0) | LINE_LEFT | LINE_RIGHT
        return
    px = max(x0, min(x1, pivot_x))
    h_cells[x0, y0] = h_cells.get((x0, y0), 0) | LINE_LEFT
    for x in range(x0, px):
        h_cells[x, y0] = h_cells.get((x, y0), 0) | LINE_RIGHT
        h_cells[x + 1, y0] = h_cells.get((x + 1, y0), 0) | LINE_LEFT
    step = 1 if y1 > y0 else -1
    out_bit = LINE_DOWN if step > 0 else LINE_UP
    in_bit = LINE_UP if step > 0 else LINE_DOWN
    for y in range(y0, y1, step):
        v_cells[px, y] = v_cells.get((px, y), 0) | out_bit
        v_cells[px, y + step] = v_cells.get((px, y + step), 0) | in_bit
    for x in range(px, x1):
        h_cells[x, y1] = h_cells.get((x, y1), 0) | LINE_RIGHT
        h_cells[x + 1, y1] = h_cells.get((x + 1, y1), 0) | LINE_LEFT
    h_cells[x1, y1] = h_cells.get((x1, y1), 0) | LINE_RIGHT

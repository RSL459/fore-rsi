# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session-wide `Cost & usage` tab renderer for `ProgressDetails` (`Work progress` TUI)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.console import Group, RenderableType
from rich.style import Style
from rich.table import Table
from rich.text import Text

from forersi.agent_runtimes.usage import (
    SessionUsageSummary,
    TokenUsage,
    format_model_rate,
    format_token_count,
    format_usd,
    resolve_model_pricing,
    session_overhead_usage,
)
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.exploration_pool import format_seconds

from .detail_widgets import (
    PROSE_MAX_WIDTH,
    TABLE_MAX_WIDTH,
    MaxWidthBlock,
    display_cell_len,
)
from .i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_ROSE,
    COLOR_SKY,
    display_harness_badge,
    localize_role_noun,
    localize_workgroup_name,
)
from .resource_status import ResourceTelemetrySnapshot, read_resource_telemetry

if TYPE_CHECKING:
    from .details import ProgressDetails

__all__ = ["build_usage_table", "format_share_bar", "render_cost_view"]

SHARE_BAR_EIGHTHS: tuple[str, ...] = ("", "▏", "▎", "▍", "▌", "▋", "▊", "▉")
SHARE_BAR_WIDTH = 10


def render_cost_view(details: ProgressDetails, summary: SessionUsageSummary) -> RenderableType:
    """Render a clean KPI strip, 6-column role/model tables, and collapsible member drill-down."""
    app = details.app
    budgets = app.task_budgets
    resources = read_resource_telemetry(app.session_directory, app.items)
    if (
        summary.is_empty
        and not budgets.has_any
        and resources.configured_count == 0
        and resources.host.disk_total_gib <= 0.0
    ):
        return Text(app.tr("No token or experiment usage recorded yet"), style="dim")

    parts: list[RenderableType] = []
    tot = summary.total

    # Section 1: Clean, non-splitting KPI pills arranged into adaptive rows.
    kpi_pills: list[Text] = []
    if tot.total_tokens > 0 or budgets.cost_budget is not None or budgets.token_budget is not None:
        cost_pill = Text(no_wrap=True)
        cost_pill.append(f"{app.tr('Estimated cost')}  ", style="dim")
        if tot.has_cost or budgets.cost_budget is not None:
            cost_pill.append(
                format_usd(tot.cost_usd, partial=bool(summary.unpriced_models)),
                style=f"bold {COLOR_GREEN}",
            )
            if budgets.cost_budget is not None:
                cost_pill.append(f" / {format_usd(budgets.cost_budget)}", style="dim")
        else:
            cost_pill.append(app.tr("Unpriced"), style=f"bold {COLOR_AMBER}")
        kpi_pills.append(cost_pill)

        tok_pill = Text(no_wrap=True)
        tok_pill.append(f"{app.tr('Total tokens')}  ", style="dim")
        tok_pill.append(format_token_count(tot.total_tokens), style="bold")
        if budgets.token_budget is not None:
            tok_pill.append(f" / {format_token_count(budgets.token_budget)}", style="dim")
        if tot.turns > 0:
            tok_pill.append(
                " · " + app.tr("{turns} calls").format(turns=f"{tot.turns:,}"),
                style="dim",
            )
        kpi_pills.append(tok_pill)

        if tot.cache_hit_rate is not None:
            pct = tot.cache_hit_rate * 100.0
            hit_style = (
                f"bold {COLOR_GREEN}" if pct >= 50.0 else (COLOR_AMBER if pct >= 20.0 else "dim")
            )
            cache_pill = Text(no_wrap=True)
            cache_pill.append(f"{app.tr('Cache hit')}  ", style="dim")
            cache_pill.append(f"{pct:.0f}%", style=hit_style)
            kpi_pills.append(cache_pill)

    if (
        summary.active_seconds and summary.active_seconds >= 1.0
    ) or budgets.time_budget is not None:
        runtime_pill = Text(no_wrap=True)
        runtime_pill.append(f"{app.tr('Active runtime')}  ", style="dim")
        runtime_pill.append(format_seconds(round(summary.active_seconds or 0.0)))
        if budgets.time_budget is not None:
            runtime_pill.append(f" / {format_seconds(round(budgets.time_budget))}", style="dim")
        kpi_pills.append(runtime_pill)

    if summary.experiment_seconds > 0:
        exp_pill = Text(no_wrap=True)
        exp_pill.append(f"{app.tr('Experiment compute')}  ", style="dim")
        wall_str = format_seconds(summary.experiment_seconds)
        if summary.experiment_unit_seconds > summary.experiment_seconds:
            unit_str = format_seconds(summary.experiment_unit_seconds)
            exp_pill.append(
                app.tr("{wall} ({units} unit-time)").format(wall=wall_str, units=unit_str),
                style=COLOR_AMBER,
            )
        else:
            exp_pill.append(wall_str, style=COLOR_AMBER)
        kpi_pills.append(exp_pill)

    if resources.configured_count > 0:
        slot_pill = Text(no_wrap=True)
        slot_pill.append(f"{app.tr('Compute slots')}  ", style="dim")
        slot_style = f"bold {COLOR_GREEN}" if resources.in_use_count > 0 else COLOR_SKY
        if resources.configured_count != resources.online_count:
            slot_pill.append(
                app.tr("{online} online · {busy} in use ({total} total)").format(
                    online=resources.online_count,
                    busy=resources.in_use_count,
                    total=resources.configured_count,
                ),
                style=slot_style,
            )
        else:
            slot_pill.append(
                app.tr("{online} online · {busy} in use").format(
                    online=resources.online_count,
                    busy=resources.in_use_count,
                ),
                style=slot_style,
            )
        kpi_pills.append(slot_pill)

    host = resources.host
    if host.disk_total_gib > 0.0:
        host_pill = Text(no_wrap=True)
        host_pill.append(f"{app.tr('Local host')}  ", style="dim")
        disk_style = (
            f"bold {COLOR_ROSE}"
            if host.disk_free_gib < 6.0
            else (COLOR_AMBER if host.disk_free_gib < 12.0 else "")
        )
        ram_bit = (
            f" · {host.ram_total_gib:.0f} GiB"
            if host.ram_total_gib is not None and host.ram_total_gib >= 1.0
            else ""
        )
        host_pill.append(
            app.tr("{cores} cores{ram} · {free:.1f} GiB free").format(
                cores=host.cpu_cores,
                ram=ram_bit,
                free=host.disk_free_gib,
            ),
            style=disk_style,
        )
        kpi_pills.append(host_pill)

    if kpi_pills:
        cfg_pill = Text(no_wrap=True)
        cfg_pill.append(
            f"⚙ {app.tr('Models & budgets')} (b)",
            style=Style(
                color=COLOR_BLUE,
                bold=True,
                meta={"@click": "app.open_budget_settings"},
            ),
        )
        kpi_pills.append(cfg_pill)
        max_kpi_width = min(TABLE_MAX_WIDTH, details.available_content_width())
        parts.extend(layout_kpi_pills(kpi_pills, max_width=max_kpi_width))

    # Section 1a: Live experiment compute slots and local workstation resources.
    if resources.configured_count > 0 or host.disk_total_gib > 0.0:
        if parts:
            parts.append(Text(""))
        res_sub = (
            f"{resources.source_session_name}"
            if resources.is_delegated_inner
            else (str(resources.configured_count) if resources.configured_count > 0 else "")
        )
        res_heading, res_expanded = details.collapsible_section_heading(
            app.tr("Compute & local resources"),
            section_key="cost:resources",
            subtitle=res_sub,
        )
        parts.append(res_heading)
        if res_expanded:
            parts.extend(render_compute_and_host_section(details, resources))

    # Section 1b: Per-harness spend, optional cap, and live quota status.
    harness_keys = list(
        dict.fromkeys([*summary.by_harness.keys(), *budgets.harness_budgets.keys()])
    )
    if harness_keys:
        if parts:
            parts.append(Text(""))
        h_heading, h_expanded = details.collapsible_section_heading(
            app.tr("By harness & budget"),
            section_key="cost:by_harness",
            subtitle=str(len(harness_keys)),
        )
        parts.append(h_heading)
        if h_expanded:
            parts.append(
                MaxWidthBlock(
                    build_harness_budget_table(details, summary, harness_keys),
                    max_width=TABLE_MAX_WIDTH,
                    indent="  ",
                )
            )

    if summary.unpriced_models:
        unpriced_line = Text()
        unpriced_line.append(f"{app.tr('Unpriced models')}  ", style=COLOR_AMBER)
        unpriced_line.append(
            app.tr("{models} (set rates in ~/.config/forersi/pricing.toml)").format(
                models=", ".join(summary.unpriced_models)
            ),
            style="dim",
        )
        parts.append(MaxWidthBlock(unpriced_line, max_width=PROSE_MAX_WIDTH))

    # Section 2: Collapsible 6-column role breakdown table.
    if summary.by_role:
        if parts:
            parts.append(Text(""))
        role_heading, role_expanded = details.collapsible_section_heading(
            app.tr("By role"),
            section_key="cost:by_role",
            subtitle=str(len(summary.by_role)),
        )
        parts.append(role_heading)
        if role_expanded:
            parts.append(
                MaxWidthBlock(
                    build_usage_table(
                        details,
                        app.tr("Role"),
                        [
                            (localize_role_noun(role, app.language), u)
                            for role, u in summary.by_role.items()
                        ],
                        total=tot,
                    ),
                    max_width=TABLE_MAX_WIDTH,
                    indent="  ",
                )
            )

    # Section 3: Collapsible 6-column model breakdown table with resolved per-1M USD rates.
    if summary.by_model:
        if parts:
            parts.append(Text(""))
        model_heading, model_expanded = details.collapsible_section_heading(
            app.tr("By model"),
            section_key="cost:by_model",
            subtitle=f"{len(summary.by_model)}  {app.tr('($/1M: in/cache/out, ↑ tiered)')}",
        )
        parts.append(model_heading)
        if model_expanded:
            parts.append(
                MaxWidthBlock(
                    build_usage_table(
                        details,
                        app.tr("Model"),
                        list(summary.by_model.items()),
                        total=tot,
                        show_rates=True,
                    ),
                    max_width=TABLE_MAX_WIDTH,
                    indent="  ",
                )
            )

    # Section 4: Collapsible per-node cost, duration, and token breakdown (with session overhead row).
    if summary.by_node:
        if parts:
            parts.append(Text(""))
        live_elapsed = summary.active_seconds if app.show_live_progress else None
        items_by_id = {
            item.exploration_id: item for item in app.items if item.exploration_id is not None
        }
        node_durations: dict[str, str] = {}
        node_rows: list[tuple[str, TokenUsage]] = []
        for node_id, node_usage in summary.by_node.items():
            matched_item = items_by_id.get(node_id)
            if matched_item is not None:
                title = app.tr("Baseline") if node_id == BASELINE_ID else matched_item.name
                label = f"#{node_id} {title}".strip()
                dur_secs = matched_item.node_duration_seconds(live_elapsed)
                if dur_secs is not None and dur_secs > 0:
                    node_durations[label] = format_seconds(dur_secs)
                elif matched_item.reused_from:
                    node_durations[label] = app.tr("Reused")
            else:
                label = f"#{node_id}"
            node_rows.append((label, node_usage))
        overhead = session_overhead_usage(summary)
        if overhead.total_tokens > 0 or overhead.cost_usd > 0.0:
            node_rows.append((app.tr("Session overhead"), overhead))
        node_heading, node_expanded = details.collapsible_section_heading(
            app.tr("By node"),
            section_key="cost:by_node",
            subtitle=str(len(node_rows)),
        )
        parts.append(node_heading)
        if node_expanded:
            parts.append(
                MaxWidthBlock(
                    build_usage_table(
                        details,
                        app.tr("Node"),
                        node_rows,
                        total=tot,
                        durations=node_durations,
                    ),
                    max_width=TABLE_MAX_WIDTH,
                    indent="  ",
                )
            )

    # Section 5: Collapsible per-member drill-down.
    if summary.members:
        if parts:
            parts.append(Text(""))
        parts.extend(render_collapsible_members(details, summary))

    return Group(*parts)


def render_compute_and_host_section(
    details: ProgressDetails,
    resources: ResourceTelemetrySnapshot,
) -> list[RenderableType]:
    """Render local workstation CPU/RAM/SSD headroom and per-slot experiment lease table."""
    app = details.app
    blocks: list[RenderableType] = []
    host = resources.host
    if host.disk_total_gib > 0.0:
        host_line = Text()
        host_line.append(f"{app.tr('Local machine')}  ", style="dim")
        host_bits = [host.os_arch, app.tr("{cores} CPU cores").format(cores=host.cpu_cores)]
        if host.ram_total_gib is not None and host.ram_total_gib >= 1.0:
            host_bits.append(app.tr("{ram:.0f} GiB RAM").format(ram=host.ram_total_gib))
        if host.load_1m is not None:
            host_bits.append(app.tr("load {load:.1f}").format(load=host.load_1m))
        host_line.append(" · ".join(host_bits))
        host_line.append(" · ", style="dim")
        disk_style = (
            f"bold {COLOR_ROSE}"
            if host.disk_free_gib < 6.0
            else (COLOR_AMBER if host.disk_free_gib < 12.0 else COLOR_GREEN)
        )
        host_line.append(
            app.tr("Disk {free:.1f} / {total:.1f} GiB free ({used:.0f}% used)").format(
                free=host.disk_free_gib,
                total=host.disk_total_gib,
                used=host.disk_used_pct,
            ),
            style=disk_style,
        )
        blocks.append(MaxWidthBlock(host_line, max_width=TABLE_MAX_WIDTH, indent="  "))

    if resources.deployment_summary:
        dep_line = Text()
        dep_line.append(f"{app.tr('Target environment')}  ", style="dim")
        dep_line.append(resources.deployment_summary)
        blocks.append(MaxWidthBlock(dep_line, max_width=TABLE_MAX_WIDTH, indent="  "))

    if resources.slots:
        table = Table(
            box=None,
            padding=(0, 2),
            collapse_padding=True,
            show_edge=False,
            header_style="dim",
        )
        table.add_column(app.tr("Resource slot"), no_wrap=True)
        table.add_column(app.tr("Status"), no_wrap=True)
        table.add_column(app.tr("Active lease"), no_wrap=True)
        table.add_column(app.tr("Specification"))
        for slot in resources.slots:
            if slot.state == "in_use":
                st_cell = Text(f"● {app.tr('In use')}", style=f"bold {COLOR_GREEN}")
                lease_bits = []
                if slot.active_item_id:
                    lease_bits.append(f"#{slot.active_item_id}")
                if slot.active_owner:
                    lease_bits.append(slot.active_owner)
                lease_cell = Text(" · ".join(lease_bits) or "—", style=COLOR_SKY)
                name_style = "bold"
            elif slot.state == "online":
                st_cell = Text(f"● {app.tr('Ready')}", style=COLOR_GREEN)
                lease_cell = Text("—", style="dim")
                name_style = ""
            else:
                st_cell = Text(f"○ {app.tr('Standby')}", style="dim")
                lease_cell = Text("—", style="dim")
                name_style = "dim"
            table.add_row(
                Text(slot.unit_id, style=name_style),
                st_cell,
                lease_cell,
                Text(slot.spec or "—", style="dim"),
            )
        blocks.append(MaxWidthBlock(table, max_width=TABLE_MAX_WIDTH, indent="  "))
    return blocks


def build_harness_budget_table(
    details: ProgressDetails,
    summary: SessionUsageSummary,
    harness_keys: list[str],
) -> Table:
    """Render per-harness usage, configured USD/token caps, and quota health."""
    app = details.app
    budgets = app.task_budgets
    pause_diag = app.current_pause_diagnostic()
    wf_default_h = "antigravity"
    table = Table(
        box=None,
        padding=(0, 2),
        collapse_padding=True,
        show_edge=False,
        header_style="dim",
    )
    table.add_column(app.tr("Harness"), no_wrap=True)
    table.add_column(app.tr("Estimated cost"), justify="right", no_wrap=True)
    table.add_column(app.tr("Total tokens"), justify="right", no_wrap=True)
    table.add_column(app.tr("Cap"), justify="right", no_wrap=True)
    table.add_column("", no_wrap=True)
    for hk in harness_keys:
        u = summary.by_harness.get(hk, TokenUsage())
        hb = budgets.harness_budgets.get(hk)
        cap_parts: list[str] = []
        cap_reached = False
        if hb is not None and hb.cost_budget is not None:
            cap_parts.append(format_usd(hb.cost_budget))
            if u.cost_usd >= hb.cost_budget:
                cap_reached = True
        if hb is not None and hb.token_budget is not None:
            cap_parts.append(format_token_count(hb.token_budget))
            if u.total_tokens >= hb.token_budget:
                cap_reached = True
        cap_text = " · ".join(cap_parts) if cap_parts else app.tr("Unlimited")
        live_qn = next(
            (q for q in app.team_snapshot.quota_notices if q.harness == hk),
            None,
        )
        if cap_reached:
            status_cell = Text(f"■ {app.tr('Cap reached')}", style=f"bold {COLOR_AMBER}")
        elif live_qn is not None:
            eta_sfx = f" ({live_qn.reset_hint})" if live_qn.reset_hint else ""
            if live_qn.active_fallbacks:
                lbl = f"⚡ {app.tr('Partial quota')}{eta_sfx} · {app.tr('Failover active')}"
            elif live_qn.whole_harness:
                lbl = f"! {app.tr('Quota out')}{eta_sfx}"
            else:
                lbl = f"! {app.tr('Partial quota')}{eta_sfx}"
            status_cell = Text(lbl, style=f"bold {COLOR_AMBER}")
        elif (
            pause_diag is not None
            and pause_diag.kind == "quota"
            and (len(harness_keys) == 1 or hk == wf_default_h)
        ):
            eta_sfx = f" ({pause_diag.reset_eta})" if pause_diag.reset_eta else ""
            status_cell = Text(f"! {app.tr('Quota out')}{eta_sfx}", style=f"bold {COLOR_AMBER}")
        else:
            status_cell = Text(f"● {app.tr('Healthy')}", style=COLOR_GREEN)
        table.add_row(
            Text(display_harness_badge(hk), style="bold"),
            format_usd(u.cost_usd),
            format_token_count(u.total_tokens),
            Text(cap_text, style="dim" if not cap_parts else ""),
            status_cell,
        )
    return table


def build_usage_table(
    details: ProgressDetails,
    label_header: str,
    rows: list[tuple[str, TokenUsage]],
    *,
    total: TokenUsage,
    show_rates: bool = False,
    durations: dict[str, str] | None = None,
) -> Table:
    """Render a calm usage breakdown combining share, calls, optional node duration, and cost."""
    app = details.app
    use_cost_share = total.fully_priced and total.cost_usd > 0.0
    sorted_rows = sorted(
        rows,
        key=lambda pair: (
            -(pair[1].cost_usd if use_cost_share else pair[1].total_tokens),
            pair[0],
        ),
    )
    table = Table(
        expand=True,
        padding=(0, 2),
        border_style="dim",
        header_style="bold dim",
        pad_edge=False,
        box=None,
    )
    table.add_column(label_header, ratio=2, no_wrap=True, overflow="ellipsis")
    if show_rates:
        table.add_column(app.tr("Rate ($/1M)"), justify="right")
    table.add_column(app.tr("Share"), width=17, no_wrap=True)
    if durations is not None:
        table.add_column(app.tr("Duration"), justify="right")
    if not show_rates:
        table.add_column(app.tr("Calls"), justify="right")
    table.add_column(app.tr("Input (cached)"), justify="right")
    table.add_column(app.tr("Output"), justify="right")
    table.add_column(app.tr("Est. cost"), justify="right")

    denom = total.cost_usd if use_cost_share else float(max(1, total.total_tokens))
    max_numer = max(
        (u.cost_usd if use_cost_share else float(u.total_tokens) for _, u in sorted_rows),
        default=0.0,
    )
    bar_color = COLOR_GREEN if use_cost_share else COLOR_BLUE
    for name, u in sorted_rows:
        numer = u.cost_usd if use_cost_share else float(u.total_tokens)
        share_cell = format_share_bar(
            numer=numer,
            denom=denom,
            max_numer=max_numer,
            bar_color=bar_color,
        )
        prompt_tokens = u.input_tokens + u.cache_read_tokens + u.cache_write_tokens
        input_cell = Text(format_token_count(prompt_tokens))
        if u.cache_read_tokens > 0 and u.cache_hit_rate is not None:
            input_cell.append(f" ({u.cache_hit_rate * 100:.0f}%)", style="dim")

        row_cells: list[RenderableType] = [Text(name, style="bold")]
        if show_rates:
            pricing = resolve_model_pricing(name)
            row_cells.append(
                Text(format_model_rate(pricing), style="dim")
                if pricing is not None
                else Text("—", style="dim")
            )
        row_cells.append(share_cell)
        if durations is not None:
            row_cells.append(Text(durations.get(name, "—"), style="dim"))
        if not show_rates:
            row_cells.append(Text(f"{u.turns:,}", style="dim"))
        row_cells.extend(
            (
                input_cell,
                Text(format_token_count(u.output_tokens)),
                format_cost_cell(details, u),
            )
        )
        table.add_row(*row_cells)
    return table


def layout_kpi_pills(pills: list[Text], *, max_width: int) -> list[Text]:
    """Pack atomic `Text` KPI pills into clean rows without splitting any single metric mid-value."""
    sep = "     "
    sep_len = len(sep)
    rows: list[Text] = []
    cur = Text(no_wrap=True)
    cur_width = 0
    for pill in pills:
        pill_w = display_cell_len(pill.plain)
        needed = pill_w if cur_width == 0 else cur_width + sep_len + pill_w
        if cur_width > 0 and needed > max_width:
            rows.append(cur)
            cur = Text(no_wrap=True)
            cur.append_text(pill)
            cur_width = pill_w
        else:
            if cur_width > 0:
                cur.append(sep)
                cur_width += sep_len
            cur.append_text(pill)
            cur_width += pill_w
    if cur_width > 0:
        rows.append(cur)
    return rows


def format_share_bar(
    *,
    numer: float,
    denom: float,
    max_numer: float,
    bar_color: str,
    bar_width: int = SHARE_BAR_WIDTH,
) -> Text:
    """Format an 80-step Unicode 1/8th sparkbar scaled to `max_numer` alongside total share `%`."""
    ratio = min(1.0, max(0.0, numer / denom)) if denom > 0 else 0.0
    rel = min(1.0, max(0.0, numer / max_numer)) if max_numer > 0 else 0.0
    eighths = max(1, round(rel * bar_width * 8)) if numer > 0 and max_numer > 0 else 0
    full_cells, rem_eighths = divmod(min(bar_width * 8, eighths), 8)
    partial_glyph = SHARE_BAR_EIGHTHS[rem_eighths] if rem_eighths and full_cells < bar_width else ""
    bar_glyphs = "█" * full_cells + partial_glyph
    pad_spaces = " " * max(0, bar_width - full_cells - (1 if partial_glyph else 0))

    pct = ratio * 100.0
    if pct <= 0.0:
        pct_label = "   0%"
    elif pct < 0.1:
        pct_label = "<0.1%"
    elif pct < 10.0:
        pct_label = f"{pct:4.1f}%"
    else:
        pct_label = f"{pct:4.0f}%"
    return Text.assemble(
        (bar_glyphs, bar_color),
        (f"{pad_spaces} {pct_label}", "dim"),
        no_wrap=True,
    )


def render_collapsible_members(
    details: ProgressDetails,
    summary: SessionUsageSummary,
) -> list[RenderableType]:
    """Render a clickable major-section toggle and optional per-agent token/cost table."""
    app = details.app
    header, expanded = details.collapsible_section_heading(
        app.tr("Members"),
        section_key="cost:by_member",
        subtitle=str(len(summary.members)),
        default_expanded=False,
    )
    if not expanded:
        return [header]

    tot = summary.total
    use_cost_share = tot.fully_priced and tot.cost_usd > 0.0
    ordered = sorted(
        summary.members,
        key=lambda m: (
            -(m.usage.cost_usd if use_cost_share else m.usage.total_tokens),
            m.workgroup,
            m.agent,
        ),
    )
    denom = tot.cost_usd if use_cost_share else float(max(1, tot.total_tokens))
    max_numer = max(
        (m.usage.cost_usd if use_cost_share else float(m.usage.total_tokens) for m in ordered),
        default=0.0,
    )
    bar_color = COLOR_GREEN if use_cost_share else COLOR_BLUE

    table = Table(
        expand=True,
        padding=(0, 2),
        border_style="dim",
        header_style="bold dim",
        pad_edge=False,
        box=None,
    )
    table.add_column(app.tr("Member"), ratio=2, no_wrap=True, overflow="ellipsis")
    table.add_column(app.tr("Role"), ratio=1, no_wrap=True, overflow="ellipsis")
    table.add_column(app.tr("Share"), width=17, no_wrap=True)
    table.add_column(app.tr("Model"), ratio=2, no_wrap=True, overflow="ellipsis")
    table.add_column(app.tr("Calls"), justify="right")
    table.add_column(app.tr("Total"), justify="right")
    table.add_column(app.tr("Est. cost"), justify="right")
    for member in ordered:
        u = member.usage
        numer = u.cost_usd if use_cost_share else float(u.total_tokens)
        wg_disp = localize_workgroup_name(member.workgroup, app.language)
        member_label = (
            f"{wg_disp} / {member.agent}"
            if app.language == "zh"
            else f"{member.workgroup}/{member.agent}"
        )
        model_text = ", ".join(member.models) or "—"
        if member.harness:
            model_text = f"{member.harness} · {model_text}" if model_text != "—" else member.harness
        table.add_row(
            Text(member_label, style=f"bold {COLOR_BLUE}"),
            Text(localize_role_noun(member.role, app.language)),
            format_share_bar(
                numer=numer,
                denom=denom,
                max_numer=max_numer,
                bar_color=bar_color,
            ),
            Text(model_text, style="dim"),
            Text(f"{u.turns:,}", style="dim"),
            Text(format_token_count(u.total_tokens)),
            format_cost_cell(details, u),
        )
    return [header, MaxWidthBlock(table, max_width=TABLE_MAX_WIDTH, indent="  ")]


def format_cost_cell(details: ProgressDetails, usage: TokenUsage) -> Text:
    """Format a USD cost cell (`$1.32`, `Unpriced`, or `—`) for usage breakdown tables."""
    if usage.has_cost:
        return Text(
            format_usd(usage.cost_usd, partial=usage.unpriced_tokens > 0),
            style=f"bold {COLOR_GREEN}",
        )
    if usage.unpriced_tokens > 0:
        return Text(details.app.tr("Unpriced"), style=COLOR_AMBER)
    return Text("—", style="dim")

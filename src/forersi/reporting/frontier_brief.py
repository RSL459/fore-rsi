# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Bounded Markdown index writer for `<session>/explorations/frontier_brief.md`."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path

from forersi.agent_runtimes.usage import (
    SessionUsageSummary,
    format_token_count,
    format_usd,
    normalize_harness_usage_map,
)
from forersi.utils.paths import write_private_text
from forersi.utils.text import contains_cjk
from forersi.workflow_runtimes.experiment_report import ExperimentMetricResult
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    EXPLORATION_RECORD_FILENAME,
    ExplorationItem,
    ExplorationItemStatus,
    ExplorationPool,
    collect_workspace_code_footprint,
    format_item_execution_efficiency,
    format_seconds,
    format_synthesis_cadence_summary,
    summarize_execution_efficiency,
)
from forersi.workflow_runtimes.knowledge_base import (
    KNOWLEDGE_KIND,
    META_KNOWLEDGE_KIND,
    KnowledgeBase,
)
from forersi.workflow_runtimes.metric_comparisons import FRONTIER_BRIEF_FILENAME
from forersi.workflow_runtimes.oversight_spend import resolve_effective_session_budget_and_usage
from forersi.workflow_runtimes.shared_docs import (
    PER_ITEM_WRAPPER_RE,
    SharedDocs,
    extract_untested_corpus_leads,
)
from forersi.workflow_runtimes.task_state import (
    CostBudgetRemaining,
    compute_cost_budget_remaining,
    resolve_exploration_cadence_policy,
)
from forersi.workflow_runtimes.workspace_provisioning import (
    is_imported_code_snapshot,
    is_populated_checkout_directory,
    is_screen_verified_lookahead,
    settled_trunk_exploration_ids,
)

from . import (
    BASELINE_ID,
    CatalogMetricEntry,
    ComparisonKey,
    compact_report_cell,
    comparison_key,
    compute_ancestors_map,
    format_catalog_external_anchor_clauses,
    format_catalog_metric_value,
    format_catalog_unbeaten_streak,
    parse_catalog_entries,
    resolve_catalog_leader_ids,
    resolve_parent_metric_anchors,
)
from .frontier_lineage import (
    MAX_FRONTIER_ACTIVE_ITEMS,
    MAX_FRONTIER_GRAPH_LINES,
    FrontierMetricSummary,
    format_mature_brief_metrics,
    is_foundation_milestone,
    is_stepping_stone_mature,
    rank_mature_frontier_nodes,
    render_frontier_lineage_graph,
    summarize_frontier_metrics,
    summarize_item_code_footprint,
)

__all__ = [
    "FRONTIER_BRIEF_FILENAME",
    "BriefBudgetProfile",
    "write_frontier_brief",
]

MAX_FRONTIER_BRIEF_BYTES = 65_536
MAX_FRONTIER_CATALOG_ITEMS = 24
MAX_FRONTIER_UNMERGED_LEAVES = 16
MAX_FRONTIER_REFERENCE_LEADERS = 12
MAX_FRONTIER_SYNTHESIS_ATTEMPTS = 16
MAX_FRONTIER_KNOWLEDGE_ENTRIES = 16
_MAX_FRONTIER_PROXY_CONDITIONS = 6


@dataclass(frozen=True, slots=True)
class BriefBudgetProfile:
    """Section sizing limits used to fit `frontier_brief.md` inside `MAX_FRONTIER_BRIEF_BYTES`."""

    catalog_limit: int
    graph_line_limit: int
    mature_desc_chars: int
    mature_metrics_chars: int
    active_limit: int
    active_desc_chars: int
    settled_note_chars: int
    include_synthesis: bool
    include_shared: bool
    kb_limit: int
    goal_max_chars: int | None = None


def write_frontier_brief(
    pool: ExplorationPool,
    goal: str,
    *,
    outcome: str | None = None,
    items: Sequence[ExplorationItem] | None = None,
    usage: SessionUsageSummary | None = None,
    knowledge_base: KnowledgeBase | None = None,
    selecting_focuses: Sequence[str] = (),
) -> Path:
    """Write a compact `<session>/explorations/frontier_brief.md` index without Matplotlib.

    Called by `write_task_report` and `BaseWorkflow.publish_frontier_brief` to publish an
    agent-oriented frontier snapshot inside `pool.directory` (`<session>/explorations/`) while
    keeping `<session>/shared/` scoped strictly to team-authored profile and runbook artifacts.

    Brief publication flow:
        resolve `items`, `ancestors_by_id`, & `summarize_frontier_metrics()`
            --> evaluate progressive `BriefBudgetProfile`s until `<= MAX_FRONTIER_BRIEF_BYTES`
            --> [overflow] trim cleanly at line boundary without dangling fenced ```text blocks
            --> write_private_text(`explorations/frontier_brief.md`)
    """
    directory = pool.directory.parent
    pool.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    brief_path = pool.directory / FRONTIER_BRIEF_FILENAME

    resolved_items = list(items) if items is not None else pool.list()
    is_zh = contains_cjk(goal)
    counts = Counter(item.status for item in resolved_items)
    active_count = sum(counts[st] for st in ACTIVE_EXPLORATION_STATUSES)
    budget_line = format_budget_brief_line(directory, pool=pool, usage=usage, is_zh=is_zh)
    exec_eff = summarize_execution_efficiency(resolved_items)
    exec_eff_line = (
        (
            f"实验启动与热复用：{exec_eff.format_summary(is_zh=True)}"
            if is_zh
            else f"Evaluation launch & reuse: {exec_eff.format_summary(is_zh=False)}"
        )
        if exec_eff.total_runs > 0
        else None
    )
    cadence_policy = resolve_exploration_cadence_policy(directory)
    cadence_policy_line = (
        f"探索与合流节律策略：{cadence_policy.format_summary(is_zh=True)}"
        if is_zh
        else f"Exploration cadence policy: {cadence_policy.format_summary(is_zh=False)}"
    )
    catalog_entries = parse_catalog_entries(pool.comparison_catalog())
    valid_leader_ids, reference_leader_ids = resolve_catalog_leader_ids(catalog_entries)
    catalog_leader_ids = valid_leader_ids | reference_leader_ids

    ancestors_by_id = compute_ancestors_map(resolved_items)
    metrics = summarize_frontier_metrics(resolved_items)
    mature_items = [
        item
        for item in resolved_items
        if item.status == "mature" and item.exploration_id is not None
    ]
    baseline_nodes = [item for item in mature_items if item.exploration_id == BASELINE_ID]
    mature_footprints: dict[str, tuple[int, str, int] | None] = {
        item.exploration_id: summarize_item_code_footprint(item)
        for item in mature_items
        if item.exploration_id is not None
    }
    selected_mature = [
        *baseline_nodes,
        *rank_mature_frontier_nodes(
            resolved_items,
            metrics=metrics,
            include_baseline=False,
            footprint_cache=mature_footprints,
        ),
    ]
    ranked_mature_ids = tuple(
        item.exploration_id for item in selected_mature if item.exploration_id is not None
    )

    active_items = [item for item in resolved_items if item.status in ACTIVE_EXPLORATION_STATUSES]
    items_by_id = {
        item.exploration_id: item for item in resolved_items if item.exploration_id is not None
    }
    imported_snapshot_ids = frozenset(
        eid
        for eid, item in items_by_id.items()
        if item.status == "retired" and is_imported_code_snapshot(pool, item)
    )
    trunk_ids = settled_trunk_exploration_ids(pool, items_by_id, leader_ids=set(catalog_leader_ids))
    lookahead_ids = frozenset(
        item.exploration_id
        for item in active_items
        if item.exploration_id is not None
        and is_screen_verified_lookahead(item.exploration_id, items_by_id, trunk_ids)
    )
    clean_focuses = [f.strip() for f in selecting_focuses if f and f.strip()]
    settled_items = [
        item
        for item in resolved_items
        if item.status in ("retired", "rejected") and item.exploration_id is not None
    ]
    resolved_kb = knowledge_base if knowledge_base is not None else KnowledgeBase(directory)
    synthesis_lines = render_synthesis_reference_lines(
        resolved_items,
        mature_items=mature_items,
        leader_ids=valid_leader_ids,
        reference_leader_ids=reference_leader_ids,
        ancestors_by_id=ancestors_by_id,
        pool=pool,
        is_zh=is_zh,
    )
    mechanism_lines = render_mechanism_and_corpus_lines(
        resolved_items,
        session_directory=directory,
        is_zh=is_zh,
    )
    shared_lines = render_shared_infrastructure_lines(directory, is_zh=is_zh)
    proxy_lines = _render_proxy_transfer_lines(
        resolved_items,
        items_by_id=items_by_id,
        is_zh=is_zh,
    )

    rendered_text = ""
    for profile in build_brief_budget_profiles():
        lines = render_brief_header_lines(
            goal,
            total_items=len(resolved_items),
            counts=counts,
            active_count=active_count,
            budget_line=budget_line,
            exec_eff_line=exec_eff_line,
            cadence_policy_line=cadence_policy_line,
            outcome=outcome,
            goal_max_chars=profile.goal_max_chars,
            is_zh=is_zh,
        )
        lines.extend(
            render_brief_catalog_lines(
                catalog_entries,
                limit=profile.catalog_limit,
                is_zh=is_zh,
            )
        )
        if proxy_lines and profile.include_synthesis:
            lines.extend(proxy_lines)
        lines.extend(
            render_frontier_lineage_graph(
                resolved_items,
                ancestors_by_id=ancestors_by_id,
                pareto_ids=metrics.pareto_ids,
                leader_ids=valid_leader_ids,
                reference_leader_ids=reference_leader_ids,
                imported_snapshot_ids=imported_snapshot_ids,
                ranked_mature_ids=ranked_mature_ids,
                is_zh=is_zh,
                max_tree_lines=profile.graph_line_limit,
            )
        )
        lines.extend(
            render_brief_mature_lines(
                selected_mature,
                pool=pool,
                directory=directory,
                metrics=metrics,
                footprints=mature_footprints,
                profile=profile,
                is_zh=is_zh,
            )
        )
        lines.extend(
            render_brief_active_lines(
                active_items,
                clean_focuses,
                lookahead_ids=lookahead_ids,
                directory=directory,
                profile=profile,
                is_zh=is_zh,
            )
        )
        lines.extend(
            render_brief_settled_lines(
                settled_items,
                pool=pool,
                directory=directory,
                valid_leader_ids=valid_leader_ids,
                catalog_leader_ids=catalog_leader_ids,
                imported_snapshot_ids=imported_snapshot_ids,
                profile=profile,
                is_zh=is_zh,
            )
        )
        if synthesis_lines and profile.include_synthesis:
            lines.extend(synthesis_lines)
        if mechanism_lines and profile.include_synthesis:
            lines.extend(mechanism_lines)
        if shared_lines:
            if profile.include_shared:
                lines.extend(shared_lines)
            else:
                lines.append(
                    "（共享工具与脚手架索引详见 `shared/`。）"
                    if is_zh
                    else "(Shared infrastructure index omitted to stay compact; inspect `shared/` directly.)"
                )
                lines.append("")
        lines.extend(
            render_knowledge_index_lines(
                resolved_kb,
                session_directory=directory,
                is_zh=is_zh,
                max_entries=profile.kb_limit,
            )
        )
        rendered_text = "\n".join(lines).rstrip() + "\n"
        if len(rendered_text.encode("utf-8")) <= MAX_FRONTIER_BRIEF_BYTES:
            break

    if len(rendered_text.encode("utf-8")) > MAX_FRONTIER_BRIEF_BYTES:
        rendered_text = trim_brief_to_byte_budget(
            rendered_text,
            is_zh=is_zh,
        )

    write_private_text(brief_path, rendered_text)
    return brief_path


# ---------------------------------------------------------------------------
# Progressive budget profiles and primary section formatters
# ---------------------------------------------------------------------------


def build_brief_budget_profiles() -> tuple[BriefBudgetProfile, ...]:
    """Return progressive per-line character tiers so full node histories fit inside `MAX_FRONTIER_BRIEF_BYTES`."""
    specs: tuple[
        tuple[int, int, int, int, int, int, int, bool, bool, int, int | None],
        ...,
    ] = (
        (
            MAX_FRONTIER_CATALOG_ITEMS,
            max(MAX_FRONTIER_GRAPH_LINES, 80),
            180,
            180,
            max(MAX_FRONTIER_ACTIVE_ITEMS, 16),
            150,
            180,
            True,
            True,
            MAX_FRONTIER_KNOWLEDGE_ENTRIES,
            None,
        ),
        (20, 48, 130, 130, 12, 110, 130, True, True, 8, None),
        (16, 32, 95, 100, 8, 90, 95, True, False, 4, None),
        (12, 20, 70, 80, 6, 70, 70, False, False, 0, 500),
        (8, 12, 55, 65, 4, 55, 55, False, False, 0, 300),
    )
    return tuple(BriefBudgetProfile(*row) for row in specs)


def trim_brief_to_byte_budget(
    rendered_text: str,
    *,
    is_zh: bool,
) -> str:
    """Trim an oversized brief cleanly on line boundaries without leaving open ```text fences."""
    footer = (
        "\n（完整记录详见 `report.md` 与 `explorations/lineage.sqlite3`。）\n"
        if is_zh
        else "\n(See `report.md` and `explorations/lineage.sqlite3` for full history.)\n"
    )

    footer_bytes = len(footer.encode("utf-8"))
    max_body_bytes = max(256, MAX_FRONTIER_BRIEF_BYTES - footer_bytes)
    trimmed_lines: list[str] = []
    used_bytes = 0
    for line in rendered_text.splitlines():
        line_bytes = len((line + "\n").encode("utf-8"))
        if used_bytes + line_bytes > max_body_bytes:
            break
        trimmed_lines.append(line)
        used_bytes += line_bytes
    if trimmed_lines.count("```text") > trimmed_lines.count("```"):
        while trimmed_lines and trimmed_lines[-1] != "```text":
            trimmed_lines.pop()
        if trimmed_lines and trimmed_lines[-1] == "```text":
            trimmed_lines.pop()
    result = "\n".join(trimmed_lines).rstrip() + footer
    if len(result.encode("utf-8")) > MAX_FRONTIER_BRIEF_BYTES:
        head_budget = max(0, MAX_FRONTIER_BRIEF_BYTES - footer_bytes)
        result = (
            result.encode("utf-8")[:head_budget].decode("utf-8", errors="ignore").rstrip() + footer
        )
    return result


def render_brief_header_lines(
    goal: str,
    *,
    total_items: int,
    counts: Counter[ExplorationItemStatus],
    active_count: int,
    budget_line: str | None,
    exec_eff_line: str | None = None,
    cadence_policy_line: str | None = None,
    outcome: str | None,
    goal_max_chars: int | None,
    is_zh: bool,
) -> list[str]:
    """Render localized title, goal, pool status counts, directory conventions, and budget line."""
    goal_text = (
        compact_report_cell(goal.strip(), max_chars=goal_max_chars)
        if goal_max_chars is not None
        else goal.strip()
    )
    title = "# 会话前沿简报" if is_zh else "# Session Frontier Brief"
    goal_line = f"目标：{goal_text}" if is_zh else f"Goal: {goal_text}"
    summary_line = (
        f"探索池汇总：共 {total_items} 个节点（成熟 {counts['mature']}、在途 {active_count}、"
        f"未采纳 {counts['retired']}、已驳回 {counts['rejected']}）"
        if is_zh
        else f"Pool summary: {total_items} total ({counts['mature']} mature, {active_count} active, "
        f"{counts['retired']} retired, {counts['rejected']} rejected)"
    )
    layout_line = (
        "目录约定：节点记录 `explorations/<id>-<slug>/record.md`、节点代码目录 `workspaces/<id>-<slug>/`、"
        "共享脚手架 `shared/`、分类知识库 `knowledge_base/`（直接用文件工具或 `git diff` 按需读取）。"
        if is_zh
        else "Directory layout: node records `explorations/<id>-<slug>/record.md`, node checkouts "
        "`workspaces/<id>-<slug>/`, shared tools `shared/`, knowledge base `knowledge_base/` "
        "(inspect directly via file tools or `git diff`)."
    )
    lines = [title, "", goal_line, summary_line, layout_line]
    if budget_line:
        lines.append(budget_line)
    if exec_eff_line:
        lines.append(exec_eff_line)
    if cadence_policy_line:
        lines.append(cadence_policy_line)
    if outcome:
        prefix = "当前状态：" if is_zh else "Outcome: "
        lines.append(f"{prefix}{compact_report_cell(outcome, max_chars=180)}")
    lines.append("")
    return lines


def render_brief_catalog_lines(
    catalog_entries: Sequence[CatalogMetricEntry],
    *,
    limit: int,
    is_zh: bool,
) -> list[str]:
    """Render canonical `#0` baseline vs strongest-node catalog lines."""
    if not catalog_entries:
        return []
    lines = ["## 核心指标进展" if is_zh else "## Metric Progress", ""]
    open_p, close_p = ("（", "）") if is_zh else (" (", ")")
    comma_sep = "，" if is_zh else ", "
    shown_catalog = catalog_entries[:limit]
    for entry in shown_catalog:
        unit = entry.unit
        streak = format_catalog_unbeaten_streak(
            entry.settled_since_best,
            entry.mature_since_best,
            is_zh=is_zh,
            style="brief",
        )
        base_val_unit = (
            f"{format_catalog_metric_value(entry.baseline_value)} {unit}".strip()
            if entry.baseline_value is not None
            else ""
        )
        if entry.baseline_value is not None:
            base_note = f"{base_val_unit}{open_p}{entry.baseline_source}{close_p}"
        elif entry.baseline_settled:
            base_note = "#0 未测此项" if is_zh else "not measured on #0"
        else:
            base_note = "待 #0 实验" if is_zh else "pending #0"
        ref_clause = ""
        if entry.best_reference_value is not None and entry.best_reference_source is not None:
            ref_val = f"{format_catalog_metric_value(entry.best_reference_value)} {unit}".strip()
            ref_delta = (
                (
                    f"，较基线 {entry.best_reference_vs_baseline}"
                    if is_zh
                    else f", {entry.best_reference_vs_baseline} vs baseline"
                )
                if entry.best_reference_vs_baseline
                else ""
            )
            ref_prefix = "；另有快筛待全量转正 " if is_zh else "; unverified reference "
            ref_clause = (
                f"{ref_prefix}{ref_val}{open_p}{entry.best_reference_source}{ref_delta}{close_p}"
            )
        if entry.best_value is not None and entry.best_source is not None:
            best_val = f"{format_catalog_metric_value(entry.best_value)} {unit}".strip()
            delta_clause = (
                (
                    f"，较基线 {entry.best_vs_baseline}"
                    if is_zh
                    else f", {entry.best_vs_baseline} vs baseline"
                )
                if entry.best_vs_baseline
                else ""
            )
            streak_clause = f"{comma_sep}{streak}" if streak else ""
            best_note = (
                f"{best_val}{open_p}{entry.best_source}{delta_clause}{streak_clause}{close_p}"
                + ref_clause
            )
        else:
            best_note = ("暂无有效实验结果" if is_zh else "no valid run yet") + ref_clause

        ext_clauses = format_catalog_external_anchor_clauses(entry, is_zh=is_zh)
        ext_suffix = f" | {' | '.join(ext_clauses)}" if ext_clauses else ""
        if is_zh:
            dir_note = "越高越好" if entry.direction == "higher" else "越低越好"
            lines.append(
                f"- `{entry.condition} / {entry.metric}`（{unit}，{dir_note}）："
                f"初始基线 {base_note} | 当前最强 {best_note}{ext_suffix}"
            )
        else:
            lines.append(
                f"- `{entry.condition} / {entry.metric}` ({unit}, {entry.direction} is better): "
                f"Baseline {base_note} | Strongest {best_note}{ext_suffix}"
            )
    if len(catalog_entries) > len(shown_catalog):
        omitted_metrics = len(catalog_entries) - len(shown_catalog)
        lines.append(
            f"- （其余 {omitted_metrics} 项指标已折叠，完整结果详见 `report.md` 与 `explorations/lineage.sqlite3`。）"
            if is_zh
            else f"- ({omitted_metrics} more metrics omitted; see `report.md` and `explorations/lineage.sqlite3`.)"
        )
    lines.append("")
    return lines


def _resolve_baseline_anchor(
    measurement: ExperimentMetricResult,
    key: ComparisonKey,
    baseline_values: Mapping[ComparisonKey, float],
) -> float | None:
    """Return `#0`'s numeric value for `key`, preferring same-run `#0` controls over stored `#0` rows."""
    for parent in measurement.parents:
        if parent.exploration_id == BASELINE_ID:
            return float(parent.value)
    return baseline_values.get(key)


def _compare_metric_group_to_anchor(
    item: ExplorationItem,
    measurements_by_key: Mapping[ComparisonKey, ExperimentMetricResult],
    *,
    items_by_id: Mapping[str, ExplorationItem],
    baseline_values: Mapping[ComparisonKey, float],
    is_reference: bool,
) -> str | None:
    """Classify a node's measured group as `'improved'`, `'regressed'`, or `'flat'` vs strongest parent/`#0`."""
    any_improved = False
    any_regressed = False
    any_compared = False
    for key, measurement in measurements_by_key.items():
        if measurement.value is None:
            continue
        parent_summary = resolve_parent_metric_anchors(
            item,
            key,
            items_by_id,
            same_run_controls=measurement.parents,
            allow_reference=is_reference,
            candidate_is_reference=is_reference,
        )
        anchor = (
            parent_summary.strongest_parent.value
            if parent_summary.strongest_parent is not None
            else _resolve_baseline_anchor(measurement, key, baseline_values)
        )
        if anchor is None:
            continue
        any_compared = True
        delta = (
            float(measurement.value) - anchor
            if key[3] == "higher"
            else anchor - float(measurement.value)
        )
        tol = max(1e-12, abs(anchor) * 1e-9)
        if delta > tol:
            any_improved = True
        elif delta < -tol:
            any_regressed = True
    if not any_compared:
        return None
    if any_regressed:
        return "regressed"
    if any_improved:
        return "improved"
    return "flat"


def _render_proxy_transfer_lines(
    items: Sequence[ExplorationItem],
    *,
    items_by_id: Mapping[str, ExplorationItem],
    is_zh: bool,
) -> list[str]:
    """Summarize factual `reference` proxy-condition reuse counts and paired `valid` transfer outcomes."""
    baseline_item = items_by_id.get(BASELINE_ID)
    baseline_values: dict[ComparisonKey, float] = {}
    if baseline_item is not None:
        for stage in baseline_item.prior_stage_evaluations:
            for m in stage.measurements:
                if m.status in ("valid", "reference") and m.value is not None:
                    baseline_values[comparison_key(m)] = float(m.value)
        for m in baseline_item.measurements:
            if m.status in ("valid", "reference") and m.value is not None:
                baseline_values[comparison_key(m)] = float(m.value)

    nodes_by_cond: dict[str, set[str]] = defaultdict(set)
    runs_by_cond: Counter[str] = Counter()
    transfer_by_cond: dict[str, Counter[str]] = defaultdict(Counter)

    for item in items:
        eid = item.exploration_id
        if not eid or eid == BASELINE_ID:
            continue
        stage_groups = [
            *(stage.measurements for stage in item.prior_stage_evaluations),
            item.measurements,
        ]
        ref_by_cond: dict[str, dict[ComparisonKey, ExperimentMetricResult]] = defaultdict(dict)
        valid_by_key: dict[ComparisonKey, ExperimentMetricResult] = {}
        for group in stage_groups:
            seen_conds_in_stage: set[str] = set()
            for m in group:
                if m.value is None:
                    continue
                key = comparison_key(m)
                if m.status == "reference":
                    ref_by_cond[m.condition][key] = m
                    seen_conds_in_stage.add(m.condition)
                elif m.status == "valid":
                    valid_by_key[key] = m
            for cond in seen_conds_in_stage:
                nodes_by_cond[cond].add(eid)
                runs_by_cond[cond] += 1

        if not ref_by_cond or not valid_by_key:
            continue
        valid_verdict = _compare_metric_group_to_anchor(
            item,
            valid_by_key,
            items_by_id=items_by_id,
            baseline_values=baseline_values,
            is_reference=False,
        )
        if valid_verdict is None:
            continue
        for cond, cond_refs in ref_by_cond.items():
            ref_verdict = _compare_metric_group_to_anchor(
                item,
                cond_refs,
                items_by_id=items_by_id,
                baseline_values=baseline_values,
                is_reference=True,
            )
            if ref_verdict == "improved":
                transfer_by_cond[cond][valid_verdict] += 1

    if not nodes_by_cond:
        return []

    ranked_conds = sorted(
        nodes_by_cond,
        key=lambda cond: (-len(nodes_by_cond[cond]), -runs_by_cond[cond], cond),
    )[:_MAX_FRONTIER_PROXY_CONDITIONS]
    lines = [
        "## 代理评估复用与全量转正对照" if is_zh else "## Proxy Evaluation Reuse & Transfer",
        "",
    ]
    for cond in ranked_conds:
        n_nodes = len(nodes_by_cond[cond])
        n_runs = runs_by_cond[cond]
        counts = transfer_by_cond.get(cond)
        total_paired = sum(counts.values()) if counts else 0
        if is_zh:
            run_clause = f"（{n_runs} 次）" if n_runs > n_nodes else ""
            if total_paired > 0 and counts is not None:
                transfer_clause = (
                    f"；代理涨分后转 `valid` {total_paired} 个 -> "
                    f"{counts['improved']} 涨、{counts['flat']} 平、{counts['regressed']} 跌"
                )
            else:
                transfer_clause = "；尚无代理涨分后的 `valid` 转正对照"
            lines.append(f"- `{cond}`：已评估 {n_nodes} 个节点{run_clause}{transfer_clause}")
        else:
            run_clause = f" ({n_runs} runs)" if n_runs > n_nodes else ""
            if total_paired > 0 and counts is not None:
                transfer_clause = (
                    f"; after proxy gains, {total_paired} ran `valid` -> "
                    f"{counts['improved']} improved, {counts['flat']} flat, {counts['regressed']} regressed"
                )
            else:
                transfer_clause = "; no paired `valid` check after proxy gains yet"
            lines.append(f"- `{cond}`: {n_nodes} node(s) evaluated{run_clause}{transfer_clause}")
    lines.append("")
    return lines


def render_brief_mature_lines(
    selected_mature: Sequence[ExplorationItem],
    *,
    pool: ExplorationPool,
    directory: Path,
    metrics: FrontierMetricSummary,
    footprints: dict[str, tuple[int, str, int] | None],
    profile: BriefBudgetProfile,
    is_zh: bool,
) -> list[str]:
    """Render all ranked `Mature Nodes` bullets without sliding-window truncation."""
    if not selected_mature:
        return []
    heading = (
        f"## 成熟节点（全量 {len(selected_mature)} 个）"
        if is_zh
        else f"## Mature Nodes ({len(selected_mature)} total)"
    )
    return [
        heading,
        "",
        *(
            format_mature_node_bullet(
                item,
                pool=pool,
                directory=directory,
                metrics=metrics,
                footprints=footprints,
                max_metrics_chars=profile.mature_metrics_chars,
                max_desc_chars=profile.mature_desc_chars,
                is_zh=is_zh,
            )
            for item in selected_mature
        ),
        "",
    ]


def render_brief_active_lines(
    active_items: Sequence[ExplorationItem],
    clean_focuses: Sequence[str],
    *,
    lookahead_ids: frozenset[str],
    directory: Path,
    profile: BriefBudgetProfile,
    is_zh: bool,
) -> list[str]:
    """Render `Live In-Flight Branches` and active direction-selection focuses."""
    if not active_items and not clean_focuses:
        return []
    lines = ["## 在途活跃分支" if is_zh else "## Live In-Flight Branches", ""]
    shown_active = active_items[-profile.active_limit :] if profile.active_limit > 0 else ()
    for item in shown_active:
        eid = item.exploration_id or ""
        parent_lbl = format_parent_clause(item.parent_exploration_ids, is_zh=is_zh)
        owner = item.explorer_name or item.workgroup_name or "unassigned"
        lookahead_note = ""
        if item.prior_stage_evaluations and is_populated_checkout_directory(
            item.code_workspace_path
        ):
            assert item.code_workspace_path is not None
            latest_stage = item.prior_stage_evaluations[-1]
            measured_stage_vals = [
                f"{m.condition}/{m.metric}={m.value:g} {m.unit}".strip()
                for m in latest_stage.measurements
                if m.value is not None
            ]
            stage_vals = "; ".join(measured_stage_vals[:3])
            rel_ws = relative_posix_path(Path(item.code_workspace_path), directory)
            if eid in lookahead_ids:
                lookahead_lbl = (
                    f"阶段{latest_stage.stage}已筛查可前瞻分支"
                    if is_zh
                    else f"lookahead stage {latest_stage.stage}"
                )
                val_clause = f": {stage_vals}" if stage_vals else ""
                lookahead_note = f" [{lookahead_lbl}{val_clause} | code: `{rel_ws}`]"
            elif stage_vals:
                stage_lbl = f"阶段{latest_stage.stage}" if is_zh else f"stage {latest_stage.stage}"
                lookahead_note = f" [{stage_lbl}: {stage_vals}]"
        lines.append(
            f"- `#{eid}` {item.name} (`{item.status}`, {owner}, {parent_lbl}){lookahead_note}: "
            f"{compact_report_cell(item.description, max_chars=profile.active_desc_chars)}"
        )
    if len(active_items) > len(shown_active):
        omitted_active = len(active_items) - len(shown_active)
        lines.append(
            f"- （其余 {omitted_active} 个在途分支详见 `explorations/lineage.sqlite3`。）"
            if is_zh
            else f"- ({omitted_active} earlier active branches omitted; see `explorations/lineage.sqlite3`.)"
        )
    focus_tag = "选方向调研中" if is_zh else "selecting direction"
    for focus_entry in clean_focuses[:6]:
        lines.append(f"- [{focus_tag}] {compact_report_cell(focus_entry, max_chars=160)}")
    lines.append("")
    return lines


def render_brief_settled_lines(
    settled_items: Sequence[ExplorationItem],
    *,
    pool: ExplorationPool,
    directory: Path,
    valid_leader_ids: frozenset[str],
    catalog_leader_ids: frozenset[str],
    imported_snapshot_ids: frozenset[str],
    profile: BriefBudgetProfile,
    is_zh: bool,
) -> list[str]:
    """Render full `Retired & Rejected History` with `record.md` and `code`/`patch` entry points."""
    if not settled_items:
        return []

    lines = [
        (
            f"## 结项与驳回历史（全量 {len(settled_items)} 个）"
            if is_zh
            else f"## Retired & Rejected History ({len(settled_items)} total)"
        ),
        "",
    ]
    for item in reversed(settled_items):
        eid = item.exploration_id or ""
        parent_lbl = format_parent_clause(item.parent_exploration_ids, is_zh=is_zh)
        rel_rec = format_relative_record_path(pool, directory, eid, item.name)
        code_hint = format_workspace_or_patch_hint(pool, directory, item)
        if eid in catalog_leader_ids:
            leader_tag = (
                ("单项最强纪录" if is_zh else "metric leader")
                if eid in valid_leader_ids
                else ("快筛领先待转正" if is_zh else "reference leader (needs valid)")
            )
            leader_badge = f" [{leader_tag} | record: `{rel_rec}`{code_hint}]"
        elif eid in imported_snapshot_ids:
            snap_tag = (
                f"导入只读快照 ({item.reused_from})"
                if is_zh
                else f"imported snapshot ({item.reused_from})"
            )
            leader_badge = f" [{snap_tag} | record: `{rel_rec}`{code_hint}]"
        elif item.status == "retired" and not item.measurements and item.checker_name is None:
            unverified_tag = "未复核单方退役" if is_zh else "unverified self-retirement"
            leader_badge = f" [{unverified_tag} | record: `{rel_rec}`{code_hint}]"
        else:
            leader_badge = f" [record: `{rel_rec}`{code_hint}]"
        note = _format_settled_node_summary(item)
        reusable_clause = _format_reusable_clause(
            item.reusable_contributions,
            max_chars=profile.settled_note_chars,
            is_zh=is_zh,
        )
        lines.append(
            f"- `#{eid}` {item.name} (`{item.status}`, {parent_lbl}){leader_badge}: "
            f"{compact_report_cell(note, max_chars=profile.settled_note_chars)}{reusable_clause}"
        )
    lines.append("")
    return lines


def format_mature_node_bullet(
    item: ExplorationItem,
    *,
    pool: ExplorationPool,
    directory: Path,
    metrics: FrontierMetricSummary,
    footprints: dict[str, tuple[int, str, int] | None],
    max_metrics_chars: int,
    max_desc_chars: int,
    is_zh: bool,
) -> str:
    """Format one ranked `mature` bullet with badges, metrics, reusable assets, record path, and LOC footprint."""
    eid = item.exploration_id or ""
    parent_lbl = format_parent_clause(item.parent_exploration_ids, is_zh=is_zh)
    badges: list[str] = []
    if eid in metrics.pareto_ids:
        badges.append("Pareto")
    if item.adopted_conditions:
        badges.append(
            f"已采纳: {', '.join(item.adopted_conditions)}"
            if is_zh
            else f"adopted: {', '.join(item.adopted_conditions)}"
        )
    elif is_foundation_milestone(item):
        badges.append("里程碑" if is_zh else "milestone")
    elif is_stepping_stone_mature(item):
        badges.append("垫脚石: adopted=[]" if is_zh else "stepping-stone: adopted=[]")
    if eff_tag := format_item_execution_efficiency(item, is_zh=is_zh):
        badges.append(eff_tag)
    badge_str = f" [{' | '.join(badges)}]" if badges else ""
    metrics_text = format_mature_brief_metrics(eid, item=item, metrics=metrics, is_zh=is_zh)
    brief_desc = compact_report_cell(
        item.analysis_summary or item.description,
        max_chars=max_desc_chars,
    )
    reusable_clause = _format_reusable_clause(
        item.reusable_contributions,
        max_chars=max_desc_chars,
        is_zh=is_zh,
    )
    rel_record = format_relative_record_path(pool, directory, eid, item.name)
    ws_label = format_workspace_or_patch_hint(
        pool,
        directory,
        item,
        footprint=footprints.get(eid),
    )
    return (
        f"- `#{eid}` {item.name} ({parent_lbl}){badge_str}: "
        f"{compact_report_cell(metrics_text, max_chars=max_metrics_chars)}; {brief_desc}{reusable_clause} "
        f"[record: `{rel_record}`{ws_label}]"
    )


def _format_settled_node_summary(item: ExplorationItem) -> str:
    """Prioritize `branch_stop_reason` over unaccepted `analysis_summary` on settled `retired`/`rejected` nodes."""
    causal_note = (item.branch_stop_reason or item.analysis_summary or "").strip()
    exp_note = (item.experiment_summary or "").strip()
    if causal_note:
        if exp_note and exp_note not in causal_note and len(exp_note) <= 96:
            return f"{causal_note} ({exp_note})"
        return causal_note
    return exp_note or item.description


def _format_reusable_clause(
    reusable_contributions: Sequence[str],
    *,
    max_chars: int,
    is_zh: bool,
) -> str:
    """Format ` | reusable: ...` / ` | 可复用: ...` when a node recorded reusable assets."""
    cleaned = [entry.strip() for entry in reusable_contributions if entry and entry.strip()]
    if not cleaned:
        return ""
    prefix = "可复用: " if is_zh else "reusable: "
    joined = "; ".join(cleaned)
    return f" | {compact_report_cell(f'{prefix}{joined}', max_chars=max(48, max_chars))}"


def format_parent_clause(parent_ids: Sequence[str], *, is_zh: bool) -> str:
    """Format localized `parents: #0, #1` or `root` attribution for brief bullets."""
    parents = ", ".join(f"#{pid}" for pid in parent_ids) or ("根节点" if is_zh else "root")
    return f"{'父节点' if is_zh else 'parents'}: {parents}"


def format_relative_record_path(
    pool: ExplorationPool,
    session_directory: Path,
    exploration_id: str,
    name: str,
) -> str:
    """Return relative POSIX path to `<session>/explorations/<id>-<slug>/record.md`."""
    return (
        pool.item_directory(exploration_id, name).relative_to(session_directory)
        / EXPLORATION_RECORD_FILENAME
    ).as_posix()


def format_workspace_or_patch_hint(
    pool: ExplorationPool,
    session_directory: Path,
    item: ExplorationItem,
    *,
    footprint: tuple[int, str, int] | None = None,
) -> str:
    """Format ` | code: ...` (with optional LOC clause) or ` | patch: ...` for `item`."""
    eid = item.exploration_id or ""
    if is_populated_checkout_directory(item.code_workspace_path):
        assert item.code_workspace_path is not None
        rel_ws = relative_posix_path(Path(item.code_workspace_path), session_directory)
        if footprint is not None:
            tot_l, max_f, max_l = footprint
            max_clause = f", max: `{max_f}` {max_l}L" if max_f else ""
            return f" | code: `{rel_ws}` | LOC: {tot_l}L{max_clause}"
        return f" | code: `{rel_ws}`"
    patch_path = pool.item_directory(eid, item.name) / "workspace.patch"
    if patch_path.is_file():
        return f" | patch: `{relative_posix_path(patch_path, session_directory)}`"
    return ""


def relative_posix_path(path: Path, base_directory: Path) -> str:
    """Return `path` relative to `base_directory` as POSIX text when nested, else full POSIX path."""
    return (
        path.relative_to(base_directory).as_posix()
        if path.is_relative_to(base_directory)
        else path.as_posix()
    )


# ---------------------------------------------------------------------------
# Budget status, synthesis guidance, mechanism families, shared & KB indices
# ---------------------------------------------------------------------------


def format_budget_brief_line(
    session_directory: Path,
    *,
    pool: ExplorationPool,
    usage: SessionUsageSummary | None,
    is_zh: bool,
) -> str | None:
    """Format remaining time, token, USD, and per-harness budgets concisely when configured."""
    eff_budget = resolve_effective_session_budget_and_usage(
        session_directory,
        own_usage=usage,
    )
    budgets = eff_budget.budgets
    if budgets is None or not budgets.has_any:
        return None
    effective_usage = eff_budget.combined_usage
    elapsed_seconds = (
        eff_budget.effective_elapsed_seconds
        if eff_budget.effective_elapsed_seconds > 0.0
        else (pool.sample_elapsed_seconds() or 0.0)
    )
    total_usage = effective_usage.total
    partial_cost = bool(effective_usage.unpriced_models) or total_usage.unpriced_tokens > 0
    clauses: list[str] = []
    if budgets.time_budget is not None:
        remaining_seconds = max(0, round(budgets.time_budget - elapsed_seconds))
        clauses.append(
            f"时长剩余 {format_seconds(remaining_seconds)} / {format_seconds(round(budgets.time_budget))}"
            if is_zh
            else f"time remaining {format_seconds(remaining_seconds)} / {format_seconds(round(budgets.time_budget))}"
        )
    clauses.extend(
        format_token_and_cost_budget_clauses(
            budgets.token_budget,
            budgets.cost_budget,
            used_tokens=total_usage.total_tokens if total_usage is not None else 0,
            used_cost_usd=total_usage.cost_usd if total_usage is not None else 0.0,
            has_cost=total_usage is not None and total_usage.has_cost,
            partial_cost=partial_cost,
            is_zh=is_zh,
        )
    )
    by_harness = normalize_harness_usage_map(effective_usage.by_harness)
    for harness_key, spec in budgets.harness_budgets.items():
        harness_usage = by_harness.get(harness_key)
        harness_parts = format_token_and_cost_budget_clauses(
            spec.token_budget,
            spec.cost_budget,
            used_tokens=harness_usage.total_tokens if harness_usage is not None else 0,
            used_cost_usd=harness_usage.cost_usd if harness_usage is not None else 0.0,
            has_cost=harness_usage is not None and harness_usage.has_cost,
            partial_cost=harness_usage is not None and harness_usage.unpriced_tokens > 0,
            is_zh=is_zh,
        )
        if harness_parts:
            separator = "、" if is_zh else ", "
            clauses.append(f"{harness_key}: {separator.join(harness_parts)}")
    if not clauses:
        return None
    return ("预算余量：" if is_zh else "Budget status: ") + " | ".join(clauses)


def format_token_and_cost_budget_clauses(
    token_budget: int | None,
    cost_budget: float | None,
    *,
    used_tokens: int,
    used_cost_usd: float,
    has_cost: bool,
    partial_cost: bool,
    is_zh: bool,
) -> list[str]:
    """Format token and USD cost budget remaining clauses for whole-task or per-harness specs."""
    parts: list[str] = []
    if token_budget is not None:
        remaining_tokens = max(0, token_budget - used_tokens)
        parts.append(
            f"Token 剩余 {format_token_count(remaining_tokens)} / {format_token_count(token_budget)}"
            if is_zh
            else f"tokens remaining {format_token_count(remaining_tokens)} / {format_token_count(token_budget)}"
        )
    if cost_budget is not None:
        parts.append(
            format_cost_budget_clause(
                compute_cost_budget_remaining(
                    cost_budget,
                    used_tokens=used_tokens,
                    used_cost_usd=used_cost_usd,
                    has_cost=has_cost,
                    partial_cost=partial_cost,
                ),
                is_zh=is_zh,
            )
        )
    return parts


def format_cost_budget_clause(cost_status: CostBudgetRemaining, *, is_zh: bool) -> str:
    """Format one whole-task or per-harness USD cost budget clause with honest unpriced bounds."""
    budget_label = format_usd(cost_status.budget_usd)
    if cost_status.remaining_usd is not None:
        remaining_label = format_usd(cost_status.remaining_usd)
        remaining_text = f"<={remaining_label}" if cost_status.partial else remaining_label
        return (
            f"费用剩余 {remaining_text} / {budget_label}"
            if is_zh
            else f"cost remaining {remaining_text} / {budget_label}"
        )
    return f"费用上限 {budget_label}" if is_zh else f"cost budget {budget_label}"


def render_synthesis_reference_lines(
    resolved_items: Sequence[ExplorationItem],
    *,
    mature_items: Sequence[ExplorationItem],
    leader_ids: AbstractSet[str] = frozenset(),
    reference_leader_ids: AbstractSet[str] = frozenset(),
    ancestors_by_id: dict[str, frozenset[str]],
    pool: ExplorationPool | None = None,
    is_zh: bool,
) -> list[str]:
    """Render advisory unmerged `mature` leaves and prior multi-parent synthesis outcomes."""
    mature_ancestors: set[str] = set()
    for item in mature_items:
        if item.exploration_id is None:
            continue
        for aid in ancestors_by_id.get(item.exploration_id, ()):
            if aid != BASELINE_ID:
                mature_ancestors.add(aid)

    unmerged_leaves = [
        item
        for item in resolved_items
        if item.exploration_id is not None
        and item.exploration_id != BASELINE_ID
        and item.exploration_id not in mature_ancestors
        and (
            item.status == "mature"
            or (item.status == "retired" and item.exploration_id in leader_ids)
        )
    ]
    unpromoted_ref_leaders = [
        item
        for item in resolved_items
        if item.exploration_id is not None
        and item.exploration_id != BASELINE_ID
        and item.exploration_id not in mature_ancestors
        and item.status == "retired"
        and item.exploration_id in reference_leader_ids
    ]
    synthesis_attempts = [
        item
        for item in resolved_items
        if item.exploration_id is not None
        and item.status != "rejected"
        and len(item.parent_exploration_ids) >= 2
    ]
    if len(unmerged_leaves) < 2 and not unpromoted_ref_leaders and not synthesis_attempts:
        return []

    def leaf_source_tag(leaf: ExplorationItem) -> str:
        parts: list[str] = []
        if is_foundation_milestone(leaf):
            parts.append("里程碑" if is_zh else "milestone")
        elif is_stepping_stone_mature(leaf):
            parts.append("垫脚石" if is_zh else "stepping-stone")
        if is_populated_checkout_directory(leaf.code_workspace_path):
            parts.append("代码可用" if is_zh else "live checkout")
        elif pool is not None and leaf.exploration_id is not None:
            from forersi.workflow_runtimes.git_lineage import resolve_node_snapshot_ref

            if resolve_node_snapshot_ref(pool, leaf.exploration_id) is not None:
                parts.append("Git 快照可重建" if is_zh else "git snapshot")
            else:
                patch_path = pool.item_directory(leaf.exploration_id, leaf.name) / "workspace.patch"
                if patch_path.is_file():
                    parts.append("仅补丁" if is_zh else "patch only")
                elif not is_foundation_milestone(leaf):
                    parts.append("无独立代码" if is_zh else "no checkout")
        return f", {', '.join(parts)}" if parts else ""

    out: list[str] = ["## 合流参考" if is_zh else "## Synthesis Reference", ""]
    if pool is not None:
        cadence_policy = resolve_exploration_cadence_policy(pool.directory.parent)
        cadence_line = format_synthesis_cadence_summary(
            resolved_items,
            max_inflight_merges=cadence_policy.max_inflight_syntheses,
            min_non_merge_spacing=cadence_policy.min_non_merge_nodes_between_syntheses,
        )
        out.append(
            f"- 当前合流节律策略：{cadence_policy.format_summary(is_zh=True)}（{cadence_line}）。"
            if is_zh
            else f"- Active synthesis cadence: {cadence_line}."
        )
    if len(unmerged_leaves) >= 2:
        shown_leaves = unmerged_leaves[-MAX_FRONTIER_UNMERGED_LEAVES:]
        leaf_tags = ", ".join(
            f"`#{it.exploration_id}` ({it.name}{leaf_source_tag(it)})" for it in shown_leaves
        )
        if len(unmerged_leaves) > len(shown_leaves):
            extra_leaves = len(unmerged_leaves) - len(shown_leaves)
            leaf_tags += f" 等另 {extra_leaves} 个分支" if is_zh else f" (+{extra_leaves} more)"
        if is_zh:
            out.append(
                f"- 尚未合流的独立成熟分支：{leaf_tags}。若机制互补且便于集成可考虑合流（将选定的开发起点排在 `parent_exploration_ids` 第一位）；若路线互斥或不便合并无需强求。"
            )
        else:
            out.append(
                f"- Independent unmerged mature branches: {leaf_tags}. Consider synthesizing when "
                "complementary and clean to integrate (place the chosen starting checkout base first "
                "in `parent_exploration_ids`); skip when mutually exclusive or awkward to merge."
            )
    if unpromoted_ref_leaders:
        shown_refs = unpromoted_ref_leaders[-MAX_FRONTIER_REFERENCE_LEADERS:]
        ref_tags = ", ".join(f"`#{it.exploration_id}` ({it.name})" for it in shown_refs)
        if len(unpromoted_ref_leaders) > len(shown_refs):
            extra_refs = len(unpromoted_ref_leaders) - len(shown_refs)
            ref_tags += f" 等另 {extra_refs} 个" if is_zh else f" (+{extra_refs} more)"
        if is_zh:
            out.append(
                f"- 快筛/单工况领先但尚未完成全量 `valid` 转正的分支：{ref_tags}。代码目录已保留，可直接派生修复兄弟工况并跑完整 `valid` 评测晋级 `mature`。"
            )
        else:
            out.append(
                f"- Unverified reference leaders awaiting full `valid` promotion: {ref_tags}. "
                "Checkouts are retained so branches can fork, repair sibling conditions, and run full `valid` evaluation into `mature`."
            )
    if synthesis_attempts:
        out.append(
            "- 已记录的多父合流尝试（首位为主父起点；含无净提升结案的组合，避免重复重测同一父集）："
            if is_zh
            else "- Recorded multi-parent synthesis attempts (first parent = primary base; including retired no-gain sets; avoid re-testing identical parent sets):"
        )
        for item in synthesis_attempts[-MAX_FRONTIER_SYNTHESIS_ATTEMPTS:]:
            eid = item.exploration_id or ""
            dedup_parents = list(dict.fromkeys(item.parent_exploration_ids))
            primary = dedup_parents[0]
            parents = " ".join(f"#{p}" for p in dedup_parents)
            fallback_tag = ""
            if item.provisioned_from_parent_id and item.provisioned_from_parent_id != primary:
                fallback_tag = (
                    f", 实际起点 #{item.provisioned_from_parent_id}"
                    if is_zh
                    else f", actual base #{item.provisioned_from_parent_id}"
                )
            note = _format_settled_node_summary(item)
            out.append(
                f"  - `#{eid}` ({parents}, `{item.status}`{fallback_tag}): {compact_report_cell(note, max_chars=140)}"
            )
    out.append("")
    return out


def render_mechanism_and_corpus_lines(
    resolved_items: Sequence[ExplorationItem],
    *,
    session_directory: Path,
    is_zh: bool,
) -> list[str]:
    """Summarize mechanism-family node distribution and untested external leads from `research_corpus.md`."""
    family_buckets: dict[str, list[ExplorationItem]] = {}
    tested_refs: list[str] = []
    for item in resolved_items:
        if item.exploration_id == BASELINE_ID or item.status == "rejected":
            continue
        if item.mechanism_family:
            family_buckets.setdefault(item.mechanism_family, []).append(item)
        tested_refs.extend(item.external_refs)
        tested_refs.append(item.description)
        if item.analysis_summary:
            tested_refs.append(item.analysis_summary)

    corpus_path = session_directory / "shared" / "research_corpus.md"
    corpus_text = ""
    if corpus_path.is_file():
        try:
            corpus_text = corpus_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            corpus_text = ""
    untested_leads = extract_untested_corpus_leads(corpus_text, tested_references=tested_refs)

    baseline_item = next((it for it in resolved_items if it.exploration_id == BASELINE_ID), None)
    base_fp_summary = (
        summarize_item_code_footprint(baseline_item) if baseline_item is not None else None
    )
    base_ws_lines = base_fp_summary[0] if base_fp_summary is not None else None

    lead_item = next(
        (
            it
            for it in reversed(resolved_items)
            if it.exploration_id != BASELINE_ID
            and it.status in ("mature", "exploring", "queued_for_experiment")
            and is_populated_checkout_directory(it.code_workspace_path)
        ),
        baseline_item,
    )
    fp_line = ""
    if lead_item is not None and lead_item.code_workspace_path:
        lead_static_fp = (
            (lead_item.verified_workspace_fingerprint or lead_item.submitted_workspace_fingerprint)
            if lead_item.status in ("mature", "retired")
            else None
        )
        fp = collect_workspace_code_footprint(
            Path(lead_item.code_workspace_path),
            shared_directory=session_directory / "shared",
            baseline_total_lines=base_ws_lines,
            workspace_fingerprint=lead_static_fp,
        )
        raw_top = fp["top_largest_files"]
        top_txt = (
            ", ".join(f"`{name}` ({cnt}L)" for name, cnt in raw_top)  # type: ignore[union-attr]
            if isinstance(raw_top, list) and raw_top
            else ("无" if is_zh else "none")
        )
        delta_val = fp["delta_vs_baseline_lines"]
        delta_txt = ""
        if isinstance(delta_val, int):
            sign = "+" if delta_val >= 0 else ""
            delta_txt = f"（较 #0 {sign}{delta_val}L）" if is_zh else f" (vs #0 {sign}{delta_val}L)"
        if is_zh:
            fp_line = (
                f"- 主干工作区体量（`#{lead_item.exploration_id}`）："
                f"{fp['source_files']} 个源码文件、共 {fp['total_lines']} 行{delta_txt}；"
                f"最大文件 Top-3: {top_txt}；`shared/` {fp['shared_files']} 个文件（{fp['shared_total_lines']} 行）"
            )
        else:
            fp_line = (
                f"- Trunk footprint (`#{lead_item.exploration_id}`): "
                f"{fp['source_files']} source file(s), {fp['total_lines']} lines{delta_txt}; "
                f"largest Top-3: {top_txt}; `shared/`: {fp['shared_files']} file(s) ({fp['shared_total_lines']} lines)"
            )

    if not family_buckets and not untested_leads and not fp_line:
        return []

    out: list[str] = [
        "## 机制家族、代码体量与待实验外部线索"
        if is_zh
        else "## Mechanism Families, Code Footprint & Untested Leads",
        "",
    ]
    if fp_line:
        out.append(fp_line)
    if family_buckets:
        ordered_families = sorted(
            family_buckets.items(),
            key=lambda kv: (-len(kv[1]), kv[0].lower()),
        )
        for fam, fam_items in ordered_families[:10]:
            mat_ids = [f"#{it.exploration_id}" for it in fam_items if it.status == "mature"]
            act_ids = [
                f"#{it.exploration_id}"
                for it in fam_items
                if it.status in ACTIVE_EXPLORATION_STATUSES
            ]
            ret_count = sum(1 for it in fam_items if it.status == "retired")
            if is_zh:
                detail = (
                    f"共 {len(fam_items)} 个节点（成熟: {', '.join(mat_ids) or '无'}；"
                    f"在途: {', '.join(act_ids) or '无'}；淘汰: {ret_count}）"
                )
            else:
                detail = (
                    f"{len(fam_items)} node(s) (mature: {', '.join(mat_ids) or 'none'}; "
                    f"active: {', '.join(act_ids) or 'none'}; retired: {ret_count})"
                )
            out.append(f"- `{fam}`: {detail}")
    if untested_leads:
        shown_leads = ", ".join(f"`{lead}`" for lead in untested_leads[:8])
        more_leads = (
            (
                f" 等另 {len(untested_leads) - 8} 条"
                if is_zh
                else f" (+{len(untested_leads) - 8} more)"
            )
            if len(untested_leads) > 8
            else ""
        )
        if is_zh:
            out.append(
                f"- `shared/research_corpus.md` 中尚未绑定节点验证的外部线索：{shown_leads}{more_leads}"
            )
        else:
            out.append(
                f"- Untested external leads in `shared/research_corpus.md`: {shown_leads}{more_leads}"
            )
    out.append("")
    return out


def render_shared_infrastructure_lines(
    session_directory: Path,
    *,
    is_zh: bool,
) -> list[str]:
    """Render a balanced index of reusable global tools, harnesses, and docs in `<session>/shared/`."""
    docs = SharedDocs(session_directory)
    reusable_global = [
        entry
        for entry in docs.list_entries(
            viewer_workgroup="explorers",
            viewer_member=None,
            include_messages=False,
        )
        if entry.scope == "global"
        and entry.key
        not in (
            "shared/target_profile.md",
            "shared/experiment_runbook.md",
            "shared/reference_landmarks.json",
        )
        and not PER_ITEM_WRAPPER_RE.search(entry.path.stem)
    ]
    if not reusable_global:
        return []
    buckets: dict[str, list] = {}
    shown: list = []
    for entry in reusable_global:
        if entry.group == "" and len(shown) < MAX_FRONTIER_KNOWLEDGE_ENTRIES:
            shown.append(entry)
        else:
            buckets.setdefault(entry.group, []).append(entry)
    bucket_keys = list(buckets)
    cursor = 0
    while len(shown) < MAX_FRONTIER_KNOWLEDGE_ENTRIES and bucket_keys:
        next_keys: list[str] = []
        for gk in bucket_keys:
            items = buckets[gk]
            if cursor < len(items):
                shown.append(items[cursor])
                if len(shown) >= MAX_FRONTIER_KNOWLEDGE_ENTRIES:
                    break
                if cursor + 1 < len(items):
                    next_keys.append(gk)
        bucket_keys = next_keys
        cursor += 1
    rank = {entry.key: idx for idx, entry in enumerate(reusable_global)}
    shown.sort(key=lambda e: rank[e.key])
    out: list[str] = [
        "## 共享基建与工具索引" if is_zh else "## Shared Infrastructure & Tooling",
        "",
    ]
    for entry in shown:
        desc = compact_report_cell(entry.summary or entry.title, max_chars=140)
        out.append(f"- `{entry.key}`: {desc}" if desc else f"- `{entry.key}`")
    if len(reusable_global) > len(shown):
        omitted = len(reusable_global) - len(shown)
        out.append(
            f"- （其余 {omitted} 项共享工具详见 `shared/`）"
            if is_zh
            else f"- ({omitted} more shared files in `shared/`)"
        )
    out.append("")
    return out


def render_knowledge_index_lines(
    knowledge_base: KnowledgeBase,
    *,
    session_directory: Path,
    is_zh: bool,
    max_entries: int = MAX_FRONTIER_KNOWLEDGE_ENTRIES,
) -> list[str]:
    """Render a compact path-and-title index of session and built-in `knowledge_base/` entries."""
    session_domain = knowledge_base.list_session(KNOWLEDGE_KIND)
    session_meta = knowledge_base.list_session(META_KNOWLEDGE_KIND)
    builtin_domain = knowledge_base.list_builtin(KNOWLEDGE_KIND)
    builtin_meta = knowledge_base.list_builtin(META_KNOWLEDGE_KIND)
    if not (session_domain or session_meta or builtin_domain or builtin_meta):
        return []
    if max_entries <= 0:
        total_entries = (
            len(session_domain) + len(session_meta) + len(builtin_domain) + len(builtin_meta)
        )
        return [
            (
                f"（知识库共 {total_entries} 条记录已折叠，详见 `knowledge_base/`。）"
                if is_zh
                else f"(Knowledge base index of {total_entries} entries omitted to stay compact; inspect `knowledge_base/` directly.)"
            ),
            "",
        ]

    out: list[str] = [
        "## 知识库索引" if is_zh else "## Knowledge Base Index",
        "",
    ]
    for kind, entries, tag_en, tag_zh in (
        (KNOWLEDGE_KIND, session_domain, "knowledge", "领域知识"),
        (META_KNOWLEDGE_KIND, session_meta, "meta-knowledge", "团队元经验"),
    ):
        if not entries:
            continue
        shown = entries[-max_entries:]
        tag = tag_zh if is_zh else tag_en
        for entry in shown:
            rel_entry = relative_posix_path(entry.path, session_directory)
            out.append(f"- [{tag}] `{rel_entry}` ({entry.title})")
        if len(entries) > len(shown):
            omitted = len(entries) - len(shown)
            idx_rel = relative_posix_path(
                knowledge_base.session_index_path(kind),
                session_directory,
            )
            out.append(
                f"- （其余 {omitted} 条已折叠，详见 `{idx_rel}`）"
                if is_zh
                else f"- ({omitted} earlier entries omitted; see `{idx_rel}`)"
            )

    for kind, entries, label_en, label_zh in (
        (KNOWLEDGE_KIND, builtin_domain, "built-in knowledge", "工作流内置知识"),
        (META_KNOWLEDGE_KIND, builtin_meta, "built-in meta-knowledge", "工作流内置元经验"),
    ):
        if not entries:
            continue
        cat_counts = Counter(entry.category for entry in entries)
        cat_summary = ", ".join(f"{cat}: {cnt}" for cat, cnt in sorted(cat_counts.items()))
        idx_paths = ", ".join(
            f"`{p.as_posix()}`" for p in knowledge_base.active_builtin_index_paths(kind)
        )
        if is_zh:
            out.append(f"- [{label_zh}] 共 {len(entries)} 条（{cat_summary}），索引：{idx_paths}")
        else:
            out.append(f"- [{label_en}] {len(entries)} entries ({cat_summary}), index: {idx_paths}")
    out.append("")
    return out

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Compact multi-hop lineage and Pareto frontier index for `explorations/frontier_brief.md`."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path

from forersi.agent_runtimes.usage import (
    SessionUsageSummary,
    format_token_count,
    format_usd,
)
from forersi.utils.paths import write_private_text
from forersi.utils.text import contains_cjk
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    EXPLORATION_RECORD_FILENAME,
    ExplorationItem,
    ExplorationPool,
    format_seconds,
)
from forersi.workflow_runtimes.knowledge_base import (
    KNOWLEDGE_KIND,
    META_KNOWLEDGE_KIND,
    KnowledgeBase,
)
from forersi.workflow_runtimes.shared_docs import PER_ITEM_WRAPPER_RE, SharedDocs
from forersi.workflow_runtimes.task import read_task_budgets
from forersi.workflow_runtimes.workspace_provisioning import is_populated_checkout_directory

from . import (
    BASELINE_ID,
    ComparisonKey,
    compact_report_cell,
    comparable_groups,
    comparison_baseline,
    compute_ancestors_map,
    format_improvement_percent,
    group_measurements,
    improvement_percent,
    relative_improvement_percent,
)

__all__ = ["FRONTIER_BRIEF_FILENAME", "write_frontier_brief"]

FRONTIER_BRIEF_FILENAME = "frontier_brief.md"
MAX_FRONTIER_ACTIVE_ITEMS = 32
MAX_FRONTIER_RECENT_SETTLED = 12
MAX_FRONTIER_KNOWLEDGE_ENTRIES = 16


@dataclass(frozen=True)
class NodeMetricSummary:
    """Comparable valid measurements and baseline-relative gains for one exploration node."""

    oriented: dict[ComparisonKey, float]
    gains: tuple[tuple[float, str], ...] = ()
    headlines: tuple[str, ...] = ()


@dataclass(frozen=True)
class FrontierMetricSummary:
    """Comparable metric count, per-node summaries, and Pareto frontier IDs across a pool."""

    total_comparable_keys: int
    by_node: dict[str, NodeMetricSummary]
    pareto_ids: frozenset[str]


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

    Called by `write_task_report` (and standalone brief refreshes) to publish an agent-oriented
    frontier snapshot inside `pool.directory` (`<session>/explorations/`) while keeping
    `<session>/shared/` scoped strictly to team-authored profile and runbook artifacts.

    Brief publication flow:
        resolve `items` & `ancestors_by_id` --> summarize_frontier_metrics()
            --> render canonical `#0` comparison catalog
            --> render_frontier_lineage_graph() (multi-hop backbone + folded leaf counts)
            --> rank & format all `mature` nodes, active branches, recent settled attempts,
                and advisory `render_synthesis_reference_lines()`
            --> write_private_text(`explorations/frontier_brief.md`)
    """
    directory = pool.directory.parent
    pool.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    brief_path = pool.directory / FRONTIER_BRIEF_FILENAME

    resolved_items = list(items) if items is not None else pool.list()
    is_zh = contains_cjk(goal)
    counts = Counter(item.status for item in resolved_items)
    catalog = pool.comparison_catalog()
    ancestors_by_id = compute_ancestors_map(resolved_items)
    metrics = summarize_frontier_metrics(resolved_items)
    mature_items = [
        item
        for item in resolved_items
        if item.status == "mature" and item.exploration_id is not None
    ]

    active_count = sum(counts[st] for st in ACTIVE_EXPLORATION_STATUSES)
    budget_line = format_budget_brief_line(
        directory,
        pool=pool,
        usage=usage,
        is_zh=is_zh,
    )
    if is_zh:
        lines: list[str] = [
            "# 会话前沿简报",
            "",
            f"目标：{goal.strip()}",
            (
                f"探索池汇总：共 {len(resolved_items)} 个节点"
                f"（成熟 {counts['mature']}、在途 {active_count}、"
                f"未采纳 {counts['retired']}、已驳回 {counts['rejected']}）"
            ),
            "目录约定：节点记录 `explorations/<id>-<slug>/record.md`、成熟代码目录 `workspaces/<id>-<slug>/`、共享脚手架 `shared/`、分类知识库 `knowledge_base/`（直接用文件工具或 `git diff` 按需读取）。",
        ]
        if budget_line:
            lines.append(budget_line)
        if outcome:
            lines.append(f"当前状态：{compact_report_cell(outcome, max_chars=180)}")
        lines.append("")
    else:
        lines = [
            "# Session Frontier Brief",
            "",
            f"Goal: {goal.strip()}",
            (
                f"Pool summary: {len(resolved_items)} total "
                f"({counts['mature']} mature, {active_count} active, "
                f"{counts['retired']} retired, {counts['rejected']} rejected)"
            ),
            "Directory layout: node records `explorations/<id>-<slug>/record.md`, mature checkouts `workspaces/<id>-<slug>/`, shared tools `shared/`, knowledge base `knowledge_base/` (inspect directly via file tools or `git diff`).",
        ]
        if budget_line:
            lines.append(budget_line)
        if outcome:
            lines.append(f"Outcome: {compact_report_cell(outcome, max_chars=180)}")
        lines.append("")

    if catalog:
        lines.append("## 核心指标进展" if is_zh else "## Metric Progress")
        lines.append("")
        for entry in catalog:
            unit = str(entry["unit"])
            bval = entry.get("baseline_value")
            bsrc = entry.get("baseline_source")
            best_val = entry.get("best_value")
            best_src = entry.get("best_source")
            best_vs_base = entry.get("best_vs_baseline")
            raw_settled = entry.get("settled_since_best")
            settled_since = (
                int(raw_settled)
                if isinstance(raw_settled, int | float | str) and raw_settled != ""
                else 0
            )
            raw_mature = entry.get("mature_since_best")
            mature_since = (
                int(raw_mature)
                if isinstance(raw_mature, int | float | str) and raw_mature != ""
                else 0
            )
            ref_val = entry.get("best_reference_value")
            ref_src = entry.get("best_reference_source")
            ref_vs_base = entry.get("best_reference_vs_baseline")
            if is_zh:
                dir_note = "越高越好" if entry["direction"] == "higher" else "越低越好"
                base_note = f"{bval} {unit}（{bsrc}）".strip() if bval is not None else "待 #0 实验"
                ref_clause = ""
                if ref_val is not None and ref_src is not None:
                    ref_delta = f"，较基线 {ref_vs_base}" if ref_vs_base else ""
                    ref_clause = (
                        f"；另有快筛待全量转正 {ref_val} {unit}".strip()
                        + f"（{ref_src}{ref_delta}）"
                    )
                if best_val is not None and best_src is not None:
                    delta_clause = f"，较基线 {best_vs_base}" if best_vs_base else ""
                    if settled_since >= 3:
                        streak_clause = (
                            f"，此后 {settled_since} 个结项、{mature_since} 个成熟节点未刷新"
                            if mature_since > 0
                            else f"，此后 {settled_since} 个结项节点未刷新"
                        )
                    else:
                        streak_clause = ""
                    best_note = (
                        f"{best_val} {unit}（{best_src}{delta_clause}{streak_clause}）".strip()
                        + ref_clause
                    )
                else:
                    best_note = "暂无有效实验结果" + ref_clause
                lines.append(
                    f"- `{entry['condition']} / {entry['metric']}`（{unit}，{dir_note}）："
                    f"初始基线 {base_note} | 当前最强 {best_note}"
                )
            else:
                base_note = f"{bval} {unit} ({bsrc})".strip() if bval is not None else "pending #0"
                ref_clause = ""
                if ref_val is not None and ref_src is not None:
                    ref_delta = f", {ref_vs_base} vs baseline" if ref_vs_base else ""
                    ref_clause = (
                        f"; unverified reference {ref_val} {unit}".strip()
                        + f" ({ref_src}{ref_delta})"
                    )
                if best_val is not None and best_src is not None:
                    delta_clause = f", {best_vs_base} vs baseline" if best_vs_base else ""
                    mature_clause = f", {mature_since} mature" if mature_since > 0 else ""
                    streak_clause = (
                        f", unbeaten across {settled_since} subsequent settled nodes{mature_clause}"
                        if settled_since >= 3
                        else ""
                    )
                    best_note = (
                        f"{best_val} {unit} ({best_src}{delta_clause}{streak_clause})".strip()
                        + ref_clause
                    )
                else:
                    best_note = "no valid run yet" + ref_clause
                lines.append(
                    f"- `{entry['condition']} / {entry['metric']}` ({unit}, {entry['direction']} is better): "
                    f"Baseline {base_note} | Strongest {best_note}"
                )
        lines.append("")

    valid_leader_ids = {
        norm
        for entry in catalog
        if isinstance(entry.get("best_source"), str)
        and (norm := str(entry["best_source"]).strip().lstrip("#"))
        and norm != BASELINE_ID
    }
    reference_leader_ids = {
        norm
        for entry in catalog
        if isinstance(entry.get("best_reference_source"), str)
        and (norm := str(entry["best_reference_source"]).strip().lstrip("#"))
        and norm != BASELINE_ID
        and norm not in valid_leader_ids
    }
    catalog_leader_ids = valid_leader_ids | reference_leader_ids
    lineage_lines = render_frontier_lineage_graph(
        resolved_items,
        ancestors_by_id=ancestors_by_id,
        pareto_ids=metrics.pareto_ids,
        leader_ids=valid_leader_ids,
        reference_leader_ids=reference_leader_ids,
        is_zh=is_zh,
    )
    if lineage_lines:
        lines.extend(lineage_lines)

    if mature_items:
        baseline_nodes = [item for item in mature_items if item.exploration_id == BASELINE_ID]
        non_baseline = [item for item in mature_items if item.exploration_id != BASELINE_ID]

        def mature_sort_key(
            it: ExplorationItem,
        ) -> tuple[int, int, int, float, float, int, float, int]:
            eid = it.exploration_id or ""
            node_metrics = metrics.by_node.get(eid)
            gains = [g for g, _ in node_metrics.gains] if node_metrics is not None else []
            is_frontier = int(eid in metrics.pareto_ids or bool(it.adopted_conditions))
            is_foundation = int(is_foundation_milestone(it))
            no_regression = int((bool(gains) and min(gains) >= -0.5) or not gains)
            mean_g = sum(gains) / len(gains) if gains else (0.0 if is_foundation else float("-inf"))
            min_g = min(gains) if gains else (0.0 if is_foundation else float("-inf"))
            cov = len(node_metrics.oriented) if node_metrics is not None else 0
            max_g = max(gains) if gains else (0.0 if is_foundation else float("-inf"))
            num_id = int(eid) if eid.isdecimal() else -1
            return (is_frontier, is_foundation, no_regression, mean_g, min_g, cov, max_g, num_id)

        selected_mature = [
            *baseline_nodes,
            *sorted(non_baseline, key=mature_sort_key, reverse=True),
        ]
        lines.append(
            f"## 成熟节点（全量 {len(selected_mature)} 个）"
            if is_zh
            else f"## Mature Nodes ({len(selected_mature)} total)"
        )
        lines.append("")
        for item in selected_mature:
            eid = item.exploration_id or ""
            parents = ", ".join(f"#{p}" for p in item.parent_exploration_ids) or (
                "根节点" if is_zh else "root"
            )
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
            badge_str = f" [{' | '.join(badges)}]" if badges else ""
            metrics_text = format_mature_brief_metrics(
                eid,
                item=item,
                metrics=metrics,
                is_zh=is_zh,
            )
            brief_desc = compact_report_cell(
                item.analysis_summary or item.description, max_chars=150
            )
            rel_record = (
                pool.item_directory(eid, item.name).relative_to(directory)
                / EXPLORATION_RECORD_FILENAME
            )
            ws_label = ""
            if is_populated_checkout_directory(item.code_workspace_path):
                assert item.code_workspace_path is not None
                ws_path = Path(item.code_workspace_path)
                rel_ws = (
                    ws_path.relative_to(directory).as_posix()
                    if ws_path.is_relative_to(directory)
                    else ws_path.as_posix()
                )
                ws_label = f" | code: `{rel_ws}`"
            else:
                patch_path = pool.item_directory(eid, item.name) / "workspace.patch"
                if patch_path.is_file():
                    ws_label = f" | patch: `{patch_path.relative_to(directory).as_posix()}`"
            parent_lbl = f"{'父节点' if is_zh else 'parents'}: {parents}"
            lines.append(
                f"- `#{eid}` {item.name} ({parent_lbl}){badge_str}: "
                f"{compact_report_cell(metrics_text, max_chars=150)}; {brief_desc} "
                f"[record: `{rel_record.as_posix()}`{ws_label}]"
            )
        lines.append("")

    active_items = [item for item in resolved_items if item.status in ACTIVE_EXPLORATION_STATUSES]
    clean_focuses = [f.strip() for f in selecting_focuses if f and f.strip()]
    if active_items or clean_focuses:
        lines.append("## 在途活跃分支" if is_zh else "## Live In-Flight Branches")
        lines.append("")
        for item in active_items[-MAX_FRONTIER_ACTIVE_ITEMS:]:
            eid = item.exploration_id or ""
            parents = ", ".join(f"#{p}" for p in item.parent_exploration_ids) or (
                "根节点" if is_zh else "root"
            )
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
                ws_p = Path(item.code_workspace_path)
                rel_ws = (
                    ws_p.relative_to(directory).as_posix()
                    if ws_p.is_relative_to(directory)
                    else ws_p.as_posix()
                )
                lookahead_lbl = (
                    f"阶段{latest_stage.stage}已筛查可前瞻分支"
                    if is_zh
                    else f"lookahead stage {latest_stage.stage}"
                )
                lookahead_note = f" [{lookahead_lbl}{f': {stage_vals}' if stage_vals else ''} | code: `{rel_ws}`]"
            lines.append(
                f"- `#{eid}` {item.name} (`{item.status}`, {owner}, {'父节点' if is_zh else 'parents'}: {parents}){lookahead_note}: "
                f"{compact_report_cell(item.description, max_chars=140)}"
            )
        focus_tag = "选方向调研中" if is_zh else "selecting direction"
        for focus_entry in clean_focuses:
            lines.append(f"- [{focus_tag}] {compact_report_cell(focus_entry, max_chars=180)}")
        lines.append("")

    settled_items = [
        item
        for item in resolved_items
        if item.status in ("retired", "rejected") and item.exploration_id is not None
    ]
    if settled_items:
        recent_settled = settled_items[-MAX_FRONTIER_RECENT_SETTLED:]
        recent_ids = {item.exploration_id for item in recent_settled}
        pinned_leaders = [
            item
            for item in settled_items
            if item.exploration_id in catalog_leader_ids and item.exploration_id not in recent_ids
        ]
        displayed_settled = [*pinned_leaders, *recent_settled]
        lines.append(
            f"## 最近结项与驳回分支（显示 {len(displayed_settled)} / {len(settled_items)}）"
            if is_zh
            else f"## Recent Retired / Rejected Attempts (showing {len(displayed_settled)} of {len(settled_items)})"
        )
        lines.append("")
        for item in reversed(displayed_settled):
            eid = item.exploration_id or ""
            parents = ", ".join(f"#{p}" for p in item.parent_exploration_ids) or (
                "根节点" if is_zh else "root"
            )
            leader_badge = ""
            if eid in catalog_leader_ids:
                rel_rec = (
                    pool.item_directory(eid, item.name).relative_to(directory)
                    / EXPLORATION_RECORD_FILENAME
                )
                code_hint = ""
                if is_populated_checkout_directory(item.code_workspace_path):
                    assert item.code_workspace_path is not None
                    ws_p = Path(item.code_workspace_path)
                    rel_ws = (
                        ws_p.relative_to(directory).as_posix()
                        if ws_p.is_relative_to(directory)
                        else ws_p.as_posix()
                    )
                    code_hint = f" | code: `{rel_ws}`"
                else:
                    patch_p = pool.item_directory(eid, item.name) / "workspace.patch"
                    if patch_p.is_file():
                        code_hint = f" | patch: `{patch_p.relative_to(directory).as_posix()}`"
                if eid in valid_leader_ids:
                    leader_tag = "单项最强纪录" if is_zh else "metric leader"
                else:
                    leader_tag = "快筛领先待转正" if is_zh else "reference leader (needs valid)"
                leader_badge = f" [{leader_tag} | record: `{rel_rec.as_posix()}`{code_hint}]"
            elif item.status == "retired" and not item.measurements and item.checker_name is None:
                unverified_tag = "未复核单方退役" if is_zh else "unverified self-retirement"
                leader_badge = f" [{unverified_tag}]"
            note = (
                item.experiment_summary
                or item.analysis_summary
                or item.branch_stop_reason
                or item.description
            )
            lines.append(
                f"- `#{eid}` {item.name} (`{item.status}`, {'父节点' if is_zh else 'parents'}: {parents}){leader_badge}: "
                f"{compact_report_cell(note, max_chars=160)}"
            )
        if len(settled_items) > len(displayed_settled):
            omitted = len(settled_items) - len(displayed_settled)
            lines.append(
                f"- （其余 {omitted} 个较早结项节点已折叠；可按目录约定查看 `explorations/<id>-<slug>/record.md` 或 `report.md`。）"
                if is_zh
                else f"- ({omitted} older settled nodes omitted; inspect `explorations/<id>-<slug>/record.md` or `report.md` on demand.)"
            )
        lines.append("")

    synthesis_lines = render_synthesis_reference_lines(
        resolved_items,
        mature_items=mature_items,
        leader_ids=valid_leader_ids,
        reference_leader_ids=reference_leader_ids,
        ancestors_by_id=ancestors_by_id,
        pool=pool,
        is_zh=is_zh,
    )
    if synthesis_lines:
        lines.extend(synthesis_lines)

    shared_infra_lines = render_shared_infrastructure_lines(
        directory,
        is_zh=is_zh,
    )
    if shared_infra_lines:
        lines.extend(shared_infra_lines)

    resolved_kb = knowledge_base if knowledge_base is not None else KnowledgeBase(directory)
    kb_lines = render_knowledge_digest_lines(
        resolved_kb,
        session_directory=directory,
        is_zh=is_zh,
    )
    if kb_lines:
        lines.extend(kb_lines)

    write_private_text(brief_path, "\n".join(lines).rstrip() + "\n")
    return brief_path


def is_foundation_milestone(item: ExplorationItem) -> bool:
    """Return True when a non-baseline `mature` node banks a non-metric milestone (`基建` / `理念` / screen foundation without `valid` measurements)."""
    return (
        item.status == "mature"
        and item.exploration_id is not None
        and item.exploration_id != BASELINE_ID
        and not item.adopted_conditions
        and not any(m.status == "valid" for m in item.measurements)
    )


def format_budget_brief_line(
    session_directory: Path,
    *,
    pool: ExplorationPool,
    usage: SessionUsageSummary | None,
    is_zh: bool,
) -> str | None:
    """Format remaining time, token, and USD budgets concisely when configured on the task."""
    budgets = read_task_budgets(session_directory)
    if budgets is None or (
        budgets.time_budget is None and budgets.token_budget is None and budgets.cost_budget is None
    ):
        return None
    elapsed = (
        usage.active_seconds
        if usage is not None and usage.active_seconds is not None
        else (pool.sample_elapsed_seconds() or 0.0)
    )
    clauses: list[str] = []
    if budgets.time_budget is not None:
        rem_t = max(0, round(budgets.time_budget - elapsed))
        clauses.append(
            f"时长剩余 {format_seconds(rem_t)} / {format_seconds(round(budgets.time_budget))}"
            if is_zh
            else f"time remaining {format_seconds(rem_t)} / {format_seconds(round(budgets.time_budget))}"
        )
    if budgets.token_budget is not None:
        used_tok = usage.total.total_tokens if usage is not None else 0
        rem_tok = max(0, budgets.token_budget - used_tok)
        clauses.append(
            f"Token 剩余 {format_token_count(rem_tok)} / {format_token_count(budgets.token_budget)}"
            if is_zh
            else f"tokens remaining {format_token_count(rem_tok)} / {format_token_count(budgets.token_budget)}"
        )
    if budgets.cost_budget is not None:
        used_usd = usage.total.cost_usd if usage is not None else 0.0
        rem_usd = max(0.0, budgets.cost_budget - used_usd)
        clauses.append(
            f"费用剩余 {format_usd(rem_usd)} / {format_usd(budgets.cost_budget)}"
            if is_zh
            else f"cost remaining {format_usd(rem_usd)} / {format_usd(budgets.cost_budget)}"
        )
    return ("预算余量：" if is_zh else "Budget status: ") + " | ".join(clauses)


def summarize_frontier_metrics(items: list[ExplorationItem]) -> FrontierMetricSummary:
    """Summarize per-node comparable gains and non-dominated Pareto IDs across `items`.

    Called by `write_frontier_brief` once per snapshot. Deduplicates valid observations per
    `(exploration_id, ComparisonKey)` and guards extra-key Pareto dominance against baseline `#0`
    regressions so partial-coverage specialists are never dominated by regressed wider sweeps.
    """
    baseline_index, groups = group_measurements(items)
    comparable = comparable_groups(items, groups)
    baselines_by_key = {
        key: comparison_baseline(obs, baseline_index) for key, obs in comparable.items()
    }
    base_oriented: dict[ComparisonKey, float] = {
        key: (base.value if key[3] == "higher" else -base.value)
        for key, base in baselines_by_key.items()
        if base is not None
    }

    oriented_by_id: dict[str, dict[ComparisonKey, float]] = {}
    gains_by_id: dict[str, dict[ComparisonKey, tuple[float, str]]] = {}
    headlines_by_id: dict[str, dict[ComparisonKey, str]] = {}
    status_by_id = {
        item.exploration_id: item.status for item in items if item.exploration_id is not None
    }
    for key, obs_list in sorted(comparable.items()):
        condition, metric, unit, direction = key
        base = baselines_by_key.get(key)
        best_obs = None
        best_oriented: float | None = None
        for obs in obs_list:
            if obs.measurement.status != "valid" or obs.measurement.value is None:
                continue
            oriented_val = (
                obs.measurement.value if direction == "higher" else -obs.measurement.value
            )
            if best_obs is None or best_oriented is None or oriented_val > best_oriented:
                best_obs = obs
                best_oriented = oriented_val
            elif (
                oriented_val == best_oriented
                and status_by_id.get(obs.exploration_id) == "mature"
                and status_by_id.get(best_obs.exploration_id) != "mature"
            ):
                best_obs = obs

        best_id = best_obs.exploration_id if best_obs is not None else None
        best_val = best_obs.measurement.value if best_obs is not None else None
        for obs in obs_list:
            if obs.measurement.status != "valid" or obs.measurement.value is None:
                continue
            val = obs.measurement.value
            oriented_by_id.setdefault(obs.exploration_id, {})[key] = (
                val if direction == "higher" else -val
            )
            gain = (
                None
                if obs.exploration_id == BASELINE_ID
                else improvement_percent(obs.measurement, base)
            )
            vs_best = (
                relative_improvement_percent(obs.measurement, best_val)
                if obs.exploration_id != BASELINE_ID and best_val is not None
                else None
            )
            annotations: list[str] = []
            if gain is not None:
                annotations.append(format_improvement_percent(gain))
            if obs.exploration_id != BASELINE_ID and best_id is not None:
                if obs.exploration_id == best_id or (vs_best is not None and abs(vs_best) < 0.005):
                    annotations.append("★best")
                elif vs_best is not None:
                    annotations.append(f"vs #{best_id} {format_improvement_percent(vs_best)}")
            gain_str = f" ({', '.join(annotations)})" if annotations else ""
            clause = f"{condition}/{metric}={val} {unit}{gain_str}".strip()
            headlines_by_id.setdefault(obs.exploration_id, {})[key] = clause
            if gain is not None:
                gains_by_id.setdefault(obs.exploration_id, {})[key] = (gain, clause)

    node_ids = oriented_by_id.keys() | gains_by_id.keys() | headlines_by_id.keys()
    by_node = {
        eid: NodeMetricSummary(
            oriented=oriented_by_id.get(eid, {}),
            gains=tuple(gains_by_id.get(eid, {}).values()),
            headlines=tuple(headlines_by_id.get(eid, {}).values()),
        )
        for eid in node_ids
    }

    mature_non_base_ids = [
        item.exploration_id
        for item in items
        if item.status == "mature"
        and item.exploration_id is not None
        and item.exploration_id != BASELINE_ID
    ]
    pareto_ids: set[str] = set()
    for uid in mature_non_base_ids:
        u_summary = by_node.get(uid)
        if u_summary is None or not u_summary.oriented:
            continue
        u_vec = u_summary.oriented
        dominated = False
        for vid in mature_non_base_ids:
            if vid == uid:
                continue
            v_summary = by_node.get(vid)
            if v_summary is None or not (v_summary.oriented.keys() >= u_vec.keys()):
                continue
            v_vec = v_summary.oriented
            extra_keys = v_vec.keys() - u_vec.keys()
            if (
                all(v_vec[k] >= u_vec[k] for k in u_vec)
                and all(k not in base_oriented or v_vec[k] >= base_oriented[k] for k in extra_keys)
                and (any(v_vec[k] > u_vec[k] for k in u_vec) or bool(extra_keys))
            ):
                dominated = True
                break
        if not dominated:
            pareto_ids.add(uid)

    return FrontierMetricSummary(
        total_comparable_keys=len(comparable),
        by_node=by_node,
        pareto_ids=frozenset(pareto_ids),
    )


def render_frontier_lineage_graph(
    resolved_items: Sequence[ExplorationItem],
    *,
    ancestors_by_id: dict[str, frozenset[str]],
    pareto_ids: frozenset[str],
    leader_ids: AbstractSet[str] = frozenset(),
    reference_leader_ids: AbstractSet[str] = frozenset(),
    is_zh: bool,
) -> list[str]:
    """Render a compact multi-hop ASCII lineage DAG for `explorations/frontier_brief.md`.

    Called by `write_frontier_brief` ahead of `Mature Nodes` so Explorers and Checkers can inspect
    full multi-hop ancestry, `retired` continuation bridges (`#0 -> #3 [retired bridge] -> #5`),
    multi-parent synthesis edges (`merge: #4 + #2` and `merged into #12`), and live active branches
    in one scannable block without repeating 1-hop `(parents; children)` text on every mature row.

    Graph construction flow:
        seed `{#0 (if present)} | mature | active` --> expand transitive `ancestors_by_id`
            --> fold terminal non-backbone `retired` / `rejected` leaves as `(+N retired)` counts
            --> attach each backbone node under its primary cycle-free backbone parent
            --> annotate multi-parent merges on both child (`merge: ...`) and secondary parents
            --> emit deterministic iterative DFS tree inside a fenced ```text block
    """
    items_in_order = [item for item in resolved_items if item.exploration_id is not None]
    if not items_in_order:
        return []
    items_by_id = {
        item.exploration_id: item for item in items_in_order if item.exploration_id is not None
    }

    seed_ids: set[str] = {
        item.exploration_id
        for item in items_in_order
        if item.exploration_id is not None
        and (
            item.status == "mature"
            or item.status in ACTIVE_EXPLORATION_STATUSES
            or (
                item.status == "retired"
                and (
                    item.exploration_id in leader_ids or item.exploration_id in reference_leader_ids
                )
            )
        )
    }
    if BASELINE_ID in items_by_id:
        seed_ids.add(BASELINE_ID)
    if not seed_ids:
        return []

    backbone_ids = set(seed_ids)
    for sid in seed_ids:
        backbone_ids.update(aid for aid in ancestors_by_id.get(sid, ()) if aid in items_by_id)

    # Stage: fold non-backbone terminal `retired`/`rejected` attempts onto their parent counts so
    # dead-end probes never bloat the tree while `retired` continuation bridges stay expanded once.
    folded_retired_by_parent: Counter[str] = Counter()
    folded_rejected_by_parent: Counter[str] = Counter()
    for item in items_in_order:
        eid = item.exploration_id
        if eid is None or eid in backbone_ids:
            continue
        for pid in dict.fromkeys(item.parent_exploration_ids):
            if item.status == "retired":
                folded_retired_by_parent[pid] += 1
            elif item.status == "rejected":
                folded_rejected_by_parent[pid] += 1

    backbone_items = [
        item
        for item in items_in_order
        if item.exploration_id is not None and item.exploration_id in backbone_ids
    ]
    leads_to_mature: set[str] = {
        item.exploration_id
        for item in backbone_items
        if item.exploration_id is not None and item.status == "mature"
    }
    for mid in list(leads_to_mature):
        leads_to_mature.update(aid for aid in ancestors_by_id.get(mid, ()) if aid in backbone_ids)

    # Stage: build a cycle-safe primary-parent spanning forest and secondary-parent merge cross-refs.
    roots: list[ExplorationItem] = []
    children_by_parent: dict[str, list[ExplorationItem]] = {}
    primary_parent_by_id: dict[str, str | None] = {}
    merged_into_mature: dict[str, list[str]] = {}
    merging_into_active: dict[str, list[str]] = {}

    for item in backbone_items:
        eid = item.exploration_id
        assert eid is not None
        parents = list(dict.fromkeys(item.parent_exploration_ids))
        primary_parent = next(
            (
                pid
                for pid in parents
                if pid in backbone_ids
                and pid != eid
                and eid not in ancestors_by_id.get(pid, frozenset())
            ),
            None,
        )
        primary_parent_by_id[eid] = primary_parent
        if primary_parent is None:
            roots.append(item)
        else:
            children_by_parent.setdefault(primary_parent, []).append(item)

        if len(parents) >= 2:
            for pid in parents:
                if pid == primary_parent or pid not in backbone_ids:
                    continue
                if eid in leads_to_mature:
                    merged_into_mature.setdefault(pid, []).append(f"#{eid}")
                else:
                    merging_into_active.setdefault(pid, []).append(f"#{eid}")

    def format_node_line(node: ExplorationItem) -> str:
        nid = node.exploration_id or ""
        parents = list(dict.fromkeys(node.parent_exploration_ids))
        primary_parent = primary_parent_by_id.get(nid)
        if len(parents) >= 2:
            merge_expr = " ".join(f"#{p}" for p in parents)
            origin = f"（合流: {merge_expr}）" if is_zh else f" (merge: {merge_expr})"
        elif primary_parent is None and parents:
            from_expr = ", ".join(f"#{p}" for p in parents)
            origin = f"（源自 {from_expr}）" if is_zh else f" (from {from_expr})"
        else:
            origin = ""

        tags: list[str] = []
        if node.status == "mature":
            tags.append("mature")
            if nid in pareto_ids:
                tags.append("Pareto")
            if node.adopted_conditions:
                tags.append(
                    f"已采纳: {', '.join(node.adopted_conditions)}"
                    if is_zh
                    else f"adopted: {', '.join(node.adopted_conditions)}"
                )
            elif is_foundation_milestone(node):
                tags.append("里程碑" if is_zh else "milestone")
        elif node.status in ACTIVE_EXPLORATION_STATUSES:
            tags.append(node.status)
            if owner_tag := (node.explorer_name or node.workgroup_name):
                tags.append(owner_tag)
        elif node.status == "retired" and nid != BASELINE_ID:
            if nid in leader_ids:
                tags.append("retired, 单项最强" if is_zh else "retired, metric leader")
            elif nid in reference_leader_ids:
                tags.append("retired, 快筛领先待转正" if is_zh else "retired, reference leader")
            else:
                tags.append("retired 桥接" if is_zh else "retired bridge")
        else:
            tags.append(node.status)

        if merged_into_mature.get(nid):
            targets = ", ".join(merged_into_mature[nid][:4])
            tags.append(f"已合入 {targets}" if is_zh else f"merged into {targets}")
        if merging_into_active.get(nid):
            targets = ", ".join(merging_into_active[nid][:4])
            tags.append(f"合流中 {targets}" if is_zh else f"merging in {targets}")

        ret_cnt = folded_retired_by_parent.get(nid, 0)
        rej_cnt = folded_rejected_by_parent.get(nid, 0)
        folded_parts: list[str] = []
        if ret_cnt:
            folded_parts.append(f"+{ret_cnt} 未采纳" if is_zh else f"+{ret_cnt} retired")
        if rej_cnt:
            folded_parts.append(f"+{rej_cnt} 已驳回" if is_zh else f"+{rej_cnt} rejected")
        folded_suffix = f" ({', '.join(folded_parts)})" if folded_parts else ""

        clean_name = compact_report_cell(node.name, max_chars=48)
        return f"#{nid} {clean_name}{origin} [{', '.join(tags)}]{folded_suffix}"

    # Stage: emit the primary-parent forest iteratively so arbitrarily deep continuation chains
    # never hit Python's call-stack recursion limit.
    tree_lines: list[str] = []
    visited: set[str] = set()
    for candidate_root in [*roots, *backbone_items]:
        if candidate_root.exploration_id is None or candidate_root.exploration_id in visited:
            continue
        stack: list[tuple[ExplorationItem, str, str, str]] = [(candidate_root, "", "", "")]
        while stack:
            node, prefix, connector, child_prefix = stack.pop()
            nid = node.exploration_id
            if nid is None or nid in visited:
                continue
            visited.add(nid)
            tree_lines.append(f"{prefix}{connector}{format_node_line(node)}")
            children = [
                ch for ch in children_by_parent.get(nid, ()) if ch.exploration_id not in visited
            ]
            for idx in range(len(children) - 1, -1, -1):
                is_last = idx == len(children) - 1
                next_connector = "└── " if is_last else "├── "
                next_child_prefix = f"{child_prefix}{'    ' if is_last else '│   '}"
                stack.append((children[idx], child_prefix, next_connector, next_child_prefix))

    return [
        "## 探索图" if is_zh else "## Exploration Graph",
        "",
        "```text",
        *tree_lines,
        "```",
        "",
    ]


def format_mature_brief_metrics(
    exploration_id: str,
    *,
    item: ExplorationItem,
    metrics: FrontierMetricSummary,
    is_zh: bool,
) -> str:
    """Format a compact multi-condition metric signature preserving both peak and worst deltas."""
    node_metrics = metrics.by_node.get(exploration_id)
    gain_pairs = node_metrics.gains if node_metrics is not None else ()
    if len(gain_pairs) >= 2:
        gains = [g for g, _ in gain_pairs]
        mean_lbl = format_improvement_percent(sum(gains) / len(gains))
        min_lbl = format_improvement_percent(min(gains))
        cov_lbl = (
            f"{len(gain_pairs)}/{metrics.total_comparable_keys}"
            if metrics.total_comparable_keys > 0
            else str(len(gain_pairs))
        )
        prefix = (
            f"{cov_lbl}项 均值{mean_lbl} 下限{min_lbl}: "
            if is_zh
            else f"{cov_lbl} metrics, avg {mean_lbl}, min {min_lbl}: "
        )
        if len(gain_pairs) <= 3:
            selected = [clause for _, clause in gain_pairs]
        else:
            ordered = sorted(gain_pairs, key=lambda pair: pair[0], reverse=True)
            selected = [
                ordered[0][1],
                ordered[len(ordered) // 2][1],
                ordered[-1][1],
            ]
        return prefix + "; ".join(selected)
    clauses = node_metrics.headlines if node_metrics is not None else ()
    if clauses:
        return "; ".join(clauses[:3])
    return (
        item.experiment_summary
        or item.analysis_summary
        or ("非指标型里程碑" if is_zh else "unmeasured milestone")
    )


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
    """Render advisory unmerged `mature` leaves and prior multi-parent synthesis outcomes.

    Keeps synthesis guidance purely informational, highlighting independent `mature` leaves that
    have not yet been subsumed into a descendant `mature` node alongside settled/in-flight
    multi-parent attempts (including `retired` syntheses with zero net gain) so agents neither
    overlook clean combinations nor repeat an already-tested parent set.
    """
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
        if is_populated_checkout_directory(leaf.code_workspace_path):
            parts.append("代码可用" if is_zh else "live checkout")
        elif pool is not None and leaf.exploration_id is not None:
            patch_path = pool.item_directory(leaf.exploration_id, leaf.name) / "workspace.patch"
            if patch_path.is_file():
                parts.append("仅补丁" if is_zh else "patch only")
            elif not is_foundation_milestone(leaf):
                parts.append("无独立代码" if is_zh else "no checkout")
        return f", {', '.join(parts)}" if parts else ""

    out: list[str] = ["## 合流参考" if is_zh else "## Synthesis Reference", ""]
    if len(unmerged_leaves) >= 2:
        leaf_tags = ", ".join(
            f"`#{it.exploration_id}` ({it.name}{leaf_source_tag(it)})" for it in unmerged_leaves
        )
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
        ref_tags = ", ".join(f"`#{it.exploration_id}` ({it.name})" for it in unpromoted_ref_leaders)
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
        for item in synthesis_attempts[-MAX_FRONTIER_RECENT_SETTLED:]:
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
            note = (
                item.experiment_summary
                or item.analysis_summary
                or item.branch_stop_reason
                or item.description
            )
            out.append(
                f"  - `#{eid}` ({parents}, `{item.status}`{fallback_tag}): {compact_report_cell(note, max_chars=140)}"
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
        and entry.key not in ("shared/target_profile.md", "shared/experiment_runbook.md")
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


def render_knowledge_digest_lines(
    knowledge_base: KnowledgeBase,
    *,
    session_directory: Path,
    is_zh: bool,
) -> list[str]:
    """Render an always-visible digest of session and built-in `knowledge_base/` entries."""
    session_domain = knowledge_base.list_session(KNOWLEDGE_KIND)
    session_meta = knowledge_base.list_session(META_KNOWLEDGE_KIND)
    builtin_domain = knowledge_base.list_builtin(KNOWLEDGE_KIND)
    builtin_meta = knowledge_base.list_builtin(META_KNOWLEDGE_KIND)
    if not (session_domain or session_meta or builtin_domain or builtin_meta):
        return []

    out: list[str] = [
        "## 知识库摘要索引" if is_zh else "## Knowledge Base Digest",
        "",
    ]
    for kind, entries, tag_en, tag_zh in (
        (KNOWLEDGE_KIND, session_domain, "knowledge", "领域知识"),
        (META_KNOWLEDGE_KIND, session_meta, "meta-knowledge", "团队元经验"),
    ):
        if not entries:
            continue
        shown = entries[-MAX_FRONTIER_KNOWLEDGE_ENTRIES:]
        tag = tag_zh if is_zh else tag_en
        for entry in shown:
            rel_entry = (
                entry.path.relative_to(session_directory).as_posix()
                if entry.path.is_relative_to(session_directory)
                else entry.path.as_posix()
            )
            out.append(
                f"- [{tag}] `{rel_entry}` ({entry.title}): "
                f"{compact_report_cell(entry.summary, max_chars=140)}"
            )
        if len(entries) > len(shown):
            omitted = len(entries) - len(shown)
            idx_path = knowledge_base.session_index_path(kind)
            idx_rel = (
                idx_path.relative_to(session_directory).as_posix()
                if idx_path.is_relative_to(session_directory)
                else idx_path.as_posix()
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

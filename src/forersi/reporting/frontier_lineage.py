# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pareto metric summarization, parsimonious equivalence ranking, and depth-folded ASCII lineage DAG."""

from __future__ import annotations

import sys
from collections import Counter
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path

from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    collect_workspace_code_footprint,
)
from forersi.workflow_runtimes.metric_comparisons import format_landmark_number
from forersi.workflow_runtimes.workspace_provisioning import is_populated_checkout_directory

from . import (
    BASELINE_ID,
    ComparisonKey,
    compact_report_cell,
    comparable_groups,
    comparison_baseline,
    format_improvement_percent,
    group_measurements,
    improvement_percent,
    relative_improvement_percent,
    resolve_parent_metric_anchors,
)

__all__ = [
    "MAX_FRONTIER_ACTIVE_ITEMS",
    "MAX_FRONTIER_GRAPH_LINES",
    "MAX_FRONTIER_GRAPH_NODES",
    "MIN_FOLDED_CHAIN_INTERIOR",
    "PARSIMONY_METRIC_REL_TOL",
    "FrontierMetricSummary",
    "NodeMetricSummary",
    "are_nodes_within_metric_equivalence",
    "format_folded_leaf_counts",
    "format_mature_brief_metrics",
    "is_foundation_milestone",
    "is_stepping_stone_mature",
    "node_equivalence_tier",
    "rank_mature_frontier_nodes",
    "render_frontier_lineage_graph",
    "summarize_frontier_metrics",
    "summarize_item_code_footprint",
]

PARSIMONY_METRIC_REL_TOL = 1e-4
MAX_FRONTIER_GRAPH_NODES = 40
MAX_FRONTIER_GRAPH_LINES = 40
MIN_FOLDED_CHAIN_INTERIOR = 5
MAX_FRONTIER_ACTIVE_ITEMS = 12


@dataclass(frozen=True, slots=True)
class NodeMetricSummary:
    """Comparable valid measurements and baseline-relative gains for one exploration node."""

    oriented: dict[ComparisonKey, float]
    gains: tuple[tuple[float, str], ...] = ()
    headlines: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class FrontierMetricSummary:
    """Comparable metric count, per-node summaries, and Pareto frontier IDs across a pool."""

    total_comparable_keys: int
    by_node: dict[str, NodeMetricSummary]
    pareto_ids: frozenset[str]


# ---------------------------------------------------------------------------
# Parsimonious frontier ranking, metric summarization, and code footprint
# ---------------------------------------------------------------------------


def rank_mature_frontier_nodes(
    items: Sequence[ExplorationItem],
    *,
    metrics: FrontierMetricSummary | None = None,
    include_baseline: bool = False,
    rel_tol: float = PARSIMONY_METRIC_REL_TOL,
    footprint_cache: dict[str, tuple[int, str, int] | None] | None = None,
) -> list[ExplorationItem]:
    """Rank `mature` frontier nodes: primary metric gain strictly first, code parsimony on equivalence ties.

    Called by `write_frontier_brief` and `workflows.task.default.explorer_driver`. Never sacrifices
    genuine primary metric gain outside `rel_tol`; when two `mature` nodes fall within the same
    `<= rel_tol` equivalence cluster against their cluster anchor, prefers smaller workspace code
    footprint (`total_lines`, `max_file_lines`), fewer spawned children, and earlier `num_id`.
    """
    item_list = list(items)
    resolved_metrics = metrics if metrics is not None else summarize_frontier_metrics(item_list)
    mature_non_base = [
        it
        for it in item_list
        if it.status == "mature"
        and it.exploration_id is not None
        and it.exploration_id != BASELINE_ID
    ]
    baseline_mature = [
        it for it in item_list if it.status == "mature" and it.exploration_id == BASELINE_ID
    ]
    if not mature_non_base:
        return list(baseline_mature) if include_baseline else []

    spawned_children_by_id: Counter[str] = Counter()
    for candidate in item_list:
        if candidate.status == "rejected":
            continue
        for parent_id in dict.fromkeys(candidate.parent_exploration_ids):
            spawned_children_by_id[parent_id] += 1

    local_fp = footprint_cache if footprint_cache is not None else {}
    for it in mature_non_base:
        eid = it.exploration_id or ""
        if eid not in local_fp:
            local_fp[eid] = summarize_item_code_footprint(it)

    def raw_metric_priority(
        it: ExplorationItem,
    ) -> tuple[int, int, int, int, float, float, float, float]:
        tier, gains, oriented = node_equivalence_tier(it, resolved_metrics)
        fallback_score = 0.0 if tier[1] else float("-inf")
        oriented_vals = list(oriented.values())
        mean_g = sum(gains) / len(gains) if gains else fallback_score
        min_g = min(gains) if gains else fallback_score
        max_g = max(gains) if gains else fallback_score
        oriented_mean = sum(oriented_vals) / len(oriented_vals) if oriented_vals else fallback_score
        return (*tier, mean_g, min_g, max_g, oriented_mean)

    metric_ordered = sorted(mature_non_base, key=raw_metric_priority, reverse=True)
    cluster_by_id: dict[str, int] = {}
    current_cluster = 0
    cluster_anchor = metric_ordered[0]
    for it in metric_ordered:
        eid = it.exploration_id or ""
        if it is not cluster_anchor and not are_nodes_within_metric_equivalence(
            cluster_anchor,
            it,
            metrics=resolved_metrics,
            rel_tol=rel_tol,
        ):
            current_cluster += 1
            cluster_anchor = it
        cluster_by_id[eid] = current_cluster

    def parsimonious_cluster_key(it: ExplorationItem) -> tuple[int, int, int, int, int]:
        eid = it.exploration_id or ""
        fp_summary = local_fp.get(eid)
        total_lines = fp_summary[0] if fp_summary is not None else sys.maxsize
        max_file_lines = fp_summary[2] if fp_summary is not None else sys.maxsize
        num_id = int(eid) if eid.isdecimal() else sys.maxsize
        return (
            cluster_by_id[eid],
            total_lines,
            max_file_lines,
            spawned_children_by_id.get(eid, 0),
            num_id,
        )

    ranked_non_base = sorted(metric_ordered, key=parsimonious_cluster_key)
    return [*ranked_non_base, *baseline_mature] if include_baseline else ranked_non_base


def summarize_frontier_metrics(items: list[ExplorationItem]) -> FrontierMetricSummary:
    """Summarize per-node comparable gains and non-dominated Pareto IDs across `items`.

    Called once per snapshot. Deduplicates valid observations per `(exploration_id, ComparisonKey)`
    and guards extra-key Pareto dominance against baseline `#0` regressions so partial-coverage
    specialists are never dominated by regressed wider sweeps.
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
    items_by_id = {item.exploration_id: item for item in items if item.exploration_id is not None}
    status_by_id = {eid: it.status for eid, it in items_by_id.items()}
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
            if (
                obs.exploration_id != BASELINE_ID
                and (obs_item := items_by_id.get(obs.exploration_id)) is not None
            ):
                strongest_p = resolve_parent_metric_anchors(
                    obs_item,
                    key,
                    items_by_id,
                    same_run_controls=obs.measurement.parents,
                ).strongest_parent
                if strongest_p is not None:
                    p_gain = relative_improvement_percent(obs.measurement, strongest_p.value)
                    if p_gain is not None:
                        p_tag = (
                            f"vs strongest #{strongest_p.resolved_id}"
                            if len(dict.fromkeys(obs_item.parent_exploration_ids)) > 1
                            else f"vs #{strongest_p.resolved_id}"
                        )
                        annotations.append(f"{p_tag} {format_improvement_percent(p_gain)}")
            if gain is not None:
                annotations.append(
                    f"vs #0 {format_improvement_percent(gain)}"
                    if annotations
                    else format_improvement_percent(gain)
                )
            if obs.exploration_id != BASELINE_ID and best_id is not None:
                if obs.exploration_id == best_id or (vs_best is not None and abs(vs_best) < 0.005):
                    annotations.append("★best")
                elif vs_best is not None:
                    annotations.append(f"vs best #{best_id} {format_improvement_percent(vs_best)}")
            gain_str = f" ({', '.join(annotations)})" if annotations else ""
            clause = f"{condition}/{metric}={format_landmark_number(val)} {unit}{gain_str}".strip()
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

    mature_adopting_ids = [
        item.exploration_id
        for item in items
        if item.status == "mature"
        and item.exploration_id is not None
        and item.exploration_id != BASELINE_ID
        and bool(item.adopted_conditions)
    ]
    pareto_ids: set[str] = set()
    for uid in mature_adopting_ids:
        u_summary = by_node.get(uid)
        if u_summary is None or not u_summary.oriented:
            continue
        u_vec = u_summary.oriented
        if base_oriented and (
            all(k in base_oriented and base_oriented[k] >= u_vec[k] for k in u_vec)
            and any(k in base_oriented and base_oriented[k] > u_vec[k] for k in u_vec)
        ):
            continue
        dominated = False
        for vid in mature_adopting_ids:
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


def summarize_item_code_footprint(
    item: ExplorationItem,
) -> tuple[int, str, int] | None:
    """Return `(total_lines, largest_file_relpath, largest_file_lines)` when a live checkout exists."""
    if not is_populated_checkout_directory(item.code_workspace_path):
        return None
    assert item.code_workspace_path is not None
    static_fp = (
        (item.verified_workspace_fingerprint or item.submitted_workspace_fingerprint)
        if item.status in ("mature", "retired")
        else None
    )
    fp = collect_workspace_code_footprint(
        Path(item.code_workspace_path),
        workspace_fingerprint=static_fp,
    )
    raw_files = fp.get("source_files")
    raw_total = fp.get("total_lines")
    if not isinstance(raw_files, int) or raw_files <= 0 or not isinstance(raw_total, int):
        return None
    raw_top = fp.get("top_largest_files")
    if isinstance(raw_top, list) and raw_top:
        max_name, max_lines = raw_top[0]
        return (raw_total, str(max_name), int(max_lines))
    return (raw_total, "", 0)


# ---------------------------------------------------------------------------
# Depth-folded ASCII lineage DAG and equivalence helpers
# ---------------------------------------------------------------------------


def render_frontier_lineage_graph(
    resolved_items: Sequence[ExplorationItem],
    *,
    ancestors_by_id: dict[str, frozenset[str]],
    pareto_ids: frozenset[str],
    leader_ids: AbstractSet[str] = frozenset(),
    reference_leader_ids: AbstractSet[str] = frozenset(),
    imported_snapshot_ids: AbstractSet[str] = frozenset(),
    ranked_mature_ids: Sequence[str] = (),
    is_zh: bool,
    max_tree_lines: int = MAX_FRONTIER_GRAPH_LINES,
) -> list[str]:
    """Render a compact, depth-folded ASCII exploration DAG for `explorations/frontier_brief.md`.

    Graph construction flow:
        seed `{#0} | mature | active | leaders` --> expand transitive `ancestors_by_id`
            --> prune excess non-frontier mature leaves when `backbone > MAX_FRONTIER_GRAPH_NODES`
            --> fold non-backbone terminal `retired` / `rejected` / pruned `mature` leaves onto parents
            --> attach each backbone node under its primary cycle-free backbone parent
            --> depth-fold interior linear chains (`>= MIN_FOLDED_CHAIN_INTERIOR`) into 1 summary line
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
                    item.exploration_id in leader_ids
                    or item.exploration_id in reference_leader_ids
                    or item.exploration_id in imported_snapshot_ids
                )
            )
        )
    }
    if BASELINE_ID in items_by_id:
        seed_ids.add(BASELINE_ID)
    if not seed_ids:
        return []

    full_backbone_ids = set(seed_ids)
    for sid in seed_ids:
        full_backbone_ids.update(aid for aid in ancestors_by_id.get(sid, ()) if aid in items_by_id)

    backbone_ids = set(full_backbone_ids)
    if len(full_backbone_ids) > MAX_FRONTIER_GRAPH_NODES:
        core_seeds: list[str] = []
        if BASELINE_ID in items_by_id:
            core_seeds.append(BASELINE_ID)
        for sid in sorted(pareto_ids | set(leader_ids) | set(reference_leader_ids)):
            if sid in items_by_id and sid not in core_seeds:
                core_seeds.append(sid)
        secondary_seeds: list[str] = []
        active_recent = [
            item.exploration_id
            for item in items_in_order
            if item.exploration_id is not None and item.status in ACTIVE_EXPLORATION_STATUSES
        ][-MAX_FRONTIER_ACTIVE_ITEMS:]
        for sid in [*active_recent, *ranked_mature_ids]:
            if sid in items_by_id and sid not in core_seeds and sid not in secondary_seeds:
                secondary_seeds.append(sid)
        kept_ids: set[str] = set(core_seeds)
        for sid in core_seeds:
            kept_ids.update(aid for aid in ancestors_by_id.get(sid, ()) if aid in items_by_id)
        if len(kept_ids) < MAX_FRONTIER_GRAPH_NODES:
            for sid in secondary_seeds:
                if sid in kept_ids:
                    continue
                extra = {sid, *(aid for aid in ancestors_by_id.get(sid, ()) if aid in items_by_id)}
                if len(kept_ids | extra) > MAX_FRONTIER_GRAPH_NODES:
                    continue
                kept_ids.update(extra)
                if len(kept_ids) >= MAX_FRONTIER_GRAPH_NODES:
                    break
        backbone_ids = kept_ids

    folded_retired_by_parent: Counter[str] = Counter()
    folded_rejected_by_parent: Counter[str] = Counter()
    folded_mature_by_parent: Counter[str] = Counter()
    for item in items_in_order:
        eid = item.exploration_id
        if eid is None or eid in backbone_ids:
            continue
        for pid in dict.fromkeys(item.parent_exploration_ids):
            if item.status == "retired":
                folded_retired_by_parent[pid] += 1
            elif item.status == "rejected":
                folded_rejected_by_parent[pid] += 1
            elif item.status == "mature":
                folded_mature_by_parent[pid] += 1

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
            elif is_stepping_stone_mature(node):
                tags.append("垫脚石" if is_zh else "stepping-stone")
        elif node.status in ACTIVE_EXPLORATION_STATUSES:
            tags.append(node.status)
            if owner_tag := (node.explorer_name or node.workgroup_name):
                tags.append(owner_tag)
        elif node.status == "retired" and nid != BASELINE_ID:
            if nid in leader_ids:
                tags.append("retired, 单项最强" if is_zh else "retired, metric leader")
            elif nid in reference_leader_ids:
                tags.append("retired, 快筛领先待转正" if is_zh else "retired, reference leader")
            elif nid in imported_snapshot_ids:
                tags.append("retired, 导入只读快照" if is_zh else "retired, imported snapshot")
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

        folded_text = format_folded_leaf_counts(
            folded_mature_by_parent.get(nid, 0),
            folded_retired_by_parent.get(nid, 0),
            folded_rejected_by_parent.get(nid, 0),
            is_zh=is_zh,
        )
        folded_suffix = f" ({folded_text})" if folded_text else ""
        clean_name = compact_report_cell(node.name, max_chars=48)
        return f"#{nid} {clean_name}{origin} [{', '.join(tags)}]{folded_suffix}"

    def is_foldable_interior_node(node: ExplorationItem, visited_ids: set[str]) -> bool:
        nid = node.exploration_id
        if nid is None or nid in visited_ids or nid == BASELINE_ID:
            return False
        if (
            nid in pareto_ids
            or nid in leader_ids
            or nid in reference_leader_ids
            or node.status in ACTIVE_EXPLORATION_STATUSES
            or len(dict.fromkeys(node.parent_exploration_ids)) >= 2
            or bool(merged_into_mature.get(nid))
            or bool(merging_into_active.get(nid))
        ):
            return False
        unvisited_children = [
            ch for ch in children_by_parent.get(nid, ()) if ch.exploration_id not in visited_ids
        ]
        return len(unvisited_children) == 1

    def push_children(items_to_push: Sequence[ExplorationItem], base_prefix: str) -> None:
        for idx in range(len(items_to_push) - 1, -1, -1):
            is_last = idx == len(items_to_push) - 1
            next_connector = "└── " if is_last else "├── "
            next_child_prefix = f"{base_prefix}{'    ' if is_last else '│   '}"
            stack.append((items_to_push[idx], base_prefix, next_connector, next_child_prefix))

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
            if len(children) == 1 and is_foldable_interior_node(children[0], visited):
                chain: list[ExplorationItem] = []
                cursor = children[0]
                seen_in_chain: set[str] = set()
                while is_foldable_interior_node(cursor, visited) and (
                    cursor.exploration_id is not None and cursor.exploration_id not in seen_in_chain
                ):
                    chain.append(cursor)
                    seen_in_chain.add(cursor.exploration_id)
                    next_candidates = [
                        ch
                        for ch in children_by_parent.get(cursor.exploration_id, ())
                        if ch.exploration_id not in visited
                        and ch.exploration_id not in seen_in_chain
                    ]
                    if len(next_candidates) != 1:
                        break
                    cursor = next_candidates[0]
                if len(chain) >= MIN_FOLDED_CHAIN_INTERIOR:
                    for skipped in chain:
                        if skipped.exploration_id is not None:
                            visited.add(skipped.exploration_id)
                    chain_ids = [s.exploration_id for s in chain if s.exploration_id is not None]
                    extra_text = format_folded_leaf_counts(
                        sum(folded_mature_by_parent.get(cid, 0) for cid in chain_ids),
                        sum(folded_retired_by_parent.get(cid, 0) for cid in chain_ids),
                        sum(folded_rejected_by_parent.get(cid, 0) for cid in chain_ids),
                        is_zh=is_zh,
                    )
                    extra_clause = f", {extra_text}" if extra_text else ""
                    fold_label = (
                        f"...（折叠 {len(chain)} 个中间节点：#{chain_ids[0]} -> ... -> #{chain_ids[-1]}{extra_clause}）"
                        if is_zh
                        else f"... ({len(chain)} intermediate nodes: #{chain_ids[0]} -> ... -> #{chain_ids[-1]}{extra_clause})"
                    )
                    tree_lines.append(f"{child_prefix}└── {fold_label}")
                    tail_next = [
                        ch
                        for ch in children_by_parent.get(chain_ids[-1], ())
                        if ch.exploration_id not in visited
                    ]
                    push_children(tail_next, f"{child_prefix}    ")
                    continue

            push_children(children, child_prefix)

    if len(tree_lines) > max_tree_lines:
        omitted_lines = len(tree_lines) - max(1, max_tree_lines - 1)
        tree_lines = [
            *tree_lines[: max(1, max_tree_lines - 1)],
            (
                f"...（另有 {omitted_lines} 行探索图已折叠，详见 explorations/lineage.sqlite3）"
                if is_zh
                else f"... (+{omitted_lines} more graph lines omitted; query explorations/lineage.sqlite3)"
            ),
        ]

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
            selected = [ordered[0][1], ordered[len(ordered) // 2][1], ordered[-1][1]]
        return prefix + "; ".join(selected)
    clauses = node_metrics.headlines if node_metrics is not None else ()
    if clauses:
        return "; ".join(clauses[:3])
    return (
        item.experiment_summary
        or item.analysis_summary
        or ("非指标型里程碑" if is_zh else "unmeasured milestone")
    )


def is_stepping_stone_mature(item: ExplorationItem) -> bool:
    """Return True when a non-baseline `mature` node promotes with `adopted_conditions=[]`."""
    return (
        item.status == "mature"
        and item.exploration_id is not None
        and item.exploration_id != BASELINE_ID
        and not item.adopted_conditions
    )


def is_foundation_milestone(item: ExplorationItem) -> bool:
    """Return True when a non-baseline `mature` node banks a non-metric foundation milestone."""
    return is_stepping_stone_mature(item) and not any(
        m.status == "valid" for m in item.measurements
    )


def node_equivalence_tier(
    item: ExplorationItem,
    metrics: FrontierMetricSummary,
) -> tuple[tuple[int, int, int, int], list[float], dict[ComparisonKey, float]]:
    """Return `((is_frontier, is_stepping_stone, no_regression, coverage), gains, oriented)`."""
    eid = item.exploration_id or ""
    summary = metrics.by_node.get(eid)
    oriented = summary.oriented if summary is not None else {}
    gains = [g for g, _ in summary.gains] if summary is not None else []
    tier = (
        int(eid in metrics.pareto_ids or bool(item.adopted_conditions)),
        int(is_stepping_stone_mature(item)),
        int((bool(gains) and min(gains) >= -0.5) or not gains),
        len(oriented),
    )
    return tier, gains, oriented


def are_nodes_within_metric_equivalence(
    anchor: ExplorationItem,
    candidate: ExplorationItem,
    *,
    metrics: FrontierMetricSummary,
    rel_tol: float = PARSIMONY_METRIC_REL_TOL,
) -> bool:
    """Return True when `anchor` and `candidate` sit in the same `<= rel_tol` metric equivalence cluster."""
    a_tier, a_gains, a_vec = node_equivalence_tier(anchor, metrics)
    c_tier, c_gains, c_vec = node_equivalence_tier(candidate, metrics)
    if a_tier != c_tier:
        return False

    if a_vec or c_vec:
        if set(a_vec) != set(c_vec):
            return False
        for key, a_val in a_vec.items():
            c_val = c_vec[key]
            scale = max(1.0, abs(a_val), abs(c_val))
            if abs(a_val - c_val) > rel_tol * scale:
                return False
        return True

    if a_gains or c_gains:
        if len(a_gains) != len(c_gains):
            return False
        pct_tol = rel_tol * 100.0
        a_mean = sum(a_gains) / len(a_gains)
        c_mean = sum(c_gains) / len(c_gains)
        return (
            abs(a_mean - c_mean) <= pct_tol
            and abs(min(a_gains) - min(c_gains)) <= pct_tol
            and abs(max(a_gains) - max(c_gains)) <= pct_tol
        )
    return True


def format_folded_leaf_counts(
    mature_count: int,
    retired_count: int,
    rejected_count: int,
    *,
    is_zh: bool,
) -> str:
    """Format folded non-backbone leaf counts (`+N mature, +M retired, +K rejected`)."""
    parts: list[str] = []
    if mature_count:
        parts.append(f"+{mature_count} 个成熟" if is_zh else f"+{mature_count} mature")
    if retired_count:
        parts.append(f"+{retired_count} 未采纳" if is_zh else f"+{retired_count} retired")
    if rejected_count:
        parts.append(f"+{rejected_count} 已驳回" if is_zh else f"+{rejected_count} rejected")
    return ", ".join(parts)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared baseline comparison re-exports, catalog models, and Markdown cell formatting for reports and UI views."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from forersi.workflow_runtimes.metric_comparisons import (
    BASELINE_ID,
    AnchorDelta,
    AnchorGapSummary,
    ComparisonKey,
    MeasuredBaseline,
    Observation,
    ParentComparisonSummary,
    ParentMetricAnchor,
    comparable_groups,
    comparison_baseline,
    comparison_key,
    compute_ancestors_map,
    evaluate_landmark_gaps,
    format_improvement_percent,
    format_landmark_number,
    group_measurements,
    improvement_percent,
    match_active_landmarks_for_key,
    relative_improvement_percent,
    resolve_parent_metric_anchors,
)

__all__ = [
    "BASELINE_ID",
    "AnchorDelta",
    "AnchorGapSummary",
    "CatalogMetricEntry",
    "ComparisonKey",
    "MeasuredBaseline",
    "Observation",
    "ParentComparisonSummary",
    "ParentMetricAnchor",
    "compact_report_cell",
    "comparable_groups",
    "comparison_baseline",
    "comparison_key",
    "compute_ancestors_map",
    "evaluate_landmark_gaps",
    "format_catalog_external_anchor_clauses",
    "format_catalog_metric_value",
    "format_catalog_unbeaten_streak",
    "format_improvement_percent",
    "format_landmark_number",
    "group_measurements",
    "improvement_percent",
    "match_active_landmarks_for_key",
    "parse_catalog_entries",
    "relative_improvement_percent",
    "resolve_catalog_leader_ids",
    "resolve_parent_metric_anchors",
]


@dataclass(frozen=True, slots=True)
class CatalogMetricEntry:
    """Typed comparison-catalog entry shared by `report.md` and `frontier_brief.md`."""

    condition: str
    metric: str
    unit: str
    direction: str
    baseline_value: object
    baseline_source: str | None
    best_value: object
    best_source: str | None
    best_vs_baseline: str | None
    settled_since_best: int
    mature_since_best: int
    best_reference_value: object
    best_reference_source: str | None
    best_reference_vs_baseline: str | None
    baseline_settled: bool = False
    strongest_floor: Mapping[str, object] | None = None
    strongest_target: Mapping[str, object] | None = None
    best_vs_floor: Mapping[str, object] | None = None
    best_vs_target: Mapping[str, object] | None = None


def compact_report_cell(text: str, *, max_chars: int = 220) -> str:
    """Collapse whitespace and cap overview cells or brief lines cleanly at `max_chars`.

    Called across `reporting/` and `ui/tui/` to produce single-line summaries without mid-clause
    truncation when natural punctuation appears in the final third of the budget. Pure string
    helper with no side effects.
    """
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    cut = collapsed[: max(1, max_chars - 1)].rstrip()
    for sep in ("；", "。", "，", "; ", ". ", ", ", " "):
        idx = cut.rfind(sep)
        if idx >= max_chars * 2 // 3:
            cut = cut[: idx + (1 if sep in {"；", "。"} else 0)].rstrip(" ,;，；")
            break
    return f"{cut}…"


def parse_catalog_entries(
    catalog: Sequence[Mapping[str, object]],
) -> tuple[CatalogMetricEntry, ...]:
    """Normalize `ExplorationPool.comparison_catalog()` dicts into typed `CatalogMetricEntry` records.

    Called by `write_task_report` and `write_frontier_brief` once per snapshot so downstream
    formatters never repeat raw dictionary parsing or integer coercions.
    """
    entries: list[CatalogMetricEntry] = []
    for raw in catalog:
        raw_settled = raw.get("settled_since_best")
        settled_since = (
            int(raw_settled)
            if isinstance(raw_settled, int | float | str) and raw_settled != ""
            else 0
        )
        raw_mature = raw.get("mature_since_best")
        mature_since = (
            int(raw_mature) if isinstance(raw_mature, int | float | str) and raw_mature != "" else 0
        )
        bsrc = raw.get("baseline_source")
        best_src = raw.get("best_source")
        best_delta = raw.get("best_vs_baseline")
        ref_src = raw.get("best_reference_source")
        ref_delta = raw.get("best_reference_vs_baseline")
        raw_floor = raw.get("strongest_floor")
        raw_target = raw.get("strongest_target")
        raw_vs_floor = raw.get("best_vs_floor")
        raw_vs_target = raw.get("best_vs_target")
        entries.append(
            CatalogMetricEntry(
                condition=str(raw.get("condition") or ""),
                metric=str(raw.get("metric") or ""),
                unit=str(raw.get("unit") or ""),
                direction=str(raw.get("direction") or "higher"),
                baseline_value=raw.get("baseline_value"),
                baseline_source=str(bsrc) if bsrc is not None else None,
                best_value=raw.get("best_value"),
                best_source=str(best_src) if best_src is not None else None,
                best_vs_baseline=str(best_delta) if best_delta else None,
                settled_since_best=settled_since,
                mature_since_best=mature_since,
                best_reference_value=raw.get("best_reference_value"),
                best_reference_source=str(ref_src) if ref_src is not None else None,
                best_reference_vs_baseline=str(ref_delta) if ref_delta else None,
                baseline_settled=bool(raw.get("baseline_settled")),
                strongest_floor=raw_floor if isinstance(raw_floor, Mapping) else None,
                strongest_target=raw_target if isinstance(raw_target, Mapping) else None,
                best_vs_floor=raw_vs_floor if isinstance(raw_vs_floor, Mapping) else None,
                best_vs_target=raw_vs_target if isinstance(raw_vs_target, Mapping) else None,
            )
        )
    return tuple(entries)


def resolve_catalog_leader_ids(
    entries: Sequence[CatalogMetricEntry],
) -> tuple[frozenset[str], frozenset[str]]:
    """Return `(valid_leader_ids, reference_leader_ids)` excluding `#0` from `entries`.

    Called by `write_task_report` and `write_frontier_brief` to pin metric-leading branches in
    bounded tables, lineage graphs, and synthesis summaries.
    """
    valid_leaders = {
        norm
        for entry in entries
        if entry.best_source
        and (norm := entry.best_source.strip().lstrip("#"))
        and norm != BASELINE_ID
    }
    reference_leaders = {
        norm
        for entry in entries
        if entry.best_reference_source
        and (norm := entry.best_reference_source.strip().lstrip("#"))
        and norm != BASELINE_ID
        and norm not in valid_leaders
    }
    return frozenset(valid_leaders), frozenset(reference_leaders)


def format_catalog_unbeaten_streak(
    settled_since_best: int,
    mature_since_best: int,
    *,
    is_zh: bool,
    style: str = "report",
) -> str:
    """Format localized unbeaten-streak notes when a metric leader holds for `>= 3` settled nodes."""
    if settled_since_best < 3:
        return ""
    if is_zh:
        return (
            f"此后 {settled_since_best} 个结项、{mature_since_best} 个成熟节点未刷新"
            if mature_since_best > 0
            else f"此后 {settled_since_best} 个结项节点未刷新"
        )
    if style == "brief":
        mature_clause = f", {mature_since_best} mature" if mature_since_best > 0 else ""
        return f"unbeaten across {settled_since_best} subsequent settled nodes{mature_clause}"
    return (
        f"unbeaten for {settled_since_best} settled / {mature_since_best} mature nodes"
        if mature_since_best > 0
        else f"unbeaten for {settled_since_best} nodes"
    )


def format_catalog_metric_value(value: object) -> str:
    """Format a catalog metric scalar cleanly via `format_landmark_number` when numeric."""
    if isinstance(value, int | float) and not isinstance(value, bool):
        return format_landmark_number(float(value))
    return str(value)


def format_catalog_external_anchor_clauses(
    entry: CatalogMetricEntry,
    *,
    is_zh: bool,
) -> list[str]:
    """Format floor and target gap clauses for `entry` (`[]` when no external anchors exist)."""
    clauses: list[str] = []
    unit_suffix = f" {entry.unit}" if entry.unit else ""
    summary_key = "summary_zh" if is_zh else "summary"

    if entry.best_vs_floor is not None:
        floor_summary = str(entry.best_vs_floor.get(summary_key) or "").strip()
        if floor_summary:
            clauses.append(("外部地板 " if is_zh else "vs Floor ") + floor_summary)
    elif entry.strongest_floor is not None:
        floor_lbl = str(entry.strongest_floor.get("label") or "").strip()
        val_txt = format_catalog_metric_value(entry.strongest_floor.get("value"))
        clauses.append(
            f"外部地板 {floor_lbl}（{val_txt}{unit_suffix}）"
            if is_zh
            else f"Floor {floor_lbl} ({val_txt}{unit_suffix})"
        )

    if entry.best_vs_target is not None:
        target_summary = str(entry.best_vs_target.get(summary_key) or "").strip()
        if target_summary:
            clauses.append(("目标参考 " if is_zh else "vs Target ") + target_summary)
    elif entry.strongest_target is not None:
        target_lbl = str(entry.strongest_target.get("label") or "").strip()
        val_txt = format_catalog_metric_value(entry.strongest_target.get("value"))
        clauses.append(
            f"目标参考 {target_lbl}（{val_txt}{unit_suffix}）"
            if is_zh
            else f"Target {target_lbl} ({val_txt}{unit_suffix})"
        )
    return clauses

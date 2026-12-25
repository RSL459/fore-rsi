# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-neutral situational briefing and read-only global Stigmergy snapshot builders.

Projects raw on-disk session state into plain conversational check-in briefings with zero LLM
token overhead and zero workflow-specific checkpoint schema leaks:
  1. `build_zero_prose_telemetry_header(...)` gives `Checker`, `Watchdog`, and `RsiDefaultWorkflow`
     first-screen structural footprint facts (`#0 -> frontier` and active-slot `Base -> Current`
     line deltas, touched subsystem sibling density, and symbol call chains), worker vs oversight
     spend split with per-node spend leaders (hidden from blind `Checker` reviews), evaluation
     or workflow-authored progress ledgers, per-node diffs, and live `InFlightPulseMonitor` activity.
  2. `build_global_situation_snapshot(...)` projects live team, budget, and frontier state for
     `Coordinator` turns without placing `Coordinator` on the critical path of worker slots.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, cast

import psutil

from forersi.agent_runtimes.usage import SessionUsageSummary, format_token_count, format_usd
from forersi.config import WorkflowConfig
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import format_human_list, format_human_wake_reasons
from forersi.workflow_runtimes import exploration_pool as pool_mod
from forersi.workflow_runtimes import (
    loader,
    task_state,
)
from forersi.workflow_runtimes import metric_comparisons as mc
from forersi.workflow_runtimes import oversight_spend as spend_mod
from forersi.workflow_runtimes import workspace_change_ledger as ledger_mod
from forersi.workflow_runtimes.experiment_report import EXPERIMENT_REPORT_FILENAME
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.inflight_pulse import MemberInFlightPulse
from forersi.workflow_runtimes.knowledge_base import KnowledgeBase
from forersi.workflow_runtimes.knowledge_bases import (
    load_snapshotted_session_knowledge_bases,
    session_knowledge_bases_root,
)
from forersi.workflow_runtimes.metric_comparisons import (
    BASELINE_ID,
    AnchorDelta,
    ComparisonKey,
    MeasuredBaseline,
    evaluate_landmark_gaps,
)
from forersi.workflow_runtimes.session_location import read_session_workflow_record
from forersi.workflow_runtimes.shared_docs import (
    NETWORK_REACHABILITY_ENV_VAR,
    SHARED_DIR_NAME,
    count_cached_corpus_entries,
    extract_session_untested_leads,
)
from forersi.workflow_runtimes.skills import load_snapshotted_session_skills, session_skills_root
from forersi.workflow_runtimes.task_state import REFERENCE_LANDMARKS_FILENAME, ReferenceLandmark
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow

WORKFLOW_TELEMETRY_SUMMARY_FILENAME = "telemetry_summary.json"
_UNSET_PARENT = object()

__all__ = [
    "WORKFLOW_TELEMETRY_SUMMARY_FILENAME",
    "build_global_situation_snapshot",
    "build_zero_prose_telemetry_header",
    "collect_session_telemetry_metrics",
    "resolve_cache_subdirs",
    "summarize_full_evaluation_durations",
    "write_workflow_telemetry_summary",
]

_SETTLED_CACHE_MAXSIZE = 512
_SETTLED_CACHE_LOCK = threading.Lock()
_SETTLED_DIFF_CACHE: OrderedDict[tuple[object, ...], object] = OrderedDict()
_EXPERIMENTER_CACHE: dict[str, bool] = {}


@dataclass(frozen=True, slots=True)
class _SessionTelemetryContext:
    """Unified read-only on-disk snapshot shared across briefing, snapshot, and metric builders."""

    session_dir: Path
    pool: ExplorationPool | None
    items: tuple[ExplorationItem, ...]
    items_by_id: dict[str, ExplorationItem]
    settled_candidates: tuple[ExplorationItem, ...]
    mature_candidates: tuple[ExplorationItem, ...]
    usage: SessionUsageSummary
    eff_budget: spend_mod.EffectiveSessionBudgetSnapshot
    spend_split: spend_mod.OversightSpendBreakdown
    landmarks: tuple[ReferenceLandmark, ...]
    checkpoint_data: Mapping[str, object]
    uses_experimenter: bool
    workflow_summary_lines: tuple[str, ...]
    agent_states: dict[str, Mapping[str, object]]
    hardware_leases: tuple[Mapping[str, object], ...] = ()
    ordered_queued_experiments: tuple[Mapping[str, object], ...] = ()
    experiment_resource_units: int = 0
    free_experiment_units: int | None = None
    last_hardware_busy_epoch: float | None = None
    session_skills_dir: Path | None = None
    session_skill_slugs: tuple[str, ...] = ()
    session_knowledge_bases_dir: Path | None = None
    session_knowledge_base_slugs: tuple[str, ...] = ()
    exploration_policy: task_state.ExplorationCadencePolicy = field(
        default_factory=task_state.ExplorationCadencePolicy
    )


@dataclass(frozen=True, slots=True)
class _FrontierSummary:
    """Single-pass `#0` vs frontier vs external floor/target projection and milestone status."""

    rows: list[str]
    baselines_by_key: dict[ComparisonKey, MeasuredBaseline]
    has_unmet_milestone: bool


# ------------------------------------------------------------------
# Primary first-screen situational briefing, Stigmergy snapshot, and metrics
# ------------------------------------------------------------------


def build_zero_prose_telemetry_header(
    session_directory: Path,
    *,
    candidate_ids: Sequence[str] = (),
    pulses: Sequence[MemberInFlightPulse] = (),
    wake_reasons: Sequence[str] = (),
    prior_expectation: Mapping[str, object] | None = None,
    first_lap_summary: Mapping[str, object] | None = None,
    network_reachability: str | None = None,
    principle_reanchor_paths: Sequence[str] = (),
    companion_session_directory: Path | None = None,
    review_tree_delta: Mapping[str, object] | None = None,
    include_spend: bool = True,
) -> str:
    """Render an objective, conversational on-disk situational briefing free of author self-praise.

    Blind `Checker` reviews pass `include_spend=False`: budget and USD spend belong to `Watchdog`,
    `Coordinator`, and the outer `Supervisor`, so reviewers judge candidates on evidence alone.
    """
    ctx = _load_session_telemetry_context(
        session_directory, companion_session_directory=companion_session_directory
    )
    full_p50, full_eval_clause = summarize_full_evaluation_durations(
        ctx.items, active_seconds=ctx.usage.active_seconds
    )
    metrics = collect_session_telemetry_metrics(
        ctx.session_dir,
        pulses=pulses,
        network_reachability=network_reachability,
        _ctx=ctx,
        _full_eval_p50=full_p50,
    )
    show_eval = ctx.uses_experimenter or any(
        it.measurements or it.prior_stage_evaluations for it in ctx.items
    )
    frontier = _FrontierSummary([], {}, False)
    if show_eval:
        frontier = summarize_frontier_ledger(
            ctx.items, landmarks=ctx.landmarks, session_directory=ctx.session_dir
        )

    wake_txt = ""
    if wake_reasons:
        wake_txt = f" Why I am checking in with you now: {format_human_wake_reasons(wake_reasons)}."
    hint = "raw code and `artifacts/`" if show_eval else "candidate modules and verification logs"
    settled_n, mature_n = len(ctx.settled_candidates), len(ctx.mature_candidates)
    promo = f"{mature_n}/{settled_n}" if settled_n else "0/0"
    runtime_txt = (
        f"Runtime and spend so far: {_format_budget_and_spend_summary(ctx, own_first=True)}"
        if include_spend
        else f"Runtime so far: {int(ctx.usage.active_seconds or 0)}s active elapsed"
    )
    lines = [
        f"Here is the live on-disk picture for session `{ctx.session_dir.name}` (please open the {hint} directly before reading any author narrative).{wake_txt}",
        *_build_screen1_footprint_lines(ctx, pulses=pulses, review_tree_delta=review_tree_delta),
        f"- {runtime_txt}. Settled candidate promotions: {promo}.",
    ]

    cur_elapsed = float(ctx.eff_budget.effective_elapsed_seconds or ctx.usage.active_seconds or 0.0)
    if show_eval:
        exec_eff = pool_mod.summarize_execution_efficiency(ctx.items)
        scored = [
            it
            for it in ctx.items
            if it.prior_stage_evaluations or any(m.value is not None for m in it.measurements)
        ]
        if not scored:
            lines.append(
                f"- Cumulative evaluation ledger (unmasked since session start): 0 formal `Experimenter` "
                f"evaluations recorded ({int(cur_elapsed)}s elapsed, zero scored nodes)."
            )
        else:
            non_base = sum(1 for it in scored if it.exploration_id != BASELINE_ID)
            ev_ts = [
                float(it.measured_at_seconds) for it in scored if it.measured_at_seconds is not None
            ]
            since_ev = max(0, int(cur_elapsed - max(ev_ts, default=0.0)))
            mat_ts = [
                float(t)
                for it in ctx.mature_candidates
                if (t := it.completed_at_seconds or it.measured_at_seconds) is not None
            ]
            since_mat = f"0 non-baseline `mature` promotions across {int(cur_elapsed)}s runtime"
            if mat_ts:
                since_mat = f"{max(0, int(cur_elapsed - max(mat_ts)))}s since last promoted `mature` candidate"
            launch_clause = (
                f" Launch modes: {exec_eff.format_summary(is_zh=False)}."
                if exec_eff.total_runs > 0
                else ""
            )
            lines.append(
                f"- Cumulative evaluation ledger (unmasked since session start): {len(scored)} scored "
                f"node(s) ({non_base} non-baseline), {since_ev}s since last evaluation, {since_mat}.{launch_clause}"
            )
        _, queue_backlog_line = _summarize_evaluation_queue_backlog(ctx)
        if queue_backlog_line:
            lines.append(queue_backlog_line)

    if ctx.workflow_summary_lines:
        lines.extend(ctx.workflow_summary_lines)
    elif not show_eval:
        active_st = pool_mod.ACTIVE_EXPLORATION_STATUSES
        active_n = sum(
            1 for it in ctx.items if it.exploration_id != BASELINE_ID and it.status in active_st
        )
        lines.append(
            f"- Candidate progress ledger (unmasked since session start): {settled_n} settled "
            f"candidate(s) ({mature_n} promoted `mature`), {active_n} active checkout(s) in flight."
        )

    if prior_expectation:
        exp_txt = (
            str(prior_expectation.get("expected_delta_evidence") or "").strip() or "none recorded"
        )
        reason_txt = format_human_wake_reasons(
            str(prior_expectation.get("prior_due_reason") or "").strip() or "initial"
        )
        prev = prior_expectation.get("last_checkin_metrics")
        pmap = prev if isinstance(prev, Mapping) else {}
        specs = (
            ("elapsed_seconds", "elapsed", "s"),
            ("nodes_total", "total nodes", ""),
            ("settled_nodes", "settled", ""),
            ("mature_non_baseline", "promoted mature", ""),
            ("cached_fulltext_papers", "unpacked papers", ""),
            ("cached_external_repos", "cloned repos", ""),
            ("compactions", "compactions", ""),
        )
        d_parts = [
            f"{lbl} {_coerce_int(metrics.get(k)) - _coerce_int(pmap.get(k)):+d}{s} (now {_coerce_int(metrics.get(k))}{s})"
            for k, lbl, s in specs
        ]
        lines.append(
            f"- What changed since our last check-in (triggered earlier by {reason_txt}): "
            f"last time you expected `{exp_txt}`. Since then on disk: {', '.join(d_parts)}."
        )

    def step_age_seconds(entry: Mapping[str, object] | None) -> int | None:
        raw = (entry or {}).get("turn_started_at_seconds")
        if isinstance(raw, int | float) and not isinstance(raw, bool):
            return max(0, int(cur_elapsed - float(raw)))
        return None

    b_left = _coerce_int(metrics["budget_remaining_seconds"])
    b_txt = f"{b_left}s remaining" if b_left >= 0 else "unbounded time budget"
    slot_comp = (
        ", ".join(f"{p.member} ({p.compaction_events}x)" for p in pulses if p.compaction_events > 0)
        or "none"
    )
    pulsed = {p.member for p in pulses}
    unpulsed: list[str] = []
    for m, e in ctx.agent_states.items():
        if m not in pulsed and e.get("role") != "Coordinator" and e.get("state") == "running":
            age_s = step_age_seconds(e)
            age_lbl = f"{age_s}s in step" if age_s is not None else "running"
            m_skills, _ = _resolve_member_skills(ctx, m)
            m_kbs = _resolve_member_knowledge_bases(ctx, m)
            sk_lbl = f", skills: {', '.join(f'`{s}`' for s in m_skills)}" if m_skills else ""
            kb_lbl = f", knowledge_bases: {', '.join(f'`{kb}`' for kb in m_kbs)}" if m_kbs else ""
            unpulsed.append(
                f"`{m}` on `{e.get('step') or 'active_turn'}` ({age_lbl}{sk_lbl}{kb_lbl})"
            )
    unsettled_txt = f"; active unsettled steps: {'; '.join(unpulsed)}" if unpulsed else ""
    eval_dur_txt = f" ({full_eval_clause})" if show_eval else ""
    lines.append(
        f"- Pacing and context health: {metrics['elapsed_seconds']}s elapsed ({b_txt}), "
        f"settling {metrics['pace_settled_per_min']} node(s)/min with median node duration "
        f"{metrics['node_duration_p50_sec']}s{eval_dur_txt}; in-flight context compactions: {slot_comp}{unsettled_txt}."
    )

    sh_root = ctx.session_dir / SHARED_DIR_NAME
    intent_txt = _format_shared_doc(
        sh_root / "operator_intent.md", "shared/operator_intent.md", "missing"
    )
    cache_txt = (
        f"{metrics['cached_fulltext_papers']} unpacked full-text paper(s) in `cache/literature/`, "
        f"{metrics['cached_external_repos']} cloned external repo(s) in `cache/repos/`"
    )
    skills_anchor_txt = ""
    if ctx.session_skills_dir is not None and ctx.session_skill_slugs:
        skills_list_txt = ", ".join(f"`{s}`" for s in ctx.session_skill_slugs)
        skills_anchor_txt = (
            f", snapshotted session skills in `{ctx.session_skills_dir}` ({skills_list_txt})"
        )
    if ctx.session_knowledge_bases_dir is not None and ctx.session_knowledge_base_slugs:
        kbs_list_txt = ", ".join(f"`{kb}`" for kb in ctx.session_knowledge_base_slugs)
        skills_anchor_txt += (
            f", snapshotted session knowledge bases in `{ctx.session_knowledge_bases_dir}` "
            f"({kbs_list_txt})"
        )
    distinct_files: set[str] = set()
    recent_list: list[str] = []
    if ctx.pool is not None and ctx.settled_candidates:
        recent_ids = {it.exploration_id for it in ctx.settled_candidates[-5:] if it.exploration_id}
        for item in ctx.settled_candidates:
            if not (eid := item.exploration_id):
                continue
            deltas = _item_deltas(ctx, item)
            distinct_files.update(rel for rel, _, _ in deltas)
            if eid in recent_ids:
                shown = (
                    ", ".join(f"`{rel}` (+{a}/-{r})" for rel, a, r in deltas[:3])
                    if deltas
                    else "0 files (+0/-0)"
                )
                more = f" (+{len(deltas) - 3} more)" if len(deltas) > 3 else ""
                recent_list.append(f"#{eid} [{item.status}]: {shown}{more}")
    recent_touches = "; ".join(recent_list) if recent_list else "none yet"
    net_tag = metrics["network_reachability"]

    if show_eval:
        prof_txt = _format_shared_doc(
            sh_root / "target_profile.md", "shared/target_profile.md", "not written yet"
        )
        opt_docs = "".join(
            f", {_format_shared_doc(sh_root / n, f'shared/{n}')}"
            for n in ("research_corpus.md", "experiment_runbook.md")
            if (sh_root / n).is_file()
        )
        lm_txt = "no external anchors declared yet (open frontier anchored on #0 and target_profile invariants)"
        if ctx.landmarks:
            has_lm_json = (sh_root / REFERENCE_LANDMARKS_FILENAME).is_file()
            lm_src = (
                "from task requirements + `shared/reference_landmarks.json`"
                if has_lm_json
                else "from task requirements"
            )
            lm_txt = f"{len(ctx.landmarks)} external reference anchor(s) ({lm_src})"
        promo_entries: list[str] = []
        for it in ctx.mature_candidates[-5:]:
            ieid, ad = it.exploration_id or "?", set(it.adopted_conditions)
            if not ad:
                promo_entries.append(f"#{ieid} stepping-stone")
                continue
            prim = next(
                (
                    m
                    for m in it.measurements
                    if m.condition in ad and m.status == "valid" and m.value is not None
                ),
                None,
            )
            if prim is None or prim.value is None:
                promo_entries.append(f"#{ieid} (unmeasured)")
                continue
            usuf = f" {prim.unit}" if prim.unit else ""
            p_summary = mc.resolve_parent_metric_anchors(
                it,
                mc.comparison_key(prim),
                ctx.items_by_id,
                same_run_controls=prim.parents,
            )
            strongest_p = p_summary.strongest_parent
            if strongest_p is not None:
                rid, rval = strongest_p.resolved_id, strongest_p.value
                r_lbl = (
                    f"strongest parent #{rid}"
                    if len(p_summary.anchors) > 1
                    else (f"ancestor #{rid}" if strongest_p.is_ancestor_fallback else f"#{rid}")
                )
            elif (fb := frontier.baselines_by_key.get(mc.comparison_key(prim))) is not None:
                rid, rval = fb.source.exploration_id, fb.value
                r_lbl = f"#{rid}"
            else:
                rid, rval, r_lbl = BASELINE_ID, None, f"#{BASELINE_ID}"
            v_txt = f"{mc.format_landmark_number(prim.value)}{usuf}"
            if rval is None:
                promo_entries.append(f"#{ieid} {v_txt}")
            else:
                pct = mc.relative_improvement_percent(prim, rval)
                p_txt = f" / {mc.format_improvement_percent(pct)}" if pct is not None else ""
                promo_entries.append(
                    f"#{ieid} {v_txt} ({mc.format_landmark_number(prim.value - rval, signed=True)}{usuf}{p_txt} vs {r_lbl})"
                )
        promos = ", ".join(promo_entries) or "none yet"
        streak_parts: list[str] = []
        if (sr := _coerce_int(metrics["local_self_retire_streak"])) > 0:
            streak_parts.append(
                f"{sr} consecutive unilateral self-retirement(s) without Checker review"
            )
        if (zhw := _coerce_int(metrics["zero_hardware_retire_streak"])) > 0:
            streak_parts.append(
                f"{zhw} trailing zero-hardware local self-retirement(s) (`has_experiment=False`)"
            )
        streaks = "".join(f"{s}, " for s in streak_parts)
        adv_lbl = (
            "settled node(s) without crossing an unbeaten floor/leaderboard target"
            if frontier.has_unmet_milestone
            else "settled node(s) since last primary frontier advance"
        )
        cand_total, ext_grounded, mech_fams, closed_streak = pool_mod.summarize_research_grounding(
            ctx.items
        )
        grounding_clause = ""
        if cand_total > 0:
            streak_note = (
                f", trailing zero-external-source streak: {closed_streak}"
                if closed_streak > 0
                else ""
            )
            grounding_clause = (
                f"; candidate research grounding: {ext_grounded}/{cand_total} non-baseline node(s) "
                f"cite external primary sources across {mech_fams} mechanism family(ies){streak_note}"
            )
        lines.append(
            f"- Primary research and shared anchors (network is `{net_tag}`): {metrics['study_rounds']} study round(s) "
            f"completed, {cache_txt}{skills_anchor_txt}, {intent_txt}, {prof_txt}{opt_docs}, and {lm_txt}{grounding_clause}."
        )
        if skill_diag_line := _build_skills_and_diagnostic_artifacts_line(ctx):
            lines.append(skill_diag_line)
        lines.append(
            f"- Exploration file-touch diversity and promotion momentum: {len(distinct_files)} distinct workspace file(s) "
            f"modified across {settled_n} settled candidate(s), {mature_n} promoted non-baseline node(s) ({promos}), "
            f"{metrics['settled_since_primary_advance']} {adv_lbl}, {streaks}{metrics['untested_corpus_leads']} "
            f"untested lead(s) waiting in `shared/research_corpus.md`; recent settled touches: {recent_touches}."
        )
    else:
        lines.append(
            f"- Task requirements and primary cache anchors (network is `{net_tag}`): {intent_txt}, {cache_txt}{skills_anchor_txt}."
        )
        if skill_diag_line := _build_skills_and_diagnostic_artifacts_line(ctx):
            lines.append(skill_diag_line)
        lines.append(
            f"- Candidate file-touch diversity and promotion momentum: {len(distinct_files)} distinct file(s) modified "
            f"across {settled_n} settled candidate(s), {mature_n} promoted non-baseline `mature` candidate(s); "
            f"recent settled touches: {recent_touches}."
        )

    if show_eval or any(it.exploration_id != BASELINE_ID for it in ctx.items):
        pol = ctx.exploration_policy
        cadence_txt = pool_mod.format_synthesis_cadence_summary(
            ctx.items,
            max_inflight_merges=pol.max_inflight_syntheses,
            min_non_merge_spacing=pol.min_non_merge_nodes_between_syntheses,
        )
        ovr_tag = " (runtime override active)" if pol.has_overrides else ""
        lines.append(
            f"- Search-tree synthesis cadence and restudy policy{ovr_tag}: {cadence_txt}; "
            f"impasse restudy streak `{pol.impasse_restudy_streak}`."
        )

    if reanchor := [p.member for p in pulses if p.compactions_since_principle_read >= 1]:
        p_txt = "the primary principle guides"
        if principle_reanchor_paths:
            p_txt = ", ".join(f"`{p}`" for p in principle_reanchor_paths)
        lines.append(
            f"- Compaction drift watch: {', '.join(f'`{m}`' for m in reanchor)} compacted context without yet re-reading {p_txt}."
        )
    if first_lap_summary:
        rh = first_lap_summary.get("verification_horizon_sec")
        h_txt = "on the next settled post-switch wave"
        if isinstance(rh, int | float) and not isinstance(rh, bool) and int(rh) > 0:
            h_txt = f"within {int(rh)}s"
        lines.append(
            f"- Active workflow-switch first-lap hypothesis: mounted `{first_lap_summary.get('switched_workflow_dir', '')}` "
            f"targeting {first_lap_summary.get('target_mechanism', '')}; we expect {first_lap_summary.get('expected_observable_delta', '')} "
            f"{h_txt} (falsified if {first_lap_summary.get('falsification_signal', '')}); "
            f"{first_lap_summary.get('slots_on_active_workflow', 0)} slot(s) currently run the new workflow and "
            f"{first_lap_summary.get('slots_pinned_to_legacy_workflow', 0)} legacy slot(s) are still draining."
        )

    if show_eval:
        hdr = "\nWhere the numbers stand against `#0` baseline:"
        if ctx.landmarks:
            hdr = "\nWhere the numbers stand against `#0` and external floors/targets:"
        lines.extend([hdr, *frontier.rows])

    lines.extend(
        _build_inspected_nodes_lines(
            ctx,
            candidate_ids=candidate_ids,
            frontier=frontier,
            show_eval_pool=show_eval,
            include_spend=include_spend,
            pulses=pulses,
        )
    )
    if shared_diffs := ledger_mod.collect_session_shared_diff_lines(ctx.session_dir):
        lines.extend(["\nShared directory changes since baseline:", *shared_diffs])

    if ctx.hardware_leases:
        lease_summaries: list[str] = []
        for lrow in ctx.hardware_leases:
            lid = str(lrow.get("item_id") or "?")
            lowner = str(lrow.get("owner") or "unassigned")
            raw_u = lrow.get("units")
            u_list = [str(u) for u in raw_u] if isinstance(raw_u, list) else []
            u_txt = ", ".join(f"`{u}`" for u in u_list) or "none"
            lpid = lrow.get("pid")
            if isinstance(lpid, int) and not isinstance(lpid, bool) and lpid > 0:
                lrunning = False
                with suppress(OSError, ValueError):
                    lrunning = psutil.pid_exists(lpid)
            else:
                lrunning = bool(lrow.get("pid_running"))
            if lrunning and lpid is not None:
                status_txt = f"detached PID {lpid} running"
            elif lpid is not None:
                status_txt = f"PID {lpid} exited (hardware lease idle)"
            else:
                status_txt = "no detached PID active (hardware lease idle)"
            lease_summaries.append(f"`#{lid}` on {u_txt} ({lowner}, {status_txt})")
        lines.append(f"- Held hardware leases on disk: {'; '.join(lease_summaries)}.")

    if pulses:
        lines.append("\nLive in-flight worker activity right now:")
        for p in pulses:
            deg = " (3+ context compactions)" if p.compaction_events >= 3 else ""
            its = ", ".join(f"`#{i}`" for i in p.item_ids) if p.item_ids else "none"
            p_skills, p_spec = _resolve_member_skills(ctx, p.member, pulse=p)
            p_kbs = _resolve_member_knowledge_bases(ctx, p.member, pulse=p)
            spec_clause = f"; specialty: {p_spec!r}" if p_spec else ""
            skills_clause = (
                f"; mounted skills: {', '.join(f'`{s}`' for s in p_skills)}"
                if p_skills
                else ("; mounted skills: none" if ctx.session_skill_slugs else "")
            )
            kbs_clause = (
                f"; mounted knowledge_bases: {', '.join(f'`{kb}`' for kb in p_kbs)}"
                if p_kbs
                else ("; mounted knowledge_bases: none" if ctx.session_knowledge_base_slugs else "")
            )
            tx = (
                f"; live transcript (`session.jsonl`): `{p.transcript_path}`"
                if p.transcript_path
                else ""
            )
            age_s = step_age_seconds(ctx.agent_states.get(p.member))
            age_txt = f"{age_s}s in current turn, " if age_s is not None else ""
            slice_txt = (
                f" [{p.turn_file_slice_reads} slice(s), {p.turn_micro_slice_reads} <=120L]"
                if p.turn_file_slice_reads > 0
                else ""
            )
            lease_txt = ""
            if p.leased_units:
                run_n = len(p.running_leased_units)
                idle_n = len(p.idle_leased_units)
                idle_tag = (
                    f", idle={', '.join(f'`{u}`' for u in p.idle_leased_units)}"
                    if idle_n > 0
                    else ""
                )
                lease_txt = (
                    f", held hardware units={len(p.leased_units)} "
                    f"({run_n} with running detached PID, {idle_n} idle{idle_tag})"
                )
            lines.append(
                f"- `{p.member}` is `{p.state}` on step `{p.step}` (items: {its}{spec_clause}{skills_clause}{kbs_clause}){deg}: "
                f"{age_txt}this turn {p.turn_tool_calls} tool call(s) "
                f"(reads={p.turn_read_calls}{slice_txt}, writes={p.turn_write_calls}, execs={p.turn_exec_calls}); "
                f"conversation total {p.tool_calls_total} tool call(s) / {p.call_count} LLM call(s), "
                f"{format_token_count(p.active_tokens)} active tokens ({format_usd(p.active_cost_usd)}), "
                f"{p.compaction_events} compaction(s), "
                f"{p.writes_since_last_exec} write(s) since last exec, error streak {p.consecutive_tool_error_streak}"
                f"{lease_txt}, "
                f"workspace diff +{p.workspace_added_lines}/-{p.workspace_deleted_lines} across "
                f"{p.workspace_files_changed} file(s) (+{p.workspace_untracked_files} untracked){tx}."
            )
    return "\n".join(lines)


def build_global_situation_snapshot(workflow: TaskPoolWorkflow) -> str:
    """Build a zero-LLM read-only live team and frontier status summary for `Coordinator` turns."""
    sdir = workflow.session_directory
    has_db = (sdir / pool_mod.EXPLORATIONS_DIR_NAME / pool_mod.EXPLORATION_DB_FILENAME).is_file()
    items = (
        workflow.exploration_pool.list()
        if not workflow.exploration_pool.read_only or has_db
        else []
    )
    ctx = _load_session_telemetry_context(
        sdir,
        items=items,
        usage=workflow.cached_usage_summary,
        active_seconds=workflow.task.elapsed_seconds,
    )
    counts: dict[str, int] = {}
    retired: list[str] = []
    for it in ctx.items:
        counts[it.status] = counts.get(it.status, 0) + 1
        if it.status == "retired" and it.exploration_id != BASELINE_ID:
            reason = " ".join((it.branch_stop_reason or "falsified or retired").split())[:140]
            retired.append(f"- `#{it.exploration_id}` ({it.name}): {reason}")

    kb = KnowledgeBase(
        sdir,
        builtin_roots=(workflow.effective_knowledge_base_roots() or workflow.knowledge_base_dirs),
    )
    kb_n = len(kb.list_session("knowledge")) + len(kb.list_session("meta-knowledge"))
    mounted_pkg_clause = (
        f"; {len(ctx.session_knowledge_base_slugs)} mounted knowledge package(s) "
        f"({', '.join(f'`{slug}`' for slug in ctx.session_knowledge_base_slugs)})"
        if ctx.session_knowledge_base_slugs
        else ""
    )
    counts_txt = (
        ", ".join(f"{v} {k}" for k, v in sorted(counts.items())) or "no nodes registered yet"
    )
    lines = [
        "Current session snapshot on disk:",
        f"- Runtime and budgets: {_format_budget_and_spend_summary(ctx, own_first=False)}.",
        f"- Exploration tree: {counts_txt}; {kb_n} session knowledge article(s){mounted_pkg_clause}; {len(WatchdogReports(sdir).list())} Watchdog review(s) logged.",
    ]
    if ctx.uses_experimenter or any(
        it.measurements or it.prior_stage_evaluations for it in ctx.items
    ):
        pol = ctx.exploration_policy
        cadence_txt = pool_mod.format_synthesis_cadence_summary(
            ctx.items,
            max_inflight_merges=pol.max_inflight_syntheses,
            min_non_merge_spacing=pol.min_non_merge_nodes_between_syntheses,
        )
        ovr_tag = " (runtime override active)" if pol.has_overrides else ""
        lines.append(
            f"- Search-tree synthesis and restudy policy{ovr_tag}: {cadence_txt}; "
            f"impasse restudy streak `{pol.impasse_restudy_streak}`."
        )
        exec_eff = pool_mod.summarize_execution_efficiency(ctx.items)
        if exec_eff.total_runs > 0:
            lines.append(f"- Evaluation launch & warm/hot reuse: {exec_eff.format_summary()}.")
        _, queue_backlog_line = _summarize_evaluation_queue_backlog(ctx)
        if queue_backlog_line:
            lines.append(queue_backlog_line)
    if skill_diag_line := _build_skills_and_diagnostic_artifacts_line(ctx):
        lines.append(skill_diag_line)
    if (stop := task_state.read_task_stop(sdir)) is not None:
        lines.append(f"- Recorded stop state: `{stop.cause}` ({stop.reason}).")

    if ctx.uses_experimenter or any(
        it.measurements or it.prior_stage_evaluations for it in ctx.items
    ):
        frontier = summarize_frontier_ledger(
            ctx.items, landmarks=ctx.landmarks, session_directory=sdir
        )
        hdr = (
            "\nCurrent scores against `#0` and external reference anchors:"
            if ctx.landmarks
            else "\nCurrent scores against `#0` baseline:"
        )
        lines.extend([hdr, *frontier.rows])
    elif ctx.workflow_summary_lines:
        lines.extend(ctx.workflow_summary_lines)

    agent_lines: list[str] = []
    for m, e in ctx.agent_states.items():
        if e.get("role") != "Coordinator" and e.get("state") != "retired":
            raw_ids = e.get("item_ids")
            its = (
                ", ".join(f"`#{i}`" for i in raw_ids)
                if isinstance(raw_ids, list) and raw_ids
                else "none"
            )
            m_skills, m_spec = _resolve_member_skills(ctx, m)
            m_kbs = _resolve_member_knowledge_bases(ctx, m)
            spec_tag = f", specialty {m_spec!r}" if m_spec else ""
            sk_tag = (
                f", skills: {', '.join(f'`{s}`' for s in m_skills)}"
                if m_skills
                else (", skills: none" if ctx.session_skill_slugs else "")
            )
            kb_tag = (
                f", knowledge_bases: {', '.join(f'`{kb}`' for kb in m_kbs)}"
                if m_kbs
                else (", knowledge_bases: none" if ctx.session_knowledge_base_slugs else "")
            )
            agent_lines.append(
                f"- `{m}` ({e.get('role')}{spec_tag}): `{e.get('state')}` at step `{e.get('step') or 'idle'}` (items: {its}{sk_tag}{kb_tag})"
            )
    if agent_lines:
        lines.extend(["\nLive team members and what each slot is doing:", *agent_lines])
    if retired:
        lines.extend(["\nRecently falsified or retired branches:", *retired[-4:]])
    return "\n".join(lines)


def collect_session_telemetry_metrics(
    session_directory: Path,
    *,
    pulses: Sequence[MemberInFlightPulse] = (),
    network_reachability: str | None = None,
    items: Sequence[ExplorationItem] | None = None,
    _ctx: _SessionTelemetryContext | None = None,
    _full_eval_p50: float | None = None,
) -> dict[str, int | float | str]:
    """Collect deterministic physical pacing, corpus cache, and spend-split telemetry metrics."""
    ctx = _ctx or _load_session_telemetry_context(session_directory, items=items)
    full_p50 = _full_eval_p50
    if _ctx is None:
        full_p50, _ = summarize_full_evaluation_durations(
            ctx.items, active_seconds=ctx.usage.active_seconds
        )
    elapsed = int(ctx.eff_budget.effective_elapsed_seconds or ctx.usage.active_seconds or 0)
    t_budget = ctx.eff_budget.budgets.time_budget
    lit_dir, repos_dir = resolve_cache_subdirs(ctx.session_dir)
    papers_n, repos_n = count_cached_corpus_entries(literature_dir=lit_dir, repos_dir=repos_dir)
    act_s = ctx.usage.active_seconds
    durs = [
        d
        for it in ctx.settled_candidates
        if (d := it.node_duration_seconds(act_s)) is not None and d >= 0
    ]
    env_net = os.environ.get(NETWORK_REACHABILITY_ENV_VAR, "").strip().lower()
    ckpt_net = str(ctx.checkpoint_data.get("network_reachability") or "").strip()
    net_state = network_reachability or env_net or ckpt_net or "unknown"
    corpus_file = ctx.session_dir / SHARED_DIR_NAME / "research_corpus.md"
    sp = ctx.spend_split
    settled_n = len(ctx.settled_candidates)
    hardware_settled_n = sum(
        1 for it in ctx.settled_candidates if not pool_mod.is_zero_hardware_local_retirement(it)
    )
    exec_eff = pool_mod.summarize_execution_efficiency(ctx.items)
    _, ext_grounded, mech_fams, closed_streak = pool_mod.summarize_research_grounding(ctx.items)
    queue_stats, _ = _summarize_evaluation_queue_backlog(ctx)
    return {
        "elapsed_seconds": elapsed,
        "budget_remaining_seconds": max(0, int(t_budget - elapsed)) if t_budget is not None else -1,
        "nodes_total": len(ctx.items),
        "exploring_nodes": queue_stats["exploring_nodes"],
        "queued_for_experiment_nodes": queue_stats["queued_nodes"],
        "non_deferred_queued_nodes": queue_stats["non_deferred_queued_nodes"],
        "tier1_screen_verified_full_queued_nodes": queue_stats["tier1_queued_nodes"],
        "experimenting_nodes": queue_stats["experimenting_nodes"],
        "experiment_resource_units": queue_stats["total_units"],
        "free_experiment_units": queue_stats["free_units"],
        "oldest_queued_wait_seconds": queue_stats["oldest_wait_seconds"],
        "idle_units_with_queue_seconds": queue_stats["idle_gap_seconds"],
        "estimated_queue_drain_seconds": queue_stats["estimated_drain_seconds"],
        "settled_nodes": settled_n,
        "hardware_settled_nodes": hardware_settled_n,
        "mature_non_baseline": len(ctx.mature_candidates),
        "settled_since_primary_advance": pool_mod.compute_settled_since_primary_advance(
            ctx.items, landmarks=ctx.landmarks
        ),
        "local_self_retire_streak": pool_mod.count_trailing_local_self_retirements(ctx.items),
        "zero_hardware_retire_streak": pool_mod.count_trailing_zero_hardware_retirements(ctx.items),
        "closed_door_zero_ref_streak": closed_streak,
        "externally_grounded_nodes": ext_grounded,
        "distinct_mechanism_families": mech_fams,
        "hot_reload_runs": exec_eff.hot_reload_runs,
        "warm_reuse_runs": exec_eff.warm_reuse_runs,
        "cold_start_runs": exec_eff.cold_start_runs,
        "startup_load_seconds": exec_eff.startup_load_seconds,
        "active_eval_seconds": exec_eff.active_eval_seconds,
        "untested_corpus_leads": len(extract_session_untested_leads(corpus_file, ctx.items)),
        "study_rounds": _coerce_int(ctx.checkpoint_data.get("study_rounds")),
        "network_reachability": net_state,
        "cached_fulltext_papers": papers_n,
        "cached_external_repos": repos_n,
        "compactions": sum(p.compaction_events for p in pulses),
        "node_duration_p50_sec": round(float(median(durs)), 1) if durs else 0.0,
        "full_eval_node_duration_p50_sec": full_p50 if full_p50 is not None else 0.0,
        "pace_settled_per_min": round(settled_n / max(elapsed / 60.0, 1.0), 3)
        if elapsed > 0
        else 0.0,
        "total_tokens": ctx.usage.total.total_tokens,
        "total_cost_usd": round(ctx.usage.total.cost_usd, 4),
        "worker_tokens": sp.worker_usage.total_tokens,
        "worker_cost_usd": round(sp.worker_usage.cost_usd, 4),
        "oversight_tokens": sp.oversight_usage.total_tokens,
        "oversight_cost_usd": round(sp.oversight_usage.cost_usd, 4),
        "oversight_share_pct": round(sp.oversight_share_pct, 2),
    }


def summarize_full_evaluation_durations(
    items: Sequence[ExplorationItem],
    *,
    active_seconds: float | None = None,
    limit: int = 5,
) -> tuple[float | None, str]:
    """Return `(median_full_node_seconds, prose_summary)` for settled nodes with valid full evaluations."""
    full_nodes = [
        it
        for it in items
        if it.exploration_id != BASELINE_ID
        and it.reused_from is None
        and it.status in ("mature", "retired")
        and any(m.status == "valid" and m.value is not None for m in it.measurements)
    ]
    if not full_nodes:
        return None, "no settled full evaluations yet"

    node_durs, eval_durs, recent = [], [], []
    tail_start = max(0, len(full_nodes) - limit)
    for idx, item in enumerate(full_nodes):
        tot, exp = item.node_duration_seconds(active_seconds), item.total_experiment_seconds()
        if (eff := float(tot) if tot is not None and tot > 0 else float(exp)) > 0:
            node_durs.append(eff)
        if exp > 0:
            eval_durs.append(float(exp))
        if idx >= tail_start:
            eid = item.exploration_id or "?"
            if tot and tot > 0 and exp > 0:
                recent.append(f"#{eid} {round(tot)}s total ({exp}s eval)")
            elif tot and tot > 0:
                recent.append(f"#{eid} {round(tot)}s total")
            elif exp > 0:
                recent.append(f"#{eid} {exp}s eval")

    if not node_durs:
        return None, "no measured full-evaluation durations yet"
    p50 = round(float(median(node_durs)), 1)
    ev_txt = f", eval p50 {round(float(median(eval_durs)), 1)}s" if eval_durs else ""
    rec_txt = f": {', '.join(recent)}" if recent else ""
    return p50, f"full-eval node p50 {p50}s{ev_txt}; recent full evaluations{rec_txt}"


def write_workflow_telemetry_summary(
    session_dir: Path, lines: Sequence[str], *, uses_experimenter: bool
) -> Path:
    """Persist workflow-authored objective progress bullets to `runtime/workflow/telemetry_summary.json`."""
    rt, wf = WorkflowConfig.RUNTIME_DIR_NAME, WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
    target = session_dir.expanduser().resolve() / rt / wf / WORKFLOW_TELEMETRY_SUMMARY_FILENAME
    payload = {
        "lines": [ln.strip() for ln in lines if isinstance(ln, str) and ln.strip()],
        "uses_experimenter": uses_experimenter,
    }
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(target, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return target


def resolve_cache_subdirs(session_dir: Path) -> tuple[Path, Path]:
    """Resolve `cache/literature` and `cache/repos` from `workflow.json` or standard project layout."""
    roots = [session_dir]
    if session_dir.parent.name == "subworkflows":
        roots.append(session_dir.parent.parent)
    for root_dir in roots:
        rec_file = root_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        if rec_file.is_file():
            with suppress(OSError, json.JSONDecodeError):
                rec = json.loads(rec_file.read_text(encoding="utf-8"))
                if (
                    isinstance(rec, Mapping)
                    and isinstance(saved := rec.get("cache_dir"), str)
                    and saved.strip()
                ):
                    croot = Path(saved.strip()).expanduser().resolve()
                    return croot / "literature", croot / "repos"

    sibling = session_dir.parent.parent / "cache"
    for cand in (sibling, session_dir.parent / "cache", session_dir / "cache"):
        if cand.is_dir():
            return cand / "literature", cand / "repos"
    return sibling / "literature", sibling / "repos"


# ------------------------------------------------------------------
# Unified session context loader & budget summary formatter
# ------------------------------------------------------------------


def _load_session_telemetry_context(
    session_directory: Path,
    *,
    items: Sequence[ExplorationItem] | None = None,
    usage: SessionUsageSummary | None = None,
    active_seconds: float | None = None,
    companion_session_directory: Path | None = None,
) -> _SessionTelemetryContext:
    """Load `ExplorationPool`, usage, merged budget, landmarks, and workflow capabilities once."""
    resolved = session_directory.expanduser().resolve()
    pool: ExplorationPool | None = None
    res_items: tuple[ExplorationItem, ...] = tuple(items) if items is not None else ()
    if (resolved / pool_mod.EXPLORATIONS_DIR_NAME / pool_mod.EXPLORATION_DB_FILENAME).is_file():
        with suppress(OSError, sqlite3.Error, ValueError):
            pool = ExplorationPool(resolved, read_only=True)
            if items is None:
                res_items = tuple(pool.list())
    by_id = {it.exploration_id: it for it in res_items if it.exploration_id is not None}
    settled = tuple(
        it
        for it in res_items
        if it.exploration_id != BASELINE_ID and it.status in ("mature", "retired")
    )
    res_usage = usage or spend_mod.collect_richer_session_usage(resolved, items=res_items)
    eff_budget = spend_mod.resolve_effective_session_budget_and_usage(
        resolved, own_usage=res_usage, active_seconds=active_seconds
    )
    res_split = spend_mod.compute_oversight_spend_breakdown(
        resolved, res_usage, companion_session_directory=companion_session_directory
    )
    rt_dir = resolved / WorkflowConfig.RUNTIME_DIR_NAME
    agent_states: dict[str, Mapping[str, object]] = {}
    hardware_leases: list[Mapping[str, object]] = []
    ordered_queued: list[Mapping[str, object]] = []
    exp_res_units = 0
    free_exp_units: int | None = None
    last_hw_busy: float | None = None
    if (states_file := rt_dir / "agent_states.json").is_file():
        with suppress(OSError, json.JSONDecodeError):
            payload = json.loads(states_file.read_text(encoding="utf-8"))
            if isinstance(payload, Mapping):
                if isinstance(hl := payload.get("hardware_leases"), list):
                    hardware_leases = [row for row in hl if isinstance(row, Mapping)]
                if isinstance(oq := payload.get("ordered_queued_experiments"), list):
                    ordered_queued = [row for row in oq if isinstance(row, Mapping)]
                if "experiment_resource_units" in payload:
                    exp_res_units = max(0, _coerce_int(payload.get("experiment_resource_units")))
                raw_free = payload.get("free_experiment_units")
                if isinstance(raw_free, int) and not isinstance(raw_free, bool):
                    free_exp_units = max(0, raw_free)
                raw_lhb = payload.get("last_hardware_busy_epoch")
                if (
                    isinstance(raw_lhb, int | float)
                    and not isinstance(raw_lhb, bool)
                    and float(raw_lhb) > 0.0
                ):
                    last_hw_busy = float(raw_lhb)
            for e in (
                payload.get("members")
                if isinstance(payload, Mapping) and isinstance(payload.get("members"), list)
                else ()
            ):
                if (
                    isinstance(e, Mapping)
                    and (wg := str(e.get("workgroup") or "").strip())
                    and (ag := str(e.get("agent") or "").strip())
                ):
                    agent_states[f"{wg}/{ag}"] = e
    if exp_res_units == 0:
        rev_for_units = task_state.read_latest_task_revision(resolved)
        if isinstance(rev_for_units, Mapping):
            sub_m = rev_for_units.get("task_submission", rev_for_units)
            cons_m = sub_m.get("constraints") if isinstance(sub_m, Mapping) else None
            res_m = cons_m.get("resources") if isinstance(cons_m, Mapping) else None
            exp_m = res_m.get("experiment_resources") if isinstance(res_m, Mapping) else None
            units_m = exp_m.get("units") if isinstance(exp_m, Mapping) else None
            if isinstance(units_m, Mapping):
                exp_res_units = len(units_m)

    wf_lines: tuple[str, ...] = ()
    exp_flag: bool | None = None
    sum_file = (
        rt_dir / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME / WORKFLOW_TELEMETRY_SUMMARY_FILENAME
    )
    if sum_file.is_file():
        with suppress(OSError, json.JSONDecodeError):
            if isinstance(sobj := json.loads(sum_file.read_text(encoding="utf-8")), Mapping):
                if isinstance(rl := sobj.get("lines"), list):
                    wf_lines = tuple(ln.strip() for ln in rl if isinstance(ln, str) and ln.strip())
                if isinstance(ue := sobj.get("uses_experimenter"), bool):
                    exp_flag = ue
    uses_exp = any(it.measurements or it.prior_stage_evaluations for it in res_items)
    if not uses_exp:
        if exp_flag is None:
            rec = read_session_workflow_record(resolved)
            spec = (
                str(rec.get("workflow_spec") or rec.get("workflow_name") or "").strip()
                if isinstance(rec, Mapping)
                else ""
            )
            if not spec and resolved.name.startswith("check-"):
                spec = resolved.name.removeprefix("check-").strip()
            if spec and spec != "generic":
                exp_flag = _EXPERIMENTER_CACHE.get(spec)
                if exp_flag is None:
                    with suppress(Exception):
                        wf_cls = loader.load_workflow_class(loader.canonicalize_workflow_spec(spec))
                        if isinstance(roles := getattr(wf_cls, "agent_roles", None), Mapping):
                            exp_flag = _EXPERIMENTER_CACHE[spec] = "Experimenter" in roles
        if exp_flag is None:
            rev = task_state.read_latest_task_revision(resolved)
            team = rev.get("agent_team") if isinstance(rev, Mapping) else None
            roles = team.get("roles") if isinstance(team, Mapping) else None
            if isinstance(roles, Mapping) and roles:
                exp_flag = "Experimenter" in roles
            else:
                obs = {
                    str(e.get("role") or "")
                    for e in agent_states.values()
                    if e.get("role") and e.get("role") != "Coordinator"
                }
                exp_flag = ("Experimenter" in obs) if obs else True
        uses_exp = exp_flag

    mature = tuple(it for it in settled if it.status == "mature")
    lms = tuple(task_state.read_reference_landmarks(resolved))
    ckpt = spend_mod.read_checkpoint_json(resolved)
    exp_policy = task_state.resolve_exploration_cadence_policy(
        resolved,
        checkpoint_data=ckpt,
    )
    snap_skills = load_snapshotted_session_skills(resolved)
    skills_dir = (session_skills_root(resolved) / "skills").resolve() if snap_skills else None
    skill_slugs = tuple(s.slug for s in snap_skills)
    snap_kbs = load_snapshotted_session_knowledge_bases(resolved)
    kbs_dir = session_knowledge_bases_root(resolved).resolve() if snap_kbs else None
    kb_slugs = tuple(kb.slug for kb in snap_kbs)
    return _SessionTelemetryContext(
        resolved,
        pool,
        res_items,
        by_id,
        settled,
        mature,
        res_usage,
        eff_budget,
        res_split,
        lms,
        ckpt,
        uses_exp,
        wf_lines,
        agent_states,
        tuple(hardware_leases),
        tuple(ordered_queued),
        exp_res_units,
        free_exp_units,
        last_hw_busy,
        skills_dir,
        skill_slugs,
        kbs_dir,
        kb_slugs,
        exp_policy,
    )


def _infer_queued_item_tier(item: ExplorationItem, mode: str) -> str:
    """Infer objective 4-tier queue priority label when reading legacy snapshots."""
    if item.exploration_id == BASELINE_ID:
        return "baseline"
    if mode == "screen":
        return "screen"
    has_screen_evidence = any(
        m.status in ("reference", "valid") and m.value is not None
        for stage in item.prior_stage_evaluations
        for m in stage.measurements
    ) or any(m.status == "reference" and m.value is not None for m in item.measurements)
    return "screen_verified_full" if has_screen_evidence else "unscreened_full"


def _summarize_evaluation_queue_backlog(
    ctx: _SessionTelemetryContext,
    *,
    now_epoch: float | None = None,
) -> tuple[dict[str, int], str]:
    """Compute evaluation-queue backlog, oldest wait age, idle-unit gap, and estimated drain time."""
    now = time.time() if now_epoch is None else now_epoch
    cur_elapsed = float(ctx.eff_budget.effective_elapsed_seconds or ctx.usage.active_seconds or 0.0)
    exploring_n = sum(1 for it in ctx.items if it.status == "exploring")
    experimenting_ids = [
        it.exploration_id for it in ctx.items if it.exploration_id and it.status == "experimenting"
    ]
    queued_items = [
        it for it in ctx.items if it.exploration_id and it.status == "queued_for_experiment"
    ]
    queued_by_id = {it.exploration_id: it for it in queued_items if it.exploration_id}

    leased_unit_set = {
        str(u).strip()
        for row in ctx.hardware_leases
        if isinstance(raw_u := row.get("units"), list)
        for u in raw_u
        if str(u).strip()
    }
    total_units = max(ctx.experiment_resource_units, len(leased_unit_set))
    free_units = (
        min(total_units, ctx.free_experiment_units)
        if ctx.free_experiment_units is not None and total_units > 0
        else max(0, total_units - len(leased_unit_set))
    )

    queue_rows: list[tuple[str, str, str, int, bool, int | None]] = []
    seen_q: set[str] = set()
    for row in ctx.ordered_queued_experiments:
        qid = str(row.get("item_id") or "").strip()
        if not qid or qid not in queued_by_id or qid in seen_q:
            continue
        seen_q.add(qid)
        q_it = queued_by_id[qid]
        mode = str(row.get("evaluation_mode") or "full").strip()
        tier = str(row.get("tier") or _infer_queued_item_tier(q_it, mode)).strip()
        req_u = max(1, _coerce_int(row.get("required_units")) or int(q_it.required_units))
        deferred = bool(row.get("deferred"))
        raw_qat = row.get("queued_at_epoch")
        wait_s = (
            max(0, round(now - float(raw_qat)))
            if isinstance(raw_qat, int | float)
            and not isinstance(raw_qat, bool)
            and float(raw_qat) > 0.0
            else None
        )
        queue_rows.append((qid, tier, mode, req_u, deferred, wait_s))
    for q_it in queued_items:
        qid = q_it.exploration_id or ""
        if not qid or qid in seen_q:
            continue
        seen_q.add(qid)
        tier = _infer_queued_item_tier(q_it, "full")
        wait_s = (
            max(0, round(cur_elapsed - float(q_it.started_at_seconds)))
            if q_it.started_at_seconds is not None and cur_elapsed >= float(q_it.started_at_seconds)
            else None
        )
        queue_rows.append((qid, tier, "full", max(1, int(q_it.required_units)), False, wait_s))

    non_deferred = [r for r in queue_rows if not r[4]]
    tier1_n = sum(1 for r in non_deferred if r[1] == "screen_verified_full")
    waits = [r[5] for r in non_deferred if r[5] is not None]
    oldest_wait_s = max(waits) if waits else 0

    idle_gap_s = 0
    if non_deferred and free_units > 0:
        if ctx.last_hardware_busy_epoch is not None and not leased_unit_set:
            idle_gap_s = max(0, round(now - ctx.last_hardware_busy_epoch))
            if oldest_wait_s > 0:
                idle_gap_s = min(idle_gap_s, oldest_wait_s) if idle_gap_s > 0 else oldest_wait_s
        elif oldest_wait_s > 0:
            idle_gap_s = oldest_wait_s

    recent_eval_secs = [
        int(it.experiment_duration_seconds)
        for it in ctx.items
        if it.reused_from is None
        and it.experiment_duration_seconds is not None
        and it.experiment_duration_seconds > 0
    ][-6:]
    per_run_s = round(float(median(recent_eval_secs))) if recent_eval_secs else 180
    exp_workers = max(
        1,
        sum(
            1
            for e in ctx.agent_states.values()
            if e.get("role") == "Experimenter" and e.get("state") not in ("retired", "failed")
        ),
    )
    est_drain_s = round(len(non_deferred) * per_run_s / exp_workers) if non_deferred else 0
    superseded = pool_mod.map_superseded_parents(ctx.items) if queue_rows else {}
    stats = {
        "exploring_nodes": exploring_n,
        "queued_nodes": len(queue_rows),
        "non_deferred_queued_nodes": len(non_deferred),
        "tier1_queued_nodes": tier1_n,
        "experimenting_nodes": len(experimenting_ids),
        "total_units": total_units,
        "free_units": free_units,
        "oldest_wait_seconds": oldest_wait_s,
        "idle_gap_seconds": idle_gap_s,
        "estimated_drain_seconds": est_drain_s,
    }
    if not queue_rows and not experimenting_ids and total_units <= 0:
        return stats, ""

    if queue_rows:
        entry_tags: list[str] = []
        for qid, tier, mode, req_u, deferred, wait_s in queue_rows[:8]:
            w_tag = f", waiting {wait_s}s" if wait_s is not None else ""
            d_tag = ", deferred" if deferred else ""
            u_tag = f", {req_u}u" if req_u > 1 else ""
            s_tag = f", {superseded[qid]}" if qid in superseded else ""
            entry_tags.append(f"`#{qid}` [{tier}, mode={mode}{u_tag}{w_tag}{d_tag}{s_tag}]")
        if len(queue_rows) > 8:
            entry_tags.append(f"+{len(queue_rows) - 8} more")
        q_clause = f"{len(queue_rows)} queued ({', '.join(entry_tags)})"
    else:
        q_clause = "0 queued"
    run_clause = (
        f"{len(experimenting_ids)} running ({', '.join(f'`#{eid}`' for eid in experimenting_ids)})"
        if experimenting_ids
        else "0 running"
    )
    unit_clause = (
        f"{free_units}/{total_units} hardware unit(s) free"
        if total_units > 0
        else "hardware units unconfigured"
    )
    extra_clauses: list[str] = []
    if non_deferred and free_units > 0:
        gap_lbl = f" for {idle_gap_s}s" if idle_gap_s > 0 else ""
        extra_clauses.append(
            f"IDLE HARDWARE WINDOW: {free_units} free unit(s) sitting unleased{gap_lbl} while {len(non_deferred)} candidate(s) wait in queue"
        )
    if oldest_wait_s > 0:
        extra_clauses.append(f"oldest queued wait {oldest_wait_s}s")
    if est_drain_s > 0:
        extra_clauses.append(f"estimated queue drain ~{est_drain_s}s (~{per_run_s}s/run)")
    tail_txt = f"; {'; '.join(extra_clauses)}" if extra_clauses else ""
    line = (
        f"- Evaluation queue backlog and hardware pipeline saturation: "
        f"{q_clause}; {run_clause}; {unit_clause}{tail_txt}."
    )
    return stats, line


def _resolve_member_skills(
    ctx: _SessionTelemetryContext,
    member_key: str,
    *,
    pulse: MemberInFlightPulse | None = None,
) -> tuple[tuple[str, ...], str | None]:
    """Resolve `(mounted_skill_slugs, specialty)` for `member_key` from pulse or `agent_states.json`."""
    clean_key = member_key.strip()
    entry = ctx.agent_states.get(clean_key)
    if entry is None and clean_key:
        short = clean_key.rsplit("/", 1)[-1]
        entry = next(
            (e for k, e in ctx.agent_states.items() if k.rsplit("/", 1)[-1] == short),
            None,
        )
    spec: str | None = None
    if pulse is not None and pulse.specialty:
        spec = pulse.specialty
    elif entry is not None and isinstance(raw_sp := entry.get("specialty"), str) and raw_sp.strip():
        spec = raw_sp.strip()

    if pulse is not None and pulse.mounted_skills:
        return pulse.mounted_skills, spec
    if entry is not None and "skills" in entry and isinstance(raw_sk := entry.get("skills"), list):
        return tuple(str(s).strip() for s in raw_sk if str(s).strip()), spec
    role_val = (pulse.role if pulse is not None and pulse.role else None) or (
        str(entry.get("role") or "") if entry is not None else ""
    )
    if role_val == "Checker":
        return (), spec
    return ctx.session_skill_slugs, spec


def _resolve_member_knowledge_bases(
    ctx: _SessionTelemetryContext,
    member_key: str,
    *,
    pulse: MemberInFlightPulse | None = None,
) -> tuple[str, ...]:
    """Resolve `mounted_knowledge_bases` slugs for `member_key` from pulse or `agent_states.json`."""
    clean_key = member_key.strip()
    entry = ctx.agent_states.get(clean_key)
    if entry is None and clean_key:
        short = clean_key.rsplit("/", 1)[-1]
        entry = next(
            (e for k, e in ctx.agent_states.items() if k.rsplit("/", 1)[-1] == short),
            None,
        )
    if pulse is not None and pulse.mounted_knowledge_bases:
        return pulse.mounted_knowledge_bases
    if (
        entry is not None
        and "knowledge_bases" in entry
        and isinstance(raw_kbs := entry.get("knowledge_bases"), list)
    ):
        return tuple(str(kb).strip() for kb in raw_kbs if str(kb).strip())
    role_val = (pulse.role if pulse is not None and pulse.role else None) or (
        str(entry.get("role") or "") if entry is not None else ""
    )
    if role_val == "Checker":
        return ()
    return ctx.session_knowledge_base_slugs


def _build_skills_and_diagnostic_artifacts_line(ctx: _SessionTelemetryContext) -> str:
    """Reconcile per-role mounted skills against on-disk `shared/` diagnostic and acceleration artifacts."""
    shared_dir = ctx.session_dir / SHARED_DIR_NAME
    snap_skills = load_snapshotted_session_skills(ctx.session_dir)
    snap_kbs = load_snapshotted_session_knowledge_bases(ctx.session_dir)
    standard_shared_docs = {
        "operator_intent.md",
        "decision_ledger.md",
        "target_profile.md",
        "experiment_runbook.md",
        "research_corpus.md",
        "reference_landmarks.json",
        "upstream_graduation.md",
        "latest_rsi_review.md",
    }
    artifact_entries: list[tuple[str, int, int]] = []
    now_epoch = time.time()
    if shared_dir.is_dir():
        with suppress(OSError):
            for p in sorted(shared_dir.rglob("*"), key=lambda entry: entry.as_posix()):
                if not p.is_file() or p.name.startswith("."):
                    continue
                rel = p.relative_to(shared_dir).as_posix()
                if rel.startswith(("messages/", "workgroups/")) or rel in standard_shared_docs:
                    continue
                st = p.stat()
                age_s = max(0, round(now_epoch - st.st_mtime))
                artifact_entries.append((rel, st.st_size, age_s))

    if not snap_skills and not snap_kbs and not artifact_entries:
        return ""

    role_mounts: dict[str, set[str]] = {}
    role_has_unfiltered: dict[str, bool] = {}
    role_kb_mounts: dict[str, set[str]] = {}
    role_seat_kb_mounts: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
    for m_key, m_entry in sorted(ctx.agent_states.items()):
        if m_entry.get("state") == "retired":
            continue
        role_name = str(m_entry.get("role") or "").strip()
        if not role_name or role_name in ("Coordinator", "Checker"):
            continue
        m_skills, _ = _resolve_member_skills(ctx, m_key)
        bucket = role_mounts.setdefault(role_name, set())
        bucket.update(m_skills)
        if m_skills and set(m_skills) == set(ctx.session_skill_slugs):
            role_has_unfiltered[role_name] = True
        if snap_kbs:
            m_kbs = _resolve_member_knowledge_bases(ctx, m_key)
            role_kb_mounts.setdefault(role_name, set()).update(m_kbs)
            seat_short = m_key.rsplit("/", 1)[-1]
            role_seat_kb_mounts.setdefault(role_name, []).append((seat_short, m_kbs))

    if (not role_mounts and snap_skills) or (not role_kb_mounts and snap_kbs):
        rev = task_state.read_latest_task_revision(ctx.session_dir)
        team = rev.get("agent_team") if isinstance(rev, Mapping) else None
        roles = team.get("roles") if isinstance(team, Mapping) else None
        if isinstance(roles, Mapping):
            need_skills = not role_mounts and bool(snap_skills)
            need_kbs = not role_kb_mounts and bool(snap_kbs)
            for role_name, allocs in roles.items():
                if role_name in ("Coordinator", "Checker") or not isinstance(allocs, list):
                    continue
                r_key = str(role_name)
                sk_bucket = role_mounts.setdefault(r_key, set()) if need_skills else None
                kb_bucket = role_kb_mounts.setdefault(r_key, set()) if need_kbs else None
                for alloc in allocs:
                    if not isinstance(alloc, Mapping) or alloc.get("quota") == 0:
                        continue
                    if sk_bucket is not None:
                        raw_sk = alloc.get("skills")
                        if isinstance(raw_sk, list) and raw_sk:
                            sk_bucket.update(str(s).strip() for s in raw_sk if str(s).strip())
                        else:
                            sk_bucket.update(ctx.session_skill_slugs)
                            role_has_unfiltered[r_key] = True
                    if kb_bucket is not None:
                        raw_kb = alloc.get("knowledge_bases")
                        if isinstance(raw_kb, list) and raw_kb:
                            kb_bucket.update(str(k).strip() for k in raw_kb if str(k).strip())
                        else:
                            kb_bucket.update(ctx.session_knowledge_base_slugs)

    role_parts: list[str] = []
    for role_name in sorted(role_mounts):
        mounted_set = sorted(role_mounts[role_name])
        if not mounted_set:
            role_parts.append(f"{role_name}: none")
        elif role_has_unfiltered.get(role_name) and len(mounted_set) > 4:
            shown = ", ".join(f"`{s}`" for s in mounted_set[:3])
            role_parts.append(f"{role_name}: all {len(mounted_set)} ({shown}, ...)")
        else:
            shown = ", ".join(f"`{s}`" for s in mounted_set[:5])
            more = f" (+{len(mounted_set) - 5} more)" if len(mounted_set) > 5 else ""
            role_parts.append(f"{role_name}: {shown}{more}")

    art_parts = [
        f"`shared/{rel}` ({sz / 1024.0:.1f} KB, updated {age}s ago)"
        for rel, sz, age in artifact_entries[:6]
    ]
    if len(artifact_entries) > 6:
        art_parts.append(f"+{len(artifact_entries) - 6} more in `shared/`")

    clauses: list[str] = []
    if role_parts:
        clauses.append("role skill mounts: " + "; ".join(role_parts))
    elif snap_skills:
        clauses.append(f"{len(snap_skills)} session skill(s) snapshotted")
    if snap_kbs:
        if role_kb_mounts:
            all_kb_set = set(ctx.session_knowledge_base_slugs)
            kb_role_parts: list[str] = []
            for r_name in sorted(role_kb_mounts):
                seat_rows = role_seat_kb_mounts.get(r_name, [])
                distinct_sets = {frozenset(kbs) for _, kbs in seat_rows}
                if len(seat_rows) > 1 and len(distinct_sets) > 1:
                    seat_bits: list[str] = []
                    for seat_name, seat_kbs in seat_rows[:6]:
                        if all_kb_set and set(seat_kbs) == all_kb_set and len(seat_kbs) > 2:
                            seat_bits.append(f"`{seat_name}`=all {len(seat_kbs)}")
                        elif seat_kbs:
                            seat_bits.append(
                                f"`{seat_name}`=[{', '.join(f'`{k}`' for k in seat_kbs)}]"
                            )
                        else:
                            seat_bits.append(f"`{seat_name}`=none")
                    if len(seat_rows) > 6:
                        seat_bits.append(f"+{len(seat_rows) - 6} more")
                    kb_role_parts.append(f"{r_name} (sharded: {', '.join(seat_bits)})")
                else:
                    kb_role_parts.append(
                        f"{r_name}: "
                        + (
                            ", ".join(f"`{kb}`" for kb in sorted(role_kb_mounts[r_name]))
                            if role_kb_mounts[r_name]
                            else "none"
                        )
                    )
            clauses.append("role knowledge_base mounts: " + "; ".join(kb_role_parts))
        else:
            clauses.append(
                "snapshotted knowledge_bases: " + ", ".join(f"`{kb.slug}`" for kb in snap_kbs)
            )
    if art_parts:
        clauses.append("on-disk `shared/` diagnostic/harness artifacts: " + ", ".join(art_parts))
    elif snap_skills:
        clauses.append("on-disk `shared/` diagnostic/harness artifacts: none produced yet")
    return f"- Skill mounts and diagnostic artifacts on disk: {' | '.join(clauses)}."


def _format_budget_and_spend_summary(ctx: _SessionTelemetryContext, *, own_first: bool) -> str:
    """Format elapsed runtime, merged token & USD spend, worker/oversight split, and node spend leaders.

    The node clause ranks `usage.by_node` (in-flight nodes included) and totals spend on nodes
    retired or still in flight since the latest session-native `mature` promotion in settlement
    order (imported `--reference` nodes rank oldest), leaving `Watchdog` and `Coordinator` to judge
    sunk cost causally rather than against a fixed ratio.
    """
    eb, usage, split = ctx.eff_budget, ctx.usage, ctx.spend_split
    b, cu = eb.budgets, eb.combined_usage.total
    split_txt = spend_mod.format_oversight_split_clause(split)
    spent_nodes = sorted(
        ((nid, u.cost_usd) for nid, u in usage.by_node.items() if u.cost_usd > 0),
        key=lambda row: -row[1],
    )
    if spent_nodes:
        leaders = ", ".join(
            f"`#{nid}` {format_usd(cost)} (`{it.status if (it := ctx.items_by_id.get(nid)) else 'unregistered'}`)"
            for nid, cost in spent_nodes[:3]
        )
        ranked = [
            it
            for _, it in sorted(
                enumerate(ctx.items), key=lambda e: pool_mod.item_settlement_order_key(e[0], e[1])
            )
        ]
        cut = max(
            (
                pos
                for pos, it in enumerate(ranked)
                if it.status == "mature" and it.exploration_id != BASELINE_ID
            ),
            default=-1,
        )
        sunk_ids = {
            it.exploration_id
            for pos, it in enumerate(ranked)
            if it.exploration_id not in (None, BASELINE_ID)
            and it.reused_from is None
            and it.status != "mature"
            and (pos > cut or it.status in pool_mod.ACTIVE_EXPLORATION_STATUSES)
        }
        sunk_usd = sum(cost for nid, cost in spent_nodes if nid in sunk_ids)
        anchor = (
            f"since the latest `mature` promotion `#{ranked[cut].exploration_id}`"
            if cut >= 0
            else "with no `mature` promotion yet"
        )
        split_txt += (
            f". Node spend leaders: {leaders}; {format_usd(sunk_usd)} on {len(sunk_ids)} "
            f"node(s) retired or still in flight {anchor}"
        )
    if own_first:
        note = ""
        if eb.is_coupled:
            cap = (
                f" / {format_usd(b.cost_budget)} shared outer budget"
                if b.cost_budget is not None
                else ""
            )
            note = f", merged outer+inner ledger: {format_token_count(cu.total_tokens)} tokens / {format_usd(cu.cost_usd)}{cap}"
        elif b.cost_budget is not None:
            note = f" / {format_usd(b.cost_budget)} budget"
        elif split.companion_session_name and split.companion_layer_label:
            ctok = usage.total.total_tokens + split.companion_total_usage.total_tokens
            cusd = usage.total.cost_usd + split.companion_total_usage.cost_usd
            c_usd_only = format_usd(split.companion_total_usage.cost_usd)
            note = f", plus {split.companion_layer_label} session `{split.companion_session_name}` at {c_usd_only} for {format_token_count(ctok)} tokens / {format_usd(cusd)} combined"
        return f"{int(usage.active_seconds or 0)}s active elapsed, {format_token_count(usage.total.total_tokens)} tokens ({format_usd(usage.total.cost_usd)}{note}). {split_txt}"
    t_cap = f" / {b.time_budget:.0f}s budget" if b.time_budget else ""
    tok_cap = f" / {format_token_count(b.token_budget)}" if b.token_budget else ""
    c_cap = f" / {format_usd(b.cost_budget)}" if b.cost_budget else ""
    lbl = "combined spent" if eb.is_coupled else "spent"
    return f"{eb.effective_elapsed_seconds:.0f}s elapsed{t_cap}, {format_token_count(cu.total_tokens)} tokens{tok_cap}, {format_usd(cu.cost_usd)} {lbl}{c_cap}. {split_txt}"


# ------------------------------------------------------------------
# Settled-node diff LRU cache & Screen-1 structural footprint projection
# ------------------------------------------------------------------


def _immutable_fp(item: ExplorationItem | None) -> str | None:
    """Return a stable content fingerprint strictly for settled `mature` or `retired` nodes."""
    if item is None or item.status not in ("mature", "retired"):
        return None
    raw = item.verified_workspace_fingerprint or item.submitted_workspace_fingerprint or ""
    return raw.strip() or None


def _parent_item(
    item: ExplorationItem, items_by_id: Mapping[str, ExplorationItem]
) -> ExplorationItem | None:
    """Resolve `item`'s physical provisioned or primary parent item from `items_by_id`."""
    if (item.exploration_id or "").strip() == BASELINE_ID:
        return None
    pid = item.provisioned_from_parent_id or (
        item.parent_exploration_ids[0] if item.parent_exploration_ids else None
    )
    return items_by_id.get(pid) if pid else items_by_id.get(BASELINE_ID)


def _cached_item_diff[ValT](
    ctx: _SessionTelemetryContext,
    item: ExplorationItem,
    tag_key: str,
    fn: Callable[[Path | None, Path | None, str | None, str, Path | None], ValT],
    *,
    parent: object = _UNSET_PARENT,
    use_patch: bool = True,
) -> ValT:
    """Resolve `item` vs parent paths/fingerprints and memoize settled-node diffs in O(1)."""
    ws_p = Path(item.code_workspace_path) if item.code_workspace_path else None
    p_it = (
        _parent_item(item, ctx.items_by_id)
        if parent is _UNSET_PARENT
        else (parent if isinstance(parent, ExplorationItem) else None)
    )
    b_ws = Path(p_it.code_workspace_path) if p_it and p_it.code_workspace_path else None
    b_fp = (
        (p_it.verified_workspace_fingerprint or p_it.submitted_workspace_fingerprint or None)
        if p_it
        else None
    )
    b_lbl = f"#{p_it.exploration_id}" if p_it and p_it.exploration_id else "HEAD"
    pf: Path | None = None
    if use_patch and ctx.pool and item.exploration_id:
        cand = ctx.pool.item_file(
            item.exploration_id, ledger_mod.WORKSPACE_PATCH_FILENAME, name=item.name
        )
        if cand.is_file():
            pf = cand
    n_fp, p_fp, ws_ok = _immutable_fp(item), _immutable_fp(p_it), bool(ws_p and ws_p.is_dir())
    key: tuple[object, ...] | None = None
    if n_fp and (p_it is None or p_fp) and (ws_ok or pf is not None):
        pm = pf.stat().st_mtime_ns if (not ws_ok and pf is not None and pf.exists()) else 0
        key = (
            tag_key,
            f"{ws_p}|{ws_ok}|{n_fp}",
            f"{b_ws}|{bool(b_ws and b_ws.is_dir())}|{p_fp or b_fp}",
            f"{pf}|{pm}",
        )
        with _SETTLED_CACHE_LOCK:
            if (hit := _SETTLED_DIFF_CACHE.get(key)) is not None:
                _SETTLED_DIFF_CACHE.move_to_end(key)
                return cast(ValT, hit)
    val = fn(ws_p, b_ws, b_fp, b_lbl, pf)
    if key is not None:
        with _SETTLED_CACHE_LOCK:
            _SETTLED_DIFF_CACHE[key] = val
            _SETTLED_DIFF_CACHE.move_to_end(key)
            while len(_SETTLED_DIFF_CACHE) > _SETTLED_CACHE_MAXSIZE:
                _SETTLED_DIFF_CACHE.popitem(last=False)
    return val


def _item_deltas(
    ctx: _SessionTelemetryContext,
    item: ExplorationItem,
    *,
    parent: object = _UNSET_PARENT,
    use_patch: bool = True,
) -> tuple[tuple[str, int, int], ...]:
    """Compute `(relative_path, added_lines, deleted_lines)` for `item` with settled-node memoization."""
    return _cached_item_diff(
        ctx,
        item,
        "deltas",
        lambda ws, bws, bfp, _, pf: ledger_mod.collect_workspace_file_deltas(
            ws, baseline_workspace_path=bws, baseline_fingerprint=bfp, archived_patch_path=pf
        ),
        parent=parent,
        use_patch=use_patch,
    )


def _build_screen1_footprint_lines(
    ctx: _SessionTelemetryContext,
    *,
    pulses: Sequence[MemberInFlightPulse],
    review_tree_delta: Mapping[str, object] | None,
) -> list[str]:
    """Render Screen-1 lead footprint, sibling density, symbol callers, frontier delta, and slot deltas."""
    out: list[str] = []
    line_memo: dict[str, tuple[int, int | None]] = {}

    def item_totals(target: ExplorationItem | None) -> tuple[int, int | None]:
        if target is None or not target.code_workspace_path:
            return 0, None
        mkey = target.exploration_id or target.code_workspace_path
        if mkey not in line_memo:
            ws = Path(target.code_workspace_path)
            if not ws.is_dir():
                line_memo[mkey] = (0, None)
            else:
                fp = pool_mod.collect_workspace_code_footprint(
                    ws, workspace_fingerprint=_immutable_fp(target)
                )
                fn = _coerce_int(fp["source_files"])
                line_memo[mkey] = (fn, _coerce_int(fp["total_lines"]) if fn > 0 else None)
        return line_memo[mkey]

    base_item = ctx.items_by_id.get(BASELINE_ID)
    base_files, base_lines = item_totals(base_item)
    lead_statuses = ("mature", "exploring", "queued_for_experiment", "experimenting")
    lead_item = base_item
    for cand in reversed(ctx.items):
        c_ws = cand.code_workspace_path
        if (
            cand.exploration_id != BASELINE_ID
            and cand.status in lead_statuses
            and c_ws
            and Path(c_ws).is_dir()
        ):
            lead_item = cand
            break
    shared_dir = ctx.session_dir / SHARED_DIR_NAME

    if lead_item and lead_item.code_workspace_path and Path(lead_item.code_workspace_path).is_dir():
        lead_ws = Path(lead_item.code_workspace_path)
        lead_parent = _parent_item(lead_item, ctx.items_by_id)
        _, p_lines = item_totals(lead_parent)
        lead_deltas: tuple[tuple[str, int, int], ...] = ()
        if lead_item.exploration_id != BASELINE_ID:
            lead_deltas = _item_deltas(ctx, lead_item, use_patch=False)
        touched_rels = tuple(rel for rel, _, _ in lead_deltas)
        fp = pool_mod.collect_workspace_code_footprint(
            lead_ws,
            shared_directory=shared_dir,
            baseline_total_lines=base_lines,
            parent_total_lines=p_lines,
            touched_relative_paths=touched_rels,
            workspace_fingerprint=_immutable_fp(lead_item),
        )
        raw_top, sh_top = fp["top_largest_files"], fp.get("shared_top_files")
        top_txt = "none"
        if isinstance(raw_top, list) and raw_top:
            top_txt = ", ".join(f"`{n}` ({c}L)" for n, c in raw_top)
        sh_txt = ""
        if isinstance(sh_top, list) and sh_top:
            sh_txt = f"; top in `shared/`: {', '.join(f'`{n}` ({c}L)' for n, c in sh_top)}"
        d_clauses: list[str] = []
        if lead_deltas:
            add_n, rem_n = sum(a for _, a, _ in lead_deltas), sum(r for _, _, r in lead_deltas)
            d_clauses.append(f"Base -> Current +{add_n}/-{rem_n} lines (net {add_n - rem_n:+d}L)")
        pd = fp.get("delta_vs_parent_lines")
        if isinstance(pd, int) and lead_parent and lead_parent.exploration_id != BASELINE_ID:
            d_clauses.append(f"{pd:+d} total lines vs parent `#{lead_parent.exploration_id}`")
        if isinstance(bd := fp.get("delta_vs_baseline_lines"), int):
            d_clauses.append(f"{bd:+d} total lines vs `#0`")
        d_txt = f" ({', '.join(d_clauses)})" if d_clauses else ""
        out.append(
            f"- Codebase footprint on lead checkout `#{lead_item.exploration_id}`: {fp['source_files']} source file(s) "
            f"totaling {fp['total_lines']} lines{d_txt}, largest files: {top_txt}; `shared/` holds {fp['shared_files']} "
            f"file(s) ({fp['shared_total_lines']} lines){sh_txt}."
        )
        if isinstance(t_dirs := fp.get("touched_directories"), list) and t_dirs:
            dir_parts = []
            for e in (x for x in t_dirs if isinstance(x, Mapping)):
                lf = e.get("largest_files")
                ts = (
                    ", ".join(f"`{fn}` {lc}L" for fn, lc in lf)
                    if isinstance(lf, list) and lf
                    else "none"
                )
                sib, tot_l = _coerce_int(e.get("sibling_files")), _coerce_int(e.get("total_lines"))
                dir_parts.append(
                    f"`{e.get('directory') or '.'}` ({sib} sibling file(s), {tot_l}L; top: {ts})"
                )
            if dir_parts:
                out.append(f"- Touched subsystem directory structure: {'; '.join(dir_parts)}.")
        if touched_rels:
            cg = ledger_mod.collect_subsystem_caller_graph(lead_ws, touched_rels)
            gp: list[str] = []
            if isinstance(up := cg.get("upstream_dependencies"), Sequence) and up:
                gp.append("upstream local dependencies: " + ", ".join(f"`{d}`" for d in up))
            if isinstance(down := cg.get("downstream_callers"), Sequence) and down:
                c_map = "; ".join(
                    f"`{s}` (`{o}`) -> {', '.join(f'`{c}`' for c in cs)}" for s, o, cs in down
                )
                gp.append(f"downstream callers/consumers: {c_map}")
            if gp:
                out.append(f"- Modified symbol call-chain map on lead checkout: {' | '.join(gp)}.")
    elif shared_dir.is_dir():
        fp = pool_mod.collect_workspace_code_footprint(None, shared_directory=shared_dir)
        out.append(
            f"- Shared directory footprint: {fp['shared_files']} file(s) ({fp['shared_total_lines']} lines)."
        )

    if base_item is not None:
        f_item = ctx.mature_candidates[-1] if ctx.mature_candidates else None
        for cand in reversed(ctx.mature_candidates):
            if cand.adopted_conditions:
                f_item = cand
                break
        if f_item is None or not f_item.exploration_id:
            if base_lines is not None:
                out.append(
                    f"- Cumulative frontier footprint vs `#0`: baseline `#0` holds {base_lines} lines "
                    f"across {base_files} source file(s) (0 promoted non-baseline `mature` nodes yet)."
                )
        else:
            cum_deltas = _item_deltas(ctx, f_item, parent=base_item)
            c_add, c_rem = sum(a for _, a, _ in cum_deltas), sum(r for _, _, r in cum_deltas)
            _, f_lines = item_totals(f_item)
            loc_txt = f"net {c_add - c_rem:+d}L (+{c_add}/-{c_rem} lines across {len(cum_deltas)} file(s))"
            if base_lines is not None and f_lines is not None:
                loc_txt = f"{base_lines}L -> {f_lines}L ({f_lines - base_lines:+d}L total LOC; +{c_add}/-{c_rem} diff lines across {len(cum_deltas)} file(s))"

            def calc_largest(
                ws: Path | None, bws: Path | None, _bfp: str | None, _t: str, _pf: Path | None
            ) -> str:
                def nl(root: Path | None, rel: str) -> int | None:
                    if root is not None and (f := root / rel).is_file():
                        with suppress(OSError):
                            if f.stat().st_size <= 2 * 1024 * 1024:
                                return f.read_bytes().count(b"\n")
                    return None

                best_k, best_row = (-1, -1), ("", None, None, 0, 0)
                for rel, add, rem in cum_deltas:
                    cur_l, orig_l = nl(ws, rel), nl(bws, rel)
                    if orig_l is None and cur_l is not None:
                        orig_l = max(0, cur_l - (add - rem))
                    rk = (cur_l if cur_l is not None else max(0, add - rem), add + rem)
                    if rk > best_k:
                        best_k, best_row = rk, (rel, orig_l, cur_l, add, rem)
                rel_p, orig_l, cur_l, add_n, rem_n = best_row
                sp = f"{orig_l}L -> {cur_l}L, " if orig_l is not None and cur_l is not None else ""
                return f"largest modified module: `{rel_p}` ({sp}net {add_n - rem_n:+d}L, +{add_n}/-{rem_n})"

            mod_txt = "largest modified module: none (0 file diffs vs `#0`)"
            if cum_deltas:
                mod_txt = _cached_item_diff(
                    ctx, f_item, "largest_mod", calc_largest, parent=base_item, use_patch=False
                )
            out.append(
                f"- Cumulative frontier footprint vs `#0` (frontier `mature` `#{f_item.exploration_id}`): {loc_txt}; {mod_txt}."
            )

    pulse_by_item = {iid: p for p in reversed(pulses) for iid in p.item_ids}
    slot_entries: list[str] = []
    covered: set[str] = set()

    def fmt_slot(hdr: str, add_n: int, rem_n: int, fn: int, untr: int, top_c: str = "") -> str:
        net = add_n - rem_n
        pos = "net_subtraction" if net < 0 else ("net_addition" if net > 0 else "net_zero")
        return f"{hdr}: +{add_n}/-{rem_n} lines (net {net:+d}L, `{pos}`, {fn} file(s), +{untr} untracked{top_c})"

    for item in ctx.items:
        eid = item.exploration_id
        if not eid or eid == BASELINE_ID or item.status not in pool_mod.ACTIVE_EXPLORATION_STATUSES:
            continue
        if not item.code_workspace_path or not Path(item.code_workspace_path).is_dir():
            continue
        bp = pulse_by_item.get(eid)
        if bp is not None:
            covered.add(bp.member)
        p_item = _parent_item(item, ctx.items_by_id)
        b_tag = f"#{p_item.exploration_id}" if p_item and p_item.exploration_id else "HEAD"
        deltas = _item_deltas(ctx, item, use_patch=False)
        add_n, rem_n = sum(a for _, a, _ in deltas), sum(r for _, _, r in deltas)
        owner = (
            f"`{bp.member}` on `#{eid}` (`{item.status}`)" if bp else f"`#{eid}` (`{item.status}`)"
        )
        top_d = max(deltas, key=lambda r: (r[1] + r[2], r[0]), default=None)
        top_c = f", top file `{top_d[0]}` (+{top_d[1]}/-{top_d[2]})" if top_d else ""
        untr_n = int(bp.workspace_untracked_files) if bp else 0
        slot_entries.append(
            fmt_slot(f"{owner} vs `{b_tag}`", add_n, rem_n, len(deltas), untr_n, top_c)
        )
    for p in pulses:
        p_counts = (
            p.workspace_files_changed,
            p.workspace_added_lines,
            p.workspace_deleted_lines,
            p.workspace_untracked_files,
        )
        if p.member not in covered and any(p_counts):
            itag = f" on {', '.join(f'`#{i}`' for i in p.item_ids)}" if p.item_ids else ""
            hdr = f"`{p.member}`{itag} (`{p.step or p.state}`)"
            slot_entries.append(fmt_slot(hdr, p_counts[1], p_counts[2], p_counts[0], p_counts[3]))
    if slot_entries:
        out.append(f"- Active slot `Base -> Current` code deltas: {'; '.join(slot_entries)}.")

    if review_tree_delta and (prev_d := str(review_tree_delta.get("prior_tree_digest") or "")):
        cur_d = str(review_tree_delta.get("tree_digest") or "")
        unchanged = _coerce_int(review_tree_delta.get("unchanged_count"))
        if cur_d == prev_d:
            out.append(
                f"- Tree digest since your last review (`{cur_d}`): 0 files changed "
                f"({unchanged} tracked workspace/`shared/` file(s) unchanged; skip re-reading untouched files)."
            )
        elif isinstance(changed := review_tree_delta.get("changed_files"), Sequence):
            shown = ", ".join(f"`{p}`" for p in list(changed)[:10]) or "none"
            more = f" (+{len(changed) - 10} more)" if len(changed) > 10 else ""
            out.append(
                f"- Tree digest delta since your last review (`{prev_d}` -> `{cur_d}`): "
                f"{len(changed)} file(s) modified or added ({shown}{more}); {unchanged} file(s) unchanged."
            )
    return out


# ------------------------------------------------------------------
# Multi-anchor frontier and per-node evaluation ledgers
# ------------------------------------------------------------------


def summarize_frontier_ledger(
    items: Sequence[ExplorationItem],
    *,
    landmarks: Sequence[ReferenceLandmark] = (),
    session_directory: Path | None = None,
) -> _FrontierSummary:
    """Build `#0` vs best vs external floor/target rows, best gains, baselines, and unmet-milestone flag."""
    item_list = list(items)
    if not item_list:
        return _FrontierSummary(
            ["- No exploration nodes have been registered in the pool yet."], {}, False
        )

    baseline_index, raw_groups = mc.group_measurements(item_list, include_stage_history=False)
    groups = mc.comparable_groups(item_list, raw_groups)
    baseline_settled = any(
        it.exploration_id == BASELINE_ID and it.status in ("mature", "retired") for it in item_list
    )
    settled_non_base = [
        it
        for it in item_list
        if it.exploration_id != BASELINE_ID and it.status in ("mature", "retired")
    ]
    n_set = len(settled_non_base)
    rows, heads_up = [], []
    baselines: dict[ComparisonKey, MeasuredBaseline] = {}
    has_unmet = False

    for key, observations in groups.items():
        valid_only = [
            o
            for o in observations
            if o.measurement.status == "valid" and o.measurement.value is not None
        ]
        cand_obs = valid_only or [o for o in observations if o.measurement.value is not None]
        if not cand_obs:
            g0 = evaluate_landmark_gaps(key, None, landmarks)
            if g0.strongest_floor is not None or any(
                lm.kind == "leaderboard_target" for lm in g0.matched_landmarks
            ):
                has_unmet = True
            continue

        cond, metric, unit, direction = key
        base = mc.comparison_baseline(observations, baseline_index)
        if base is not None:
            baselines[key] = base
        sign = 1.0 if direction == "higher" else -1.0
        best_obs = max(cand_obs, key=lambda o: sign * float(o.measurement.value or 0.0))
        best_val = float(best_obs.measurement.value or 0.0)
        usuf = f" {unit}" if unit else ""
        ref_tag = " (reference stage)" if best_obs.measurement.status == "reference" else ""
        gain_txt = ""
        base_txt = "not measured on #0" if baseline_settled else "pending #0"
        if base is not None:
            base_txt = (
                f"{mc.format_landmark_number(base.value)}{usuf} on #{base.source.exploration_id}"
            )
            if (
                best_obs.exploration_id != BASELINE_ID
                and (gain := mc.improvement_percent(best_obs.measurement, base)) is not None
            ):
                gain_txt = (
                    f" ({mc.format_improvement_percent(gain)} vs #{base.source.exploration_id})"
                )

        gaps = evaluate_landmark_gaps(key, best_val, landmarks)
        if any(
            d.is_behind
            and d.anchor.kind in ("oss_floor", "official_reference", "leaderboard_target")
            for d in gaps.all_deltas
        ):
            has_unmet = True
        clauses = [
            f"#0 baseline is {base_txt}",
            f"current best is {mc.format_landmark_number(best_val)}{usuf} on #{best_obs.exploration_id}{ref_tag}{gain_txt}",
            *(_format_anchor_delta(d, floor_source=True) for d in gaps.all_deltas),
        ]
        rows.append(f"- `{cond}` / `{metric}` ({direction} is better): {'; '.join(clauses)}.")

        if gaps.vs_floor is not None and gaps.vs_floor.is_behind:
            flm = gaps.vs_floor.anchor
            src_note = ""
            if flm.source_ref:
                cited = mc.count_nodes_referencing_token(settled_non_base, flm.source_ref)
                src_note = f", and `{flm.source_ref}` cited by 0/{n_set} settled nodes"
                if cited > 0:
                    src_note = f", `{flm.source_ref}` cited by {cited}/{n_set} settled nodes without parity or Checker disproof; stall protection active"
            heads_up.append(
                f"  - Heads-up (untested_stronger_floor on `{cond} / {metric}`): external floor `{flm.label}` "
                f"({mc.format_landmark_number(flm.value)}{usuf}) leads best node #{best_obs.exploration_id} "
                f"({gaps.vs_floor.format_delta_only()}; 0/{n_set} settled nodes reached parity{src_note})."
            )
        elif unmet_t := [
            d for d in gaps.all_deltas if d.anchor.kind == "leaderboard_target" and d.is_behind
        ]:
            t_txt = ", ".join(
                d.format_clause(include_label=True, include_source=False, is_zh=False)
                for d in unmet_t
            )
            heads_up.append(
                f"  - Heads-up (unmet_leaderboard_target on `{cond} / {metric}`): best node #{best_obs.exploration_id} "
                f"({mc.format_landmark_number(best_val)}{usuf}) trails {len(unmet_t)} leaderboard target(s): {t_txt}."
            )

    rows.extend(heads_up)
    if session_directory is not None:
        _, repos_dir = resolve_cache_subdirs(session_directory)
        if repos_dir.is_dir():
            local_cache = repos_dir.resolve().is_relative_to(session_directory.resolve())
            c_parts = [lm.source_ref for lm in landmarks if lm.source_ref]
            for doc in ("target_profile.md", "research_corpus.md"):
                if (p := session_directory / SHARED_DIR_NAME / doc).is_file():
                    with suppress(OSError, UnicodeError):
                        c_parts.append(p.read_text(encoding="utf-8", errors="ignore"))
            corpus_low = "\n".join(c_parts).lower()
            if local_cache or corpus_low.strip():
                rev = task_state.read_latest_task_revision(session_directory)
                env_m = rev.get("environment_variables") if isinstance(rev, Mapping) else None
                ro_envs = {
                    Path(v.strip()).name.lower()
                    for v in (env_m.values() if isinstance(env_m, Mapping) else ())
                    if isinstance(v, str) and v.strip()
                }
                settled_hw = [
                    it
                    for it in item_list
                    if it.status in ("mature", "retired")
                    and not pool_mod.is_zero_hardware_local_retirement(it)
                ]
                repos: list[str] = []
                with suppress(OSError):
                    for entry in sorted(repos_dir.iterdir(), key=lambda p: p.name):
                        low = entry.name.lower()
                        if not entry.is_dir() or low.startswith(".") or low in ro_envs:
                            continue
                        if (
                            "__" not in low and session_directory.name.lower().startswith(f"{low}-")
                        ) or not (toks := mc.build_reference_match_tokens(entry.name)):
                            continue
                        in_corpus = f"cache/repos/{low}" in corpus_low or (
                            "__" in entry.name and any(t in corpus_low for t in toks)
                        )
                        if (local_cache or in_corpus) and mc.count_nodes_referencing_token(
                            settled_hw, entry.name
                        ) == 0:
                            repos.append(entry.name)
                if repos:
                    rows.append(
                        f"- Heads-up (untested_stronger_floor in `cache/repos/`): cloned external repo(s) "
                        f"{', '.join(f'`{r}`' for r in repos[:6])} sit on disk with 0/{n_set} settled nodes testing them yet."
                    )
    return _FrontierSummary(
        rows=rows or ["- No valid comparable measurements have been recorded yet."],
        baselines_by_key=baselines if rows else {},
        has_unmet_milestone=has_unmet,
    )


def _build_inspected_nodes_lines(
    ctx: _SessionTelemetryContext,
    *,
    candidate_ids: Sequence[str],
    frontier: _FrontierSummary,
    show_eval_pool: bool,
    include_spend: bool,
    pulses: Sequence[MemberInFlightPulse] = (),
) -> list[str]:
    """Render per-node spend (when included), multi-anchor measurements, parent diffs, and `#0` diffs."""
    if ctx.pool is None:
        return []
    targets = {str(cid).strip() for cid in candidate_ids if str(cid).strip()}
    tail_ids, active_st = {id(it) for it in ctx.items[-4:]}, pool_mod.ACTIVE_EXPLORATION_STATUSES
    inspected = (
        [it for it in ctx.items if it.exploration_id in targets]
        if targets
        else [it for it in ctx.items if it.status in active_st or id(it) in tail_ids]
    )
    if not inspected:
        return []

    pulse_by_item = {iid: p for p in pulses for iid in p.item_ids}
    state_member_by_item: dict[str, str] = {}
    for m_key, m_entry in ctx.agent_states.items():
        if m_entry.get("role") == "Checker":
            continue
        raw_ids = m_entry.get("item_ids")
        if isinstance(raw_ids, list):
            for raw_id in raw_ids:
                cid = str(raw_id).strip()
                if cid:
                    state_member_by_item.setdefault(cid, m_key)

    facets = ["spend"] if include_spend else []
    facets += ["measurements"] if show_eval_pool else []
    noun = "Nodes" if show_eval_pool else "Candidates"
    out = [
        f"\n{noun} to inspect directly on disk ({format_human_list([*facets, 'raw file changes'])}):"
    ]
    root_base = ctx.items_by_id.get(BASELINE_ID)
    for item in inspected:
        eid = item.exploration_id or "?"
        nu = ctx.usage.by_node.get(eid)
        spend_txt = (
            f", {format_token_count(nu.total_tokens) if nu else '0'} tokens, "
            f"{format_usd(nu.cost_usd if nu else 0.0)}"
            if include_spend
            else ""
        )
        dur_s = item.node_duration_seconds(ctx.usage.active_seconds)
        parents_txt = ", ".join(f"`#{pid}`" for pid in item.parent_exploration_ids) or "none"
        bound_pulse = pulse_by_item.get(eid)
        owner_member = (
            bound_pulse.member
            if bound_pulse is not None
            else (
                state_member_by_item.get(eid)
                or (
                    f"{item.workgroup_name}/{item.explorer_name}"
                    if item.workgroup_name and item.explorer_name
                    else (item.explorer_name or "")
                )
            )
        )
        node_skills_txt = ""
        if owner_member or ctx.session_skill_slugs or ctx.session_knowledge_base_slugs:
            n_skills, n_spec = _resolve_member_skills(ctx, owner_member, pulse=bound_pulse)
            n_kbs = _resolve_member_knowledge_bases(ctx, owner_member, pulse=bound_pulse)
            owner_tag = f", owner `{owner_member}`" if owner_member else ""
            spec_tag = f" ({n_spec})" if n_spec else ""
            node_skills_txt = f"{owner_tag}{spec_tag}"
            if n_skills:
                node_skills_txt += ", mounted skills: " + ", ".join(f"`{s}`" for s in n_skills)
            if n_kbs:
                node_skills_txt += ", mounted knowledge_bases: " + ", ".join(
                    f"`{kb}`" for kb in n_kbs
                )
        adopted_txt = ""
        if show_eval_pool or item.adopted_conditions:
            ac_list = (
                ", ".join(f"`{c}`" for c in item.adopted_conditions)
                if item.adopted_conditions
                else "none (stepping-stone / unpromoted)"
            )
            adopted_txt = f", adopted conditions: {ac_list}"
        out.append(
            f"- Node `#{eid}` ({item.name}, status `{item.status}`, parents: {parents_txt}{node_skills_txt}{adopted_txt}): "
            f"{f'{dur_s:.1f}s' if dur_s is not None else '0.0s'} active work{spend_txt}."
        )
        if show_eval_pool or item.measurements or item.prior_stage_evaluations:
            if not item.exploration_id:
                out.append("  - evaluation log: missing exploration_id")
            else:
                cmd_cnt = len(item.experiment_commands)
                if (
                    not cmd_cnt
                    and (
                        rep := ctx.pool.item_file(
                            item.exploration_id, EXPERIMENT_REPORT_FILENAME, name=item.name
                        )
                    ).is_file()
                ):
                    with suppress(OSError, json.JSONDecodeError):
                        obj = json.loads(rep.read_text(encoding="utf-8"))
                        if isinstance(obj, Mapping) and isinstance(
                            cmds := obj.get("experiment_commands"), list
                        ):
                            cmd_cnt = len(cmds)
                if not item.measurements and not item.prior_stage_evaluations:
                    out.append(
                        f"  - evaluation log: no measurements recorded yet ({cmd_cnt} command(s) logged)"
                    )
                else:
                    eff_tag = pool_mod.format_item_execution_efficiency(item, is_zh=False)
                    eff_hdr = f"; {eff_tag}" if eff_tag else ""
                    out.append(f"  - evaluation log ({cmd_cnt} command(s) logged{eff_hdr}):")
                    for st in item.prior_stage_evaluations:
                        s_parts = [
                            f"`{sm.condition} / {sm.metric}`={mc.format_landmark_number(sm.value)}{f' {sm.unit}' if sm.unit else ''} ({sm.status})"
                            for sm in st.measurements[:4]
                            if sm.value is not None
                        ]
                        if s_parts:
                            at_txt = (
                                f", measured_at={st.measured_at_seconds:.0f}s"
                                if st.measured_at_seconds is not None
                                else ""
                            )
                            st_mode_parts: list[str] = []
                            if st.execution_mode:
                                st_mode_parts.append(st.execution_mode)
                            if (
                                st.startup_load_seconds is not None
                                or st.active_eval_seconds is not None
                            ):
                                st_mode_parts.append(
                                    f"load {float(st.startup_load_seconds or 0.0):g}s / "
                                    f"eval {float(st.active_eval_seconds or 0.0):g}s"
                                )
                            st_eff = f", {', '.join(st_mode_parts)}" if st_mode_parts else ""
                            out.append(
                                f"    * prior stage {st.stage} ({st.duration_seconds}s{at_txt}{st_eff}): {', '.join(s_parts)}"
                            )
                    expected_by_pair: dict[tuple[str, str], float] = {}
                    for tm in item.target_metrics:
                        if tm.expected_value is not None:
                            expected_by_pair[
                                (tm.condition.strip().lower(), tm.metric.strip().lower())
                            ] = float(tm.expected_value)
                    matched_expected_pairs: set[tuple[str, str]] = set()
                    for m in item.measurements[:6]:
                        m_key, usuf = mc.comparison_key(m), (f" {m.unit}" if m.unit else "")
                        val_txt = (
                            f"{mc.format_landmark_number(m.value)}{usuf}"
                            if m.value is not None
                            else "null"
                        )
                        comps: list[str] = []
                        pair_low = (m.condition.strip().lower(), m.metric.strip().lower())
                        exp_val = expected_by_pair.get(pair_low)
                        if eid != BASELINE_ID and exp_val is not None:
                            matched_expected_pairs.add(pair_low)
                            exp_txt = f"{mc.format_landmark_number(exp_val)}{usuf}"
                            if m.value is not None:
                                diff_vs_exp = mc.format_landmark_number(
                                    m.value - exp_val,
                                    signed=True,
                                )
                                pct_vs_exp = mc.relative_improvement_percent(
                                    m,
                                    exp_val,
                                    allow_reference=True,
                                )
                                pct_txt = (
                                    f" / {mc.format_improvement_percent(pct_vs_exp)}"
                                    if pct_vs_exp is not None
                                    else ""
                                )
                                comps.append(
                                    f"pre-run expected {exp_txt} (actual vs expected: {diff_vs_exp}{usuf}{pct_txt})"
                                )
                            else:
                                comps.append(f"pre-run expected {exp_txt}")
                        if eid != BASELINE_ID and m.value is not None:
                            allow_ref = m.status == "reference"
                            p_summary = mc.resolve_parent_metric_anchors(
                                item,
                                m_key,
                                ctx.items_by_id,
                                same_run_controls=m.parents,
                                allow_reference=allow_ref,
                                candidate_is_reference=allow_ref,
                            )
                            strongest_p = p_summary.strongest_parent
                            if m.status in ("valid", "reference") and strongest_p is not None:
                                sp_pct = mc.relative_improvement_percent(
                                    m,
                                    strongest_p.value,
                                    allow_reference=True,
                                )
                                if sp_pct is not None:
                                    sp_delta = mc.format_landmark_number(
                                        m.value - strongest_p.value,
                                        signed=True,
                                    )
                                    sp_tag = (
                                        f"strongest parent #{strongest_p.resolved_id}"
                                        if len(p_summary.anchors) > 1
                                        else (
                                            f"nearest ancestor #{strongest_p.resolved_id}"
                                            if strongest_p.is_ancestor_fallback
                                            else f"parent #{strongest_p.resolved_id}"
                                        )
                                    )
                                    comps.append(
                                        f"{mc.format_improvement_percent(sp_pct)} ({sp_delta}{usuf}) vs {sp_tag} ({mc.format_landmark_number(strongest_p.value)}{usuf})"
                                    )
                                for anc in p_summary.anchors:
                                    if anc.resolved_id == strongest_p.resolved_id:
                                        continue
                                    anc_pct = mc.relative_improvement_percent(
                                        m,
                                        anc.value,
                                        allow_reference=True,
                                    )
                                    if anc_pct is not None and len(comps) < 4:
                                        anc_lbl = (
                                            f"ancestor #{anc.resolved_id}"
                                            if anc.is_ancestor_fallback
                                            else f"parent #{anc.resolved_id}"
                                        )
                                        comps.append(
                                            f"{mc.format_improvement_percent(anc_pct)} vs {anc_lbl} ({mc.format_landmark_number(anc.value)}{usuf})"
                                        )
                            base = frontier.baselines_by_key.get(m_key)
                            base_eid = base.source.exploration_id if base is not None else ""
                            if (
                                base is not None
                                and m.status in ("valid", "reference")
                                and (
                                    g0 := mc.improvement_percent(
                                        m,
                                        base,
                                        allow_reference=allow_ref,
                                    )
                                )
                                is not None
                            ):
                                cum_tag = (
                                    f"#{base_eid} cumulative"
                                    if strongest_p is not None and base_eid == BASELINE_ID
                                    else f"#{base_eid}"
                                )
                                comps.append(
                                    f"{mc.format_improvement_percent(g0)} vs {cum_tag} ({mc.format_landmark_number(base.value)}{usuf})"
                                )
                            comps.extend(
                                _format_anchor_delta(d)
                                for d in evaluate_landmark_gaps(
                                    m_key, m.value, ctx.landmarks
                                ).all_deltas
                            )
                        comp_txt = f" ({'; '.join(comps)})" if comps else ""
                        out.append(
                            f"    * `{m.condition} / {m.metric}` ({m.status}): `{val_txt}`{comp_txt} (raw evidence: {m.evidence})"
                        )
                    if eid != BASELINE_ID and item.measurements:
                        unmatched_targets = [
                            f"`{tm.condition} / {tm.metric}`={mc.format_landmark_number(tm.expected_value)}{f' {tm.unit}' if tm.unit else ''}"
                            for tm in item.target_metrics
                            if tm.expected_value is not None
                            and (tm.condition.strip().lower(), tm.metric.strip().lower())
                            not in matched_expected_pairs
                        ]
                        if not expected_by_pair:
                            out.append(
                                "    * pre-run `expected_value` alignment: none declared in `target_metrics` for measured conditions"
                            )
                        elif unmatched_targets:
                            out.append(
                                "    * pre-run `expected_value` condition mismatch (declared on unmeasured condition(s)): "
                                + ", ".join(unmatched_targets[:4])
                            )
        if not item.code_workspace_path:
            continue

        def render_ns(
            it: ExplorationItem, *, p: object = _UNSET_PARENT, lbl: str = "", patch: bool = True
        ) -> tuple[str, ...]:
            return _cached_item_diff(
                ctx,
                it,
                f"ns:{lbl}",
                lambda ws, bws, bfp, tag, pf: (
                    tuple(
                        ledger_mod.collect_workspace_numstat_lines(
                            ws,
                            baseline_workspace_path=bws,
                            baseline_fingerprint=bfp,
                            archived_patch_path=pf,
                            baseline_label=lbl or tag,
                        )
                    )
                    if ws
                    else ()
                ),
                parent=p,
                use_patch=patch,
            )

        out.extend("  " + ln for ln in render_ns(item))
        p_item = _parent_item(item, ctx.items_by_id)
        if (
            eid == BASELINE_ID
            or root_base is None
            or (p_item and p_item.exploration_id == BASELINE_ID)
        ):
            continue
        if not Path(item.code_workspace_path).is_dir():
            continue
        r_ws = Path(root_base.code_workspace_path) if root_base.code_workspace_path else None
        if (
            (r_ws and r_ws.is_dir())
            or root_base.verified_workspace_fingerprint
            or root_base.submitted_workspace_fingerprint
        ):
            out.extend(
                "  " + ln
                for ln in render_ns(item, p=root_base, lbl="baseline #0 (cumulative)", patch=False)
            )
    return out


def _format_anchor_delta(delta: AnchorDelta, *, floor_source: bool = False) -> str:
    """Format an external floor, theoretical bound, or leaderboard target comparison clause."""
    is_tb, is_fl = delta.anchor.kind == "theoretical_bound", delta.role == "floor"
    prefix = (
        "vs external floor "
        if is_fl
        else ("vs theoretical bound " if is_tb else "vs leaderboard target ")
    )
    return prefix + delta.format_clause(
        include_label=True, include_source=floor_source and is_fl, is_zh=False
    )


def _format_shared_doc(file_path: Path, display_label: str, missing_note: str = "missing") -> str:
    """Format exact line count and KB size for a shared reference document on disk."""
    if not file_path.is_file():
        return f"`{display_label}` {missing_note}"
    try:
        raw_bytes = file_path.read_bytes()
    except OSError:
        return f"`{display_label}` unreadable"
    line_count = len(raw_bytes.decode("utf-8", errors="replace").splitlines())
    return f"`{display_label}` ({line_count} lines, {len(raw_bytes) / 1024.0:.1f} KB on disk)"


def _coerce_int(raw: object) -> int:
    """Convert numeric JSON values safely to integers."""
    if isinstance(raw, bool):
        return 0
    if isinstance(raw, int | float):
        return int(raw)
    return int(raw.strip()) if isinstance(raw, str) and raw.strip().lstrip("-").isdigit() else 0

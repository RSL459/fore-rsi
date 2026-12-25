# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pi Coding Agent transcript token-usage and active prompt-token readers."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path

from forersi.agent_runtimes.pricing import ModelPricing, int_field
from forersi.agent_runtimes.usage_store import (
    IncrementalFileLedger,
    MemberAccumulator,
    MemberUsage,
    PromptTokenTrace,
    decode_member_entry,
    infer_role_name,
    lookup_cached_member,
    stat_sig,
    store_cached_member,
    update_incremental_jsonl_ledger,
)

__all__ = [
    "collect_pi_members",
    "collect_single_pi_member",
    "latest_pi_prompt_tokens",
    "resolve_active_pi_transcript",
    "resolve_pi_transcripts",
]


def collect_pi_members(
    harnesses_root: Path,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> list[MemberUsage]:
    """Scan `runtime/harnesses/pi/member-*` directories across archived and active `.jsonl` files."""
    pi_dir = harnesses_root / "pi"
    if not pi_dir.is_dir():
        return []
    results: list[MemberUsage] = []
    try:
        entries = sorted(pi_dir.iterdir())
    except OSError:
        return []
    for entry in entries:
        parsed = decode_member_entry(entry.name)
        if parsed is None or parsed[2] is not None:
            continue
        with suppress(OSError):
            if not entry.is_dir():
                continue
        workgroup, agent, _ = parsed
        member = collect_single_pi_member(
            entry,
            workgroup,
            agent,
            role_lookup,
            pricing_overrides,
            pricing_sig=pricing_sig,
        )
        if member is not None:
            results.append(member)
    return results


def collect_single_pi_member(
    entry: Path,
    workgroup: str,
    agent: str,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> MemberUsage | None:
    """Scan one Pi member directory (`archive-*.jsonl` + `session.jsonl`) incrementally."""
    try:
        if not entry.is_dir():
            return None
        transcripts = resolve_pi_transcripts(entry)
        if not transcripts:
            return None
        transcript_sigs: list[tuple[Path, tuple[int, int] | None]] = []
        for tp in transcripts:
            sig = stat_sig(tp)
            if sig is None:
                return None
            transcript_sigs.append((tp, sig))
        active_transcript = resolve_active_pi_transcript(entry)
        active_resolved = active_transcript.resolve() if active_transcript is not None else None
    except OSError:
        return None

    role = infer_role_name(agent, role_lookup)
    cache_key = (
        "pi",
        entry,
        tuple(transcript_sigs),
        role,
        pricing_sig,
    )
    found, cached_member = lookup_cached_member(cache_key)
    if found:
        return cached_member

    active_prompt_trace: PromptTokenTrace | None = None
    acc = MemberAccumulator(workgroup, agent, role, "pi")
    state_key = ("pi", pricing_sig)
    try:
        for transcript in transcripts:
            snap = update_incremental_jsonl_ledger(
                transcript,
                state_key=state_key,
                harness="pi",
                pricing_overrides=pricing_overrides,
                apply_record=apply_pi_record,
                strict_io=True,
            )
            acc.merge_model_usage(snap.by_model, snap.model_order)
            if active_resolved is not None and transcript.resolve() == active_resolved:
                active_prompt_trace = snap.prompt_trace
    except OSError:
        return None

    built = acc.build(active_prompt_trace=active_prompt_trace)
    kept = built if (built.usage.total_tokens > 0 or built.usage.cost_usd > 0.0) else None
    store_cached_member(cache_key, kept)
    return kept


def latest_pi_prompt_tokens(member_dir: Path) -> int:
    """Return the active Pi conversation's latest single-call prompt size in tokens, or `0`."""
    transcript = resolve_active_pi_transcript(member_dir)
    if transcript is None:
        return 0
    snap = update_incremental_jsonl_ledger(
        transcript,
        state_key=("pi", ()),
        harness="pi",
        pricing_overrides={},
        apply_record=apply_pi_record,
    )
    return max(0, snap.prompt_trace.latest_prompt_tokens)


def resolve_active_pi_transcript(member_dir: Path) -> Path | None:
    """Return the currently bound Pi `session.jsonl`, ignoring `archive-*.jsonl` rotations."""
    if not member_dir.is_dir():
        return None
    session_file = member_dir / "session.jsonl"
    return session_file if session_file.is_file() else None


def resolve_pi_transcripts(member_dir: Path) -> tuple[Path, ...]:
    """Locate all archived and active `.jsonl` transcripts for a Pi member."""
    if not member_dir.is_dir():
        return ()
    return tuple(p for p in sorted(member_dir.glob("*.jsonl")) if p.is_file())


def resolve_pi_model_label(provider: object, model_id: object) -> str | None:
    """Format `(provider, model_id)` as `<provider>/<model_id>` when present, else `None`."""
    if not isinstance(model_id, str) or not (clean_model := model_id.strip()):
        return None
    if (
        isinstance(provider, str)
        and (clean_provider := provider.strip())
        and "/" not in clean_model
    ):
        return f"{clean_provider}/{clean_model}"
    return clean_model


def extract_pi_provider_cost(usage: Mapping[str, object]) -> float | None:
    """Extract positive provider-reported USD cost from a Pi `usage` object when present."""
    cost_obj = usage.get("cost")
    if isinstance(cost_obj, dict) and isinstance(cost_obj.get("total"), int | float):
        raw_total = float(cost_obj["total"])
        if raw_total > 0.0 or bool(cost_obj.get("totalFromProvider")):
            return raw_total
    return None


def apply_pi_record(ledger: IncrementalFileLedger, parsed: dict[str, object]) -> None:
    """Fold one Pi JSONL entry into `ledger` in O(1), including `compaction` summarizer calls."""
    entry_type = parsed.get("type")
    if entry_type == "session" and isinstance(session_id := parsed.get("id"), str):
        clean_session_id = session_id.strip()
        if clean_session_id:
            ledger.conversation_key = f"pi:{clean_session_id}"
        return
    if entry_type == "model_change":
        if model_label := resolve_pi_model_label(parsed.get("provider"), parsed.get("modelId")):
            ledger.current_model = model_label
        return
    if entry_type == "compaction":
        raw_id = parsed.get("id")
        compact_key = (
            f"compact:{raw_id}"
            if isinstance(raw_id, str) and raw_id
            else f"compact-line-{ledger.line_index}"
        )
        if isinstance(usage := parsed.get("usage"), dict):
            compact_model = (
                resolve_pi_model_label(
                    parsed.get("provider"),
                    parsed.get("model") or parsed.get("modelId"),
                )
                or ledger.current_model
            )
            input_tokens = int_field(usage, "input")
            cache_read = int_field(usage, "cacheRead")
            cache_write = int_field(usage, "cacheWrite")
            output_tokens = int_field(usage, "output")
            raw_cost = extract_pi_provider_cost(usage)
            if input_tokens + cache_read + cache_write + output_tokens > 0 or (
                raw_cost is not None and raw_cost > 0.0
            ):
                ledger.upsert_call(
                    compact_key,
                    compact_model,
                    input_tokens=input_tokens,
                    cache_read_tokens=cache_read,
                    cache_write_tokens=cache_write,
                    output_tokens=output_tokens,
                    provider_cost_usd=raw_cost,
                    prompt_tokens=0,
                    track_root_model=False,
                )
        ledger.prompt_tracker.record_compaction(compact_key)
        return
    msg = parsed.get("message")
    if (
        not isinstance(msg, dict)
        or msg.get("role") != "assistant"
        or not isinstance(usage := msg.get("usage"), dict)
    ):
        return
    entry_id = str(parsed.get("id") or f"line-{ledger.line_index}")
    raw_cost = extract_pi_provider_cost(usage)
    model_str = (
        resolve_pi_model_label(msg.get("provider"), msg.get("model")) or ledger.current_model
    )
    input_tokens = int_field(usage, "input")
    cache_read = int_field(usage, "cacheRead")
    cache_write = int_field(usage, "cacheWrite")
    ledger.upsert_call(
        entry_id,
        model_str,
        input_tokens=input_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        output_tokens=int_field(usage, "output"),
        provider_cost_usd=raw_cost,
        prompt_tokens=input_tokens + cache_read + cache_write,
    )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pi Coding Agent transcript token-usage and active prompt-token readers."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from datetime import datetime
from pathlib import Path

from forersi.agent_runtimes.codex.usage import codex_subscription_windows
from forersi.agent_runtimes.pricing import ModelPricing, int_field
from forersi.agent_runtimes.usage_store import (
    MemberAccumulator,
    MemberUsage,
    QuotaAmount,
    QuotaReading,
    decode_member_entry,
    infer_role_name,
    iter_jsonl_dicts,
    latest_subscription_windows,
    lookup_cached_member,
    stat_sig,
    store_cached_member,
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
    for entry in sorted(pi_dir.iterdir()):
        if not entry.is_dir():
            continue
        parsed = decode_member_entry(entry.name)
        if parsed is None or parsed[2] is not None:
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
    """Scan one Pi member directory (`archive-*.jsonl` + `session.jsonl`)."""
    if not entry.is_dir():
        return None
    role = infer_role_name(agent, role_lookup)
    transcripts = resolve_pi_transcripts(entry)
    if not transcripts:
        return None
    cache_key = (
        "pi",
        entry,
        tuple((tp, stat_sig(tp)) for tp in transcripts),
        role,
        pricing_sig,
    )
    found, cached_member = lookup_cached_member(cache_key)
    if found:
        return cached_member

    acc = MemberAccumulator(workgroup, agent, role, "pi")
    by_id: dict[tuple[str, str], dict[str, object]] = {}
    observations: list[QuotaReading] = []
    for transcript in transcripts:
        for idx, record in enumerate(iter_jsonl_dicts(transcript, slim_pi_record)):
            if isinstance(windows := record.get("subscription_windows"), tuple):
                observations.extend(windows)
                continue
            entry_id = str(record.get("id") or f"line-{idx}")
            msg = record.get("message")
            if (
                isinstance(msg, dict)
                and msg.get("role") == "assistant"
                and isinstance(msg.get("usage"), dict)
            ):
                by_id[(transcript.name, entry_id)] = msg

    for msg in by_id.values():
        usage = msg["usage"]
        assert isinstance(usage, dict)
        cost_obj = usage.get("cost")
        raw_cost = (
            float(cost_obj["total"])
            if isinstance(cost_obj, dict) and isinstance(cost_obj.get("total"), (int, float))
            else None
        )
        model_id, provider = msg.get("model"), msg.get("provider")
        model_str = (
            f"{provider}/{model_id}"
            if isinstance(provider, str)
            and provider
            and isinstance(model_id, str)
            and model_id
            and "/" not in model_id
            else (str(model_id) if isinstance(model_id, str) else None)
        )
        acc.add_call(
            model_str,
            input_tokens=int_field(usage, "input"),
            cache_read_tokens=int_field(usage, "cacheRead"),
            cache_write_tokens=int_field(usage, "cacheWrite"),
            output_tokens=int_field(usage, "output"),
            provider_cost_usd=raw_cost,
            pricing_overrides=pricing_overrides,
        )
    built = acc.build(subscription_windows=latest_subscription_windows(observations))
    kept = (
        built
        if (
            built.usage.total_tokens > 0 or built.usage.cost_usd > 0.0 or built.subscription_windows
        )
        else None
    )
    store_cached_member(cache_key, kept)
    return kept


def latest_pi_prompt_tokens(member_dir: Path) -> int:
    """Return the active Pi conversation's latest single-call prompt size in tokens, or `0`."""
    transcript = resolve_active_pi_transcript(member_dir)
    if transcript is None:
        return 0
    latest = 0
    for record in iter_jsonl_dicts(transcript, slim_pi_record):
        msg = record.get("message")
        if (
            isinstance(msg, dict)
            and msg.get("role") == "assistant"
            and isinstance(usage := msg.get("usage"), dict)
        ):
            latest = (
                int_field(usage, "input")
                + int_field(usage, "cacheRead")
                + int_field(usage, "cacheWrite")
            )
    return max(0, latest)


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


def slim_pi_record(parsed: dict[str, object]) -> dict[str, object] | None:
    """Retain only assistant usage and allowlisted Pi quota metadata from one JSONL row."""
    if parsed.get("type") == "custom" and parsed.get("customType") == "forersi-rate-limits":
        return {"subscription_windows": pi_rate_counters(parsed)}
    if parsed.get("type") == "custom" and parsed.get("customType") == "forersi-quota":
        return {
            "subscription_windows": tuple(
                codex_subscription_windows(
                    parsed.get("data"), parsed.get("timestamp"), source="pi.codex_headers"
                )
            )
        }
    slim: dict[str, object] = {}
    if "id" in parsed:
        slim["id"] = parsed["id"]
    msg = parsed.get("message")
    if isinstance(msg, dict):
        slim_msg = {key: msg[key] for key in ("role", "model", "provider", "usage") if key in msg}
        if slim_msg:
            slim["message"] = slim_msg
    return slim if slim else None


def pi_rate_counters(entry: dict[str, object]) -> tuple[QuotaAmount, ...]:
    """Read numeric response counters scoped to the responding Pi provider and model."""
    data = entry.get("data")
    stamp = entry.get("timestamp")
    if not isinstance(data, dict) or not isinstance(stamp, str):
        return ()
    try:
        observed = datetime.fromisoformat(stamp)
        if observed.tzinfo is None:
            return ()
        observed_at = observed.timestamp()
    except (ValueError, OSError, OverflowError):
        return ()
    provider, model, counters = data.get("provider"), data.get("model"), data.get("counters")
    if not isinstance(provider, str) or not provider or not isinstance(counters, dict):
        return ()
    pool = f"{provider}.{model}" if isinstance(model, str) and model else provider
    result = []
    for unit, row in counters.items():
        if not isinstance(row, dict):
            continue
        with suppress(ValueError):
            result.append(
                QuotaAmount(
                    source="pi.rate_headers",
                    limit_id=pool,
                    kind="rate",
                    unit=unit,
                    remaining=row.get("remaining"),
                    resets_at=row.get("resets_at"),
                    observed_at=observed_at,
                )
            )
    return tuple(result)

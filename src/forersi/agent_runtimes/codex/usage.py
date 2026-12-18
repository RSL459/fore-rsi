# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""OpenAI Codex rollout token-usage and active prompt-token readers."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import suppress
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from forersi.agent_runtimes.pricing import ModelPricing, int_field
from forersi.agent_runtimes.usage_store import (
    MemberAccumulator,
    MemberUsage,
    SubscriptionWindow,
    decode_member_entry,
    infer_role_name,
    iter_jsonl_dicts,
    latest_subscription_windows,
    lookup_cached_member,
    merge_codex_rollout_files,
    stat_sig,
    store_cached_member,
)

__all__ = [
    "collect_codex_members",
    "collect_single_codex_member",
    "discover_codex_history_members",
    "latest_codex_prompt_tokens",
]


def collect_codex_members(
    session_dir: Path,
    harnesses_root: Path,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> list[MemberUsage]:
    """Scan registered and archived Codex rollout files via monotonic `total_token_usage` deltas."""
    codex_dir = harnesses_root / "codex"
    if not codex_dir.is_dir():
        return []
    member_stems: dict[str, tuple[str, str]] = {}
    for entry in codex_dir.iterdir():
        if not entry.is_file():
            continue
        parsed = decode_member_entry(entry.name)
        if parsed is not None:
            ext = parsed[2] or ""
            if ext in ("id", "history-ids", "subagent-ids") or ext.endswith(
                (".id", ".history-ids", ".subagent-ids")
            ):
                canonical_stem = f"member-{parsed[0].encode().hex()}-{parsed[1].encode().hex()}"
                member_stems[canonical_stem] = (parsed[0], parsed[1])
    for hist_member in discover_codex_history_members(session_dir):
        parsed = decode_member_entry(hist_member)
        if parsed is not None and parsed[2] == "id":
            member_stems.setdefault(hist_member[:-3], (parsed[0], parsed[1]))

    results: list[MemberUsage] = []
    for member_stem in sorted(member_stems):
        workgroup, agent = member_stems[member_stem]
        member = collect_single_codex_member(
            session_dir,
            codex_dir,
            member_stem,
            workgroup,
            agent,
            role_lookup,
            pricing_overrides,
            pricing_sig=pricing_sig,
        )
        if member is not None:
            results.append(member)
    return results


def collect_single_codex_member(
    session_dir: Path,
    codex_dir: Path,
    member_stem: str,
    workgroup: str,
    agent: str,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> MemberUsage | None:
    """Scan all archived and active rollout files for one Codex member."""
    if not codex_dir.is_dir():
        return None
    # Break import cycle: base_workflow -> usage -> codex.usage -> codex.threads -> sessions.manager.
    from forersi.agent_runtimes.codex.threads import (
        member_record_files,
        member_subagent_files,
    )
    from forersi.agent_runtimes.saved_transcript import collect_mirrored_codex_thread_ids

    entry = codex_dir / f"{member_stem}.id"
    native_parents = [
        rollout_path
        for rollout_path in member_record_files(session_dir, entry)
        if rollout_path.suffix == ".jsonl"
    ]
    native_subagents = [
        rollout_path
        for rollout_path in member_subagent_files(session_dir, entry)
        if rollout_path.suffix == ".jsonl"
    ]
    mirrored_parents: list[Path] = []
    mirrored_subagents: list[Path] = []
    mirrored_sessions_dir = codex_dir / "sessions"
    if mirrored_sessions_dir.is_dir():
        for thread_id in collect_mirrored_codex_thread_ids(entry):
            mirrored_parents.extend(
                sorted(mirrored_sessions_dir.rglob(f"rollout-*{thread_id}*.jsonl"))
            )
        for subagent_ids_file in (
            codex_dir / f"{member_stem}.subagent-ids",
            *sorted(codex_dir.glob(f"{member_stem}.scope-*.subagent-ids")),
        ):
            if subagent_ids_file.is_file():
                with suppress(OSError):
                    for raw_sub_id in subagent_ids_file.read_text(
                        encoding="utf-8", errors="replace"
                    ).splitlines():
                        clean_sub_id = raw_sub_id.strip()
                        if clean_sub_id:
                            mirrored_subagents.extend(
                                sorted(
                                    mirrored_sessions_dir.rglob(f"rollout-*{clean_sub_id}*.jsonl")
                                )
                            )
    parent_list = merge_codex_rollout_files(native_parents, mirrored_parents)
    parent_rollouts = set(parent_list)
    parent_logical_names = {
        rollout_path.name.removesuffix(".zst") for rollout_path in parent_list
    }
    subagent_list = [
        rollout_path
        for rollout_path in merge_codex_rollout_files(native_subagents, mirrored_subagents)
        if rollout_path not in parent_rollouts
        and rollout_path.name.removesuffix(".zst") not in parent_logical_names
    ]
    rollouts = [*parent_list, *subagent_list]
    if not rollouts:
        return None

    role = infer_role_name(agent, role_lookup)
    cache_key = (
        "codex",
        entry,
        stat_sig(entry),
        tuple((rollout_path, stat_sig(rollout_path)) for rollout_path in rollouts),
        role,
        pricing_sig,
    )
    found, cached_member = lookup_cached_member(cache_key)
    if found:
        return cached_member

    accumulator = MemberAccumulator(workgroup, agent, role, "codex")
    observations: list[SubscriptionWindow] = []
    parent_model: str | None = None
    parent_seen_events: set[tuple[str, int]] = set()
    for rollout in rollouts:
        # Reset cumulative baseline per rollout file so rotated and subagent threads sum cleanly,
        # while `seen_events` advances `prev_counts` across revert rollouts sharing earlier events.
        is_parent = rollout in parent_rollouts
        seen_events = parent_seen_events if is_parent else set()
        current_model = parent_model
        prev_counts = (0, 0, 0, 0, 0)
        for record in iter_jsonl_dicts(rollout, slim_codex_record):
            rec_type, payload = record.get("type"), record.get("payload")
            if not isinstance(payload, dict):
                continue
            if rec_type == "session_meta":
                base_inst = payload.get("base_instructions")
                prov = base_inst.get("provenance") if isinstance(base_inst, dict) else None
                if isinstance(prov, dict) and isinstance(prov.get("model"), str):
                    current_model = prov["model"]
                    if is_parent:
                        parent_model = current_model
            elif rec_type == "turn_context":
                if isinstance(payload.get("model"), str) and payload["model"]:
                    current_model = payload["model"]
                    if is_parent:
                        parent_model = current_model
            elif rec_type == "event_msg" and payload.get("type") == "token_count":
                if isinstance(windows := record.get("subscription_windows"), tuple):
                    observations.extend(windows)
                info = payload.get("info")
                if not isinstance(info, dict) or not isinstance(
                    total_usage := info.get("total_token_usage"), dict
                ):
                    continue
                current_counts = (
                    int_field(total_usage, "input_tokens"),
                    int_field(total_usage, "cached_input_tokens"),
                    int_field(total_usage, "cache_write_input_tokens"),
                    int_field(total_usage, "output_tokens"),
                    int_field(total_usage, "total_tokens"),
                )
                signature = (str(record.get("timestamp") or ""), current_counts[4])
                if signature in seen_events:
                    prev_counts = current_counts
                    continue
                seen_events.add(signature)
                if current_counts[4] < prev_counts[4] and isinstance(
                    last_usage := info.get("last_token_usage"), dict
                ):
                    delta_input_raw = int_field(last_usage, "input_tokens")
                    delta_cache_read = int_field(last_usage, "cached_input_tokens")
                    delta_cache_write = int_field(last_usage, "cache_write_input_tokens")
                    delta_output = int_field(last_usage, "output_tokens")
                elif current_counts[4] > prev_counts[4]:
                    delta_input_raw = max(0, current_counts[0] - prev_counts[0])
                    delta_cache_read = max(0, current_counts[1] - prev_counts[1])
                    delta_cache_write = max(0, current_counts[2] - prev_counts[2])
                    delta_output = max(0, current_counts[3] - prev_counts[3])
                else:
                    continue
                prev_counts = current_counts
                # Codex `input_tokens` includes `cached_input_tokens` + `cache_write_input_tokens`.
                accumulator.add_call(
                    current_model,
                    input_tokens=max(0, delta_input_raw - delta_cache_read - delta_cache_write),
                    cache_read_tokens=delta_cache_read,
                    cache_write_tokens=delta_cache_write,
                    output_tokens=delta_output,
                    pricing_overrides=pricing_overrides,
                )
    built = accumulator.build(subscription_windows=latest_subscription_windows(observations))
    kept = built if built.usage.total_tokens > 0 or built.subscription_windows else None
    store_cached_member(cache_key, kept)
    return kept


def latest_codex_prompt_tokens(session_dir: Path, codex_dir: Path, stem: str) -> int:
    """Return the active Codex thread's latest single-call prompt size in tokens, or `0`."""
    id_file = codex_dir / f"{stem}.id"
    if not id_file.is_file():
        return 0
    # Break import cycle: base_workflow -> usage -> codex.usage -> codex.threads -> sessions.manager.
    from forersi.agent_runtimes.codex.threads import CodexThread, open_thread_index

    try:
        saved_thread_id = id_file.read_text(encoding="utf-8").strip()
        if not saved_thread_id:
            return 0
        with open_thread_index() as index:
            row = index.execute(
                "SELECT thread_id, codex_home, sqlite_home, log_dir FROM codex_threads "
                "WHERE workflow = ? AND member = ?",
                (str(session_dir), id_file.name),
            ).fetchone()
        if row is None or row[0] != saved_thread_id:
            return 0
        thread_id, codex_home, sqlite_home, log_dir = row
        home = Path(codex_home)
        rollouts = CodexThread(
            id=thread_id,
            rollout=home / "sessions" / f"rollout-{thread_id}.jsonl",
            home=home,
            sqlite_home=Path(sqlite_home),
            log_dir=log_dir,
        ).record_files()
    except (OSError, sqlite3.Error, ValueError):
        return 0
    latest = 0
    for rollout in rollouts:
        if rollout.suffix != ".jsonl":
            continue
        for record in iter_jsonl_dicts(rollout, slim_codex_record):
            payload = record.get("payload")
            if (
                record.get("type") == "event_msg"
                and isinstance(payload, dict)
                and payload.get("type") == "token_count"
                and isinstance(info := payload.get("info"), dict)
                and isinstance(last := info.get("last_token_usage"), dict)
            ):
                latest = int_field(last, "input_tokens")
    return max(0, latest)


def discover_codex_history_members(session_dir: Path) -> tuple[str, ...]:
    """Return `member-*.id` names recorded in Codex history/subagent tables for `session_dir`."""
    # Break import cycle: base_workflow -> usage -> codex.usage -> codex.threads -> sessions.manager.
    from forersi.agent_runtimes.codex.threads import open_thread_index

    with suppress(OSError, sqlite3.Error), open_thread_index() as index:
        rows = index.execute(
            "SELECT DISTINCT member FROM codex_thread_history WHERE workflow = ? "
            "UNION SELECT DISTINCT member FROM codex_subagent_threads WHERE workflow = ?",
            (str(session_dir), str(session_dir)),
        ).fetchall()
        return tuple(str(row[0]) for row in rows if row and isinstance(row[0], str))
    return ()


def slim_codex_record(parsed: dict[str, object]) -> dict[str, object] | None:
    """Retain only model provenance and `token_count` events from one Codex rollout JSONL row."""
    rec_type = parsed.get("type")
    payload = parsed.get("payload")
    if not isinstance(payload, dict):
        return None
    if rec_type == "session_meta":
        slim_meta: dict[str, object] = {}
        if isinstance(payload.get("id"), str):
            slim_meta["id"] = payload["id"]
        base_inst = payload.get("base_instructions")
        prov = base_inst.get("provenance") if isinstance(base_inst, dict) else None
        if isinstance(prov, dict) and "model" in prov:
            slim_meta["base_instructions"] = {"provenance": {"model": prov["model"]}}
        return {"type": rec_type, "payload": slim_meta} if slim_meta else None
    if rec_type == "turn_context" and "model" in payload:
        return {"type": rec_type, "payload": {"model": payload["model"]}}
    if rec_type == "event_msg" and payload.get("type") == "token_count":
        slim: dict[str, object] = {
            "type": rec_type,
            "payload": {"type": "token_count", "info": payload.get("info")},
        }
        if limits := payload.get("rate_limits"):
            slim["subscription_windows"] = tuple(
                codex_subscription_windows(limits, parsed.get("timestamp"))
            )
        if "timestamp" in parsed:
            slim["timestamp"] = parsed["timestamp"]
        return slim
    return None


def codex_subscription_windows(
    limits: object, timestamp: object, *, source: str = "codex.rate_limits"
) -> Iterator[SubscriptionWindow]:
    """Extract only rolling limits from a timestamped Codex event, even without a token delta."""
    if not isinstance(limits, dict) or not isinstance(timestamp, str):
        return
    try:
        observed = datetime.fromisoformat(timestamp)
        if observed.tzinfo is None:
            return
        observed_at = observed.timestamp()
    except (ValueError, OverflowError, OSError):
        return
    for key in ("primary", "secondary"):
        window = limits.get(key)
        if not isinstance(window, dict):
            continue
        used = window.get("used_percent")
        if type(used) not in (float, int) or not 0 <= used <= 100:
            continue
        with suppress(ValidationError):
            yield SubscriptionWindow(
                source=source,
                limit_id=limits.get("limit_id") or "codex",
                window_minutes=window.get("window_minutes"),
                remaining_percent=100 - used,
                observed_at=observed_at,
                resets_at=window.get("resets_at"),
            )

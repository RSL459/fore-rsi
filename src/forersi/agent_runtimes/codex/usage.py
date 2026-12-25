# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""OpenAI Codex rollout token-usage and active prompt-token readers."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import closing, suppress
from dataclasses import dataclass, replace
from pathlib import Path

from forersi.agent_runtimes.pricing import ModelPricing, int_field
from forersi.agent_runtimes.usage_store import (
    FileUsageSnapshot,
    IncrementalFileLedger,
    MemberAccumulator,
    MemberUsage,
    PromptTokenTrace,
    decode_member_entry,
    infer_role_name,
    lookup_cached_member,
    merge_codex_rollout_files,
    read_binding_text_strict,
    stat_sig,
    store_cached_member,
    update_incremental_jsonl_ledger,
)

__all__ = [
    "collect_codex_members",
    "collect_single_codex_member",
    "discover_codex_history_members",
    "latest_codex_prompt_tokens",
]

MAX_CACHED_CODEX_MEMBER_ROLLOUTS = 1024
CODEX_MEMBER_ROLLOUT_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class CachedCodexMemberRollouts:
    """Cached resolved `(parent_list, subagent_list)` for one Codex member when metadata is unchanged."""

    codex_dir_sig: tuple[int, int] | None
    meta_file_sigs: tuple[tuple[Path, tuple[int, int] | None], ...]
    index_db_sig: tuple[
        tuple[int, int] | None,
        tuple[int, int] | None,
        tuple[int, int] | None,
    ]
    mirrored_dir_exists: bool
    mirrored_tree_sig: tuple[tuple[Path, int, int, int], ...]
    native_watched_dirs: tuple[tuple[Path, bool, tuple[tuple[Path, int, int, int], ...]], ...]
    parent_list: tuple[Path, ...]
    subagent_list: tuple[Path, ...]


CODEX_MEMBER_ROLLOUT_CACHE: OrderedDict[tuple[Path, Path], CachedCodexMemberRollouts] = (
    OrderedDict()
)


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
    with suppress(OSError):
        for entry in codex_dir.iterdir():
            parsed = decode_member_entry(entry.name)
            if parsed is None:
                continue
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
        dir_tree_sig_matches,
        find_mirrored_codex_rollouts,
        member_record_files,
        member_subagent_files,
        snapshot_codex_dir_tree_sig,
    )
    from forersi.agent_runtimes.saved_transcript import collect_mirrored_codex_thread_ids
    from forersi.sessions.manager import session_index_path

    entry = codex_dir / f"{member_stem}.id"
    mirrored_sessions_dir = codex_dir / "sessions"
    index_path = session_index_path()
    index_db_sig = (
        stat_sig(index_path),
        stat_sig(Path(f"{index_path}-wal")),
        stat_sig(Path(f"{index_path}-shm")),
    )
    codex_dir_sig = stat_sig(codex_dir)
    resolution_key = (session_dir, entry)

    parent_list: list[Path] | None = None
    subagent_list: list[Path] | None = None
    with CODEX_MEMBER_ROLLOUT_LOCK:
        cached_rollouts = CODEX_MEMBER_ROLLOUT_CACHE.get(resolution_key)
        if cached_rollouts is not None:
            CODEX_MEMBER_ROLLOUT_CACHE.move_to_end(resolution_key)
    if (
        cached_rollouts is not None
        and cached_rollouts.codex_dir_sig == codex_dir_sig
        and cached_rollouts.index_db_sig == index_db_sig
        and mirrored_sessions_dir.is_dir() == cached_rollouts.mirrored_dir_exists
        and (
            not cached_rollouts.mirrored_dir_exists
            or dir_tree_sig_matches(cached_rollouts.mirrored_tree_sig)
        )
        and all(
            stat_sig(meta_path) == expected_sig
            for meta_path, expected_sig in cached_rollouts.meta_file_sigs
        )
        and all(
            watch_dir.is_dir() == existed and (not existed or dir_tree_sig_matches(tree_sig))
            for watch_dir, existed, tree_sig in cached_rollouts.native_watched_dirs
        )
    ):
        parent_list = list(cached_rollouts.parent_list)
        subagent_list = list(cached_rollouts.subagent_list)

    if parent_list is None or subagent_list is None:
        mirrored_exists = mirrored_sessions_dir.is_dir()
        mirrored_ids: list[str] = []
        subagent_ids: list[str] = []
        # Releasing an OS file lock does not change `(mtime_ns, size)`; defer this member on
        # any transient lock or rotation race so partial rollout lists are never cached.
        try:
            subagent_scope_files = tuple(
                sorted(codex_dir.glob(f"{member_stem}.scope-*.subagent-ids"))
            )
            subagent_ids_files = (
                codex_dir / f"{member_stem}.subagent-ids",
                *subagent_scope_files,
            )
            scope_id_files = tuple(sorted(codex_dir.glob(f"{member_stem}.scope-*.id")))
            scope_history_files = tuple(
                sorted(codex_dir.glob(f"{member_stem}.scope-*.history-ids"))
            )
            native_files = member_record_files(session_dir, entry)
            native_subagent_files = member_subagent_files(session_dir, entry)
            if mirrored_exists:
                mirrored_ids = collect_mirrored_codex_thread_ids(entry, strict=True)
                raw_main_subs, _ = read_binding_text_strict(subagent_ids_files[0])
                if raw_main_subs:
                    subagent_ids.extend(
                        clean_id
                        for raw_sub_id in raw_main_subs.splitlines()
                        if (clean_id := raw_sub_id.strip())
                    )
                for scoped_sub_file in subagent_scope_files:
                    for raw_sub_id in scoped_sub_file.read_text(
                        encoding="utf-8", errors="replace"
                    ).splitlines():
                        if clean_id := raw_sub_id.strip():
                            subagent_ids.append(clean_id)
        except (OSError, sqlite3.Error):
            return None
        native_parents = [
            rollout_path for rollout_path in native_files if rollout_path.suffix == ".jsonl"
        ]
        native_subagents = [
            rollout_path
            for rollout_path in native_subagent_files
            if rollout_path.suffix == ".jsonl"
        ]
        mirrored_parents = (
            find_mirrored_codex_rollouts(mirrored_sessions_dir, mirrored_ids)
            if mirrored_exists
            else []
        )
        mirrored_subagents = (
            find_mirrored_codex_rollouts(mirrored_sessions_dir, subagent_ids)
            if (mirrored_exists and subagent_ids)
            else []
        )
        meta_files: list[Path] = [
            entry,
            codex_dir / f"{member_stem}.history-ids",
            *subagent_ids_files,
            *scope_id_files,
            *scope_history_files,
        ]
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
        if parent_list or subagent_list:
            native_roots: set[Path] = set()
            for rollout_path in (*native_parents, *native_subagents):
                for ancestor in rollout_path.parents:
                    if ancestor.name in ("sessions", "archived_sessions"):
                        native_roots.add(ancestor.parent / "sessions")
                        native_roots.add(ancestor.parent / "archived_sessions")
                        break
            native_watched = tuple(
                (
                    watch_dir,
                    watch_dir.is_dir(),
                    snapshot_codex_dir_tree_sig(watch_dir, include_zst=True),
                )
                for watch_dir in sorted(native_roots)
            )
            new_cached = CachedCodexMemberRollouts(
                codex_dir_sig=codex_dir_sig,
                meta_file_sigs=tuple((p, stat_sig(p)) for p in dict.fromkeys(meta_files)),
                index_db_sig=index_db_sig,
                mirrored_dir_exists=mirrored_exists,
                mirrored_tree_sig=(
                    snapshot_codex_dir_tree_sig(mirrored_sessions_dir, include_zst=False)
                    if mirrored_exists
                    else ()
                ),
                native_watched_dirs=native_watched,
                parent_list=tuple(parent_list),
                subagent_list=tuple(subagent_list),
            )
            with CODEX_MEMBER_ROLLOUT_LOCK:
                CODEX_MEMBER_ROLLOUT_CACHE[resolution_key] = new_cached
                CODEX_MEMBER_ROLLOUT_CACHE.move_to_end(resolution_key)
                while len(CODEX_MEMBER_ROLLOUT_CACHE) > MAX_CACHED_CODEX_MEMBER_ROLLOUTS:
                    CODEX_MEMBER_ROLLOUT_CACHE.popitem(last=False)
    rollouts = [*parent_list, *subagent_list]
    if not rollouts:
        return None

    try:
        raw_active_id, entry_sig = read_binding_text_strict(entry)
    except OSError:
        return None
    active_thread_id = raw_active_id.strip() if raw_active_id else ""

    role = infer_role_name(agent, role_lookup)
    cache_key = (
        "codex",
        entry,
        entry_sig,
        tuple((rollout_path, stat_sig(rollout_path)) for rollout_path in rollouts),
        role,
        pricing_sig,
    )
    found, cached_member = lookup_cached_member(cache_key)
    if found:
        return cached_member

    accumulator = MemberAccumulator(workgroup, agent, role, "codex")
    parent_model: str | None = None
    parent_seen_events: set[tuple[str, int]] = set()
    active_prompt_trace: PromptTokenTrace | None = None
    try:
        for rollout in parent_list:
            snap = update_incremental_jsonl_ledger(
                rollout,
                state_key=("codex", pricing_sig, parent_model),
                harness="codex",
                pricing_overrides=pricing_overrides,
                apply_record=apply_codex_record,
                initial_model=parent_model,
                strict_io=True,
            )
            if parent_seen_events and not parent_seen_events.isdisjoint(snap.seen_events):
                # Rare revert rollout sharing earlier `(timestamp, total_tokens)` events: replay overlap safely.
                snap = replay_overlapping_codex_rollout(
                    rollout,
                    pricing_overrides=pricing_overrides,
                    initial_model=parent_model,
                    shared_seen_events=parent_seen_events,
                    strict_io=True,
                )
            else:
                parent_seen_events.update(snap.seen_events)
            accumulator.merge_model_usage(snap.by_model, snap.model_order)
            if snap.current_model:
                parent_model = snap.current_model
            if (
                active_thread_id
                and active_thread_id in rollout.name
                and (
                    snap.prompt_trace.call_count > 0
                    or snap.prompt_trace.compaction_events > 0
                    or active_prompt_trace is None
                )
            ):
                active_prompt_trace = replace(
                    snap.prompt_trace,
                    conversation_key=f"codex:{active_thread_id}",
                )

        for rollout in subagent_list:
            snap = update_incremental_jsonl_ledger(
                rollout,
                state_key=("codex", pricing_sig, parent_model),
                harness="codex",
                pricing_overrides=pricing_overrides,
                apply_record=apply_codex_record,
                initial_model=parent_model,
                strict_io=True,
            )
            accumulator.merge_model_usage(snap.by_model, snap.model_order)
    except OSError:
        return None

    built = accumulator.build(active_prompt_trace=active_prompt_trace)
    kept = built if built.usage.total_tokens > 0 else None
    store_cached_member(cache_key, kept)
    return kept


def latest_codex_prompt_tokens(session_dir: Path, codex_dir: Path, stem: str) -> int:
    """Return the active Codex thread's latest single-call prompt size in tokens, or `0`."""
    id_file = codex_dir / f"{stem}.id"
    if not id_file.is_file():
        return 0
    # Break import cycle: base_workflow -> usage -> codex.usage -> codex.threads -> sessions.manager.
    from forersi.agent_runtimes.codex.threads import (
        CodexThread,
        find_mirrored_codex_rollouts,
        open_thread_index,
        resolve_recorded_codex_home,
    )

    try:
        saved_thread_id = id_file.read_text(encoding="utf-8").strip()
    except OSError:
        return 0
    if not saved_thread_id:
        return 0

    native_rollouts: list[Path] = []
    with (
        suppress(OSError, sqlite3.Error, ValueError),
        open_thread_index() as index,
        closing(
            index.execute(
                "SELECT thread_id, codex_home, sqlite_home, log_dir FROM codex_threads "
                "WHERE workflow = ? AND member = ?",
                (str(session_dir), id_file.name),
            )
        ) as cursor,
    ):
        row = cursor.fetchone()
        if row is not None and row[0] == saved_thread_id:
            thread_id, codex_home, sqlite_home, log_dir = row
            home = resolve_recorded_codex_home(codex_home, sqlite_home)
            native_rollouts = [
                rollout
                for rollout in CodexThread(
                    id=thread_id,
                    rollout=home / "sessions" / f"rollout-{thread_id}.jsonl",
                    home=home,
                    sqlite_home=Path(sqlite_home),
                    log_dir=log_dir,
                ).record_files()
                if rollout.suffix == ".jsonl"
            ]

    mirrored_sessions_dir = codex_dir / "sessions"
    mirrored_rollouts = find_mirrored_codex_rollouts(mirrored_sessions_dir, (saved_thread_id,))
    rollouts = merge_codex_rollout_files(native_rollouts, mirrored_rollouts)
    latest = 0
    for rollout in rollouts:
        if rollout.suffix != ".jsonl":
            continue
        snap = update_incremental_jsonl_ledger(
            rollout,
            state_key=("codex", (), None),
            harness="codex",
            pricing_overrides={},
            apply_record=apply_codex_record,
        )
        if snap.prompt_trace.call_count > 0 or snap.prompt_trace.compaction_events > 0:
            latest = snap.prompt_trace.latest_prompt_tokens
    return max(0, latest)


def discover_codex_history_members(session_dir: Path) -> tuple[str, ...]:
    """Return `member-*.id` names recorded in Codex history/subagent tables for `session_dir`."""
    # Break import cycle: base_workflow -> usage -> codex.usage -> codex.threads -> sessions.manager.
    from forersi.agent_runtimes.codex.threads import open_thread_index

    with (
        suppress(OSError, sqlite3.Error),
        open_thread_index() as index,
        closing(
            index.execute(
                "SELECT DISTINCT member FROM codex_thread_history WHERE workflow = ? "
                "UNION SELECT DISTINCT member FROM codex_subagent_threads WHERE workflow = ?",
                (str(session_dir), str(session_dir)),
            )
        ) as cursor,
    ):
        rows = cursor.fetchall()
        return tuple(str(row[0]) for row in rows if row and isinstance(row[0], str))
    return ()


def apply_codex_record(ledger: IncrementalFileLedger, parsed: dict[str, object]) -> None:
    """Fold one Codex rollout JSONL row into `ledger` in O(1)."""
    rec_type, payload = parsed.get("type"), parsed.get("payload")
    payload_type = payload.get("type") if isinstance(payload, dict) else None
    if rec_type in ("compacted", "context_compacted") or (
        rec_type == "event_msg" and payload_type in ("compacted", "context_compacted")
    ):
        ledger.prompt_tracker.record_compaction()
        return
    if not isinstance(payload, dict):
        return
    if rec_type == "session_meta":
        base_inst = payload.get("base_instructions")
        prov = base_inst.get("provenance") if isinstance(base_inst, dict) else None
        if isinstance(prov, dict) and isinstance(prov.get("model"), str):
            ledger.current_model = prov["model"]
        return
    if rec_type == "turn_context":
        if isinstance(payload.get("model"), str) and payload["model"]:
            ledger.current_model = payload["model"]
        return
    if rec_type != "event_msg" or payload.get("type") != "token_count":
        return
    info = payload.get("info")
    if not isinstance(info, dict):
        return
    last_usage = info.get("last_token_usage")
    last_prompt_tokens = (
        int_field(last_usage, "input_tokens") if isinstance(last_usage, dict) else 0
    )
    total_usage = info.get("total_token_usage")
    if not isinstance(total_usage, dict):
        if last_prompt_tokens > 0:
            ledger.prompt_tracker.record_call(ledger.line_index, last_prompt_tokens)
        return

    current_counts = (
        int_field(total_usage, "input_tokens"),
        int_field(total_usage, "cached_input_tokens"),
        int_field(total_usage, "cache_write_input_tokens"),
        int_field(total_usage, "output_tokens"),
        int_field(total_usage, "total_tokens"),
    )
    signature = (str(parsed.get("timestamp") or ""), current_counts[4])
    if signature in ledger.seen_events:
        ledger.prev_counts = current_counts
        return
    ledger.seen_events.add(signature)
    if current_counts[4] < ledger.prev_counts[4] and isinstance(last_usage, dict):
        delta_input_raw = int_field(last_usage, "input_tokens")
        delta_cache_read = int_field(last_usage, "cached_input_tokens")
        delta_cache_write = int_field(last_usage, "cache_write_input_tokens")
        delta_output = int_field(last_usage, "output_tokens")
    elif current_counts[4] > ledger.prev_counts[4]:
        delta_input_raw = max(0, current_counts[0] - ledger.prev_counts[0])
        delta_cache_read = max(0, current_counts[1] - ledger.prev_counts[1])
        delta_cache_write = max(0, current_counts[2] - ledger.prev_counts[2])
        delta_output = max(0, current_counts[3] - ledger.prev_counts[3])
    else:
        if last_prompt_tokens > 0:
            active_id = ledger.prompt_tracker.active_call_id
            ledger.prompt_tracker.record_call(
                active_id if active_id is not None else ledger.line_index,
                last_prompt_tokens,
            )
        return
    ledger.prev_counts = current_counts
    call_prompt_tokens = last_prompt_tokens if last_prompt_tokens > 0 else delta_input_raw
    # Codex `input_tokens` includes `cached_input_tokens` + `cache_write_input_tokens`.
    ledger.append_call(
        ledger.current_model,
        input_tokens=max(0, delta_input_raw - delta_cache_read - delta_cache_write),
        cache_read_tokens=delta_cache_read,
        cache_write_tokens=delta_cache_write,
        output_tokens=delta_output,
        prompt_tokens=call_prompt_tokens,
    )


def replay_overlapping_codex_rollout(
    rollout: Path,
    *,
    pricing_overrides: Mapping[str, ModelPricing],
    initial_model: str | None,
    shared_seen_events: set[tuple[str, int]],
    strict_io: bool = False,
) -> FileUsageSnapshot:
    """Replay one revert rollout sharing earlier `(timestamp, total_tokens)` events without double-counting."""
    ledger = IncrementalFileLedger(
        "codex",
        pricing_overrides,
        initial_model=initial_model,
    )
    ledger.seen_events = shared_seen_events
    try:
        with rollout.open("r", encoding="utf-8", errors="replace") as stream:
            for raw_line in stream:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped)
                except ValueError:
                    continue
                if isinstance(parsed, dict):
                    ledger.line_index += 1
                    apply_codex_record(ledger, parsed)
    except OSError:
        if strict_io:
            raise
    return ledger.snapshot()

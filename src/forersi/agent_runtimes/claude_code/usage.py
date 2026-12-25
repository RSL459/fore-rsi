# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Claude Code transcript token-usage and active prompt-token readers."""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import replace
from pathlib import Path

from forersi.agent_runtimes.pricing import ModelPricing, int_field
from forersi.agent_runtimes.usage_store import (
    IncrementalFileLedger,
    MemberAccumulator,
    MemberUsage,
    PromptTokenTrace,
    can_use_claude_transcript_link,
    decode_member_entry,
    infer_role_name,
    lookup_cached_member,
    read_binding_text_strict,
    stat_sig,
    store_cached_member,
    update_incremental_jsonl_ledger,
)

__all__ = [
    "collect_claude_members",
    "collect_single_claude_member",
    "latest_claude_prompt_tokens",
]


def collect_claude_members(
    harnesses_root: Path,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> list[MemberUsage]:
    """Scan `runtime/harnesses/claude` active and archived member transcripts with stream dedup."""
    claude_dir = harnesses_root / "claude"
    if not claude_dir.is_dir():
        return []
    stems: dict[str, tuple[str, str]] = {}
    with suppress(OSError):
        for entry in claude_dir.iterdir():
            parsed = decode_member_entry(entry.name)
            if (
                parsed is not None
                and parsed[2] is not None
                and (parsed[2] in ("session", "history-sessions") or parsed[2].endswith(".session"))
            ):
                ext = parsed[2]
                stem = entry.name[: -(len(ext) + 1)]
                stems[stem] = (parsed[0], parsed[1])
    projects_agents = claude_dir / "projects" / "agents"
    if projects_agents.is_dir():
        with suppress(OSError):
            for proj_dir in projects_agents.iterdir():
                with suppress(OSError):
                    if not proj_dir.is_dir():
                        continue
                parsed = decode_member_entry(proj_dir.name)
                if parsed is not None and parsed[2] is None:
                    stems.setdefault(proj_dir.name, (parsed[0], parsed[1]))

    results: list[MemberUsage] = []
    for member_stem in sorted(stems):
        workgroup, agent = stems[member_stem]
        member = collect_single_claude_member(
            claude_dir,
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


def collect_single_claude_member(
    claude_dir: Path,
    member_stem: str,
    workgroup: str,
    agent: str,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> MemberUsage | None:
    """Scan all rotated `<uuid>.jsonl`, `.history-sessions`, and subagent transcripts for one Claude member."""
    if not claude_dir.is_dir():
        return None
    entry = claude_dir / f"{member_stem}.session"
    history_entry = claude_dir / f"{member_stem}.history-sessions"
    bindings: list[dict[str, object]] = []
    active_conversation_id = ""
    # Defer this member when any binding file is locked or concurrently rotated so partial
    # bindings or missing `active_prompt_trace` values are never cached under `stat_sig`.
    try:
        raw_history_text, history_sig = read_binding_text_strict(history_entry)
        raw_entry_text, entry_sig = read_binding_text_strict(entry)
        scope_entries = tuple(sorted(claude_dir.glob(f"{member_stem}.scope-*.session")))
        scope_payloads: list[tuple[Path, tuple[int, int] | None, str]] = []
        for scope_entry in scope_entries:
            scope_text, scope_sig = read_binding_text_strict(scope_entry)
            if scope_text is None:
                return None
            scope_payloads.append((scope_entry, scope_sig, scope_text))
    except OSError:
        return None

    if raw_history_text:
        for raw_line in raw_history_text.splitlines():
            if raw_line.strip():
                with suppress(ValueError):
                    parsed_history = json.loads(raw_line)
                    if isinstance(parsed_history, dict):
                        bindings.append(parsed_history)
    if raw_entry_text:
        with suppress(ValueError):
            raw_binding = json.loads(raw_entry_text)
            if isinstance(raw_binding, dict):
                bindings.append(raw_binding)
                if isinstance(raw_id := raw_binding.get("id"), str):
                    active_conversation_id = raw_id.strip()
    for _, _, scope_text in scope_payloads:
        with suppress(ValueError):
            raw_scope = json.loads(scope_text)
            if isinstance(raw_scope, dict):
                bindings.append(raw_scope)

    agent_proj_dir = claude_dir / "projects" / "agents" / member_stem
    root_by_name: OrderedDict[str, Path] = OrderedDict()
    seen_root_paths: set[Path] = set()
    live_subagent_dirs: list[Path] = []
    portable_subagent_dirs: list[Path] = []
    try:
        if agent_proj_dir.is_dir():
            for root_file in sorted(agent_proj_dir.glob("*.jsonl")):
                if root_file.is_file():
                    seen_root_paths.add(root_file.resolve())
                    root_by_name[root_file.name] = root_file
            for conv_subdir in sorted(agent_proj_dir.iterdir()):
                if conv_subdir.is_dir():
                    portable_subagent_dirs.append(conv_subdir / "subagents")
        for binding in bindings:
            conversation_id = binding.get("id")
            raw_previous = binding.get("previous_transcript_links")
            candidate_links = [
                binding.get("transcript_link"),
                *(raw_previous if isinstance(raw_previous, list) else ()),
            ]
            for link in candidate_links:
                if not (isinstance(link, str) and link):
                    continue
                link_path = Path(link)
                if not can_use_claude_transcript_link(link_path, claude_dir=claude_dir):
                    continue
                if link_path.is_file() and link_path.resolve() not in seen_root_paths:
                    seen_root_paths.add(link_path.resolve())
                    existing_root = root_by_name.get(link_path.name)
                    if (
                        existing_root is None
                        or link_path.stat().st_size > existing_root.stat().st_size
                    ):
                        root_by_name[link_path.name] = link_path
                if isinstance(conversation_id, str) and conversation_id:
                    live_subagent_dirs.append(link_path.parent / conversation_id / "subagents")
        root_transcripts = list(root_by_name.values())
        if not root_transcripts:
            return None

        seen_subagent_paths: set[Path] = set()
        seen_subagent_logical_keys: set[tuple[str, str]] = set()
        subagent_transcripts: list[Path] = []
        for subagents_directory in (*live_subagent_dirs, *portable_subagent_dirs):
            if not subagents_directory.is_dir():
                continue
            logical_conversation = subagents_directory.parent.name
            for subagent_file in sorted(subagents_directory.glob("*.jsonl")):
                if not subagent_file.is_file():
                    continue
                resolved_subagent = subagent_file.resolve()
                logical_key = (logical_conversation, subagent_file.name)
                if (
                    resolved_subagent not in seen_subagent_paths
                    and logical_key not in seen_subagent_logical_keys
                ):
                    seen_subagent_paths.add(resolved_subagent)
                    seen_subagent_logical_keys.add(logical_key)
                    subagent_transcripts.append(subagent_file)
    except OSError:
        return None

    role = infer_role_name(agent, role_lookup)
    cache_key = (
        "claude",
        entry,
        entry_sig,
        history_sig,
        tuple((sf, s_sig) for sf, s_sig, _ in scope_payloads),
        tuple((p, stat_sig(p)) for p in root_transcripts),
        tuple((p, stat_sig(p)) for p in subagent_transcripts),
        role,
        pricing_sig,
    )
    found, cached_member = lookup_cached_member(cache_key)
    if found:
        return cached_member

    # Claude streams multiple JSONL rows per API response sharing `message.id`; ledger upserts in O(1).
    acc = MemberAccumulator(workgroup, agent, role, "claude")
    active_filename = f"{active_conversation_id}.jsonl" if active_conversation_id else ""
    active_prompt_trace: PromptTokenTrace | None = None
    state_key = ("claude", pricing_sig)
    try:
        for tpath in root_transcripts:
            snap = update_incremental_jsonl_ledger(
                tpath,
                state_key=state_key,
                harness="claude",
                pricing_overrides=pricing_overrides,
                apply_record=apply_claude_record,
                strict_io=True,
            )
            acc.merge_model_usage(snap.by_model, snap.model_order)
            if active_filename and tpath.name == active_filename:
                active_prompt_trace = replace(
                    snap.prompt_trace,
                    conversation_key=f"claude:{active_conversation_id}",
                )
        for sub_path in subagent_transcripts:
            snap = update_incremental_jsonl_ledger(
                sub_path,
                state_key=state_key,
                harness="claude",
                pricing_overrides=pricing_overrides,
                apply_record=apply_claude_record,
                strict_io=True,
            )
            acc.merge_model_usage(snap.by_model, snap.model_order)
    except OSError:
        return None

    built = acc.build(active_prompt_trace=active_prompt_trace)
    kept = built if (built.usage.total_tokens > 0 or built.usage.cost_usd > 0.0) else None
    store_cached_member(cache_key, kept)
    return kept


def latest_claude_prompt_tokens(claude_dir: Path, stem: str) -> int:
    """Return the active Claude conversation's latest single-call prompt size in tokens, or `0`."""
    session_entry = claude_dir / f"{stem}.session"
    if not session_entry.is_file():
        return 0
    try:
        binding = json.loads(session_entry.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    if (
        not isinstance(binding, dict)
        or not isinstance(conv_id := binding.get("id"), str)
        or not conv_id
    ):
        return 0
    owned = claude_dir / "projects" / "agents" / stem / f"{conv_id}.jsonl"
    link = binding.get("transcript_link")
    link_path = (
        Path(link)
        if isinstance(link, str)
        and link
        and Path(link).is_file()
        and can_use_claude_transcript_link(Path(link), claude_dir=claude_dir)
        else None
    )
    transcript: Path | None = owned if owned.is_file() else None
    if link_path is not None:
        if transcript is None:
            transcript = link_path
        else:
            with suppress(OSError):
                if link_path.stat().st_size > transcript.stat().st_size:
                    transcript = link_path
    if transcript is None:
        return 0
    snap = update_incremental_jsonl_ledger(
        transcript,
        state_key=("claude", ()),
        harness="claude",
        pricing_overrides={},
        apply_record=apply_claude_record,
    )
    return max(0, snap.prompt_trace.latest_prompt_tokens)


def apply_claude_record(ledger: IncrementalFileLedger, parsed: dict[str, object]) -> None:
    """Fold one Claude Code JSONL row into `ledger` in O(1), deduplicating streaming `message.id`."""
    is_sidechain = bool(
        parsed.get("isSidechain")
        or parsed.get("parent_tool_use_id")
        or parsed.get("parentToolUseID")
    )
    if parsed.get("subtype") == "compact_boundary" and not is_sidechain:
        raw_uuid = parsed.get("uuid")
        ledger.prompt_tracker.record_compaction(
            f"compact:{raw_uuid}" if isinstance(raw_uuid, str) and raw_uuid else None
        )
        return
    msg = parsed.get("message")
    if not isinstance(msg, dict) or not isinstance(usage := msg.get("usage"), dict):
        return
    msg_id = str(msg.get("id") or parsed.get("uuid") or f"line-{ledger.line_index}")
    cost_val = parsed.get("costUSD")
    raw_cost = float(cost_val) if isinstance(cost_val, int | float) else None
    model_str = str(msg["model"]) if isinstance(msg.get("model"), str) else None
    input_tokens = int_field(usage, "input_tokens")
    cache_read = int_field(usage, "cache_read_input_tokens")
    cache_write = int_field(usage, "cache_creation_input_tokens")
    ledger.upsert_call(
        msg_id,
        model_str,
        input_tokens=input_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        output_tokens=int_field(usage, "output_tokens"),
        provider_cost_usd=raw_cost,
        prompt_tokens=0 if is_sidechain else (input_tokens + cache_read + cache_write),
        track_root_model=not is_sidechain,
    )

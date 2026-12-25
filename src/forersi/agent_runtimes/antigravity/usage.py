# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Antigravity (`agy`) brain transcript discovery, descendant tracking, and token-usage readers."""

from __future__ import annotations

import json
import re
import time
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path

from forersi.agent_runtimes.ephemeral import iter_jsonl_dicts
from forersi.agent_runtimes.pricing import ModelPricing, int_field
from forersi.agent_runtimes.usage_store import (
    JSONL_CACHE_LOCK,
    IncrementalFileLedger,
    MemberAccumulator,
    MemberUsage,
    PromptTokenTrace,
    decode_member_entry,
    encode_member_stem,
    infer_role_name,
    lookup_cached_member,
    read_binding_text_strict,
    stat_sig,
    store_cached_member,
    update_incremental_jsonl_ledger,
)
from forersi.utils.paths import write_private_text

from .acp import decode_transcript_arg
from .record_file import AGY_BRAIN_STORES, can_use_native_agy_brain, is_link_or_junction

__all__ = [
    "AGY_SUBAGENT_CREATED_RE",
    "AgySubagentCursor",
    "apply_agy_record",
    "collect_agy_members",
    "collect_single_agy_member",
    "discover_agy_descendant_ids",
    "find_agy_transcript",
    "latest_agy_prompt_tokens",
    "record_agy_conversation_cost",
]

AGY_SUBAGENT_CREATED_RE = re.compile(
    r'Created the following subagent:\s*\{.*?"conversationId"\s*:\s*"([0-9a-fA-F-]{36})"',
    re.DOTALL,
)
AGY_MESSAGE_SENT_RE = re.compile(r'Message sent to "([0-9a-fA-F-]{36})"')
AGY_SYSTEM_SENDER_RE = re.compile(r"\bsender=([0-9a-fA-F-]{36})\b")
AGY_SESSION_USAGE_CACHE: OrderedDict[tuple[object, ...], tuple[MemberUsage, ...]] = OrderedDict()


@dataclass
class AgySubagentCursor:
    """Incremental byte-offset tracker for live `agy` subagent spawns and child mtimes."""

    cursor_path: Path | None = None
    cursor_ino: int = 0
    cursor_offset: int = 0
    session_spawned: int = 0
    known_ids: set[str] = field(default_factory=set)
    running_ids: set[str] = field(default_factory=set)
    latest_planner_step_index: int = -1
    pending_step_spawns: int = 0
    pending_step_anchor: int = -1
    last_child_mtime_check_mono: float = 0.0
    cached_child_mtime: float = 0.0

    def reset_watermark(self, conversation_files: Sequence[Path]) -> None:
        """Advance the live subagent cursor past pre-restart transcript history on launch/resume."""
        self.session_spawned = 0
        self.known_ids.clear()
        self.running_ids.clear()
        self.latest_planner_step_index = -1
        self.pending_step_spawns = 0
        self.pending_step_anchor = -1
        self.last_child_mtime_check_mono = 0.0
        self.cached_child_mtime = 0.0
        if not conversation_files:
            self.cursor_path = None
            self.cursor_ino = 0
            self.cursor_offset = 0
            return
        primary = conversation_files[0]
        try:
            st = primary.stat()
        except OSError:
            self.cursor_path = None
            self.cursor_ino = 0
            self.cursor_offset = 0
            return
        self.cursor_path = primary
        self.cursor_ino = st.st_ino
        self.cursor_offset = st.st_size

    def inspect(
        self,
        conversation_files: Sequence[Path],
        *,
        id_file: Path,
        include_child_mtime: bool = False,
    ) -> tuple[int, int, float]:
        """Incrementally scan newly appended `transcript.jsonl` bytes for active subagent state."""
        if conversation_files:
            primary = conversation_files[0]
            try:
                st = primary.stat()
            except OSError:
                st = None
            if st is not None:
                same_migrated_transcript = (
                    self.cursor_path is not None
                    and len(self.cursor_path.parents) > 2
                    and len(primary.parents) > 2
                    and self.cursor_path.parents[2].name == primary.parents[2].name
                    and st.st_size >= self.cursor_offset
                )
                if same_migrated_transcript:
                    self.cursor_path = primary
                    self.cursor_ino = st.st_ino
                elif (
                    self.cursor_path != primary
                    or self.cursor_ino != st.st_ino
                    or st.st_size < self.cursor_offset
                ):
                    self.cursor_path = primary
                    self.cursor_ino = st.st_ino
                    self.cursor_offset = 0
                    self.session_spawned = 0
                    self.known_ids.clear()
                    self.running_ids.clear()
                    self.latest_planner_step_index = -1
                    self.pending_step_spawns = 0
                    self.pending_step_anchor = -1
                if st.st_size > self.cursor_offset:
                    try:
                        with primary.open("rb") as stream:
                            stream.seek(self.cursor_offset)
                            chunk = stream.read()
                    except OSError:
                        chunk = b""
                    last_nl = chunk.rfind(b"\n")
                    if last_nl != -1:
                        complete = chunk[: last_nl + 1]
                        self.cursor_offset += len(complete)
                        for entry in iter_jsonl_dicts(complete.decode("utf-8", errors="replace")):
                            self.apply_entry(entry)

        if not include_child_mtime or not self.known_ids:
            return (self.session_spawned, len(self.running_ids), 0.0)

        now_mono = time.monotonic()
        if (now_mono - self.last_child_mtime_check_mono) >= 2.0:
            self.last_child_mtime_check_mono = now_mono
            latest_mtime = 0.0
            agy_dir = id_file.parent
            all_children = dict.fromkeys(
                (
                    *self.known_ids,
                    *discover_agy_descendant_ids(self.known_ids, agy_dir=agy_dir),
                )
            )
            for cid in all_children:
                if (
                    child_tp := find_agy_transcript(cid, agy_dir=agy_dir, member_stem=id_file.stem)
                ) is not None:
                    with suppress(OSError):
                        latest_mtime = max(latest_mtime, child_tp.stat().st_mtime)
            self.cached_child_mtime = latest_mtime
        return (self.session_spawned, len(self.running_ids), self.cached_child_mtime)

    def apply_entry(self, entry: dict[str, object]) -> None:
        """Update live subagent tracking counters from one newly appended `transcript.jsonl` row."""
        entry_type = entry.get("type")
        content = entry.get("content")
        if entry_type == "GENERIC" and isinstance(content, str):
            if "Created the following subagent:" in content:
                for raw_cid in AGY_SUBAGENT_CREATED_RE.findall(content):
                    cid = raw_cid.lower()
                    self.session_spawned += 1
                    self.known_ids.add(cid)
                    self.running_ids.add(cid)
                    self.pending_step_spawns = max(0, self.pending_step_spawns - 1)
            elif 'Message sent to "' in content:
                for raw_cid in AGY_MESSAGE_SENT_RE.findall(content):
                    cid = raw_cid.lower()
                    if cid in self.known_ids:
                        self.running_ids.add(cid)
        elif entry_type == "SYSTEM_MESSAGE" and isinstance(content, str):
            for raw_cid in AGY_SYSTEM_SENDER_RE.findall(content):
                self.running_ids.discard(raw_cid.lower())
        elif entry_type == "PLANNER_RESPONSE":
            raw_step = entry.get("step_index")
            if isinstance(raw_step, int):
                self.latest_planner_step_index = raw_step
            tool_calls = entry.get("tool_calls")
            if not isinstance(tool_calls, list):
                return
            for call in tool_calls:
                if not isinstance(call, dict) or call.get("name") != "manage_subagents":
                    continue
                args = call.get("args")
                if not isinstance(args, dict):
                    continue
                action_raw = args.get("Action")
                action = decode_transcript_arg(action_raw) if isinstance(action_raw, str) else ""
                if action == "kill_all":
                    self.running_ids.clear()
                elif action == "kill":
                    ids_raw = args.get("ConversationIds")
                    if isinstance(ids_raw, str):
                        try:
                            ids_raw = json.loads(ids_raw)
                        except json.JSONDecodeError:
                            ids_raw = []
                    if isinstance(ids_raw, list):
                        for killed in ids_raw:
                            if isinstance(killed, str):
                                self.running_ids.discard(decode_transcript_arg(killed).lower())


def collect_agy_members(
    harnesses_root: Path,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    role_sig: tuple[tuple[str, str], ...] = (),
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> list[MemberUsage]:
    """Scan Antigravity `PLANNER_RESPONSE` entries across archived and active member conversations."""
    agy_dir = harnesses_root / "agy"
    if not agy_dir.is_dir():
        return []

    agy_sig = build_agy_dir_signature(agy_dir)
    agy_cache_key = (agy_dir, agy_sig, role_sig, pricing_sig) if agy_sig is not None else None
    if agy_cache_key is not None:
        with JSONL_CACHE_LOCK:
            if (cached_agy := AGY_SESSION_USAGE_CACHE.get(agy_cache_key)) is not None:
                AGY_SESSION_USAGE_CACHE.move_to_end(agy_cache_key)
                return list(cached_agy)

    discovered: dict[tuple[str, str], str] = {}
    had_lock_deferral = agy_sig is None
    try:
        entries = list(agy_dir.iterdir())
    except OSError:
        return []
    for entry in entries:
        parsed = decode_member_entry(entry.name)
        if parsed is None or parsed[2] is None:
            continue
        if parsed[2] not in ("id", "history-ids") and not parsed[2].endswith(".id"):
            continue
        workgroup, agent, _ = parsed
        discovered.setdefault((workgroup, agent), encode_member_stem(workgroup, agent))

    results: list[MemberUsage] = []
    for (workgroup, agent), stem in sorted(discovered.items()):
        built, deferred = _collect_agy_member_with_status(
            agy_dir,
            stem,
            workgroup,
            agent,
            role_lookup,
            pricing_overrides,
            pricing_sig=pricing_sig,
        )
        if deferred:
            had_lock_deferral = True
        if built is not None:
            results.append(built)

    if agy_cache_key is not None and not had_lock_deferral:
        with JSONL_CACHE_LOCK:
            AGY_SESSION_USAGE_CACHE[agy_cache_key] = tuple(results)
            AGY_SESSION_USAGE_CACHE.move_to_end(agy_cache_key)
            while len(AGY_SESSION_USAGE_CACHE) > 256:
                AGY_SESSION_USAGE_CACHE.popitem(last=False)
    return results


def collect_single_agy_member(
    agy_dir: Path,
    member_stem: str,
    workgroup: str,
    agent: str,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> MemberUsage | None:
    """Scan archived and active transcripts for one Antigravity member in O(1) fleet time."""
    built, _ = _collect_agy_member_with_status(
        agy_dir,
        member_stem,
        workgroup,
        agent,
        role_lookup,
        pricing_overrides,
        pricing_sig=pricing_sig,
    )
    return built


def _collect_agy_member_with_status(
    agy_dir: Path,
    member_stem: str,
    workgroup: str,
    agent: str,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> tuple[MemberUsage | None, bool]:
    """Return `(member_usage, deferred_on_io_lock)` for one Antigravity member."""
    if not agy_dir.is_dir():
        return None, False
    entry = agy_dir / f"{member_stem}.id"
    history_file = entry.with_suffix(".history-ids")
    cost_file = entry.with_suffix(".cost.json")

    try:
        active_conversation_id, history_conversation_ids = read_agy_member_ids(entry, strict=True)
        acp_cost_usd = read_acp_usd_cost(cost_file, strict=True)
        scope_files = tuple(sorted(agy_dir.glob(f"{member_stem}.scope-*.id")))
    except OSError:
        return None, True
    if not active_conversation_id and not history_conversation_ids and acp_cost_usd is None:
        return None, False

    root_conversation_ids = tuple(
        conversation_id
        for conversation_id in dict.fromkeys((*history_conversation_ids, active_conversation_id))
        if conversation_id
    )
    try:
        root_sources = [
            (conversation_id, transcript_path)
            for conversation_id in root_conversation_ids
            if (
                transcript_path := find_agy_transcript(
                    conversation_id, agy_dir=agy_dir, member_stem=member_stem
                )
            )
            is not None
        ]
        sub_sources = [
            (subagent_id, subagent_transcript)
            for subagent_id in discover_agy_descendant_ids(
                root_conversation_ids,
                agy_dir=agy_dir,
                pricing_overrides=pricing_overrides,
                pricing_sig=pricing_sig,
                strict_io=True,
            )
            if (
                subagent_transcript := find_agy_transcript(
                    subagent_id, agy_dir=agy_dir, member_stem=member_stem
                )
            )
            is not None
        ]
    except OSError:
        return None, True
    if not root_sources and not sub_sources and acp_cost_usd is None:
        return None, False

    role = infer_role_name(agent, role_lookup)
    cache_key = (
        "agy",
        entry,
        stat_sig(entry),
        stat_sig(history_file),
        tuple((scope_file, stat_sig(scope_file)) for scope_file in scope_files),
        stat_sig(cost_file),
        tuple(
            (conversation_id, stat_sig(transcript_path))
            for conversation_id, transcript_path in root_sources
        ),
        tuple(
            (session_id, stat_sig(transcript_path)) for session_id, transcript_path in sub_sources
        ),
        role,
        pricing_sig,
    )
    found, cached_member = lookup_cached_member(cache_key)
    if found:
        return cached_member, False

    try:
        built = build_agy_member_usage(
            workgroup=workgroup,
            agent=agent,
            role=role,
            active_conversation_id=active_conversation_id,
            root_sources=root_sources,
            sub_sources=sub_sources,
            acp_cost_usd=acp_cost_usd,
            pricing_overrides=pricing_overrides,
            pricing_sig=pricing_sig,
            strict_io=True,
        )
    except OSError:
        return None, True
    kept = built if (built.usage.total_tokens > 0 or built.usage.cost_usd > 0.0) else None
    store_cached_member(cache_key, kept)
    return kept, False


def latest_agy_prompt_tokens(agy_dir: Path, stem: str) -> int:
    """Return the active Antigravity conversation's latest single-call prompt size in tokens, or `0`."""
    id_file = agy_dir / f"{stem}.id"
    if not id_file.is_file():
        return 0
    try:
        conversation_id = id_file.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return 0
    if (
        not conversation_id
        or (
            transcript_path := find_agy_transcript(
                conversation_id, agy_dir=agy_dir, member_stem=stem
            )
        )
        is None
    ):
        return 0
    snap = update_incremental_jsonl_ledger(
        transcript_path,
        state_key=("agy", ()),
        harness="agy",
        pricing_overrides={},
        apply_record=apply_agy_record,
    )
    return max(0, snap.prompt_trace.latest_prompt_tokens)


def find_agy_transcript(
    conversation_id: str,
    *,
    agy_dir: Path | None = None,
    member_stem: str | None = None,
) -> Path | None:
    """Locate Antigravity's `transcript.jsonl` in workflow-owned `conversations/` or `~/.gemini`."""
    rel_log = Path(".system_generated") / "logs" / "transcript.jsonl"
    owned_match: Path | None = None
    if agy_dir is not None:
        conv_root = agy_dir / "conversations"
        if member_stem is not None:
            owned = conv_root / member_stem / conversation_id / rel_log
            if owned.is_file():
                owned_match = owned.resolve()
        elif conv_root.is_dir():
            for match in conv_root.glob(
                f"*/{conversation_id}/.system_generated/logs/transcript.jsonl"
            ):
                if match.is_file():
                    owned_match = match.resolve()
                    break
    native_root = Path.home() / ".gemini"
    for store in AGY_BRAIN_STORES:
        native_brain = native_root / store / "brain" / conversation_id
        if not can_use_native_agy_brain(conversation_id, native_brain, agy_dir=agy_dir):
            continue
        if owned_match is not None and is_link_or_junction(native_brain):
            continue
        candidate = native_brain / rel_log
        if candidate.is_file():
            if owned_match is None:
                return candidate.resolve()
            with suppress(OSError):
                if candidate.stat().st_size > owned_match.stat().st_size:
                    return candidate.resolve()
    return owned_match


def discover_agy_descendant_ids(
    root_ids: Iterable[str],
    *,
    agy_dir: Path | None = None,
    pricing_overrides: Mapping[str, ModelPricing] | None = None,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
    strict_io: bool = False,
) -> tuple[str, ...]:
    """Return unique descendant subagent conversation UUIDs spawned via `invoke_subagent`."""
    resolved_overrides = pricing_overrides or {}
    state_key = ("agy", pricing_sig)
    seen: set[str] = {cid.lower() for cid in root_ids if cid}
    descendants: list[str] = []
    frontier = [cid for cid in root_ids if cid]
    while frontier:
        current = frontier.pop(0)
        tp = find_agy_transcript(current, agy_dir=agy_dir)
        if tp is None:
            continue
        snap = update_incremental_jsonl_ledger(
            tp,
            state_key=state_key,
            harness="agy",
            pricing_overrides=resolved_overrides,
            apply_record=apply_agy_record,
            strict_io=strict_io,
        )
        for child in snap.subagent_ids:
            norm = child.lower()
            if norm not in seen:
                seen.add(norm)
                descendants.append(norm)
                frontier.append(norm)
    return tuple(descendants)


def record_agy_conversation_cost(
    cost_path: Path,
    *,
    conversation_key: str,
    total_usd: float,
    cost_by_conversation: dict[str, float] | None,
    last_recorded_cost_usd: float | None,
) -> tuple[dict[str, float] | None, float | None]:
    """Persist cumulative USD cost across active and rotated `agy` conversations to `.cost.json`."""
    amount = round(max(0.0, total_usd), 6)
    if amount <= 0:
        return cost_by_conversation, last_recorded_cost_usd
    if cost_by_conversation is None:
        loaded: dict[str, float] = {}
        if cost_path.is_file():
            with suppress(OSError, ValueError):
                raw = json.loads(cost_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    by_conv = raw.get("by_conversation")
                    if isinstance(by_conv, dict):
                        for k, v in by_conv.items():
                            if isinstance(k, str) and isinstance(v, (int, float)) and v > 0:
                                loaded[k] = round(float(v), 6)
                    elif isinstance(raw.get("amount"), (int, float)) and raw["amount"] > 0:
                        loaded[conversation_key] = round(float(raw["amount"]), 6)
        cost_by_conversation = loaded
    norm_key = conversation_key.lower()
    prior = cost_by_conversation.get(norm_key, 0.0)
    if amount <= prior and last_recorded_cost_usd is not None:
        return cost_by_conversation, last_recorded_cost_usd
    cost_by_conversation[norm_key] = max(prior, amount)
    total_amount = round(sum(cost_by_conversation.values()), 6)
    if total_amount != last_recorded_cost_usd:
        last_recorded_cost_usd = total_amount
        write_private_text(
            cost_path,
            json.dumps(
                {
                    "amount": total_amount,
                    "currency": "USD",
                    "by_conversation": cost_by_conversation,
                }
            )
            + "\n",
        )
    return cost_by_conversation, last_recorded_cost_usd


def apply_agy_record(ledger: IncrementalFileLedger, parsed: dict[str, object]) -> None:
    """Fold one Antigravity JSONL row into `ledger` in O(1)."""
    rec_type = parsed.get("type")
    if rec_type == "PLANNER_RESPONSE":
        step_key = (
            parsed.get("step_index", ledger.line_index),
            parsed.get("created_at", ledger.line_index),
        )
        model_str = str(parsed["model"]) if isinstance(parsed.get("model"), str) else None
        input_tokens = int_field(parsed, "input_tokens")
        cache_read = int_field(parsed, "cache_read_tokens")
        cache_write = int_field(parsed, "cache_write_tokens")
        ledger.upsert_call(
            step_key,
            model_str,
            input_tokens=input_tokens,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            output_tokens=int_field(parsed, "output_tokens"),
            prompt_tokens=input_tokens + cache_read + cache_write,
        )
        return
    if rec_type == "CHECKPOINT":
        checkpoint_key = (
            "checkpoint",
            parsed.get("step_index", ledger.line_index),
            parsed.get("created_at", ledger.line_index),
        )
        model_str = (
            str(parsed["model"]) if isinstance(parsed.get("model"), str) else ledger.current_model
        )
        input_tokens = int_field(parsed, "input_tokens")
        cache_read = int_field(parsed, "cache_read_tokens")
        cache_write = int_field(parsed, "cache_write_tokens")
        output_tokens = int_field(parsed, "output_tokens")
        if input_tokens + cache_read + cache_write + output_tokens > 0:
            ledger.upsert_call(
                checkpoint_key,
                model_str,
                input_tokens=input_tokens,
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
                output_tokens=output_tokens,
                prompt_tokens=0,
                track_root_model=False,
            )
        ledger.prompt_tracker.record_compaction(checkpoint_key)
        return
    if (
        rec_type == "GENERIC"
        and isinstance(content := parsed.get("content"), str)
        and "Created the following subagent:" in content
    ):
        ids = AGY_SUBAGENT_CREATED_RE.findall(content)
        if ids:
            ledger.add_subagent_ids(ids)


def build_agy_member_usage(
    *,
    workgroup: str,
    agent: str,
    role: str,
    active_conversation_id: str = "",
    root_sources: list[tuple[str, Path]],
    sub_sources: list[tuple[str, Path]],
    acp_cost_usd: float | None,
    pricing_overrides: Mapping[str, ModelPricing],
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
    strict_io: bool = False,
) -> MemberUsage:
    """Aggregate deduplicated `PLANNER_RESPONSE` steps across root and descendant transcripts."""
    acc = MemberAccumulator(workgroup, agent, role, "agy")
    active_norm = active_conversation_id.strip().lower()
    active_prompt_trace: PromptTokenTrace | None = None
    state_key = ("agy", pricing_sig)
    seen_root_cids: set[str] = set()
    for cid, tp in root_sources:
        norm_cid = cid.lower()
        if norm_cid in seen_root_cids:
            continue
        seen_root_cids.add(norm_cid)
        snap = update_incremental_jsonl_ledger(
            tp,
            state_key=state_key,
            harness="agy",
            pricing_overrides=pricing_overrides,
            apply_record=apply_agy_record,
            strict_io=strict_io,
        )
        acc.merge_model_usage(snap.by_model, snap.model_order)
        if active_norm and norm_cid == active_norm:
            active_prompt_trace = replace(
                snap.prompt_trace,
                conversation_key=f"agy:{active_norm}",
            )
    seen_sub_cids: set[str] = set()
    for sub_id, sub_tp in sub_sources:
        norm_sub = sub_id.lower()
        if norm_sub in seen_sub_cids:
            continue
        seen_sub_cids.add(norm_sub)
        snap = update_incremental_jsonl_ledger(
            sub_tp,
            state_key=state_key,
            harness="agy",
            pricing_overrides=pricing_overrides,
            apply_record=apply_agy_record,
            strict_io=strict_io,
        )
        acc.merge_model_usage(snap.by_model, snap.model_order)

    built = acc.build(active_prompt_trace=active_prompt_trace)
    if (
        acp_cost_usd is not None
        and not built.usage.fully_priced
        and acp_cost_usd > built.usage.cost_usd
    ):
        built = replace(
            built,
            usage=replace(
                built.usage,
                cost_usd=acp_cost_usd,
                priced_tokens=built.usage.total_tokens,
                unpriced_tokens=0,
            ),
        )
    return built


def read_agy_member_ids(entry: Path, *, strict: bool = False) -> tuple[str, list[str]]:
    """Read `(active_conv_id, history_and_stashed_conv_ids)` for an Antigravity member."""
    history_file = entry.with_suffix(".history-ids")
    if strict:
        raw_conv, _ = read_binding_text_strict(entry)
        conv_id = raw_conv.strip() if raw_conv else ""
        raw_history, _ = read_binding_text_strict(history_file)
        history_cids = (
            [line.strip() for line in raw_history.splitlines() if line.strip()]
            if raw_history
            else []
        )
        for scope_file in sorted(entry.parent.glob(f"{entry.stem}.scope-*.id")):
            raw_scope, _ = read_binding_text_strict(scope_file)
            if raw_scope is None:
                raise FileNotFoundError(scope_file)
            stashed_cid = raw_scope.strip()
            if stashed_cid and stashed_cid not in history_cids:
                history_cids.append(stashed_cid)
        return (conv_id, history_cids)

    try:
        conv_id = entry.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        conv_id = ""
    try:
        history_cids = [
            line.strip()
            for line in history_file.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip()
        ]
    except OSError:
        history_cids = []
    with suppress(OSError):
        for scope_file in sorted(entry.parent.glob(f"{entry.stem}.scope-*.id")):
            with suppress(OSError):
                stashed_cid = scope_file.read_text(encoding="utf-8", errors="replace").strip()
                if stashed_cid and stashed_cid not in history_cids:
                    history_cids.append(stashed_cid)
    return (conv_id, history_cids)


def read_acp_usd_cost(cost_file: Path, *, strict: bool = False) -> float | None:
    """Read a positive USD cost amount from an Antigravity `.cost.json` file if present."""
    if strict:
        raw_cost, _ = read_binding_text_strict(cost_file)
        if not raw_cost:
            return None
        try:
            cost_data = json.loads(raw_cost)
        except ValueError:
            return None
    else:
        if not cost_file.is_file():
            return None
        try:
            cost_data = json.loads(cost_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
    if (
        isinstance(cost_data, dict)
        and str(cost_data.get("currency") or "").upper() == "USD"
        and isinstance(cost_data.get("amount"), (int, float))
        and cost_data["amount"] > 0
    ):
        return float(cost_data["amount"])
    return None


def build_agy_dir_signature(agy_dir: Path) -> tuple[object, ...] | None:
    """Build a `(path, mtime_ns, size)` signature across `agy` bindings and brain transcripts.

    Returns `None` when any binding file or transcript hits a transient lock or rotation `OSError`
    so `collect_agy_members` skips `AGY_SESSION_USAGE_CACHE` rather than caching a partial snapshot.
    """
    entries: list[tuple[str, tuple[int, int] | None, tuple[object, ...] | None]] = []
    root_cids: list[str] = []
    try:
        children = sorted(agy_dir.iterdir())
        for child in children:
            suffix = child.suffix
            if suffix not in (".id", ".history-ids", ".json"):
                continue
            if not child.is_file():
                continue
            child_sig = stat_sig(child)
            if child_sig is None:
                return None
            tp_sig: tuple[object, ...] | None = None
            parsed_member = decode_member_entry(child.name)
            canonical_stem = (
                encode_member_stem(parsed_member[0], parsed_member[1])
                if parsed_member is not None
                else child.stem
            )
            if suffix == ".id":
                raw_cid, child_sig = read_binding_text_strict(child)
                if raw_cid is None:
                    return None
                cid = raw_cid.strip()
                if cid:
                    root_cids.append(cid)
                    if (
                        tp := find_agy_transcript(cid, agy_dir=agy_dir, member_stem=canonical_stem)
                    ) is not None:
                        tp_sig = stat_sig(tp)
            elif suffix == ".history-ids":
                raw_hist, child_sig = read_binding_text_strict(child)
                if raw_hist is None:
                    return None
                hist_sigs: list[tuple[str, tuple[int, int] | None]] = []
                for raw_cid in raw_hist.splitlines():
                    cid = raw_cid.strip()
                    if cid:
                        root_cids.append(cid)
                        tp = find_agy_transcript(cid, agy_dir=agy_dir, member_stem=canonical_stem)
                        hist_sigs.append((cid, stat_sig(tp) if tp is not None else None))
                tp_sig = tuple(hist_sigs)
            entries.append((child.name, child_sig, tp_sig))
        for sub_id in discover_agy_descendant_ids(root_cids, agy_dir=agy_dir, strict_io=True):
            sub_tp = find_agy_transcript(sub_id, agy_dir=agy_dir)
            entries.append(
                (f"subagent:{sub_id}", None, stat_sig(sub_tp) if sub_tp is not None else None)
            )
    except OSError:
        return None
    return tuple(entries)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only terminal panes and transcript formatting for paused or archived workflow members."""

from __future__ import annotations

import asyncio
import base64
import json
import re
import sqlite3
import tempfile
from collections import OrderedDict
from collections.abc import Callable, Collection, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import suppress
from pathlib import Path
from urllib.parse import unquote

from forersi.agent_runtimes import (
    HARNESS_STORAGE_DIRS,
    find_saved_member_harnesses,
    get_agent_runtime_class,
)
from forersi.agent_runtimes.base_runtime import (
    AGENT_STATE_METADATA_KEY,
    member_pane_key,
)
from forersi.agent_runtimes.transcript_heritage import (
    TranscriptTurnRecord,
    extract_human_dialogue_heritage,
    extract_settled_step_heritage,
    inspect_transcript_principle_reads,
    parse_transcript_turn_records,
)
from forersi.agent_runtimes.turn_attribution import (
    TurnAttributionIndex,
    display_speaker_label,
    load_turn_attribution_index,
)
from forersi.agent_runtimes.usage_store import (
    AGENT_NUMBER_SUFFIX_RE,
    BUILTIN_ROLE_NAMES,
    can_use_claude_transcript_link,
    decode_member_entry,
    encode_member_stem,
    infer_role_name,
    merge_codex_rollout_files,
    parse_member_seat_and_generation,
    read_binding_text_strict,
    read_checkpoint_retired_records,
    workgroup_rank,
)
from forersi.config import (
    AgentConfig,
    WorkflowConfig,
    read_ui_language,
    ui_language_path,
)
from forersi.utils.math_text import render_markdown_math
from forersi.utils.terminal import ensure_terminal_pane
from forersi.workflow_runtimes.session_location import rebase_session_internal_path

__all__ = [
    "TranscriptTurnRecord",
    "collect_mirrored_codex_thread_ids",
    "discover_saved_members",
    "encode_dormant_fold_marker",
    "extract_human_dialogue_heritage",
    "extract_settled_step_heritage",
    "format_dormant_member_transcript",
    "format_transcript_markdown_ansi",
    "format_transcript_user_turn",
    "format_transient_continuation_notice",
    "infer_member_role_name",
    "inspect_transcript_principle_reads",
    "is_transient_continuation_prompt",
    "list_saved_member_transcript_files",
    "mount_saved_member_panes",
    "normalize_model_and_effort",
    "normalize_transcript_model_label",
    "parse_transcript_turn_records",
    "read_tail_lines",
    "render_saved_member_transcript",
    "resolve_external_session_member_roster",
    "workgroup_order",
]

DORMANT_RENDER_BYTE_CAP = 14_000_000
DORMANT_JSONL_TAIL_BYTES = 32_000_000
DORMANT_FOLD_OSC_PREFIX = "\x1b]777;fold;"
DORMANT_FOLD_OSC_RE = re.compile(r"\x1b\]777;fold;\d+;[A-Za-z0-9+/=]*\x07")
MAX_FOLD_DETAIL_LINES = 80
MAX_FOLD_DETAIL_CHARS = 4_800
TRANSIENT_CONTINUATION_PREFIXES: tuple[str, ...] = (
    "Your previous turn was interrupted by a transient API or connection error.",
    "The previous turn was interrupted by a transient API or connection error.",
)
EFFORT_TOKEN_SET = frozenset({"low", "medium", "high", "xhigh", "max"})
EMBEDDED_EFFORT_PAREN_RE = re.compile(
    r"\s*\((low|medium|high|xhigh|max)\)\s*$",
    flags=re.IGNORECASE,
)
EMBEDDED_EFFORT_SUFFIX_RE = re.compile(
    r"^(gemini-[0-9a-z.-]+?)-(low|medium|high|xhigh|max)$",
    flags=re.IGNORECASE,
)
TRANSCRIPT_MD_LINK_RE = re.compile(r"\[([^\[\]\n]+)\]\(([^()\s]+)\)")
TRANSCRIPT_HEADING_RE = re.compile(r"^(\s*)#{1,6}\s+(.+?)\s*$")
TRANSCRIPT_BULLET_RE = re.compile(r"^(\s*)[-*+]\s+(.+)$")
TRANSCRIPT_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
TRANSCRIPT_BOLD_RE = re.compile(r"\*\*([^\*\n]+?)\*\*")


async def mount_saved_member_panes(
    terminal_session_name: str,
    session_directory: Path,
    workspace_id: str,
    *,
    paused_members: AbstractSet[tuple[str, str]] | None = None,
    member_states: Mapping[tuple[str, str], str] | None = None,
    default_state: str = "retired",
    role_configs: Mapping[str, AgentConfig] | None = None,
    skip_members: Collection[tuple[str, str]] = (),
    inner_session_name: str | None = None,
) -> None:
    """Mount zero-PTY transcript panes on canonical `member_pane_key`s for saved workflow members.

    Called during `standby`, `resume`, offline archived viewing, and post-run shutdown. Because
    every pane uses the exact same `member_pane_key(workgroup, agent)` as `AgentRuntime.pane_key`,
    any member that later wakes up during `resume` or standby promotion updates its existing
    sidebar entry in place without creating duplicate tabs.

    Mount flow:
        scan `<session>/runtime/harnesses/*` for saved `(workgroup, agent)` pairs
            --> sort by `(int(workgroup_order), workgroup, agent)` and skip `skip_members`
            --> `ensure_terminal_pane(key=member_pane_key(workgroup, agent), dormant=True, tokens={group, order, member, state})`
    """
    skipped = set(skip_members)
    members = discover_saved_members(session_directory) - skipped
    if not members:
        return
    ordered = sorted(
        members,
        key=lambda pair: (int(workgroup_order(pair[0])), pair[0], agent_sort_key(pair[1])),
    )
    configs_by_role = dict(role_configs) if role_configs else {}
    role_lookup = {name.lower(): name for name in configs_by_role}
    cwd = Path(tempfile.gettempdir())

    async def mount_member(workgroup_name: str, agent_name: str) -> None:
        explicit_state = (
            member_states.get((workgroup_name, agent_name)) if member_states is not None else None
        )
        if explicit_state:
            state = explicit_state
        elif paused_members is not None and (workgroup_name, agent_name) in paused_members:
            state = "paused"
        else:
            state = default_state
        tokens = {
            "forersi_group": workgroup_name,
            "forersi_group_order": workgroup_order(workgroup_name),
            "forersi_member": agent_name,
            AGENT_STATE_METADATA_KEY: state,
        }
        base_key = member_pane_key(workgroup_name, agent_name)
        if inner_session_name:
            tokens["forersi_inner_session"] = inner_session_name
            pane_key = f"forersi.inner.{inner_session_name}.{base_key}"
            pane_label = f"{inner_session_name}:{workgroup_name}/{agent_name}"
        else:
            pane_key = base_key
            pane_label = f"{workgroup_name}/{agent_name}"
        role_cfg = configs_by_role.get(
            infer_member_role_name(workgroup_name, agent_name, role_lookup)
        )
        model_label = ""
        if role_cfg is not None:
            model_label = normalize_transcript_model_label(role_cfg.model, role_cfg.effort)
        rendered = await asyncio.to_thread(
            format_dormant_member_transcript,
            session_directory,
            workgroup_name,
            agent_name,
            model_label=model_label,
        )
        await ensure_terminal_pane(
            terminal_session_name,
            key=pane_key,
            working_directory=cwd,
            workspace_id=workspace_id,
            label=pane_label,
            tokens=tokens,
            dormant=True,
            dormant_text=rendered,
        )

    await asyncio.gather(
        *(mount_member(workgroup_name, agent_name) for workgroup_name, agent_name in ordered)
    )


def resolve_external_session_member_roster(
    session_directory: Path,
    *,
    workflow_state: str,
    session_live: bool,
    saved_pairs: AbstractSet[tuple[str, str]] | None = None,
) -> list[tuple[str, str, str, str, str]]:
    """Hydrate `(workgroup, agent, state, model_badge, transcript_path)` from `agent_states.json`."""
    inactive_fallback_state = (
        "paused" if workflow_state in ("stopped", "paused", "interrupted", "failed") else "retired"
    )
    resolved_session_root = session_directory.resolve()
    is_ssh_mirror = False
    workflow_record_path = (
        resolved_session_root / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )
    if workflow_record_path.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            parsed_workflow = json.loads(workflow_record_path.read_text(encoding="utf-8"))
            if isinstance(parsed_workflow, Mapping):
                is_ssh_mirror = bool(str(parsed_workflow.get("remote_ssh_target") or "").strip())
    member_metadata: dict[tuple[str, str], tuple[str, str, str]] = {}
    states_path = resolved_session_root / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
    if states_path.is_file():
        try:
            raw_states = json.loads(states_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            raw_states = None
        if isinstance(raw_states, Mapping):
            for entry in raw_states.get("members", ()) or ():
                if not isinstance(entry, Mapping):
                    continue
                workgroup_name = str(entry.get("workgroup") or "").strip()
                agent_name = str(entry.get("agent") or "").strip()
                if not workgroup_name or not agent_name:
                    continue
                member_state = str(entry.get("state") or "").strip().lower()
                if not session_live and member_state in (
                    "",
                    "running",
                    "queued",
                    "ready",
                    "waiting",
                    "sleeping",
                ):
                    member_state = inactive_fallback_state
                elif (
                    session_live
                    and workgroup_name == "global"
                    and agent_name == "coordinator"
                    and member_state in ("", "waiting", "sleeping")
                ):
                    member_state = "ready"
                model_name = str(entry.get("model") or "").strip()
                effort_name = str(entry.get("effort") or "").strip()
                model_badge = (
                    normalize_transcript_model_label(model_name, effort_name)
                    if (model_name or effort_name)
                    else ""
                )
                transcript_path = str(entry.get("transcript_path") or "").strip()
                if is_ssh_mirror and transcript_path:
                    try:
                        if (
                            not Path(transcript_path)
                            .resolve()
                            .is_relative_to(resolved_session_root)
                        ):
                            transcript_path = ""
                    except OSError:
                        transcript_path = ""
                default_state = (
                    (
                        "ready"
                        if (workgroup_name == "global" and agent_name == "coordinator")
                        else "sleeping"
                    )
                    if session_live
                    else inactive_fallback_state
                )
                member_metadata[workgroup_name, agent_name] = (
                    member_state or default_state,
                    model_badge,
                    transcript_path,
                )

    discovered_pairs = (
        set(saved_pairs) if saved_pairs is not None else discover_saved_members(session_directory)
    )
    all_pairs = sorted(
        discovered_pairs | set(member_metadata),
        key=lambda pair: (int(workgroup_order(pair[0])), pair[0], agent_sort_key(pair[1])),
    )
    roster: list[tuple[str, str, str, str, str]] = []
    for workgroup_name, agent_name in all_pairs:
        if workgroup_name == "global" and agent_name == "coordinator":
            fallback_state = "ready" if session_live else inactive_fallback_state
        elif bool(member_metadata):
            fallback_state = "retired"
        elif not session_live:
            fallback_state = inactive_fallback_state
        else:
            fallback_state = "sleeping"
        member_state, model_badge, transcript_path = member_metadata.get(
            (workgroup_name, agent_name),
            (fallback_state, "", ""),
        )
        roster.append((workgroup_name, agent_name, member_state, model_badge, transcript_path))
    return roster


def format_dormant_member_transcript(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
    *,
    model_label: str = "",
    live_headless: bool = False,
) -> str:
    """Build the ANSI-styled header, saved transcript body, and optional live footer."""
    is_zh = read_ui_language(ui_language_path()) == "zh"
    clean_model = normalize_transcript_model_label(model_label)
    badge = f" \x1b[2m· {clean_model}\x1b[0m" if clean_model else ""
    header = f"\x1b[1;36m{workgroup_name}/{agent_name}\x1b[0m{badge}"
    raw_body = render_saved_member_transcript(session_directory, workgroup_name, agent_name).strip()
    body = (
        trim_dormant_body_lines_to_byte_cap(raw_body, DORMANT_RENDER_BYTE_CAP, is_zh=is_zh)
        if raw_body
        else ""
    )
    if live_headless:
        live_notice = (
            "\x1b[36m● 后台执行中\x1b[0m" if is_zh else "\x1b[36m● Running in background\x1b[0m"
        )
        if body:
            return f"{header}\n\n{body}\n\n{live_notice}\n"
        starting = "正在启动本轮推理…" if is_zh else "Starting turn…"
        return f"{header}\n\n\x1b[2m({starting})\x1b[0m\n\n{live_notice}\n"
    if body:
        return f"{header}\n\n{body}\n"
    empty_label = "暂无历史记录" if is_zh else "No saved transcript"
    return f"{header}\n\n\x1b[2m({empty_label})\x1b[0m\n"


def render_saved_member_transcript(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
) -> str:
    """Format the saved conversation history for `(workgroup_name, agent_name)` chronologically."""
    transcript_files = list_saved_member_transcript_files(
        session_directory, workgroup_name, agent_name
    )
    if not transcript_files:
        return ""

    is_zh = read_ui_language(ui_language_path()) == "zh"
    attribution = load_turn_attribution_index(
        session_directory,
        workgroup_name,
        agent_name,
    )
    agy_root = (
        session_directory
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.HARNESSES_DIR_NAME
        / "agy"
    )
    member_stem = encode_member_stem(workgroup_name, agent_name)
    selected_reversed: list[tuple[Path, int | None]] = []
    remaining_jsonl_bytes = DORMANT_JSONL_TAIL_BYTES
    for path in reversed(transcript_files):
        if path.name == "transcript.jsonl" and ".system_generated" in path.parts:
            selected_reversed.append((path, None))
            continue
        if remaining_jsonl_bytes <= 0:
            continue
        try:
            file_size = path.stat().st_size
        except OSError:
            continue
        selected_reversed.append((path, max(1, min(file_size, remaining_jsonl_bytes))))
        remaining_jsonl_bytes -= file_size

    segments: list[str] = []
    next_fold_id = 1
    for path, jsonl_budget in reversed(selected_reversed):
        if jsonl_budget is None:
            from forersi.agent_runtimes.antigravity.transcript_view import format_native_transcript

            sys_idx = path.parts.index(".system_generated")
            if sys_idx >= 1 and (
                text := format_native_transcript(
                    path.parts[sys_idx - 1],
                    agy_dir=agy_root if agy_root.is_dir() else None,
                    member_stem=member_stem,
                    fold_id_start=next_fold_id,
                    attribution=attribution,
                    is_zh=is_zh,
                )
            ):
                next_fold_id += text.count(DORMANT_FOLD_OSC_PREFIX) + 1
                segments.append(text)
            continue
        if text := format_jsonl_messages(
            path,
            max_bytes=jsonl_budget,
            fold_id_start=next_fold_id,
            attribution=attribution,
            is_zh=is_zh,
        ):
            next_fold_id += text.count(DORMANT_FOLD_OSC_PREFIX) + 1
            segments.append(text)
    return "\n\n".join(segments)


def workgroup_order(workgroup_name: str) -> str:
    """Return a zero-free numeric sort token ordering `global`, `watchdogs`, `explorers`, `checkers`, and `experimenters`."""
    return str(workgroup_rank(workgroup_name))


def _safe_mtime(path: Path) -> float:
    """Return `path.stat().st_mtime`, or `0.0` when `path` is concurrently rotated or locked."""
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def discover_saved_members(session_directory: Path) -> set[tuple[str, str]]:
    """Return all `(workgroup_name, agent_name)` pairs that own saved harness conversations."""
    harnesses_root = (
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
    )
    try:
        if not harnesses_root.is_dir():
            return set()
        subdirs = list(harnesses_root.iterdir())
    except OSError:
        return set()
    candidates: set[tuple[str, str]] = set()
    for subdir in subdirs:
        with suppress(OSError):
            if not subdir.is_dir():
                continue
        scan_dirs = [subdir, subdir / "conversations", subdir / "projects" / "agents"]
        for scan_dir in scan_dirs:
            with suppress(OSError):
                if not scan_dir.is_dir():
                    continue
                for entry in scan_dir.iterdir():
                    parsed = decode_member_entry(entry.name)
                    if parsed is not None:
                        candidates.add((parsed[0], parsed[1]))
    with suppress(OSError):
        has_codex_dir = (harnesses_root / "codex").is_dir()
    if has_codex_dir:
        # Break import cycle with agent_runtimes.codex.usage.
        from forersi.agent_runtimes.codex.usage import discover_codex_history_members

        for hist_member in discover_codex_history_members(session_directory):
            parsed = decode_member_entry(hist_member)
            if parsed is not None:
                candidates.add((parsed[0], parsed[1]))
    return {
        pair
        for pair in candidates
        if find_saved_member_harnesses(session_directory, pair[0], pair[1])
        or list_saved_member_transcript_files(session_directory, pair[0], pair[1])
    }


def list_saved_member_transcript_files(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
) -> list[Path]:
    """Return chronological saved conversation JSONL files for `(workgroup_name, agent_name)` across all harnesses."""
    harnesses = list(find_saved_member_harnesses(session_directory, workgroup_name, agent_name))
    harnesses_root = (
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
    )
    with suppress(OSError):
        if harnesses_root.is_dir():
            for harness_key, storage_dir in HARNESS_STORAGE_DIRS.items():
                if harness_key not in harnesses and (harnesses_root / storage_dir).is_dir():
                    harnesses.append(harness_key)

    discovered: list[Path] = []
    seen: set[Path] = set()

    def add_path(candidate: Path) -> None:
        try:
            if not candidate.is_file():
                return
            resolved = candidate.resolve()
        except OSError:
            return
        if resolved not in seen:
            seen.add(resolved)
            discovered.append(resolved)

    for raw in read_checkpoint_retired_records(session_directory).get(
        f"{workgroup_name}/{agent_name}", ()
    ):
        add_path(Path(rebase_session_internal_path(raw, session_directory)))

    for harness in harnesses:
        runtime_cls = get_agent_runtime_class(harness)
        if runtime_cls.harness_name == "agy":
            # Break import cycle with agent_runtimes.antigravity.usage.
            from forersi.agent_runtimes.antigravity.record_file import (
                agy_member_conversations_dir,
            )
            from forersi.agent_runtimes.antigravity.usage import find_agy_transcript

            id_path = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".id"
            )
            root_conversation_ids: list[str] = []
            history_path = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".history-ids"
            )
            with suppress(OSError):
                if history_path.is_file():
                    for line in history_path.read_text(
                        encoding="utf-8", errors="replace"
                    ).splitlines():
                        conversation_id = line.strip()
                        if conversation_id and conversation_id not in root_conversation_ids:
                            root_conversation_ids.append(conversation_id)
            with suppress(OSError):
                if id_path.parent.is_dir():
                    scope_files = sorted(
                        id_path.parent.glob(f"{id_path.stem}.scope-*.id"),
                        key=_safe_mtime,
                    )
                    for meta in scope_files:
                        with suppress(OSError):
                            conversation_id = meta.read_text(
                                encoding="utf-8", errors="replace"
                            ).strip()
                            if conversation_id and conversation_id not in root_conversation_ids:
                                root_conversation_ids.append(conversation_id)
            conversations_directory = agy_member_conversations_dir(id_path)
            with suppress(OSError):
                if conversations_directory.is_dir():
                    owned_dirs: list[Path] = []
                    for entry in conversations_directory.iterdir():
                        with suppress(OSError):
                            if entry.is_dir():
                                owned_dirs.append(entry)
                    owned_dirs.sort(key=_safe_mtime)
                    for owned_dir in owned_dirs:
                        if owned_dir.name not in root_conversation_ids:
                            root_conversation_ids.append(owned_dir.name)
            with suppress(OSError):
                if id_path.is_file():
                    active_id = id_path.read_text(encoding="utf-8", errors="replace").strip()
                    if active_id:
                        if active_id in root_conversation_ids:
                            root_conversation_ids.remove(active_id)
                        root_conversation_ids.append(active_id)
            for conversation_id in root_conversation_ids:
                with suppress(OSError):
                    if transcript_path := find_agy_transcript(
                        conversation_id, agy_dir=id_path.parent, member_stem=id_path.stem
                    ):
                        add_path(transcript_path)
        elif runtime_cls.harness_name == "pi":
            member_dir = runtime_cls.member_file_path(session_directory, workgroup_name, agent_name)
            with suppress(OSError):
                if member_dir.is_dir():
                    archived = sorted(
                        [*member_dir.glob("scope-*.jsonl"), *member_dir.glob("archive-*.jsonl")],
                        key=_safe_mtime,
                    )
                    for path in archived:
                        add_path(path)
                    add_path(member_dir / "session.jsonl")
                    for path in sorted(member_dir.glob("*.jsonl")):
                        add_path(path)
        elif runtime_cls.harness_name == "claude":
            session_file = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".session"
            )
            claude_dir = session_file.parent
            claude_by_name: OrderedDict[str, Path] = OrderedDict()
            claude_candidates: list[Path] = []

            def collect_claude_meta(
                payload: object,
                target_dir: Path,
                candidates: list[Path],
            ) -> None:
                if not isinstance(payload, dict):
                    return
                if (
                    isinstance(link := payload.get("transcript_link"), str)
                    and link
                    and can_use_claude_transcript_link(Path(link), claude_dir=target_dir)
                ):
                    candidates.append(Path(link))
                if isinstance(conversation_id := payload.get("id"), str) and conversation_id:
                    with suppress(OSError):
                        if target_dir.is_dir():
                            candidates.extend(
                                match
                                for match in sorted(target_dir.rglob(f"{conversation_id}.jsonl"))
                                if "subagents" not in match.parts
                            )

            history_file = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".history-sessions"
            )
            with suppress(OSError):
                if history_file.is_file():
                    for raw_line in history_file.read_text(
                        encoding="utf-8", errors="replace"
                    ).splitlines():
                        with suppress(ValueError):
                            collect_claude_meta(json.loads(raw_line), claude_dir, claude_candidates)
            with suppress(OSError):
                if claude_dir.is_dir():
                    scope_sessions = sorted(
                        claude_dir.glob(f"{session_file.stem}.scope-*.session"),
                        key=_safe_mtime,
                    )
                    for meta_file in scope_sessions:
                        with suppress(OSError, ValueError):
                            collect_claude_meta(
                                json.loads(meta_file.read_text(encoding="utf-8")),
                                claude_dir,
                                claude_candidates,
                            )
            project_directory = claude_dir / "projects" / "agents" / session_file.stem
            with suppress(OSError):
                if project_directory.is_dir():
                    claude_candidates.extend(
                        sorted(project_directory.glob("*.jsonl"), key=_safe_mtime)
                    )
            with suppress(OSError, ValueError):
                if session_file.is_file():
                    collect_claude_meta(
                        json.loads(session_file.read_text(encoding="utf-8")),
                        claude_dir,
                        claude_candidates,
                    )
            for candidate in claude_candidates:
                with suppress(OSError):
                    if not candidate.is_file():
                        continue
                    existing = claude_by_name.get(candidate.name)
                    if existing is None or candidate.stat().st_size > existing.stat().st_size:
                        claude_by_name[candidate.name] = candidate
            for claude_root in claude_by_name.values():
                add_path(claude_root)
        elif runtime_cls.harness_name == "codex":
            # Break import cycle with agent_runtimes.codex.
            from forersi.agent_runtimes.codex.threads import (
                find_mirrored_codex_rollouts,
                member_record_files,
            )

            id_path = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".id"
            )
            native_rollouts: list[Path] = []
            with suppress(OSError, sqlite3.Error):
                native_rollouts = [
                    r
                    for r in member_record_files(session_directory, id_path)
                    if r.suffix == ".jsonl"
                ]
            mirrored_rollouts: list[Path] = []
            with suppress(OSError):
                mirrored_rollouts = find_mirrored_codex_rollouts(
                    id_path.parent / "sessions",
                    collect_mirrored_codex_thread_ids(id_path),
                )
            for rollout in merge_codex_rollout_files(native_rollouts, mirrored_rollouts):
                add_path(rollout)

    discovered.sort(key=_safe_mtime)
    return discovered


def collect_mirrored_codex_thread_ids(id_path: Path, *, strict: bool = False) -> list[str]:
    """Return chronological Codex `thread_id`s from `.history-ids`, `.scope-*.id`, and `.id`."""
    canonical_stem = id_path.name.split(".", 1)[0]
    parent_dir = id_path.parent
    thread_ids: list[str] = []
    if strict:
        raw_main_history, _ = read_binding_text_strict(parent_dir / f"{canonical_stem}.history-ids")
        if raw_main_history:
            for raw_line in raw_main_history.splitlines():
                if (clean_id := raw_line.strip()) and clean_id not in thread_ids:
                    thread_ids.append(clean_id)
        for scoped_history in sorted(parent_dir.glob(f"{canonical_stem}.scope-*.history-ids")):
            raw_scoped_history, _ = read_binding_text_strict(scoped_history)
            if raw_scoped_history is None:
                raise FileNotFoundError(scoped_history)
            for raw_line in raw_scoped_history.splitlines():
                if (clean_id := raw_line.strip()) and clean_id not in thread_ids:
                    thread_ids.append(clean_id)
        for scoped_id_file in sorted(parent_dir.glob(f"{canonical_stem}.scope-*.id")):
            raw_scoped_id, _ = read_binding_text_strict(scoped_id_file)
            if raw_scoped_id is None:
                raise FileNotFoundError(scoped_id_file)
            if clean_id := raw_scoped_id.strip():
                if clean_id in thread_ids:
                    thread_ids.remove(clean_id)
                thread_ids.append(clean_id)
        raw_active_id, _ = read_binding_text_strict(parent_dir / f"{canonical_stem}.id")
        if raw_active_id and (clean_id := raw_active_id.strip()):
            if clean_id in thread_ids:
                thread_ids.remove(clean_id)
            thread_ids.append(clean_id)
        return thread_ids

    history_files: tuple[Path, ...] = ()
    with suppress(OSError):
        history_files = (
            parent_dir / f"{canonical_stem}.history-ids",
            *sorted(parent_dir.glob(f"{canonical_stem}.scope-*.history-ids")),
        )
    for history_file in history_files:
        with suppress(OSError):
            if history_file.is_file():
                for raw_line in history_file.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines():
                    clean_id = raw_line.strip()
                    if clean_id and clean_id not in thread_ids:
                        thread_ids.append(clean_id)
    candidate_files: tuple[Path, ...] = ()
    with suppress(OSError):
        candidate_files = (
            *sorted(parent_dir.glob(f"{canonical_stem}.scope-*.id")),
            parent_dir / f"{canonical_stem}.id",
        )
    for candidate_file in candidate_files:
        with suppress(OSError):
            if candidate_file.is_file():
                clean_id = candidate_file.read_text(encoding="utf-8", errors="replace").strip()
                if clean_id:
                    if clean_id in thread_ids:
                        thread_ids.remove(clean_id)
                    thread_ids.append(clean_id)
    return thread_ids


def infer_member_role_name(
    workgroup_name: str,
    agent_name: str,
    role_lookup: Mapping[str, str] | None = None,
) -> str:
    """Map `(workgroup_name, agent_name)` to its canonical workflow role name."""
    extra = role_lookup or {}
    known = {**BUILTIN_ROLE_NAMES, **{k.lower(): v for k, v in extra.items()}}
    stem = AGENT_NUMBER_SUFFIX_RE.sub("", agent_name.strip()).lower()
    if stem in known:
        return known[stem]
    group_stem = "coordinator" if workgroup_name == "global" else workgroup_name.rstrip("s").lower()
    if group_stem in known:
        return known[group_stem]
    return infer_role_name(agent_name, extra)


def normalize_model_and_effort(
    raw_model: str | None,
    raw_effort: str | None = None,
) -> tuple[str, str]:
    """Return `(canonical_model, effort)` without duplicate embedded effort suffixes."""
    effort = (raw_effort or "").strip().lower()
    text = (raw_model or "").strip()
    if not text:
        return ("", effort)
    if not effort:
        if " · " in text:
            head, _, tail = text.rpartition(" · ")
            if tail.strip().lower() in EFFORT_TOKEN_SET:
                text, effort = head.strip(), tail.strip().lower()
        else:
            head, sep, tail = text.rpartition(" ")
            if sep and tail.strip().lower() in EFFORT_TOKEN_SET:
                text, effort = head.strip(), tail.strip().lower()
    if match := EMBEDDED_EFFORT_PAREN_RE.search(text):
        if not effort:
            effort = match.group(1).lower()
        text = EMBEDDED_EFFORT_PAREN_RE.sub("", text).strip()
    lower = text.lower()
    if lower in ("gemini 4 neon", "gemini-4-neon"):
        text = "gemini-4-neon"
    elif lower in ("gemini 4 hydrogen", "gemini-4-hydrogen"):
        text = "gemini-4-hydrogen"
    elif lower in ("gemini 4 carbon", "gemini-4-carbon"):
        text = "gemini-4-carbon"
    elif suffix_match := EMBEDDED_EFFORT_SUFFIX_RE.match(text):
        if not effort:
            effort = suffix_match.group(2).lower()
        text = suffix_match.group(1).lower()
    return (text, effort)


def normalize_transcript_model_label(
    raw_model: str | None,
    raw_effort: str | None = None,
) -> str:
    """Format a clean `model · effort` header tag without duplicated effort suffixes."""
    model, effort = normalize_model_and_effort(raw_model, raw_effort)
    if not model:
        return effort
    return f"{model} · {effort}" if effort else model


def encode_dormant_fold_marker(fold_id: int, detail_lines: Sequence[str]) -> str:
    """Encode an OSC-777 foldable detail block ignored by legacy terminals and expandable in ForeRSI."""
    cleaned: list[str] = []
    total_chars = 0
    truncated = False
    for raw in detail_lines:
        for sub in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            safe = sub.replace("\x1b]", "").replace("\x07", "")
            if (
                len(cleaned) >= MAX_FOLD_DETAIL_LINES
                or total_chars + len(safe) > MAX_FOLD_DETAIL_CHARS
            ):
                truncated = True
                break
            cleaned.append(f"    \x1b[2m│\x1b[0m {safe}")
            total_chars += len(safe) + 1
        if truncated:
            break
    if not cleaned:
        return ""
    if truncated:
        cleaned.append("    \x1b[2m│ …\x1b[0m")
    payload = "\n".join(cleaned).encode("utf-8", errors="replace")
    b64 = base64.standard_b64encode(payload).decode("ascii")
    return f"{DORMANT_FOLD_OSC_PREFIX}{fold_id};{b64}\x07"


def read_tail_lines(path: Path, max_bytes: int | None) -> tuple[list[str], bool]:
    """Read UTF-8 lines from `path`, seeking to the last `max_bytes` when larger."""
    if max_bytes is None or max_bytes <= 0:
        return path.read_text(encoding="utf-8", errors="replace").splitlines(), False
    with path.open("rb") as handle:
        handle.seek(0, 2)
        size = handle.tell()
        if size <= max_bytes:
            handle.seek(0)
            return handle.read().decode("utf-8", errors="replace").splitlines(), False
        handle.seek(size - max_bytes)
        chunk = handle.read()
    newline_idx = chunk.find(b"\n")
    if newline_idx != -1:
        chunk = chunk[newline_idx + 1 :]
    return chunk.decode("utf-8", errors="replace").splitlines(), True


def clean_transcript_links(text: str) -> str:
    """Replace `[label](file://...)` or `[label](https://...)` links with clean cyan labels."""

    def replace_link(match: re.Match[str]) -> str:
        label = match.group(1).strip()
        target = match.group(2).strip()
        if label.startswith(("file://", "http://", "https://")) or "%E" in label.upper():
            decoded = unquote(label)
            tail = decoded.rstrip("/").rsplit("/", 1)[-1]
            if tail:
                label = tail
        elif not label and target:
            label = unquote(target.rstrip("/").rsplit("/", 1)[-1])
        return f"\x1b[36m{label}\x1b[39m"

    return TRANSCRIPT_MD_LINK_RE.sub(replace_link, text)


def format_transcript_markdown_ansi(raw_prose: str) -> str:
    """Render Markdown headings, lists, bold spans, inline code, math, and fenced code into clean ANSI."""
    stripped = raw_prose.strip()
    if not stripped:
        return ""
    output_lines: list[str] = []
    in_code_fence = False
    for raw_line in stripped.splitlines():
        line = raw_line.rstrip()
        fence_probe = line.lstrip()
        if fence_probe.startswith("```"):
            in_code_fence = not in_code_fence
            continue
        if in_code_fence:
            output_lines.append(f"  \x1b[2m│\x1b[0m \x1b[36m{line}\x1b[0m")
            continue
        if not line.strip():
            if output_lines and output_lines[-1] != "":
                output_lines.append("")
            continue
        rendered = clean_transcript_links(line)
        if "$" in rendered or "\\" in rendered:
            rendered = render_markdown_math(rendered)
        if heading_match := TRANSCRIPT_HEADING_RE.match(rendered):
            title_text = TRANSCRIPT_BOLD_RE.sub(r"\1", heading_match.group(2).strip())
            title_text = TRANSCRIPT_INLINE_CODE_RE.sub(r"\1", title_text)
            if output_lines and output_lines[-1] != "":
                output_lines.append("")
            output_lines.append(f"\x1b[1;36m{title_text}\x1b[0m")
            continue
        if bullet_match := TRANSCRIPT_BULLET_RE.match(rendered):
            indent = "  " if len(bullet_match.group(1)) < 2 else "    "
            rendered = f"{indent}\x1b[2m•\x1b[0m {bullet_match.group(2)}"
        rendered = TRANSCRIPT_INLINE_CODE_RE.sub(
            lambda m: f"\x1b[36m{m.group(1)}\x1b[39m", rendered
        )
        rendered = TRANSCRIPT_BOLD_RE.sub(lambda m: f"\x1b[1m{m.group(1)}\x1b[22m", rendered)
        output_lines.append(rendered)
    return "\n".join(output_lines).strip()


def is_transient_continuation_prompt(raw_text: str) -> bool:
    """Return `True` when `raw_text` is an automatic transient-disconnect retry prompt."""
    cleaned = " ".join(raw_text.strip().split())
    return any(cleaned.startswith(prefix) for prefix in TRANSIENT_CONTINUATION_PREFIXES)


def format_transient_continuation_notice(count: int, *, is_zh: bool) -> str:
    """Render coalesced transient reconnect retries as one compact dim gray status line."""
    if count <= 1:
        text = "⟳ 连接中断后自动续跑" if is_zh else "⟳ Auto-continued after transient disconnect"
    else:
        text = (
            f"⟳ 连接中断后自动续跑（已合并 {count} 次重试）"
            if is_zh
            else f"⟳ Auto-continued after transient disconnect ({count} retries coalesced)"
        )
    return f"\x1b[2m{text}\x1b[0m"


def format_transcript_user_turn(
    raw_text: str,
    *,
    attribution: TurnAttributionIndex | None,
    make_fold: Callable[[list[str]], str],
    is_zh: bool,
) -> str:
    """Render one incoming turn as a minimal single-line foldable speaker prefix."""
    raw_lines = [ln.rstrip() for ln in raw_text.splitlines()]
    if not any(ln.strip() for ln in raw_lines):
        return ""
    raw_speaker = attribution.resolve_speaker(raw_text) if attribution is not None else None
    speaker_label = display_speaker_label(raw_speaker, is_zh=is_zh)
    full_lines = _strip_leading_speaker_prefix(
        raw_lines,
        raw_speaker=raw_speaker,
        speaker_label=speaker_label,
    )
    non_empty = [ln.strip() for ln in full_lines if ln.strip()]
    if not non_empty:
        return ""
    skip_task_header = raw_speaker in (None, "", "workflow", "system", "host")
    head_line = _pick_user_turn_headline(full_lines, skip_task_header=skip_task_header)
    head = head_line[:140]
    colon = "：" if is_zh else ": "
    extra = ""
    if len(non_empty) > 1:
        extra = (
            f" \x1b[2m(+{len(non_empty) - 1} 行)\x1b[0m"
            if is_zh
            else f" \x1b[2m(+{len(non_empty) - 1} lines)\x1b[0m"
        )
    marker = (
        make_fold(full_lines)
        if (len(non_empty) > 1 or len(head_line) > 140 or len(full_lines) > 1)
        else ""
    )
    return f"{marker}\x1b[1;36m{speaker_label}{colon}\x1b[0m\x1b[1m{head}\x1b[0m{extra}"


def _pick_user_turn_headline(lines: Sequence[str], *, skip_task_header: bool) -> str:
    """Select the primary human-readable headline for a collapsed turn summary row."""
    non_empty = [ln.strip() for ln in lines if ln.strip()]
    if not non_empty:
        return ""
    start_idx = 0
    if skip_task_header and non_empty[0].startswith("## Task Requirements ("):
        for idx, raw_line in enumerate(lines):
            stripped = raw_line.strip()
            if idx > 0 and stripped.startswith(
                (
                    "Let's ",
                    "Step ",
                    "Before we jump",
                    "[Coordinator Wakeup",
                    "Read ",
                )
            ):
                start_idx = idx
                break
    for raw_line in lines[start_idx:]:
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.startswith(("Read only the primary files", "Read only the task declaration")):
            continue
        cleaned = stripped.lstrip("# ").strip()
        if cleaned:
            return cleaned
    return non_empty[0].lstrip("# ").strip() or non_empty[0]


def _strip_leading_speaker_prefix(
    lines: Sequence[str],
    *,
    raw_speaker: str | None,
    speaker_label: str,
) -> list[str]:
    """Strip redundant leading `{speaker}:` / `{speaker}：` prefixes matching the attributed speaker."""
    cleaned = [ln.rstrip() for ln in lines]
    first_idx = next((idx for idx, ln in enumerate(cleaned) if ln.strip()), None)
    if first_idx is None:
        return cleaned

    tokens: list[str] = []
    if raw_speaker is not None:
        raw_clean = raw_speaker.strip()
        short_clean = raw_clean.rsplit("/", 1)[-1].strip()
        short_low = short_clean.lower()
        for candidate in (raw_clean, short_clean):
            if candidate and candidate not in tokens:
                tokens.append(candidate)
        if short_low in ("", "workflow", "system", "host"):
            for alias in ("workflow", "工作流"):
                if alias not in tokens:
                    tokens.append(alias)
        elif short_low in ("you", "user", "operator", "human"):
            for alias in ("you", "operator", "user", "你"):
                if alias not in tokens:
                    tokens.append(alias)
    label_clean = speaker_label.strip()
    if label_clean and label_clean not in tokens:
        tokens.append(label_clean)
    if not tokens:
        return cleaned

    ordered_tokens = sorted(tokens, key=len, reverse=True)
    head_line = cleaned[first_idx]
    stripped_any = False
    while True:
        probe = head_line.lstrip()
        probe_low = probe.lower()
        matched_len = 0
        for token in ordered_tokens:
            tok_low = token.lower()
            if probe_low.startswith((f"{tok_low}:", f"{tok_low}：")):
                matched_len = len(token) + 1
                break
        if matched_len == 0:
            break
        head_line = probe[matched_len:].lstrip(" \t")
        stripped_any = True

    if not stripped_any:
        return cleaned
    if head_line.strip():
        cleaned[first_idx] = head_line
        return cleaned
    if any(ln.strip() for ln in cleaned[first_idx + 1 :]):
        remainder = cleaned[first_idx + 1 :]
        while remainder and not remainder[0].strip():
            remainder.pop(0)
        return remainder
    return [ln.rstrip() for ln in lines]


def trim_dormant_body_lines_to_byte_cap(raw_body: str, max_bytes: int, *, is_zh: bool) -> str:
    """Strip oldest hidden OSC-777 fold attachments first, trimming visible lines only above `max_bytes`."""
    encoded = raw_body.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return raw_body

    lines = raw_body.split("\n")
    excess_bytes = len(encoded) - max_bytes
    reclaimed = 0
    for idx, line in enumerate(lines):
        if reclaimed >= excess_bytes:
            break
        if line.startswith(DORMANT_FOLD_OSC_PREFIX):
            stripped_line = DORMANT_FOLD_OSC_RE.sub("", line, count=1)
            saved = len(line.encode("utf-8", errors="replace")) - len(
                stripped_line.encode("utf-8", errors="replace")
            )
            if saved > 0:
                lines[idx] = stripped_line
                reclaimed += saved
    stripped_body = "\n".join(lines)
    if len(stripped_body.encode("utf-8", errors="replace")) <= max_bytes:
        return stripped_body

    notice = (
        "\x1b[2m… (更早的对话轮次已省略)\x1b[0m"
        if is_zh
        else "\x1b[2m… (earlier conversation turns omitted)\x1b[0m"
    )
    budget = max(4_096, max_bytes - len(notice.encode("utf-8")) - 4)
    kept_reversed: list[str] = []
    used_bytes = 0
    for line in reversed(lines):
        line_bytes = len(line.encode("utf-8", errors="replace")) + 1
        if used_bytes + line_bytes > budget:
            break
        kept_reversed.append(line)
        used_bytes += line_bytes
    while kept_reversed and not kept_reversed[-1].strip():
        kept_reversed.pop()
    kept_reversed.reverse()
    if not kept_reversed:
        return notice
    return f"{notice}\n\n" + "\n".join(kept_reversed)


def agent_sort_key(agent_name: str) -> tuple[int, str, int, int]:
    """Order `explorer` before `checker` within a workgroup and sort `(seat, generation)` numerically."""
    role_rank = {
        "coordinator": 0,
        "supervisor": 1,
        "maintainer": 1,
        "watchdog": 1,
        "auditor": 1,
        "explorer": 2,
        "curator": 2,
        "checker": 3,
        "experimenter": 4,
    }
    prefix, seat, generation = parse_member_seat_and_generation(agent_name)
    return (role_rank.get(prefix, 9), prefix, seat, generation)


def format_jsonl_messages(
    path: Path,
    *,
    max_bytes: int | None = DORMANT_JSONL_TAIL_BYTES,
    fold_id_start: int = 1,
    attribution: TurnAttributionIndex | None = None,
    is_zh: bool | None = None,
) -> str:
    """Extract readable user prompts, assistant turns, expandable reasoning, and tool calls/outputs from JSONL."""
    resolved_zh = read_ui_language(ui_language_path()) == "zh" if is_zh is None else is_zh
    chunks: list[str] = []
    codex_event_fallback: list[str] = []
    has_codex_response_items = False
    fold_id = max(1, fold_id_start)
    pending_transient_retries = 0
    pending_event_transient_retries = 0

    def next_fold(detail_lines: list[str]) -> str:
        nonlocal fold_id
        marker = encode_dormant_fold_marker(fold_id, detail_lines)
        if marker:
            fold_id += 1
        return marker

    def flush_transient(target_chunks: list[str], *, event_stream: bool = False) -> None:
        nonlocal pending_transient_retries, pending_event_transient_retries
        count = pending_event_transient_retries if event_stream else pending_transient_retries
        if count > 0:
            target_chunks.append(format_transient_continuation_notice(count, is_zh=resolved_zh))
            if event_stream:
                pending_event_transient_retries = 0
            else:
                pending_transient_retries = 0

    def push_user_turn(
        raw_text: str, target_chunks: list[str], *, event_stream: bool = False
    ) -> None:
        nonlocal pending_transient_retries, pending_event_transient_retries
        if is_transient_continuation_prompt(raw_text):
            if event_stream:
                pending_event_transient_retries += 1
            else:
                pending_transient_retries += 1
            return
        flush_transient(target_chunks, event_stream=event_stream)
        rendered_user = format_transcript_user_turn(
            raw_text,
            attribution=attribution,
            make_fold=next_fold,
            is_zh=resolved_zh,
        )
        if rendered_user:
            target_chunks.append(rendered_user)

    try:
        lines, truncated = read_tail_lines(path, max_bytes)
        if truncated:
            chunks.append("\x1b[2m… (earlier conversation turns omitted)\x1b[0m")
        parsed_entries: list[dict[str, object]] = []
        tool_outputs_by_id: dict[str, str] = {}
        for raw in lines:
            raw = raw.strip()
            if not raw:
                continue
            try:
                entry = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(entry, dict):
                continue
            parsed_entries.append(entry)
            rec_type = entry.get("type")
            payload = entry.get("payload")
            if (
                rec_type == "response_item"
                and isinstance(payload, dict)
                and payload.get("type") in ("function_call_output", "custom_tool_call_output")
            ):
                call_id = str(payload.get("call_id") or "").strip()
                out = payload.get("output")
                if call_id and out is not None:
                    tool_outputs_by_id[call_id] = (
                        out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
                    )
            msg = raw_msg if isinstance(raw_msg := entry.get("message"), dict) else entry
            content_list = msg.get("content")
            if isinstance(content_list, list):
                for block in content_list:
                    if isinstance(block, dict) and block.get("type") in (
                        "tool_result",
                        "toolResult",
                    ):
                        tool_call_id = str(
                            block.get("tool_use_id") or block.get("toolCallId") or ""
                        ).strip()
                        out_txt = extract_plain_tool_output(block.get("content"))
                        if tool_call_id and out_txt:
                            tool_outputs_by_id[tool_call_id] = out_txt

        coalesced_entries = coalesce_streaming_message_entries(parsed_entries)
        for entry in coalesced_entries:
            rec_type = entry.get("type")
            payload = entry.get("payload")
            if rec_type == "response_item" and isinstance(payload, dict):
                ptype = payload.get("type")
                if ptype == "message":
                    role = payload.get("role")
                    is_assistant = role in ("assistant", "agent")
                    text = extract_content_text(
                        payload.get("content"),
                        tool_outputs_by_id=tool_outputs_by_id,
                        make_fold=next_fold,
                        render_prose_math=is_assistant,
                    )
                    if not text:
                        continue
                    if role == "user":
                        has_codex_response_items = True
                        push_user_turn(text, chunks)
                    elif is_assistant:
                        has_codex_response_items = True
                        flush_transient(chunks)
                        chunks.append(text)
                elif ptype in ("function_call", "custom_tool_call") and isinstance(
                    tname := payload.get("name"), str
                ):
                    has_codex_response_items = True
                    flush_transient(chunks)
                    raw_args = payload.get("arguments") or payload.get("input")
                    parsed_args: object = raw_args
                    if isinstance(raw_args, str) and raw_args.lstrip().startswith("{"):
                        try:
                            parsed_args = json.loads(raw_args)
                        except ValueError:
                            parsed_args = None
                    hint = format_tool_input_hint(parsed_args)
                    call_id = str(payload.get("call_id") or "").strip()
                    detail_lines = build_generic_tool_detail(
                        parsed_args if parsed_args is not None else raw_args,
                        tool_outputs_by_id.get(call_id, ""),
                    )
                    marker = next_fold(detail_lines) if detail_lines else ""
                    lead = "  " if marker else ""
                    chunks.append(f"{marker}{lead}\x1b[32m• {tname}\x1b[0m{hint}")
                elif ptype == "reasoning":
                    summary_txt = extract_content_text(payload.get("summary"))
                    if summary_txt:
                        summary_lines = [
                            line.strip() for line in summary_txt.splitlines() if line.strip()
                        ]
                        if summary_lines:
                            has_codex_response_items = True
                            flush_transient(chunks)
                            marker = (
                                next_fold([line.rstrip() for line in summary_txt.splitlines()])
                                if len(summary_lines) > 1 or len(summary_lines[-1]) > 120
                                else ""
                            )
                            lead = "  " if marker else ""
                            chunks.append(
                                f"{marker}{lead}\x1b[2;3m· {summary_lines[-1][:120]}\x1b[0m"
                            )
                continue
            if rec_type == "event_msg" and isinstance(payload, dict):
                ev_type = payload.get("type")
                ev_msg = payload.get("message")
                if isinstance(ev_msg, str) and ev_msg.strip():
                    if ev_type == "user_message":
                        push_user_turn(ev_msg.strip(), codex_event_fallback, event_stream=True)
                    elif ev_type == "agent_message":
                        flush_transient(codex_event_fallback, event_stream=True)
                        codex_event_fallback.append(format_transcript_markdown_ansi(ev_msg.strip()))
                continue

            msg = raw_msg if isinstance(raw_msg := entry.get("message"), dict) else entry
            role = msg.get("role") or entry.get("type")
            raw_content = msg.get("content") if msg.get("content") is not None else msg.get("text")
            if role == "toolResult" and isinstance(msg.get("toolCallId"), str):
                continue
            is_assistant = role in ("assistant", "agent")
            text = extract_content_text(
                raw_content,
                tool_outputs_by_id=tool_outputs_by_id,
                make_fold=next_fold,
                render_prose_math=is_assistant,
            )
            if not text:
                continue
            if role == "user":
                push_user_turn(text, chunks)
            elif is_assistant:
                flush_transient(chunks)
                chunks.append(text)
        flush_transient(chunks)
        flush_transient(codex_event_fallback, event_stream=True)
    except OSError:
        return ""
    if not has_codex_response_items and codex_event_fallback:
        chunks.extend(codex_event_fallback)
    return "\n\n".join(chunks)


def extract_plain_tool_output(raw_content: object) -> str:
    """Extract plain text from a structured `tool_result` content field."""
    if isinstance(raw_content, str):
        return raw_content.strip()
    if isinstance(raw_content, list):
        out: list[str] = []
        for entry in raw_content:
            if isinstance(entry, str) and entry.strip():
                out.append(entry.strip())
            elif (
                isinstance(entry, dict)
                and isinstance(txt := entry.get("text"), str)
                and txt.strip()
            ):
                out.append(txt.strip())
        return "\n".join(out)
    return ""


def build_generic_tool_detail(raw_input: object, raw_output: str) -> list[str]:
    """Format expandable argument + execution output lines for a JSONL tool call."""
    lines: list[str] = []
    if isinstance(raw_input, dict) and raw_input:
        if isinstance(cmd := raw_input.get("command") or raw_input.get("cmd"), str) and cmd.strip():
            for idx, line in enumerate(cmd.strip().splitlines()):
                lines.append(f"\x1b[36m{'$ ' if idx == 0 else '  '}{line}\x1b[0m")
        else:
            lines.extend(json.dumps(raw_input, ensure_ascii=False, indent=2).splitlines())
    elif isinstance(raw_input, str) and raw_input.strip():
        lines.extend(raw_input.strip().splitlines())
    if raw_output and raw_output.strip():
        if lines:
            lines.append("\x1b[2m── output ──\x1b[0m")
        lines.extend(raw_output.strip().splitlines())
    return lines


def format_tool_input_hint(raw_input: object) -> str:
    """Format a compact one-field argument preview for a tool call block."""
    if isinstance(raw_input, dict):
        for key in (
            "file_path",
            "path",
            "command",
            "cmd",
            "pattern",
            "description",
            "session_name",
        ):
            if isinstance(val := raw_input.get(key), str) and val.strip():
                first = " ".join(val.strip().splitlines()[0].split())
                return f" \x1b[2m{first[:72]}\x1b[0m"
    return ""


def coalesce_streaming_message_entries(
    entries: Sequence[dict[str, object]],
) -> list[dict[str, object]]:
    """Merge streaming Claude Code JSONL rows sharing `message.id` without duplicating or dropping blocks."""
    result: list[dict[str, object]] = []
    index_by_message_id: dict[str, int] = {}
    for entry in entries:
        raw_message = entry.get("message")
        if not isinstance(raw_message, dict):
            result.append(entry)
            continue
        role = raw_message.get("role") or entry.get("type")
        message_id = str(raw_message.get("id") or "").strip()
        content = raw_message.get("content")
        if role not in ("assistant", "agent") or not message_id or not isinstance(content, list):
            result.append(entry)
            continue
        existing_idx = index_by_message_id.get(message_id)
        if existing_idx is None:
            copied_message = {**raw_message, "content": list(content)}
            index_by_message_id[message_id] = len(result)
            result.append({**entry, "message": copied_message})
            continue
        existing_entry = result[existing_idx]
        existing_message = existing_entry.get("message")
        if not isinstance(existing_message, dict) or not isinstance(
            existing_blocks := existing_message.get("content"), list
        ):
            result[existing_idx] = entry
            continue
        merged_blocks = merge_streaming_content_blocks(existing_blocks, content)
        result[existing_idx] = {
            **existing_entry,
            **entry,
            "message": {**existing_message, **raw_message, "content": merged_blocks},
        }
    return result


def merge_streaming_content_blocks(
    prior_blocks: Sequence[object],
    incoming_blocks: Sequence[object],
) -> list[object]:
    """Merge cumulative or per-block streamed `content` arrays for one `message.id`."""
    merged = list(prior_blocks)
    for block in incoming_blocks:
        if not isinstance(block, dict):
            if block not in merged:
                merged.append(block)
            continue
        block_type = block.get("type")
        if block_type in ("tool_use", "toolCall"):
            tool_id = str(block.get("id") or "").strip()
            replaced = False
            if tool_id:
                for idx, existing in enumerate(merged):
                    if (
                        isinstance(existing, dict)
                        and existing.get("type") in ("tool_use", "toolCall")
                        and str(existing.get("id") or "").strip() == tool_id
                    ):
                        merged[idx] = block
                        replaced = True
                        break
            if not replaced:
                merged.append(block)
        elif block_type == "thinking":
            new_thought = str(block.get("thinking") or "")
            replaced = False
            for idx, existing in enumerate(merged):
                if isinstance(existing, dict) and existing.get("type") == "thinking":
                    old_thought = str(existing.get("thinking") or "")
                    if new_thought.startswith(old_thought) or old_thought.startswith(new_thought):
                        merged[idx] = block if len(new_thought) >= len(old_thought) else existing
                        replaced = True
                        break
            if not replaced:
                merged.append(block)
        elif block_type == "text":
            new_text = str(block.get("text") or "")
            replaced = False
            for idx, existing in enumerate(merged):
                if isinstance(existing, dict) and existing.get("type") == "text":
                    old_text = str(existing.get("text") or "")
                    if new_text.startswith(old_text) or old_text.startswith(new_text):
                        merged[idx] = block if len(new_text) >= len(old_text) else existing
                        replaced = True
                        break
            if not replaced:
                merged.append(block)
        elif block not in merged:
            merged.append(block)
    return merged


def extract_content_text(
    content: object,
    *,
    tool_outputs_by_id: Mapping[str, str] | None = None,
    make_fold: object = None,
    render_prose_math: bool = False,
) -> str:
    """Flatten string or structured content-block arrays into trimmed text with optional fold markers."""
    if isinstance(content, str):
        stripped = content.strip()
        if not stripped:
            return ""
        return format_transcript_markdown_ansi(stripped) if render_prose_math else stripped
    if isinstance(content, list):
        parts: list[str] = []
        outputs = tool_outputs_by_id or {}
        fold_fn = make_fold if callable(make_fold) else None
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(
                    format_transcript_markdown_ansi(item) if render_prose_math else item.strip()
                )
            elif isinstance(item, dict):
                block_type = item.get("type")
                if block_type in ("tool_result", "toolResult"):
                    continue
                if block_type == "thinking" and isinstance(thought := item.get("thinking"), str):
                    lines = [line.strip() for line in thought.splitlines() if line.strip()]
                    if lines:
                        marker = ""
                        if fold_fn is not None and (len(lines) > 1 or len(lines[-1]) > 120):
                            marker = str(fold_fn([line.rstrip() for line in thought.splitlines()]))
                        lead = "  " if marker else ""
                        parts.append(f"{marker}{lead}\x1b[2;3m· {lines[-1][:120]}\x1b[0m")
                elif block_type in ("tool_use", "toolCall") and isinstance(
                    tool_name := item.get("name"), str
                ):
                    raw_input = item.get("input") or item.get("arguments")
                    hint = format_tool_input_hint(raw_input)
                    tool_call_id = str(item.get("id") or "").strip()
                    marker = ""
                    if fold_fn is not None:
                        details = build_generic_tool_detail(
                            raw_input, outputs.get(tool_call_id, "")
                        )
                        if details:
                            marker = str(fold_fn(details))
                    lead = "  " if marker else ""
                    parts.append(f"{marker}{lead}\x1b[32m• {tool_name}\x1b[0m{hint}")
                else:
                    text = item.get("text")
                    if isinstance(text, str) and text.strip():
                        parts.append(
                            format_transcript_markdown_ansi(text)
                            if render_prose_math
                            else text.strip()
                        )
        return "\n".join(parts)
    return ""

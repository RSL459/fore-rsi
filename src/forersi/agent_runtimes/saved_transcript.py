# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only terminal panes and transcript formatting for paused or archived workflow members."""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import tempfile
from collections.abc import Collection, Mapping
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.agent_runtimes import (
    HARNESS_STORAGE_DIRS,
    create_agent_runtime,
    find_saved_member_harnesses,
    get_agent_runtime_class,
)
from forersi.agent_runtimes.usage_store import (
    AGENT_NUMBER_SUFFIX_RE,
    BUILTIN_ROLE_NAMES,
    decode_member_entry,
    infer_role_name,
    workgroup_rank,
)
from forersi.config import (
    AgentConfig,
    WorkflowConfig,
    read_ui_language,
    ui_language_path,
)
from forersi.utils.terminal import (
    call_terminal_rpc,
    ensure_terminal_pane,
    run_terminal,
)

if TYPE_CHECKING:
    from forersi.agent_runtimes.base_runtime import AgentRuntime
    from forersi.agent_runtimes.tool_mcp import ToolMcpHost

__all__ = [
    "discover_saved_members",
    "format_dormant_member_transcript",
    "infer_member_role_name",
    "mount_saved_member_panes",
    "mount_standby_member_runtimes",
    "preview_pane_key",
    "remove_preview_pane",
    "render_saved_member_transcript",
    "workgroup_order",
]

PREVIEW_KEY_PREFIX = "preview"


async def mount_saved_member_panes(
    terminal_session_name: str,
    session_directory: Path,
    workspace_id: str,
    *,
    paused_members: AbstractSet[tuple[str, str]] | None = None,
    skip_members: Collection[tuple[str, str]] = (),
) -> None:
    """Mount read-only transcript panes for saved workflow members in `session_directory`.

    Called by `DefaultWorkflow.run_workflow` in `standby` mode (skipping the live standby
    Coordinator) and by `sessions.host.resume_existing_workflow` when opening an offline archived
    viewer. Each preview pane displays the member's saved transcript on the primary terminal
    buffer without starting an LLM CLI process, and is automatically replaced in place by
    `AgentRuntime.get_pane()` if the member resumes later.

    Preview mount flow:
        scan `<session>/runtime/harnesses/*` for saved `(workgroup, agent)` pairs
            --> sort by `(int(workgroup_order), workgroup, agent)`
            --> skip `skip_members` (e.g. live standby Coordinator)
            --> `ensure_terminal_pane(key="preview-<group>-<agent>", tokens={group, order, member, state})`
    """
    skipped = set(skip_members)
    members = discover_saved_members(session_directory) - skipped
    if not members:
        return
    ordered = sorted(
        members,
        key=lambda pair: (int(workgroup_order(pair[0])), pair[0], agent_sort_key(pair[1])),
    )
    cwd = Path(tempfile.gettempdir())

    async def mount_member(workgroup_name: str, agent_name: str) -> None:
        tokens = {
            "forersi_group": workgroup_name,
            "forersi_group_order": workgroup_order(workgroup_name),
            "forersi_member": agent_name,
        }
        if paused_members is not None and (workgroup_name, agent_name) in paused_members:
            tokens["forersi_state"] = "paused"
        rendered = await asyncio.to_thread(
            format_dormant_member_transcript, session_directory, workgroup_name, agent_name
        )
        pkey = preview_pane_key(workgroup_name, agent_name)
        pane = await ensure_terminal_pane(
            terminal_session_name,
            key=pkey,
            working_directory=cwd,
            workspace_id=workspace_id,
            label=f"{workgroup_name}/{agent_name}",
            tokens=tokens,
            dormant=True,
            dormant_text=rendered,
        )
        PREVIEW_TERMINAL_IDS.setdefault(terminal_session_name, {})[pkey] = pane["terminal_id"]

    await asyncio.gather(*(mount_member(wg, ag) for wg, ag in ordered))


async def mount_standby_member_runtimes(
    session_directory: Path,
    workspace_id: str,
    *,
    tool_mcp_host: ToolMcpHost,
    default_harness: str,
    role_configs: Mapping[str, AgentConfig] = (),  # type: ignore[assignment]
    paused_members: AbstractSet[tuple[str, str]] | None = None,
    skip_members: Collection[tuple[str, str]] = (),
) -> list[AgentRuntime]:
    """Mount saved members dormant in `standby` and wake their native `--resume` CLI on sidebar focus.

    Called by `DefaultWorkflow.run_workflow` when opening a paused or finished session in `standby`
    mode. Keeps startup at `0` child PTYs (`<10 ms` scrollable dormant transcripts) while registering
    each member's `AgentRuntime` with `PaneActivationManager` so clicking any member row in the left
    sidebar immediately attaches its native CLI conversation view in place. Falls back to read-only
    dormant panes for any harness whose CLI is unavailable on the viewing host.
    """
    skipped = set(skip_members)
    members = discover_saved_members(session_directory) - skipped
    if not members:
        return []
    ordered = sorted(
        members,
        key=lambda pair: (int(workgroup_order(pair[0])), pair[0], agent_sort_key(pair[1])),
    )
    configs_by_role = dict(role_configs) if role_configs else {}
    role_lookup = {name.lower(): name for name in configs_by_role}
    resolved_specs: list[tuple[str, str, AgentConfig]] = []
    unique_probes: dict[tuple[str, str | None], bool] = {}
    for wg, ag in ordered:
        saved_harnesses = find_saved_member_harnesses(session_directory, wg, ag)
        harness = saved_harnesses[0] if saved_harnesses else default_harness
        role_key = infer_member_role_name(wg, ag, role_lookup)
        role_cfg = configs_by_role.get(role_key)
        if role_cfg is not None and role_cfg.harness == harness:
            cfg = AgentConfig(
                harness=harness,
                model=role_cfg.model,
                effort=role_cfg.effort,
                max_subagents=role_cfg.max_subagents,
                context_window_tokens=role_cfg.context_window_tokens,
                auto_compact_percent=role_cfg.auto_compact_percent,
            )
        else:
            cfg = AgentConfig(
                harness=harness,
                model=role_cfg.model if role_cfg is not None and harness == default_harness else None,
                effort=role_cfg.effort if role_cfg is not None and harness == default_harness else None,
            )
        probe_key = (harness, cfg.model if harness == "pi" else None)
        unique_probes.setdefault(probe_key, False)
        resolved_specs.append((wg, ag, cfg))

    probe_keys = list(unique_probes)
    probe_results = await asyncio.gather(
        *(
            get_agent_runtime_class(h).can_open_standby(model=m)
            for h, m in probe_keys
        ),
        return_exceptions=True,
    )
    for key, ok in zip(probe_keys, probe_results):
        unique_probes[key] = ok is True

    cwd = Path(tempfile.gettempdir())
    terminal_session_name = session_directory.name

    async def mount_one(wg: str, ag: str, cfg: AgentConfig) -> AgentRuntime | None:
        is_paused = paused_members is not None and (wg, ag) in paused_members
        initial_state = "paused" if is_paused else "retired"
        probe_key = (cfg.harness, cfg.model if cfg.harness == "pi" else None)
        if unique_probes.get(probe_key, False):
            runtime = create_agent_runtime(
                cfg,
                session_directory,
                workgroup_name=wg,
                agent_name=ag,
                tool_mcp_host=tool_mcp_host,
                tools=(),
            )
            if runtime.has_saved_conversation():
                try:
                    await runtime.start(
                        workspace_id,
                        initial_state=initial_state,
                        is_entry=False,
                        focus_pane=False,
                    )
                    return runtime
                except Exception:  # noqa: BLE001 -- fall back cleanly to dormant transcript preview.
                    await runtime.close(fast=True)

        tokens = {
            "forersi_group": wg,
            "forersi_group_order": workgroup_order(wg),
            "forersi_member": ag,
        }
        if is_paused:
            tokens["forersi_state"] = "paused"
        rendered = await asyncio.to_thread(
            format_dormant_member_transcript, session_directory, wg, ag
        )
        pkey = preview_pane_key(wg, ag)
        pane = await ensure_terminal_pane(
            terminal_session_name,
            key=pkey,
            working_directory=cwd,
            workspace_id=workspace_id,
            label=f"{wg}/{ag}",
            tokens=tokens,
            dormant=True,
            dormant_text=rendered,
        )
        PREVIEW_TERMINAL_IDS.setdefault(terminal_session_name, {})[pkey] = pane["terminal_id"]
        return None

    mounted = await asyncio.gather(*(mount_one(wg, ag, cfg) for wg, ag, cfg in resolved_specs))
    return [rt for rt in mounted if rt is not None]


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


PREVIEW_TERMINAL_IDS: dict[str, dict[str, str]] = {}
PREVIEW_SCANNED_SESSIONS: set[str] = set()


async def remove_preview_pane(
    terminal_session_name: str,
    workgroup_name: str,
    agent_name: str,
) -> None:
    """Remove any read-only standby preview pane for `(workgroup_name, agent_name)` in O(1)."""
    target_key = preview_pane_key(workgroup_name, agent_name)
    known = PREVIEW_TERMINAL_IDS.get(terminal_session_name)
    if known is None and terminal_session_name not in PREVIEW_SCANNED_SESSIONS:
        PREVIEW_SCANNED_SESSIONS.add(terminal_session_name)
        known = PREVIEW_TERMINAL_IDS.setdefault(terminal_session_name, {})
        try:
            rpc_res = await call_terminal_rpc(terminal_session_name, "pane.list", {})
            if rpc_res is not None:
                panes = rpc_res.get("panes", ())
            else:
                listing = await run_terminal(
                    ["pane", "list"], terminal_session_name, capture_output=True
                )
                panes = json.loads(listing.stdout)["result"]["panes"]
            for pane in panes:
                mkey = pane.get("managed_key")
                tid = pane.get("terminal_id")
                if isinstance(mkey, str) and mkey.startswith(f"{PREVIEW_KEY_PREFIX}-") and tid:
                    known[mkey] = str(tid)
        except (OSError, subprocess.CalledProcessError, KeyError, ValueError):
            return
    if not known:
        return
    terminal_id = known.pop(target_key, None)
    if terminal_id is None:
        return
    try:
        rpc_removed = await call_terminal_rpc(
            terminal_session_name,
            "pane.remove",
            {"key": target_key, "terminal_id": terminal_id},
        )
        if rpc_removed is None:
            await run_terminal(
                ["pane", "remove", "--key", target_key, "--terminal-id", terminal_id],
                terminal_session_name,
                capture_output=True,
            )
    except (OSError, subprocess.CalledProcessError):
        pass


def format_dormant_member_transcript(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
    *,
    model_label: str = "",
    live_headless: bool = False,
) -> str:
    """Build the ANSI-styled header, saved transcript body, and optional live footer."""
    badge = f" \x1b[2m· {model_label}\x1b[0m" if model_label else ""
    header = f"\x1b[1;36m{workgroup_name}/{agent_name}\x1b[0m{badge}"
    body = render_saved_member_transcript(session_directory, workgroup_name, agent_name).strip()
    is_zh = read_ui_language(ui_language_path()) == "zh"
    if live_headless:
        live_notice = (
            "\x1b[36m● 后台回合实时执行中（推理与工具步骤实时流式刷新；本轮结束后自动切换为交互式终端）\x1b[0m"
            if is_zh
            else "\x1b[36m● Running live turn (streaming steps; interactive CLI attaches when turn completes)\x1b[0m"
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
    """Format the most recent saved conversation transcript for `(workgroup_name, agent_name)`."""
    harnesses = list(find_saved_member_harnesses(session_directory, workgroup_name, agent_name))
    harnesses_root = (
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
    )
    if harnesses_root.is_dir():
        for harness_key, storage_dir in HARNESS_STORAGE_DIRS.items():
            if harness_key not in harnesses and (harnesses_root / storage_dir).is_dir():
                harnesses.append(harness_key)

    for harness in harnesses:
        runtime_cls = get_agent_runtime_class(harness)
        if runtime_cls.harness_name == "agy":
            from forersi.agent_runtimes.antigravity.record_file import (
                agy_member_conversations_dir,
            )
            from forersi.agent_runtimes.antigravity.runtime import (
                format_native_transcript,
            )

            id_path = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".id"
            )
            candidate_ids: list[str] = []
            if id_path.is_file():
                cid = id_path.read_text(encoding="utf-8").strip()
                if cid:
                    candidate_ids.append(cid)
            if id_path.parent.is_dir():
                scope_ids = sorted(
                    id_path.parent.glob(f"{id_path.stem}.scope-*.id"),
                    key=lambda p: p.stat().st_mtime if p.is_file() else 0.0,
                    reverse=True,
                )
                for scope_path in scope_ids:
                    cid = scope_path.read_text(encoding="utf-8").strip()
                    if cid and cid not in candidate_ids:
                        candidate_ids.append(cid)
            history_path = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".history-ids"
            )
            if history_path.is_file():
                for line in reversed(history_path.read_text(encoding="utf-8").splitlines()):
                    if line.strip() and line.strip() not in candidate_ids:
                        candidate_ids.append(line.strip())
            conv_dir = agy_member_conversations_dir(id_path)
            if conv_dir.is_dir():
                owned_dirs = sorted(
                    (d for d in conv_dir.iterdir() if d.is_dir()),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                for owned_dir in owned_dirs:
                    if owned_dir.name not in candidate_ids:
                        candidate_ids.append(owned_dir.name)
            for conversation_id in candidate_ids:
                if text := format_native_transcript(
                    conversation_id,
                    agy_dir=id_path.parent,
                    member_stem=id_path.stem,
                ):
                    return text
        elif runtime_cls.harness_name == "pi":
            member_dir = runtime_cls.member_file_path(session_directory, workgroup_name, agent_name)
            record = member_dir / "session.jsonl"
            if record.is_file() and (text := format_jsonl_messages(record)):
                return text
            if member_dir.is_dir():
                archives = sorted(
                    [
                        *member_dir.glob("scope-*.jsonl"),
                        *member_dir.glob("archive-*.jsonl"),
                    ],
                    key=lambda p: p.stat().st_mtime if p.is_file() else 0.0,
                    reverse=True,
                )
                for archive_file in archives:
                    if text := format_jsonl_messages(archive_file):
                        return text
        elif runtime_cls.harness_name == "claude":
            session_file = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".session"
            )
            conv_ids: list[str] = []
            if session_file.is_file():
                try:
                    conv_id = json.loads(session_file.read_text(encoding="utf-8")).get("id")
                    if isinstance(conv_id, str) and conv_id:
                        conv_ids.append(conv_id)
                except (OSError, ValueError):
                    pass
            if session_file.parent.is_dir():
                scope_files = sorted(
                    session_file.parent.glob(f"{session_file.stem}.scope-*.session"),
                    key=lambda p: p.stat().st_mtime if p.is_file() else 0.0,
                    reverse=True,
                )
                for scope_file in scope_files:
                    try:
                        scope_id = json.loads(scope_file.read_text(encoding="utf-8")).get("id")
                        if isinstance(scope_id, str) and scope_id and scope_id not in conv_ids:
                            conv_ids.append(scope_id)
                    except (OSError, ValueError):
                        continue
            history_file = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".history-sessions"
            )
            if history_file.is_file():
                for raw_line in reversed(history_file.read_text(encoding="utf-8").splitlines()):
                    try:
                        hist_id = json.loads(raw_line).get("id")
                        if isinstance(hist_id, str) and hist_id:
                            conv_ids.append(hist_id)
                    except (OSError, ValueError):
                        continue
            for conv_id in conv_ids:
                for candidate in session_file.parent.rglob(f"{conv_id}.jsonl"):
                    if text := format_jsonl_messages(candidate):
                        return text
        elif runtime_cls.harness_name == "codex":
            from forersi.agent_runtimes.codex.threads import member_record_files

            id_path = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".id"
            )
            for rollout in reversed(member_record_files(session_directory, id_path)):
                if text := format_jsonl_messages(rollout):
                    return text

    checkpoint_path = (
        session_directory
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / "checkpoint.json"
    )
    if checkpoint_path.is_file():
        try:
            retired = json.loads(checkpoint_path.read_text(encoding="utf-8")).get(
                "retired_records", {}
            )
            for raw in retired.get(f"{workgroup_name}/{agent_name}", ()):
                candidate = Path(raw)
                if not candidate.is_file():
                    continue
                if (
                    candidate.name == "transcript.jsonl"
                    and ".system_generated" in candidate.parts
                ):
                    from forersi.agent_runtimes.antigravity.runtime import (
                        format_native_transcript,
                    )

                    sys_idx = candidate.parts.index(".system_generated")
                    if sys_idx >= 1:
                        agy_root = (
                            session_directory
                            / WorkflowConfig.RUNTIME_DIR_NAME
                            / WorkflowConfig.HARNESSES_DIR_NAME
                            / "agy"
                        )
                        if text := format_native_transcript(
                            candidate.parts[sys_idx - 1],
                            agy_dir=agy_root if agy_root.is_dir() else None,
                        ):
                            return text
                if text := format_jsonl_messages(candidate):
                    return text
        except (OSError, ValueError):
            pass
    return ""


def workgroup_order(workgroup_name: str) -> str:
    """Return a zero-free numeric sort token ordering `global`, `watchdogs`, `explorers`, `checkers`, and `experimenters`."""
    return str(workgroup_rank(workgroup_name))


def preview_pane_key(workgroup_name: str, agent_name: str) -> str:
    """Return the managed pane key used for a member's read-only standby/archived preview pane."""
    return f"{PREVIEW_KEY_PREFIX}-{workgroup_name}-{agent_name}"


def discover_saved_members(session_directory: Path) -> set[tuple[str, str]]:
    """Return all `(workgroup_name, agent_name)` pairs that own saved harness conversations."""
    harnesses_root = (
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
    )
    if not harnesses_root.is_dir():
        return set()
    candidates: set[tuple[str, str]] = set()
    for subdir in harnesses_root.iterdir():
        if not subdir.is_dir():
            continue
        for entry in subdir.iterdir():
            parsed = decode_member_entry(entry.name)
            if parsed is not None:
                candidates.add((parsed[0], parsed[1]))
    return {
        pair
        for pair in candidates
        if find_saved_member_harnesses(session_directory, pair[0], pair[1])
    }


def agent_sort_key(agent_name: str) -> tuple[int, str, int]:
    """Order `explorer` before `checker` within a workgroup and sort numbered suffixes numerically."""
    role_rank = {
        "coordinator": 0,
        "supervisor": 1,
        "watchdog": 1,
        "explorer": 2,
        "checker": 3,
        "experimenter": 4,
    }
    if match := re.fullmatch(r"([a-z0-9_]+)-(\d+)", agent_name):
        prefix, number = match[1], int(match[2])
        return (role_rank.get(prefix, 9), prefix, number)
    return (role_rank.get(agent_name, 9), agent_name, 0)


def format_jsonl_messages(path: Path) -> str:
    """Extract readable user prompts, assistant turns, reasoning hints, and tool calls from JSONL."""
    chunks: list[str] = []
    codex_event_fallback: list[str] = []
    has_codex_response_items = False
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            for raw in handle:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    entry = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(entry, dict):
                    continue
                rec_type = entry.get("type")
                payload = entry.get("payload")
                if rec_type == "response_item" and isinstance(payload, dict):
                    ptype = payload.get("type")
                    if ptype == "message":
                        role = payload.get("role")
                        text = extract_content_text(payload.get("content"))
                        if not text:
                            continue
                        if role == "user":
                            has_codex_response_items = True
                            chunks.append(
                                "\n".join(f"\x1b[1;36m> {ln}\x1b[0m" for ln in text.splitlines())
                            )
                        elif role in ("assistant", "agent"):
                            has_codex_response_items = True
                            chunks.append(text)
                    elif ptype in ("function_call", "custom_tool_call") and isinstance(
                        tname := payload.get("name"), str
                    ):
                        has_codex_response_items = True
                        raw_args = payload.get("arguments") or payload.get("input")
                        parsed_args: object = raw_args
                        if isinstance(raw_args, str) and raw_args.lstrip().startswith("{"):
                            try:
                                parsed_args = json.loads(raw_args)
                            except ValueError:
                                parsed_args = None
                        hint = format_tool_input_hint(parsed_args)
                        chunks.append(f"  \x1b[32m• {tname}\x1b[0m{hint}")
                    elif ptype == "reasoning":
                        summary_txt = extract_content_text(payload.get("summary"))
                        if summary_txt:
                            lines = [ln.strip() for ln in summary_txt.splitlines() if ln.strip()]
                            if lines:
                                has_codex_response_items = True
                                chunks.append(f"  \x1b[2;3m· {lines[-1][:120]}\x1b[0m")
                    continue
                if rec_type == "event_msg" and isinstance(payload, dict):
                    ev_type = payload.get("type")
                    ev_msg = payload.get("message")
                    if isinstance(ev_msg, str) and ev_msg.strip():
                        if ev_type == "user_message":
                            codex_event_fallback.append(
                                "\n".join(
                                    f"\x1b[1;36m> {ln}\x1b[0m" for ln in ev_msg.strip().splitlines()
                                )
                            )
                        elif ev_type == "agent_message":
                            codex_event_fallback.append(ev_msg.strip())
                    continue

                msg = entry.get("message") if isinstance(entry.get("message"), dict) else entry
                role = msg.get("role") or entry.get("type")
                raw_content = msg.get("content") if msg.get("content") is not None else msg.get("text")
                text = extract_content_text(raw_content)
                if not text:
                    continue
                if role == "user":
                    quoted = "\n".join(f"\x1b[1;36m> {line}\x1b[0m" for line in text.splitlines())
                    chunks.append(quoted)
                elif role in ("assistant", "agent"):
                    chunks.append(text)
    except OSError:
        return ""
    if not has_codex_response_items and codex_event_fallback:
        chunks.extend(codex_event_fallback)
    return "\n\n".join(chunks)


def format_tool_input_hint(raw_in: object) -> str:
    """Format a compact one-field argument preview for a tool call block."""
    if isinstance(raw_in, dict):
        for key in ("file_path", "path", "command", "pattern", "description", "session_name"):
            if isinstance(val := raw_in.get(key), str) and val.strip():
                return f" \x1b[2m{val.strip()[:72]}\x1b[0m"
    return ""


def extract_content_text(content: object) -> str:
    """Flatten string or structured content-block arrays into plain trimmed text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                block_type = item.get("type")
                if block_type == "thinking" and isinstance(thought := item.get("thinking"), str):
                    lines = [ln.strip() for ln in thought.splitlines() if ln.strip()]
                    if lines:
                        parts.append(f"  \x1b[2;3m· {lines[-1][:120]}\x1b[0m")
                elif block_type in ("tool_use", "toolCall") and isinstance(
                    tool_name := item.get("name"), str
                ):
                    raw_in = item.get("input") or item.get("arguments")
                    hint = format_tool_input_hint(raw_in)
                    parts.append(f"  \x1b[32m• {tool_name}\x1b[0m{hint}")
                else:
                    text = item.get("text")
                    if isinstance(text, str) and text.strip():
                        parts.append(text.strip())
        return "\n".join(parts)
    return ""

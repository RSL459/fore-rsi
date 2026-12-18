# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Self-contained stdlib SSH stdio responder streaming remote session deltas and executing controls.

Executed remotely over `ssh -T` via `remote_mirror.remote_python_shell_command` using only the
Python standard library (compatible down to system Python 3.8+) so remote hosts need no open ports,
background daemons, or matched virtualenv imports on `sys.path`. Keeping this responder in a
standalone typed `.py` module ensures Ruff, multi-OS `ty`, and repo hygiene checks validate every line.
"""

from __future__ import annotations

import base64
import ctypes
import json
import math
import os
import queue
import shlex
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

__all__ = [
    "REMOTE_PROTOCOL_PREFIX",
]

WINDOWS_KERNEL32: Any = None
if os.name == "nt":
    from ctypes import wintypes

    WINDOWS_KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    WINDOWS_KERNEL32.OpenProcess.argtypes = (
        wintypes.DWORD,
        wintypes.BOOL,
        wintypes.DWORD,
    )
    WINDOWS_KERNEL32.OpenProcess.restype = wintypes.HANDLE
    WINDOWS_KERNEL32.GetExitCodeProcess.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.DWORD),
    )
    WINDOWS_KERNEL32.GetExitCodeProcess.restype = wintypes.BOOL
    WINDOWS_KERNEL32.CloseHandle.argtypes = (wintypes.HANDLE,)
    WINDOWS_KERNEL32.CloseHandle.restype = wintypes.BOOL

REMOTE_PROTOCOL_PREFIX = "FORERSI_SYNC:"
TRANSCRIPT_TAIL_BYTE_CAP = 524_288
MAX_SYNCED_FILE_BYTES = 2_097_152
MAX_DELTA_FRAME_ENCODED_BYTES = 1_048_576
HEARTBEAT_INTERVAL_SECONDS = 15.0
CODEX_MISSING_ROLLOUT_RECHECK_SECONDS = 5.0
# Standalone remote SSH script (stdin) cannot import `forersi.utils.paths`.
WINDOWS_TRANSIENT_REPLACE_WINERRORS = frozenset({5, 32})
WINDOWS_REPLACE_RETRY_DELAYS_SECONDS = (0.01, 0.02, 0.04, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3)
REMOTE_SUBPROCESS_CREATIONFLAGS = (
    getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
)
WORKFLOW_STATE_SIGNATURE_CODES: dict[str, int] = {
    "running": 1,
    "stopped": 2,
    "completed": 3,
    "failed": 4,
    "interrupted": 5,
}

ALLOWED_DOT_DIRECTORIES: frozenset[str] = frozenset({".system_generated"})
EXCLUDED_DIRECTORY_NAMES: frozenset[str] = frozenset(
    {
        "workspaces",
        "artifacts",
        "report_assets",
        ".chart_cache",
        "scratch",
        "browser_sandbox",
        "staging",
        "portable_workflow",
        "portable_active_workflow",
        "ephemeral_subagents",
        "__pycache__",
        ".git",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
    }
)
EXCLUDED_FILE_NAMES: frozenset[str] = frozenset(
    {
        ".client-kitty",
        ".client-ssh",
        ".charts-overlay.json",
        ".host-location.json",
        ".resume-request",
        ".stop-request",
        ".workflow-switch",
        "transcript_full.jsonl",
        "workflow.log",
    }
)
EXCLUDED_SUFFIXES: tuple[str, ...] = (
    ".lock",
    ".sock",
    ".pid",
    ".pyc",
    ".pyo",
    ".sqlite3-wal",
    ".sqlite3-shm",
    ".sqlite3-journal",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".pdf",
    ".mp4",
    ".zip",
    ".tar",
    ".tgz",
    ".gz",
    ".xz",
    ".bz2",
    ".zst",
    ".7z",
    ".whl",
    ".parquet",
    ".feather",
    ".arrow",
    ".npy",
    ".npz",
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".onnx",
    ".bin",
    ".so",
    ".dylib",
    ".dll",
    ".exe",
)
TEXT_TRANSCRIPT_SUFFIXES: tuple[str, ...] = (".jsonl", ".log", ".txt", ".md")


def run_remote_stdio_responder(encoded_argument: str | None = None) -> None:
    """Decode Base64 startup arguments and serve `list`, control, or continuous delta streaming.

    Responder flow:
        decode Base64 JSON request
            +-- mode == "list"                     --> emit session inventory rows --> END
            +-- mode in ("stop", "resume_detach")  --> invoke remote `forersi` CLI --> emit result --> END
            +-- mode in ("stream", "resume_and_stream")
                    --> optional detached `resume` when stopped
                    --> emit bounded initial `delta` batch (`lineage.sqlite3` backup + metadata)
                    --> loop: drain stdin control queue (`ack`) + emit batched `delta` / `keepalive`
    """
    argument_token = encoded_argument if encoded_argument is not None else sys.argv[1]
    request_config = json.loads(base64.b64decode(argument_token).decode("utf-8"))
    mode = str(request_config["mode"])
    raw_output_dir = request_config.get("output_dir")
    explicit_output_dir = str(raw_output_dir) if isinstance(raw_output_dir, str) else None

    if mode == "list":
        emit_protocol_frame(
            {"type": "list", "rows": list_remote_sessions_table(explicit_output_dir)}
        )
        return

    session_name = str(request_config["session"])
    session_directory = resolve_remote_session_directory(session_name, explicit_output_dir)

    if mode in ("stop", "resume_detach"):
        subcommand = ("stop",) if mode == "stop" else ("resume", "--detach")
        completed = subprocess.run(
            build_remote_forersi_cli_command(
                *subcommand, session_name=session_name, session_directory=session_directory
            ),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            creationflags=REMOTE_SUBPROCESS_CREATIONFLAGS,
        )
        emit_protocol_frame(
            {
                "type": "control_result",
                "returncode": completed.returncode,
                "stdout": completed.stdout,
                "stderr": completed.stderr,
            }
        )
        return

    record_file = session_directory / "runtime" / "workflow.json"
    if not record_file.is_file():
        emit_protocol_frame(
            {
                "type": "error",
                "message": f"Session {session_name!r} does not exist on remote host ({session_directory}).",
            }
        )
        return

    if mode == "resume_and_stream":
        _, effective_state, _ = reconcile_remote_workflow_record(
            read_json_dictionary(record_file),
            session_directory=session_directory,
        )
        if effective_state != "running":
            completed = subprocess.run(
                build_remote_forersi_cli_command(
                    "resume",
                    "--detach",
                    session_name=session_name,
                    session_directory=session_directory,
                ),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                creationflags=REMOTE_SUBPROCESS_CREATIONFLAGS,
            )
            if completed.returncode != 0:
                message = (completed.stderr or completed.stdout or "Remote resume failed.").strip()
                emit_protocol_frame({"type": "error", "message": message})
                return

    command_queue: queue.Queue[bytes | None] = queue.Queue()

    def read_stdin_lines() -> None:
        with suppress(Exception):
            for raw_line in sys.stdin.buffer:
                command_queue.put(raw_line)
        command_queue.put(None)

    threading.Thread(target=read_stdin_lines, daemon=True).start()

    known_signatures: dict[str, tuple[int, ...]] = {}
    codex_rollout_cache: dict[str, tuple[Path | None, float]] = {}
    initial_updates, initial_removed = collect_session_delta(
        session_directory, known_signatures, codex_rollout_cache
    )
    emit_delta_frames(initial_updates, initial_removed, initial=True)
    last_heartbeat_at = time.monotonic()

    while True:
        batch = drain_pending_commands(command_queue, timeout=0.5)
        for raw_command in batch:
            if raw_command is None:
                return
            decoded_line = raw_command.decode("utf-8", errors="replace").strip()
            if not decoded_line:
                continue
            with suppress(Exception):
                command_message = json.loads(decoded_line)
                if not isinstance(command_message, dict):
                    continue
                if command_message.get("cmd") == "quit":
                    return
                handle_remote_control_command(command_message, session_directory, session_name)
                emit_protocol_frame({"type": "ack", "cmd": str(command_message.get("cmd") or "")})

        updates, removed = collect_session_delta(
            session_directory, known_signatures, codex_rollout_cache
        )
        if updates or removed:
            emit_delta_frames(updates, removed, initial=False)
            last_heartbeat_at = time.monotonic()
        elif time.monotonic() - last_heartbeat_at >= HEARTBEAT_INTERVAL_SECONDS:
            emit_protocol_frame({"type": "keepalive"})
            last_heartbeat_at = time.monotonic()


def emit_delta_frames(
    updates: Mapping[str, str],
    removed: Sequence[str],
    *,
    initial: bool,
) -> None:
    """Split `updates` and `removed` into bounded `delta` frames tagged with `batch_complete`."""
    removed_list = list(removed)
    if not updates:
        emit_protocol_frame(
            {
                "type": "delta",
                "initial": initial,
                "batch_complete": True,
                "updates": {},
                "removed": removed_list,
            }
        )
        return

    update_batches: list[dict[str, str]] = []
    current_batch: dict[str, str] = {}
    current_encoded_bytes = 0
    for relative_posix, encoded_blob in updates.items():
        entry_bytes = len(relative_posix) + len(encoded_blob) + 8
        if current_batch and current_encoded_bytes + entry_bytes > MAX_DELTA_FRAME_ENCODED_BYTES:
            update_batches.append(current_batch)
            current_batch = {}
            current_encoded_bytes = 0
        current_batch[relative_posix] = encoded_blob
        current_encoded_bytes += entry_bytes
    if current_batch:
        update_batches.append(current_batch)

    total_batches = len(update_batches)
    for batch_index, batch_updates in enumerate(update_batches):
        emit_protocol_frame(
            {
                "type": "delta",
                "initial": initial,
                "batch_complete": batch_index == total_batches - 1,
                "updates": batch_updates,
                "removed": removed_list if batch_index == 0 else [],
            }
        )


def drain_pending_commands(
    command_queue: queue.Queue[bytes | None],
    *,
    timeout: float,
) -> list[bytes | None]:
    """Block up to `timeout` seconds for one command line, then drain any queued follow-ups."""
    batch: list[bytes | None] = []
    try:
        batch.append(command_queue.get(timeout=timeout))
        while True:
            try:
                batch.append(command_queue.get_nowait())
            except queue.Empty:
                break
    except queue.Empty:
        pass
    return batch


def collect_session_delta(
    session_directory: Path,
    known_signatures: dict[str, tuple[int, ...]],
    codex_rollout_cache: dict[str, tuple[Path | None, float]],
) -> tuple[dict[str, str], list[str]]:
    """Scan `session_directory` and external Codex rollouts, returning compressed delta updates."""
    updates: dict[str, str] = {}
    current_paths: set[str] = set()
    rollout_files, history_payloads = collect_codex_virtual_entries(
        session_directory, codex_rollout_cache
    )

    for walk_root, directory_names, file_names in os.walk(session_directory):
        walk_path = Path(walk_root)
        relative_root = walk_path.relative_to(session_directory)
        if walk_path.name == "workflow_archive":
            directory_names[:] = []
        elif walk_path.name == ".system_generated":
            directory_names[:] = ["logs"] if "logs" in directory_names else []
        elif relative_root.parts[-2:] == (".system_generated", "logs"):
            directory_names[:] = []
        else:
            directory_names[:] = [
                name for name in sorted(directory_names) if is_syncable_directory_name(name)
            ]
        for file_name in sorted(file_names):
            relative_path = (relative_root / file_name) if relative_root.parts else Path(file_name)
            if not should_sync_relative_path(relative_path.parts):
                continue
            relative_posix = relative_path.as_posix()
            if relative_posix in rollout_files:
                continue
            full_path = Path(walk_root) / file_name
            try:
                file_stat = full_path.stat()
            except OSError:
                continue
            signature = build_file_signature(full_path, relative_path.parts, file_stat)
            current_paths.add(relative_posix)
            if known_signatures.get(relative_posix) == signature:
                continue
            pre_wal_signature = (
                read_sqlite_wal_signature(full_path) if file_name == "lineage.sqlite3" else ()
            )
            payload_bytes = read_syncable_file_bytes(
                full_path, relative_path.parts, file_stat.st_size
            )
            if payload_bytes is None:
                continue
            if (
                file_name == "lineage.sqlite3"
                and read_sqlite_wal_signature(full_path) == pre_wal_signature
            ):
                with suppress(OSError):
                    signature = build_file_signature(
                        full_path, relative_path.parts, full_path.stat()
                    )
            known_signatures[relative_posix] = signature
            updates[relative_posix] = base64.b64encode(
                zlib.compress(payload_bytes, level=3)
            ).decode("ascii")

    for virtual_history_posix, history_bytes in history_payloads.items():
        history_signature = (len(history_bytes), zlib.crc32(history_bytes))
        current_paths.add(virtual_history_posix)
        if known_signatures.get(virtual_history_posix) == history_signature:
            continue
        known_signatures[virtual_history_posix] = history_signature
        updates[virtual_history_posix] = base64.b64encode(
            zlib.compress(history_bytes, level=3)
        ).decode("ascii")

    for virtual_posix, rollout_path in rollout_files.items():
        try:
            rollout_stat = rollout_path.stat()
        except OSError:
            continue
        virtual_parts = tuple(virtual_posix.split("/"))
        rollout_signature = (rollout_stat.st_mtime_ns, rollout_stat.st_size)
        current_paths.add(virtual_posix)
        if known_signatures.get(virtual_posix) == rollout_signature:
            continue
        rollout_bytes = read_syncable_file_bytes(rollout_path, virtual_parts, rollout_stat.st_size)
        if rollout_bytes is None:
            continue
        known_signatures[virtual_posix] = rollout_signature
        updates[virtual_posix] = base64.b64encode(zlib.compress(rollout_bytes, level=3)).decode(
            "ascii"
        )

    removed_paths = sorted(set(known_signatures) - current_paths)
    for removed_key in removed_paths:
        known_signatures.pop(removed_key, None)
    return updates, removed_paths


def collect_codex_virtual_entries(
    session_directory: Path,
    codex_rollout_cache: dict[str, tuple[Path | None, float]],
) -> tuple[dict[str, Path], dict[str, bytes]]:
    """Collect external Codex rollout JSONL paths and `.history-ids`/`.subagent-ids` virtual blobs."""
    workflow_roots: list[Path] = [session_directory]
    subworkflows_directory = session_directory / "subworkflows"
    if subworkflows_directory.is_dir():
        with suppress(OSError):
            for child_directory in sorted(subworkflows_directory.iterdir()):
                if child_directory.is_dir():
                    workflow_roots.append(child_directory)

    (
        owned_homes,
        thread_owners,
        indexed_workflow_members,
        indexed_workflow_subagents,
    ) = read_remote_codex_index()
    default_codex_home = Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex"))
    now_monotonic = time.monotonic()
    rollout_entries: dict[str, Path] = {}
    history_entries: dict[str, bytes] = {}

    for workflow_root in workflow_roots:
        codex_directory = workflow_root / "runtime" / "harnesses" / "codex"
        workflow_keys = {str(workflow_root), str(workflow_root.resolve())}
        owns_native_storage = not is_remote_relocated_session_directory(
            workflow_root,
            read_json_dictionary(workflow_root / "runtime" / "workflow.json") or {},
        )
        matched_member_threads: dict[str, list[str]] = {}
        matched_subagent_threads: dict[str, list[str]] = {}
        owned_indexed_threads: set[str] = set()
        active_id_file_threads: set[str] = set()
        discovered_thread_ids: list[str] = []

        if codex_directory.is_dir():
            on_disk_history_files: list[Path] = []
            on_disk_subagent_files: list[Path] = []
            on_disk_id_files: list[Path] = []
            with suppress(OSError):
                on_disk_history_files = sorted(codex_directory.glob("*.history-ids"))
                on_disk_subagent_files = sorted(codex_directory.glob("*.subagent-ids"))
                on_disk_id_files = sorted(codex_directory.glob("*.id"))
            for history_file in on_disk_history_files:
                stem = history_file.name.split(".", 1)[0]
                if not stem.startswith("member-"):
                    continue
                bucket = matched_member_threads.setdefault(stem, [])
                with suppress(OSError):
                    for raw_line in history_file.read_text(
                        encoding="utf-8", errors="replace"
                    ).splitlines():
                        thread_id = raw_line.strip()
                        if thread_id and "/" not in thread_id and "\\" not in thread_id:
                            if thread_id not in bucket:
                                bucket.append(thread_id)
                            if thread_id not in discovered_thread_ids:
                                discovered_thread_ids.append(thread_id)
            for subagent_file in on_disk_subagent_files:
                stem = subagent_file.name.split(".", 1)[0]
                if not stem.startswith("member-"):
                    continue
                bucket = matched_subagent_threads.setdefault(stem, [])
                with suppress(OSError):
                    for raw_line in subagent_file.read_text(
                        encoding="utf-8", errors="replace"
                    ).splitlines():
                        thread_id = raw_line.strip()
                        if thread_id and "/" not in thread_id and "\\" not in thread_id:
                            if thread_id not in bucket:
                                bucket.append(thread_id)
                            if thread_id not in discovered_thread_ids:
                                discovered_thread_ids.append(thread_id)
            for id_file in on_disk_id_files:
                with suppress(OSError):
                    for raw_line in id_file.read_text(
                        encoding="utf-8", errors="replace"
                    ).splitlines():
                        thread_id = raw_line.strip()
                        if thread_id and "/" not in thread_id and "\\" not in thread_id:
                            active_id_file_threads.add(thread_id)
                            if thread_id not in discovered_thread_ids:
                                discovered_thread_ids.append(thread_id)

        for (indexed_workflow, member_name), thread_list in indexed_workflow_members.items():
            if indexed_workflow in workflow_keys and member_name.startswith("member-"):
                stem = member_name.split(".", 1)[0]
                bucket = matched_member_threads.setdefault(stem, [])
                for item_id in thread_list:
                    owned_indexed_threads.add(item_id)
                    if item_id not in bucket:
                        bucket.append(item_id)
        for (indexed_workflow, member_name), thread_list in indexed_workflow_subagents.items():
            if indexed_workflow in workflow_keys and member_name.startswith("member-"):
                stem = member_name.split(".", 1)[0]
                bucket = matched_subagent_threads.setdefault(stem, [])
                for item_id in thread_list:
                    owned_indexed_threads.add(item_id)
                    if item_id not in bucket:
                        bucket.append(item_id)

        if (
            not codex_directory.is_dir()
            and not matched_member_threads
            and not matched_subagent_threads
        ):
            continue

        relative_codex_posix = (
            (workflow_root.relative_to(session_directory) / "runtime" / "harnesses" / "codex")
            if workflow_root != session_directory
            else Path("runtime/harnesses/codex")
        ).as_posix()

        for stem, thread_list in sorted(matched_member_threads.items()):
            if thread_list:
                history_posix = f"{relative_codex_posix}/{stem}.history-ids"
                history_entries[history_posix] = ("\n".join(thread_list) + "\n").encode("utf-8")
                for item_id in thread_list:
                    if item_id not in discovered_thread_ids:
                        discovered_thread_ids.append(item_id)

        for stem, thread_list in sorted(matched_subagent_threads.items()):
            if thread_list:
                subagent_posix = f"{relative_codex_posix}/{stem}.subagent-ids"
                history_entries[subagent_posix] = ("\n".join(thread_list) + "\n").encode("utf-8")
                for item_id in thread_list:
                    if item_id not in discovered_thread_ids:
                        discovered_thread_ids.append(item_id)

        for thread_id in discovered_thread_ids:
            if "/" in thread_id or "\\" in thread_id:
                continue
            is_foreign_thread = any(
                owner not in workflow_keys for owner in thread_owners.get(thread_id, ())
            )
            owned_home = next(
                (
                    owned_homes[(workflow_key, thread_id)]
                    for workflow_key in workflow_keys
                    if (workflow_key, thread_id) in owned_homes
                ),
                None,
            )
            can_probe_native = (
                owns_native_storage
                and not is_foreign_thread
                and (
                    owned_home is not None
                    or thread_id in owned_indexed_threads
                    or thread_id in active_id_file_threads
                )
            )
            cache_key = f"{relative_codex_posix}:{thread_id}"
            cached_entry = codex_rollout_cache.get(cache_key)
            rollout_file: Path | None = None
            if cached_entry is not None:
                cached_path, checked_at = cached_entry
                if cached_path is not None and cached_path.is_file():
                    cached_is_local_snapshot = codex_directory.is_dir() and remote_path_is_inside(
                        cached_path, codex_directory
                    )
                    if not (
                        cached_is_local_snapshot
                        and can_probe_native
                        and (
                            thread_id in active_id_file_threads
                            or now_monotonic - checked_at >= CODEX_MISSING_ROLLOUT_RECHECK_SECONDS
                        )
                    ):
                        rollout_file = cached_path
                elif now_monotonic - checked_at < CODEX_MISSING_ROLLOUT_RECHECK_SECONDS:
                    continue
            if rollout_file is None:
                search_homes: list[Path] = []
                if owned_home is not None and owns_native_storage and not is_foreign_thread:
                    search_homes.append(owned_home)
                if (
                    owns_native_storage
                    and not is_foreign_thread
                    and (thread_id in owned_indexed_threads or thread_id in active_id_file_threads)
                    and default_codex_home not in search_homes
                ):
                    search_homes.append(default_codex_home)
                if codex_directory.is_dir() and codex_directory not in search_homes:
                    search_homes.append(codex_directory)
                rollout_file = locate_remote_codex_rollout(thread_id, search_homes)
                codex_rollout_cache[cache_key] = (rollout_file, now_monotonic)
            if rollout_file is not None:
                virtual_posix = f"{relative_codex_posix}/sessions/{rollout_file.name}"
                rollout_entries[virtual_posix] = rollout_file
    return rollout_entries, history_entries


def read_remote_codex_index() -> tuple[
    dict[tuple[str, str], Path],
    dict[str, set[str]],
    dict[tuple[str, str], list[str]],
    dict[tuple[str, str], list[str]],
]:
    """Read `(workflow, thread_id) -> codex_home`, thread owners, parent member threads, and subagent threads."""
    session_index_file = remote_user_state_directory() / "sessions.sqlite3"
    if not session_index_file.is_file():
        return {}, {}, {}, {}
    owned_homes: dict[tuple[str, str], Path] = {}
    thread_owners: dict[str, set[str]] = {}
    workflow_members: dict[tuple[str, str], list[str]] = {}
    workflow_subagents: dict[tuple[str, str], list[str]] = {}
    with suppress(Exception):
        connection = sqlite3.connect(read_only_sqlite_uri(session_index_file), uri=True)
        try:
            for table_name in ("codex_thread_history", "codex_threads"):
                with suppress(sqlite3.Error):
                    for workflow_path, member_name, thread_id, codex_home in connection.execute(
                        f"SELECT workflow, member, thread_id, codex_home FROM {table_name} ORDER BY rowid ASC"
                    ):
                        clean_workflow = str(workflow_path or "")
                        clean_id = str(thread_id or "")
                        resolved_owner: str | None = None
                        if clean_workflow and clean_id:
                            canonical_owner = clean_workflow
                            with suppress(OSError):
                                resolved_owner = str(Path(clean_workflow).resolve())
                                canonical_owner = resolved_owner
                                if codex_home:
                                    owned_homes[(resolved_owner, clean_id)] = Path(str(codex_home))
                            thread_owners.setdefault(clean_id, set()).add(canonical_owner)
                            if codex_home:
                                owned_homes[(clean_workflow, clean_id)] = Path(str(codex_home))
                        if clean_workflow and member_name and clean_id:
                            for workflow_key in (
                                (clean_workflow, resolved_owner)
                                if resolved_owner and resolved_owner != clean_workflow
                                else (clean_workflow,)
                            ):
                                bucket = workflow_members.setdefault(
                                    (workflow_key, str(member_name)), []
                                )
                                if clean_id not in bucket:
                                    bucket.append(clean_id)
            with suppress(sqlite3.Error):
                for workflow_path, member_name, thread_id, codex_home in connection.execute(
                    "SELECT workflow, member, thread_id, codex_home "
                    "FROM codex_subagent_threads ORDER BY rowid ASC"
                ):
                    clean_workflow = str(workflow_path or "")
                    clean_id = str(thread_id or "")
                    resolved_owner = None
                    if clean_workflow and clean_id:
                        canonical_owner = clean_workflow
                        with suppress(OSError):
                            resolved_owner = str(Path(clean_workflow).resolve())
                            canonical_owner = resolved_owner
                            if codex_home:
                                owned_homes[(resolved_owner, clean_id)] = Path(str(codex_home))
                        thread_owners.setdefault(clean_id, set()).add(canonical_owner)
                        if codex_home:
                            owned_homes[(clean_workflow, clean_id)] = Path(str(codex_home))
                    if clean_workflow and member_name and clean_id:
                        for workflow_key in (
                            (clean_workflow, resolved_owner)
                            if resolved_owner and resolved_owner != clean_workflow
                            else (clean_workflow,)
                        ):
                            bucket = workflow_subagents.setdefault(
                                (workflow_key, str(member_name)), []
                            )
                            if clean_id not in bucket:
                                bucket.append(clean_id)
        finally:
            connection.close()
    return owned_homes, thread_owners, workflow_members, workflow_subagents


def locate_remote_codex_rollout(thread_id: str, search_homes: Sequence[Path]) -> Path | None:
    """Locate the newest uncompressed `rollout-*-<thread_id>*.jsonl` file across `search_homes`.

    On equal `(mtime_ns, file_size)` (for example right after per-turn `shutil.copy2` mirrors a
    live `CODEX_HOME` rollout into `runtime/harnesses/codex/sessions/`), earlier `search_homes`
    (live external `owned_home` / `default_codex_home`) take precedence over the local snapshot.
    """
    pattern = f"rollout-*-{thread_id}*.jsonl"
    candidates: list[tuple[int, Path]] = []
    for home_index, home_directory in enumerate(search_homes):
        sessions_root = home_directory / "sessions"
        if sessions_root.is_dir():
            with suppress(OSError):
                candidates.extend(
                    (home_index, match) for match in sessions_root.rglob(pattern) if match.is_file()
                )
        archived_root = home_directory / "archived_sessions"
        if archived_root.is_dir():
            with suppress(OSError):
                candidates.extend(
                    (home_index, match) for match in archived_root.glob(pattern) if match.is_file()
                )
    if not candidates:
        return None

    def candidate_sort_key(entry: tuple[int, Path]) -> tuple[int, int, int]:
        home_index, candidate_path = entry
        with suppress(OSError):
            candidate_stat = candidate_path.stat()
            return (candidate_stat.st_mtime_ns, candidate_stat.st_size, -home_index)
        return (0, 0, -home_index)

    candidates.sort(key=candidate_sort_key)
    return candidates[-1][1]


def is_syncable_directory_name(directory_name: str) -> bool:
    """Allow normal session subdirectories plus Antigravity's `.system_generated` transcript tree."""
    if directory_name in EXCLUDED_DIRECTORY_NAMES:
        return False
    return not (directory_name.startswith(".") and directory_name not in ALLOWED_DOT_DIRECTORIES)


def read_sqlite_wal_signature(database_path: Path) -> tuple[int, int] | tuple[()]:
    """Return `(st_mtime_ns, st_size)` of `lineage.sqlite3-wal` when present."""
    with suppress(OSError):
        wal_stat = Path(f"{database_path}-wal").stat()
        return (wal_stat.st_mtime_ns, wal_stat.st_size)
    return ()


def is_workflow_record_relative_parts(relative_parts: Sequence[str]) -> bool:
    """Return `True` for root `runtime/workflow.json` and `subworkflows/*/runtime/workflow.json`."""
    return tuple(relative_parts) == ("runtime", "workflow.json") or (
        len(relative_parts) == 4
        and relative_parts[0] == "subworkflows"
        and tuple(relative_parts[2:]) == ("runtime", "workflow.json")
    )


def build_file_signature(
    full_path: Path,
    relative_parts: Sequence[str],
    file_stat: os.stat_result,
) -> tuple[int, ...]:
    """Build a modification/size signature including SQLite WAL/SHM and remote PID liveness."""
    parts = [file_stat.st_mtime_ns, file_stat.st_size]
    if full_path.name == "lineage.sqlite3":
        for wal_suffix in ("-wal", "-shm"):
            with suppress(OSError):
                wal_stat = Path(f"{full_path}{wal_suffix}").stat()
                parts.extend([wal_stat.st_mtime_ns, wal_stat.st_size])
    elif is_workflow_record_relative_parts(relative_parts):
        _, effective_state, standby_live = reconcile_remote_workflow_record(
            read_json_dictionary(full_path),
            session_directory=full_path.parent.parent,
        )
        parts.extend(
            [
                WORKFLOW_STATE_SIGNATURE_CODES.get(effective_state, 0),
                1 if standby_live else 0,
            ]
        )
    return tuple(parts)


def read_syncable_file_bytes(
    full_path: Path,
    relative_parts: Sequence[str],
    file_size: int,
) -> bytes | None:
    """Read consistent SQLite backup bytes, reconciled workflow JSON, transcript tails, or metadata."""
    try:
        if full_path.name == "lineage.sqlite3":
            return snapshot_sqlite_database_bytes(full_path)
        if is_workflow_record_relative_parts(relative_parts):
            raw_record = read_json_dictionary(full_path)
            if not raw_record:
                return full_path.read_bytes() if file_size <= MAX_SYNCED_FILE_BYTES else None
            reconciled_record, _, _ = reconcile_remote_workflow_record(
                raw_record,
                session_directory=full_path.parent.parent,
            )
            return (json.dumps(reconciled_record, indent=2, ensure_ascii=False) + "\n").encode(
                "utf-8"
            )
        if (
            "harnesses" in relative_parts
            and full_path.name.endswith(TEXT_TRANSCRIPT_SUFFIXES)
            and file_size > TRANSCRIPT_TAIL_BYTE_CAP
        ):
            with full_path.open("rb") as handle:
                handle.seek(max(0, file_size - TRANSCRIPT_TAIL_BYTE_CAP))
                tail_chunk = handle.read()
            newline_offset = tail_chunk.find(b"\n")
            return tail_chunk[newline_offset + 1 :] if newline_offset != -1 else tail_chunk
        if file_size <= MAX_SYNCED_FILE_BYTES:
            return full_path.read_bytes()
    except Exception:
        return None
    return None


def should_sync_relative_path(relative_parts: Sequence[str]) -> bool:
    """Exclude heavy checkouts/artifacts/caches and transient locks while allowing session metadata."""
    if not relative_parts:
        return False
    if any(not is_syncable_directory_name(part) for part in relative_parts[:-1]):
        return False
    file_name = relative_parts[-1]
    if "workflow_archive" in relative_parts[:-1]:
        return relative_parts[-2] == "workflow_archive" and file_name == "history.jsonl"
    if ".system_generated" in relative_parts:
        marker_index = relative_parts.index(".system_generated")
        return tuple(relative_parts[marker_index:]) == (
            ".system_generated",
            "logs",
            "transcript.jsonl",
        )
    if (
        len(relative_parts) >= 4
        and relative_parts[-3:-1] == ("harnesses", "codex")
        and file_name.endswith((".history-ids", ".subagent-ids"))
    ):
        return False
    return not (
        file_name in EXCLUDED_FILE_NAMES
        or (file_name.startswith("workflow.") and file_name.endswith(".log"))
        or file_name.startswith(".")
        or file_name.endswith(EXCLUDED_SUFFIXES)
    )


def handle_remote_control_command(
    command_message: Mapping[str, object],
    session_directory: Path,
    session_name: str,
) -> None:
    """Apply stop/resume, task revisions, steering prompts, or workflow preferences atomically."""
    command_kind = str(command_message.get("cmd") or "")
    target_workflow_dir = resolve_target_workflow_directory(
        session_directory, command_message.get("subworkflow")
    )
    if target_workflow_dir is None:
        return
    target_session_name = (
        session_name if target_workflow_dir == session_directory else target_workflow_dir.name
    )
    record_file = target_workflow_dir / "runtime" / "workflow.json"

    if command_kind == "stop_request":
        stop_mode = "finish" if command_message.get("mode") == "finish" else "pause"
        _, effective_state, standby_live = reconcile_remote_workflow_record(
            read_json_dictionary(record_file),
            session_directory=target_workflow_dir,
        )
        if stop_mode == "finish" and effective_state != "running" and not standby_live:
            finalized = subprocess.run(
                [
                    discover_remote_forersi_python(),
                    "-m",
                    "forersi.workflow_runtimes.quota_recovery",
                    "--finalize-paused-stop",
                    str(target_workflow_dir),
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=15.0,
                check=False,
                creationflags=REMOTE_SUBPROCESS_CREATIONFLAGS,
            )
            if finalized.returncode != 0:
                write_atomic_remote_bytes(
                    target_workflow_dir / "runtime" / ".stop-request", b"finish\n"
                )
                subprocess.Popen(
                    build_remote_forersi_cli_command(
                        "stop",
                        session_name=target_session_name,
                        session_directory=target_workflow_dir,
                    ),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=(os.name != "nt"),
                    creationflags=REMOTE_SUBPROCESS_CREATIONFLAGS,
                )
        else:
            write_atomic_remote_bytes(
                target_workflow_dir / "runtime" / ".stop-request", f"{stop_mode}\n".encode()
            )
    elif command_kind == "resume_request":
        _, _, standby_live = reconcile_remote_workflow_record(
            read_json_dictionary(record_file),
            session_directory=target_workflow_dir,
        )
        if standby_live:
            write_atomic_remote_bytes(
                target_workflow_dir / "runtime" / ".resume-request", b"resume\n"
            )
        else:
            subprocess.Popen(
                build_remote_forersi_cli_command(
                    "resume",
                    "--detach",
                    session_name=target_session_name,
                    session_directory=target_workflow_dir,
                ),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=(os.name != "nt"),
                creationflags=REMOTE_SUBPROCESS_CREATIONFLAGS,
            )
    elif command_kind == "push_task_revision":
        file_name = str(command_message.get("filename") or "")
        if (
            file_name.startswith("revision_")
            and file_name.endswith(".json")
            and "/" not in file_name
            and "\\" not in file_name
        ):
            destination = target_workflow_dir / "runtime" / "task" / file_name
            if not destination.exists():
                decoded_bytes = base64.b64decode(str(command_message.get("content_b64") or ""))
                write_atomic_remote_bytes(destination, decoded_bytes)
    elif command_kind == "push_coordinator_prompts":
        raw_lines = command_message.get("lines")
        if isinstance(raw_lines, list):
            valid_lines = [
                str(entry).strip()
                for entry in raw_lines
                if isinstance(entry, str) and str(entry).strip()
            ]
            if valid_lines:
                prompts_destination = target_workflow_dir / "runtime" / ".coordinator-prompts.jsonl"
                prompts_destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                payload = ("\n".join(valid_lines) + "\n").encode("utf-8")
                with prompts_destination.open("ab") as handle:
                    handle.write(payload)
                    handle.flush()
    elif command_kind == "update_workflow_preferences" and record_file.is_file():
        apply_remote_workflow_preferences(
            session_name=target_session_name,
            session_directory=target_workflow_dir,
            record_file=record_file,
            command_message=command_message,
        )


def resolve_target_workflow_directory(
    session_directory: Path, raw_subworkflow: object
) -> Path | None:
    """Resolve root `session_directory` or a validated `subworkflows/<name>` child directory."""
    if raw_subworkflow is None or raw_subworkflow == "":
        return session_directory
    if not isinstance(raw_subworkflow, str):
        return None
    subworkflow_name = raw_subworkflow.strip()
    if (
        not subworkflow_name
        or subworkflow_name in (".", "..")
        or "/" in subworkflow_name
        or "\\" in subworkflow_name
    ):
        return None
    candidate = (session_directory / "subworkflows" / subworkflow_name).resolve()
    subworkflows_root = (session_directory / "subworkflows").resolve()
    if candidate.parent != subworkflows_root or not candidate.is_dir():
        return None
    return candidate


def apply_remote_workflow_preferences(
    *,
    session_name: str,
    session_directory: Path,
    record_file: Path,
    command_message: Mapping[str, object],
) -> None:
    """Persist `auto_resume_on_quota_reset` and migrated `harness`/`entry_model` preserving `mtime`."""
    auto_resume = command_message.get("auto_resume_on_quota_reset")
    raw_harness = command_message.get("harness")
    has_entry_model = "entry_model" in command_message
    raw_entry_model = command_message.get("entry_model")

    prior_stat = None
    with suppress(OSError):
        prior_stat = record_file.stat()
    parsed_record = read_json_dictionary(record_file)
    _, effective_state, _ = reconcile_remote_workflow_record(
        parsed_record,
        session_directory=record_file.parent.parent,
    )
    auto_resume_changed = False
    changed = False
    if parsed_record:
        if (
            isinstance(auto_resume, bool)
            and parsed_record.get("auto_resume_on_quota_reset") != auto_resume
        ):
            parsed_record["auto_resume_on_quota_reset"] = auto_resume
            auto_resume_changed = True
            changed = True
        if (
            isinstance(raw_harness, str)
            and raw_harness
            and parsed_record.get("harness") != raw_harness
        ):
            parsed_record["harness"] = raw_harness
            changed = True
        if (
            has_entry_model
            and (raw_entry_model is None or isinstance(raw_entry_model, str))
            and parsed_record.get("entry_model") != raw_entry_model
        ):
            parsed_record["entry_model"] = raw_entry_model
            changed = True
        if changed:
            encoded_record = (
                json.dumps(parsed_record, indent=2, ensure_ascii=False) + "\n"
            ).encode("utf-8")
            write_atomic_remote_bytes(record_file, encoded_record)
            if prior_stat is not None and effective_state != "running":
                with suppress(OSError):
                    os.utime(record_file, ns=(prior_stat.st_atime_ns, prior_stat.st_mtime_ns))

    should_sync_quota_watcher = (
        isinstance(auto_resume, bool)
        and session_directory.parent.name != "subworkflows"
        and (
            auto_resume_changed
            or (auto_resume and effective_state != "running")
            or (
                not auto_resume
                and any(
                    (session_directory / "runtime" / lock_name).is_file()
                    for lock_name in (".host-guardian.json", ".quota-auto-resume.json")
                )
            )
        )
    )
    if should_sync_quota_watcher:
        remote_python = discover_remote_forersi_python()
        with suppress(Exception):
            subprocess.run(
                [
                    remote_python,
                    "-m",
                    "forersi.workflow_runtimes.quota_recovery",
                    "--set-auto-resume",
                    session_name,
                    str(session_directory),
                    "1" if auto_resume else "0",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=15.0,
                check=False,
                creationflags=REMOTE_SUBPROCESS_CREATIONFLAGS,
            )


def is_remote_relocated_session_directory(
    session_directory: Path,
    raw_record: Mapping[str, object],
) -> bool:
    """Return whether `session_directory` on the remote host is an unrebased copy or relocated folder."""
    resolved = session_directory.resolve()
    is_subworkflow = resolved.parent.name == "subworkflows"
    root_session = resolved.parent.parent if is_subworkflow else resolved
    current_hostname = (
        os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME", "")
    )
    probe_roots = (resolved, root_session) if is_subworkflow else (resolved,)
    has_root_marker = False
    for root in probe_roots:
        marker_data = read_json_dictionary(root / "runtime" / ".host-location.json")
        if marker_data and isinstance(marker_data.get("host_location"), str):
            if root == root_session:
                has_root_marker = True
            if marker_data["host_location"] != f"{current_hostname}:{root}":
                return True
    root_record = (
        read_json_dictionary(root_session / "runtime" / "workflow.json") or {}
        if is_subworkflow
        else raw_record
    )
    saved_name = root_record.get("session_name")
    if isinstance(saved_name, str) and saved_name and saved_name != root_session.name:
        return True
    if has_root_marker:
        return False
    if detect_remote_unmarked_relocation(root_session, root_record):
        return True
    if is_subworkflow:
        return detect_remote_unmarked_relocation(resolved, raw_record)
    return False


def detect_remote_unmarked_relocation(
    session_root: Path,
    record: Mapping[str, object],
) -> bool:
    """Infer cross-directory or cross-host relocation on the remote host when `.host-location.json` is absent."""
    runtime_dir = session_root / "runtime"
    subworkflows_payload = read_json_dictionary(runtime_dir / "subworkflows.json")
    raw_subworkflows = (
        subworkflows_payload.get("subworkflows") if isinstance(subworkflows_payload, dict) else None
    )
    if isinstance(raw_subworkflows, list):
        for entry in raw_subworkflows:
            if not isinstance(entry, dict):
                continue
            raw_subworkflow_dir = str(entry.get("directory") or "").strip()
            if raw_subworkflow_dir and not remote_path_is_inside(
                Path(raw_subworkflow_dir).expanduser(), session_root
            ):
                return True

    database_path = session_root / "explorations" / "lineage.sqlite3"
    if database_path.is_file():
        rows: list[tuple[object, object]] = []
        with suppress(Exception):
            connection = sqlite3.connect(read_only_sqlite_uri(database_path), uri=True)
            try:
                rows = connection.execute(
                    "SELECT exploration_id, code_workspace_path FROM explorations "
                    "WHERE code_workspace_path IS NOT NULL AND code_workspace_path != ''"
                ).fetchall()
            finally:
                connection.close()
        for exploration_id, raw_workspace_path in rows:
            workspace_path_text = str(raw_workspace_path).strip()
            if not workspace_path_text:
                continue
            normalized_workspace = workspace_path_text.replace("\\", "/").rstrip("/")
            if "/workspaces/" in normalized_workspace:
                workspace_leaf = normalized_workspace.rsplit("/workspaces/", 1)[1]
                if (
                    workspace_leaf
                    and "/" not in workspace_leaf
                    and not remote_path_is_inside(
                        Path(workspace_path_text).expanduser(), session_root
                    )
                    and (
                        str(exploration_id) != "0"
                        or not Path(workspace_path_text).expanduser().exists()
                        or (session_root / "workspaces" / workspace_leaf).exists()
                    )
                ):
                    return True
            elif str(exploration_id) == "0" and not Path(workspace_path_text).expanduser().exists():
                return True

    harnesses_dir = runtime_dir / "harnesses"
    claude_dir = harnesses_dir / "claude"
    if claude_dir.is_dir():
        claude_marker = "/runtime/harnesses/claude/"
        with suppress(OSError):
            for session_file in claude_dir.glob("member-*.session"):
                parsed_session = read_json_dictionary(session_file)
                if not isinstance(parsed_session, dict):
                    continue
                raw_link = str(parsed_session.get("transcript_link") or "").strip()
                if not raw_link:
                    continue
                if remote_is_foreign_os_path(raw_link):
                    return True
                link_path = Path(raw_link).expanduser()
                if link_path.is_symlink():
                    resolved_target = link_path.resolve()
                    normalized_target = str(resolved_target).replace("\\", "/")
                    if claude_marker in normalized_target and not remote_path_is_inside(
                        resolved_target, session_root
                    ):
                        return True
                elif link_path.is_file():
                    conversation_id = str(parsed_session.get("id") or "").strip()
                    raw_member_stem = session_file.name.split(".scope-", 1)[0]
                    member_stem = (
                        raw_member_stem[: -len(".session")]
                        if raw_member_stem.endswith(".session")
                        else raw_member_stem
                    )
                    expected_owned = (
                        claude_dir
                        / "projects"
                        / "agents"
                        / member_stem
                        / f"{conversation_id}.jsonl"
                    )
                    if (
                        conversation_id
                        and expected_owned.is_file()
                        and link_path.stat().st_nlink > 1
                        and not os.path.samefile(link_path, expected_owned)
                    ):
                        return True

    agy_dir = harnesses_dir / "agy"
    if agy_dir.is_dir():
        agy_marker = "/runtime/harnesses/agy/"
        expected_agy_prefix = str(agy_dir.resolve()).replace("\\", "/")
        with suppress(OSError):
            for settings_file in agy_dir.glob("member-*.settings.json"):
                with suppress(OSError, UnicodeError):
                    raw_settings = settings_file.read_text(encoding="utf-8", errors="ignore")
                    normalized_settings = raw_settings.replace("\\\\", "/").replace("\\", "/")
                    if (
                        agy_marker in normalized_settings
                        and expected_agy_prefix not in normalized_settings
                    ):
                        return True

    active_payload = read_json_dictionary(runtime_dir / "active_workflow.json")
    if isinstance(active_payload, dict):
        active_dir = str(active_payload.get("workflow_dir") or "").strip()
        if active_dir and (
            not Path(active_dir).expanduser().is_dir()
            or (
                remote_path_has_session_internal_marker(active_dir, session_root)
                and not remote_path_is_inside(Path(active_dir).expanduser(), session_root)
            )
        ):
            return True

    working_dir = record.get("working_directory")
    if (
        isinstance(working_dir, str)
        and working_dir.strip()
        and not Path(working_dir).expanduser().is_dir()
    ):
        return True

    cache_dir = record.get("cache_dir")
    if (
        isinstance(cache_dir, str)
        and cache_dir.strip()
        and not remote_is_usable_cache_dir(cache_dir)
    ):
        return True

    saved_task = record.get("task")
    if isinstance(saved_task, str) and saved_task.strip():
        task_candidate = Path(saved_task).expanduser()
        if not task_candidate.is_file():
            return True
        if remote_path_has_session_internal_marker(
            saved_task, session_root
        ) and not remote_path_is_inside(task_candidate, session_root):
            return True

    saved_spec = str(record.get("workflow_spec") or "").strip()
    if saved_spec:
        spec_path_text = strip_remote_workflow_spec_class_suffix(saved_spec)
        if remote_path_has_session_internal_marker(
            spec_path_text, session_root
        ) and not remote_path_is_inside(Path(spec_path_text).expanduser(), session_root):
            return True
        looks_like_local_spec = (
            "/" in spec_path_text
            or "\\" in spec_path_text
            or spec_path_text.endswith(".py")
            or (
                len(spec_path_text) >= 2
                and spec_path_text[0].isalpha()
                and spec_path_text[1] == ":"
            )
        )
        if looks_like_local_spec and not Path(spec_path_text).expanduser().exists():
            return True
    return False


def remote_path_is_inside(candidate: Path, root: Path) -> bool:
    """Return whether `candidate` resolves within `root` without crashing on invalid foreign paths."""
    try:
        candidate.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def remote_is_foreign_os_path(raw_path: str) -> bool:
    """Return whether `raw_path` uses another OS family's path syntax."""
    if os.name != "nt":
        return "\\" in raw_path or (
            len(raw_path) >= 2 and raw_path[0].isalpha() and raw_path[1] == ":"
        )
    return raw_path.startswith("/") and not raw_path.startswith("//")


def remote_path_has_session_internal_marker(raw_path: str, session_root: Path) -> bool:
    """Return whether `raw_path` targets a ForeRSI-internal runtime subtree matching `rebase_session_internal_path`."""
    cleaned = raw_path.strip()
    if not cleaned or "\n" in cleaned or "\r" in cleaned:
        return False
    normalized = cleaned.replace("\\", "/")
    is_absolute_path = normalized.startswith("/") or (
        len(normalized) >= 2 and normalized[0].isalpha() and normalized[1] == ":"
    )
    if not is_absolute_path:
        return False
    if session_root.parent.name != "subworkflows" and "/subworkflows/" in normalized:
        return bool(normalized.rsplit("/subworkflows/", 1)[1])
    for marker in (
        "/runtime/harnesses/",
        "/runtime/workflow_archive/",
        "/runtime/task/",
    ):
        if marker in normalized and normalized.rsplit(marker, 1)[1]:
            return True
    for portable_dir in ("portable_active_workflow", "portable_workflow"):
        exact_marker = f"/runtime/{portable_dir}"
        if normalized.endswith(exact_marker) or f"{exact_marker}/" in normalized:
            return True
    return False


def remote_is_usable_cache_dir(raw_cache: str) -> bool:
    """Return whether `raw_cache` is a native-OS path whose nearest existing ancestor is writable."""
    cleaned = raw_cache.strip()
    if not cleaned or remote_is_foreign_os_path(cleaned):
        return False
    candidate = Path(cleaned).expanduser()
    if not candidate.is_absolute():
        return False
    probe = candidate
    while not probe.exists():
        if probe.parent == probe:
            return False
        probe = probe.parent
    return probe.is_dir() and os.access(probe, os.W_OK)


def strip_remote_workflow_spec_class_suffix(workflow_spec: str) -> str:
    """Strip a trailing `:ClassName` suffix while preserving Windows drive-letter colons."""
    cleaned = workflow_spec.strip()
    if not cleaned or ":" not in cleaned:
        return cleaned
    prefix, _, suffix = cleaned.rpartition(":")
    if (
        prefix
        and suffix
        and "/" not in suffix
        and "\\" not in suffix
        and not (
            len(cleaned) >= 2 and cleaned[0].isalpha() and cleaned[1] == ":" and len(prefix) == 1
        )
    ):
        return prefix
    return cleaned


def reconcile_remote_workflow_record(
    raw_record: Mapping[str, object],
    *,
    session_directory: Path | None = None,
) -> tuple[dict[str, object], str, bool]:
    """Reconcile `state` and `standby_live` against actual remote host PIDs and directory ownership."""
    reconciled = dict(raw_record)
    raw_state = str(reconciled.get("state") or "")
    relocated = session_directory is not None and is_remote_relocated_session_directory(
        session_directory, reconciled
    )
    if relocated:
        if session_directory is not None and session_directory.parent.name != "subworkflows":
            reconciled["session_name"] = session_directory.name
        effective_state = "stopped" if raw_state == "running" else raw_state
        standby_live = False
    else:
        host_alive = is_remote_process_alive(
            reconciled.get("pid"), reconciled.get("process_created_at")
        )
        effective_state = (
            "interrupted" if (raw_state == "running" and not host_alive) else raw_state
        )
        standby_live = is_remote_process_alive(
            reconciled.get("standby_pid"), reconciled.get("standby_created_at")
        )
    if raw_state:
        reconciled["state"] = effective_state
    reconciled["remote_standby_live"] = standby_live
    return reconciled, effective_state, standby_live


def is_remote_process_alive(pid_value: object, created_at_value: object = None) -> bool:
    """Return whether `pid_value` is a live non-zombie process on this remote machine."""
    if not isinstance(pid_value, int) or isinstance(pid_value, bool) or pid_value <= 0:
        return False
    expected_created_at: float | None = None
    if (
        isinstance(created_at_value, (int, float))
        and not isinstance(created_at_value, bool)
        and math.isfinite(float(created_at_value))
        and float(created_at_value) > 0.0
    ):
        expected_created_at = float(created_at_value)

    if os.name == "nt":
        if WINDOWS_KERNEL32 is None:
            return False
        handle = WINDOWS_KERNEL32.OpenProcess(0x1000, False, pid_value)
        if not handle:
            return bool(ctypes.get_last_error() == 5)
        try:
            exit_code = ctypes.c_ulong(0)
            if not WINDOWS_KERNEL32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return bool(exit_code.value == 259)
        finally:
            WINDOWS_KERNEL32.CloseHandle(handle)

    try:
        os.kill(pid_value, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    except OSError:
        return False

    proc_stat_path = Path(f"/proc/{pid_value}/stat")
    if proc_stat_path.is_file():
        with suppress(OSError, ValueError):
            stat_text = proc_stat_path.read_text(encoding="utf-8", errors="replace")
            close_paren = stat_text.rfind(")")
            if close_paren != -1:
                fields = stat_text[close_paren + 2 :].split()
                if fields and fields[0] == "Z":
                    return False
                if expected_created_at is not None and len(fields) > 19:
                    boot_epoch = read_linux_boot_time_seconds()
                    clock_ticks = int(os.sysconf("SC_CLK_TCK"))
                    if boot_epoch is not None and clock_ticks > 0:
                        process_start = boot_epoch + (int(fields[19]) / float(clock_ticks))
                        if abs(process_start - expected_created_at) > 5.0:
                            return False
    return True


def read_linux_boot_time_seconds() -> float | None:
    """Parse `btime` epoch seconds from `/proc/stat` on Linux hosts."""
    proc_global_stat = Path("/proc/stat")
    if not proc_global_stat.is_file():
        return None
    with suppress(OSError, ValueError):
        for raw_line in proc_global_stat.read_text(encoding="utf-8", errors="replace").splitlines():
            if raw_line.startswith("btime "):
                tokens = raw_line.split()
                if len(tokens) >= 2:
                    return float(tokens[1])
    return None


def list_remote_sessions_table(explicit_output_dir: str | None) -> list[list[str]]:
    """Collect `[session_name, workflow_name, workflow_state, remote_status]` rows on this host."""
    bindings = read_remote_session_bindings()
    search_roots = [
        Path(explicit_output_dir).expanduser() if explicit_output_dir else Path("./outputs")
    ]
    for bound_directory in bindings.values():
        if bound_directory not in search_roots:
            search_roots.append(bound_directory)

    workflows: dict[str, tuple[str, str, str]] = {}
    for root_directory in search_roots:
        if not root_directory.is_dir():
            continue
        for child_directory in sorted(root_directory.iterdir()):
            record_data = read_json_dictionary(child_directory / "runtime" / "workflow.json")
            if not record_data:
                continue
            name = child_directory.name
            if name not in workflows or bindings.get(name) == root_directory:
                _, reconciled_state, standby_live = reconcile_remote_workflow_record(
                    record_data,
                    session_directory=child_directory,
                )
                workflow_state = reconciled_state or "—"
                remote_status = (
                    "standby"
                    if standby_live
                    else ("running" if workflow_state == "running" else "stopped")
                )
                workflows[name] = (
                    str(record_data.get("workflow_name") or "—"),
                    workflow_state,
                    remote_status,
                )

    return [
        [name, *workflows.get(name, ("—", "—", "—"))]
        for name in sorted(set(bindings) | set(workflows))
    ]


def resolve_remote_session_directory(session_name: str, explicit_output_dir: str | None) -> Path:
    """Locate `<output_dir>/<session_name>` from explicit flag, `sessions.sqlite3`, or `./outputs`."""
    bindings = read_remote_session_bindings()
    candidates: list[Path] = []
    if explicit_output_dir:
        candidates.append(Path(explicit_output_dir).expanduser())
    if session_name in bindings:
        candidates.append(bindings[session_name])
    candidates.append(Path("./outputs"))
    for base_directory in candidates:
        candidate_directory = base_directory / session_name
        if (candidate_directory / "runtime" / "workflow.json").is_file():
            return candidate_directory.resolve()
    fallback = (
        Path(explicit_output_dir).expanduser()
        if explicit_output_dir
        else bindings.get(session_name, Path("./outputs"))
    )
    return (fallback / session_name).resolve()


def remote_user_state_directory() -> Path:
    """Resolve the ForeRSI user state directory across Linux, macOS, and Windows."""
    xdg_state = os.environ.get("XDG_STATE_HOME")
    if xdg_state:
        return Path(xdg_state) / "forersi"
    if os.name == "nt":
        local_appdata = os.environ.get("LOCALAPPDATA")
        if local_appdata:
            return Path(local_appdata) / "forersi"
        user_profile = os.environ.get("USERPROFILE")
        if user_profile:
            return Path(user_profile) / "AppData" / "Local" / "forersi"
        return Path.home() / "AppData" / "Local" / "forersi"
    return Path.home() / ".local" / "state" / "forersi"


def read_only_sqlite_uri(database_path: Path) -> str:
    """Build a cross-platform percent-encoded `file:///...?mode=ro` SQLite URI."""
    return f"{database_path.resolve().as_uri()}?mode=ro"


def read_remote_session_bindings() -> dict[str, Path]:
    """Read `session_name -> output_dir` mappings from the remote `sessions.sqlite3` index."""
    session_index_file = remote_user_state_directory() / "sessions.sqlite3"
    if not session_index_file.is_file():
        return {}
    bindings: dict[str, Path] = {}
    with suppress(Exception):
        connection = sqlite3.connect(read_only_sqlite_uri(session_index_file), uri=True)
        try:
            for name, directory in connection.execute(
                "SELECT session_name, output_dir FROM sessions"
            ):
                bindings[str(name)] = Path(str(directory))
        finally:
            connection.close()
    return bindings


def discover_remote_forersi_executable() -> Path | None:
    """Return the installed `forersi` CLI executable path on the remote host when present."""
    executable_name = "forersi.exe" if os.name == "nt" else "forersi"
    tool_bin_subdir = "Scripts" if os.name == "nt" else "bin"
    candidates: list[str | None] = [shutil.which("forersi")]
    uv_tool_bin_dir = os.environ.get("UV_TOOL_BIN_DIR")
    if uv_tool_bin_dir:
        candidates.append(str(Path(uv_tool_bin_dir) / executable_name))
    uv_tool_dir = os.environ.get("UV_TOOL_DIR")
    if uv_tool_dir:
        candidates.append(str(Path(uv_tool_dir) / "forersi" / tool_bin_subdir / executable_name))
    xdg_bin_home = os.environ.get("XDG_BIN_HOME")
    if xdg_bin_home:
        candidates.append(str(Path(xdg_bin_home) / executable_name))
    xdg_data_home = os.environ.get("XDG_DATA_HOME")
    if xdg_data_home:
        candidates.append(
            str(
                Path(xdg_data_home) / "uv" / "tools" / "forersi" / tool_bin_subdir / executable_name
            )
        )
    candidates.append(str(Path.home() / ".local" / "bin" / executable_name))
    candidates.append(
        str(
            Path.home()
            / ".local"
            / "share"
            / "uv"
            / "tools"
            / "forersi"
            / tool_bin_subdir
            / executable_name
        )
    )
    if os.name == "nt":
        appdata = os.environ.get("APPDATA")
        if appdata:
            candidates.append(
                str(Path(appdata) / "uv" / "tools" / "forersi" / "Scripts" / executable_name)
            )
        candidates.append(
            str(
                Path.home()
                / "AppData"
                / "Roaming"
                / "uv"
                / "tools"
                / "forersi"
                / "Scripts"
                / executable_name
            )
        )
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    return None


def discover_remote_forersi_python() -> str:
    """Resolve the Python interpreter backing the remote `forersi` installation."""
    cli_path = discover_remote_forersi_executable()
    uv_tool_dir = os.environ.get("UV_TOOL_DIR")
    if os.name == "nt":
        windows_candidates: list[Path] = []
        if cli_path is not None:
            windows_candidates.append(cli_path.with_name("python.exe"))
            windows_candidates.append(cli_path.parent.parent / "Scripts" / "python.exe")
        if uv_tool_dir:
            windows_candidates.append(Path(uv_tool_dir) / "forersi" / "Scripts" / "python.exe")
        appdata = os.environ.get("APPDATA")
        if appdata:
            windows_candidates.append(
                Path(appdata) / "uv" / "tools" / "forersi" / "Scripts" / "python.exe"
            )
        windows_candidates.append(
            Path.home()
            / "AppData"
            / "Roaming"
            / "uv"
            / "tools"
            / "forersi"
            / "Scripts"
            / "python.exe"
        )
        for candidate in windows_candidates:
            if candidate.is_file():
                return str(candidate)
        return sys.executable

    if cli_path is not None:
        with suppress(OSError):
            with cli_path.open("rb") as handle:
                header_bytes = handle.read(1024)
            interpreter = extract_shebang_python_interpreter(header_bytes)
            if interpreter is not None and Path(interpreter).is_file():
                return interpreter
    posix_candidates: list[Path] = []
    if uv_tool_dir:
        posix_candidates.append(Path(uv_tool_dir) / "forersi" / "bin" / "python")
    xdg_data_home = os.environ.get("XDG_DATA_HOME")
    if xdg_data_home:
        posix_candidates.append(Path(xdg_data_home) / "uv" / "tools" / "forersi" / "bin" / "python")
    posix_candidates.append(
        Path.home() / ".local" / "share" / "uv" / "tools" / "forersi" / "bin" / "python"
    )
    for candidate in posix_candidates:
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def extract_shebang_python_interpreter(header_bytes: bytes) -> str | None:
    """Extract a Python executable path from a POSIX `#!` line or `#!/bin/sh` `exec` trampoline."""
    if not header_bytes.startswith(b"#!"):
        return None
    lines = header_bytes.decode("utf-8", errors="replace").splitlines()
    if not lines:
        return None
    shebang_line = lines[0][2:].strip()
    try:
        shebang_tokens = shlex.split(shebang_line)
    except ValueError:
        shebang_tokens = shebang_line.split()
    if not shebang_tokens:
        return None

    candidate: str | None = None
    first_name = Path(shebang_tokens[0]).name.lower()
    if first_name == "env":
        for token in shebang_tokens[1:]:
            if not token.startswith("-") and "=" not in token:
                candidate = token
                break
    elif first_name in ("sh", "dash", "bash"):
        for raw_line in lines[1:6]:
            stripped = raw_line.strip()
            if "exec" not in stripped:
                continue
            try:
                exec_tokens = shlex.split(stripped)
            except ValueError:
                continue
            if len(exec_tokens) >= 2 and exec_tokens[0] == "exec":
                candidate = exec_tokens[1]
                break
    else:
        candidate = shebang_tokens[0]

    if candidate and "python" in Path(candidate).name.lower():
        return candidate
    return None


def build_remote_forersi_cli_command(
    *subcommand_tokens: str,
    session_name: str,
    session_directory: Path,
) -> list[str]:
    """Construct a remote `forersi <subcommand> --session ... --output-dir ...` argv vector."""
    cli_path = discover_remote_forersi_executable()
    launcher = (
        [str(cli_path)]
        if cli_path is not None
        else [discover_remote_forersi_python(), "-m", "forersi"]
    )
    return [
        *launcher,
        *subcommand_tokens,
        "--session",
        session_name,
        "--output-dir",
        str(session_directory.parent),
    ]


def snapshot_sqlite_database_bytes(database_path: Path) -> bytes:
    """Copy a live WAL-mode SQLite database into a consistent single-file byte snapshot."""
    with tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False) as temp_handle:
        temp_database_path = Path(temp_handle.name)
    try:
        source_connection = sqlite3.connect(
            read_only_sqlite_uri(database_path), uri=True, timeout=10.0
        )
        try:
            destination_connection = sqlite3.connect(temp_database_path)
            try:
                source_connection.backup(destination_connection)
            finally:
                destination_connection.close()
        finally:
            source_connection.close()
        return temp_database_path.read_bytes()
    finally:
        with suppress(OSError):
            temp_database_path.unlink(missing_ok=True)


def read_json_dictionary(json_path: Path) -> dict[str, object]:
    """Read `json_path` as a JSON object dictionary, returning `{}` on missing or corrupt data."""
    with suppress(Exception):
        if json_path.is_file():
            parsed = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                return parsed
    return {}


def write_atomic_remote_bytes(destination: Path, data: bytes) -> None:
    """Write `data` to `destination` via a private sibling staging file and atomic `os.replace`."""
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    staging_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=str(destination.parent),
            delete=False,
        ) as temporary:
            staging_path = Path(temporary.name)
            temporary.write(data)
        for retry_delay in (*WINDOWS_REPLACE_RETRY_DELAYS_SECONDS, None):
            try:
                os.replace(staging_path, destination)
                break
            except OSError as error:
                if (
                    os.name != "nt"
                    or getattr(error, "winerror", None) not in WINDOWS_TRANSIENT_REPLACE_WINERRORS
                    or retry_delay is None
                ):
                    raise
                try:
                    is_type_mismatch = stat.S_ISDIR(staging_path.stat().st_mode) != stat.S_ISDIR(
                        destination.stat().st_mode
                    )
                except OSError:
                    is_type_mismatch = False
                if is_type_mismatch:
                    raise
                time.sleep(retry_delay)
    finally:
        if staging_path is not None:
            with suppress(OSError):
                staging_path.unlink(missing_ok=True)


def emit_protocol_frame(payload: Mapping[str, object]) -> None:
    """Write one UTF-8 `FORERSI_SYNC:` JSON frame line to stdout regardless of remote locale."""
    encoded_line = (
        REMOTE_PROTOCOL_PREFIX + json.dumps(dict(payload), separators=(",", ":")) + "\n"
    ).encode("utf-8")
    sys.stdout.buffer.write(encoded_line)
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    run_remote_stdio_responder()

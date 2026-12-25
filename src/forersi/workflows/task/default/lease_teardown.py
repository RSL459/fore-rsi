# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner hardware experiment lease process teardown and interrupted-lease release.

Owns local process-tree termination (`psutil` descendants, POSIX process-group signals, Windows
`taskkill /T /F`), bounded remote/cloud `cleanup_command` execution with atomic log capture
(`<session>/runtime/hooks/lease_cleanup-<id>.log`), unit-collision protection on failed remote
teardown, Watchdog kick/invalidation lease reclamation, and `Experimenter.release_interrupted_lease`:

    kick_and_respawn / repair_pool(invalidate) / quota_failover / return_queued_experiment
        --> teardown_experiment_lease(table, exploration_id, ...)
            --> terminate_local_pid_tree(lease.pid) + run_lease_cleanup_command(lease.cleanup_command)
                +-- [PID dead & cleanup exit 0] --> free units from active_leases, update pool & wake
                +-- [cleanup failed / timeout]  --> retain lease as interrupted=True with
                                                    last_cleanup_status & alert Watchdog/Experimenter
                    --> Experimenter verifies host --> verify_and_release_interrupted_lease(...)
"""

from __future__ import annotations

import asyncio
import os
import re
import signal
import socket
import sys
from collections.abc import Iterable, Mapping
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import psutil

from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS, terminate_process_tree
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationPool,
)

from .checkpoint import EvaluationMode, checkpoint_file_path, load_checkpoint, save_checkpoint
from .promotion_hooks import HOOKS_DIR_NAME, publish_runtime_hook_alert

if TYPE_CHECKING:
    from .checkpoint import EvaluationMode
    from .experimenter_driver import ExperimentLeaseTable

type InterruptedLeaseDisposition = Literal["requeue", "bounce", "retire"]

__all__ = [
    "LEASE_CLEANUP_TIMEOUT_SECONDS",
    "InterruptedLeaseDisposition",
    "drain_active_experiment_leases",
    "find_units_requiring_cleanup_command",
    "is_pid_alive",
    "lease_cleanup_log_path",
    "run_lease_cleanup_command",
    "teardown_experiment_lease",
    "teardown_invalidated_node_lease",
    "teardown_kicked_explorer_slot_lease",
    "teardown_owner_experiment_leases",
    "teardown_saved_checkpoint_leases",
    "terminate_local_pid_tree",
    "verify_and_release_interrupted_lease",
]

# Covers a WAN SSH connection handshake + remote PGID signal or cloud session stop CLI call
# without allowing a hung network endpoint to stall Watchdog kick_and_respawn or pool repair.
LEASE_CLEANUP_TIMEOUT_SECONDS = 20.0

CLOUD_POOL_UNIT_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:colab|colab_pool|colab-pool|runpod|vastai|modal|sagemaker|vertex)(?:[^a-z0-9]|$)|云端",
    re.IGNORECASE,
)
REMOTE_TRANSPORT_UNIT_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:ssh|jumphost|proxyjump|remote|slurm|sbatch|srun|kubectl|cloud|cluster|server_eval_slot)(?:[^a-z0-9]|$)"
    r"|(?:^|(?<=[\s(\[{'\",;:=]))[a-z_][a-z0-9._-]{0,31}@"
    r"(?!(?:v?\d+(?:[.-]|$)|(?:latest|next|canary|beta|alpha|rc|stable|nightly|experimental|dev|main|master|head|sha256)\b))"
    r"(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)*[a-z0-9-]*[a-z][a-z0-9-]*(?=$|[\s)\]}'\",;:/])"
    r"|远端|远程|集群",
    re.IGNORECASE,
)
NAMED_REMOTE_HOST_RE = re.compile(
    r"(?:^|[^a-z0-9])(zxcpu\d+|dsftrain\d*|dgx\d+)(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)
OFF_BOX_COMMAND_RE = re.compile(
    r"""(?:^|[;&|()\s`'"])(?:[^\s;&|()`'"]*/)?(?:ssh|colab-pool|colab|sbatch|srun|kubectl)(?:['"])?(?:\s|$)""",
)
IPV4_CANDIDATE_RE = re.compile(
    r"(?<![.\w-])(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?![.\w-])",
)
SOFTWARE_VERSION_PREFIX_RE = re.compile(
    r"(?:linux|kernel|darwin|macos|windows|ubuntu|debian|centos|rhel|rocky"
    r"|cuda|cudnn|tensorrt|nccl|rocm|driver|pytorch|torch|tensorflow|jax|triton"
    r"|onnx(?:runtime(?:-[a-z0-9]+)?)?|python|node(?:\.js)?|npm|pnpm|yarn|bun|deno"
    r"|rust|cargo|golang|gcc|g\+\+|clang|llvm|cmake|glibc|openmpi|mpich"
    r"|version|ver|release|build)"
    r"\s*(?:v|=|:|@)?\s*$",
    re.IGNORECASE,
)
SCOPED_PACKAGE_AT_PREFIX_RE = re.compile(
    r"@[a-z0-9._-]+/[a-z0-9._-]+@$",
    re.IGNORECASE,
)


# ------------------------------------------------------------------
# Primary lease teardown and Experimenter interrupted-lease release entry points
# ------------------------------------------------------------------


async def teardown_experiment_lease(
    table: ExperimentLeaseTable,
    exploration_id: str,
    *,
    reason: str,
    requeue: bool = False,
    deferred: bool = False,
    retire_reason: str | None = None,
    bounce_reason: str | None = None,
    preserve_shared_siblings: bool = True,
    owner_confirmed_released: bool = False,
) -> tuple[bool, str]:
    """Reap local process tree, execute registered `cleanup_command`, and reconcile hardware units."""
    workflow = table.workflow
    eid = exploration_id.strip()
    lease = table.active_leases.get(eid)
    local_dead = True
    cmd_ok = True
    status_summary = "no_active_lease"

    if lease is not None:
        sibling_leases = (
            [other for other_id, other in table.active_leases.items() if other_id != eid]
            if preserve_shared_siblings
            else []
        )
        same_owner_unit_retained = bool(
            owner_confirmed_released
            and lease.owner
            and any(
                other.owner == lease.owner and bool(set(other.units) & set(lease.units))
                for other in sibling_leases
            )
        )
        pid_shared = same_owner_unit_retained or bool(
            lease.pid is not None and any(other.pid == lease.pid for other in sibling_leases)
        )
        cleanup_shared = same_owner_unit_retained or bool(
            lease.cleanup_command
            and any(other.cleanup_command == lease.cleanup_command for other in sibling_leases)
        )
        if pid_shared:
            local_dead = True
        else:
            local_dead = await terminate_local_pid_tree(lease.pid)
        if lease.cleanup_command and not cleanup_shared:
            cmd_ok, status_summary, _ = await run_lease_cleanup_command(
                workflow.session_directory,
                workflow.runtime_directory,
                eid,
                lease.cleanup_command,
                reason=reason,
            )
        elif pid_shared or cleanup_shared:
            status_summary = "shared_pipeline_sibling_preserved"
        else:
            status_summary = (
                "local_pid_terminated" if lease.pid is not None else "no_tracked_process"
            )

    if eid in table.fifo_queue:
        table.fifo_queue.remove(eid)

    if retire_reason is not None:
        table.queued_modes.pop(eid, None)
        with suppress(FileNotFoundError):
            workflow.exploration_pool.update(
                eid,
                status="retired",
                branch_stop_reason=retire_reason,
            )
        if ev := table.item_events.get(eid):
            ev.set()
    elif bounce_reason is not None:
        table.queued_modes.pop(eid, None)
        with suppress(FileNotFoundError):
            workflow.exploration_pool.update(
                eid,
                status="exploring",
                experiment_summary=bounce_reason,
            )
        if ev := table.item_events.get(eid):
            ev.set()

    if lease is None or (local_dead and cmd_ok):
        had_lease = table.active_leases.pop(eid, None) is not None
        if had_lease:
            table.deferred_until_queue_change.clear()
        if deferred:
            table.deferred_until_queue_change.add(eid)
        if requeue and retire_reason is None and bounce_reason is None:
            with suppress(FileNotFoundError):
                item = workflow.exploration_pool.get(eid)
                if item.status == "experimenting":
                    workflow.exploration_pool.update(eid, status="queued_for_experiment")
                if item.status in ("queued_for_experiment", "experimenting") and (
                    eid not in table.fifo_queue
                ):
                    table.fifo_queue.append(eid)
        workflow.save_checkpoint()
        table.notify_queue()
        return True, status_summary

    failure_detail = f"cleanup_incomplete ({reason}): local_pid_dead={local_dead}, {status_summary}"
    lease.interrupted = True
    lease.last_cleanup_status = failure_detail
    lease.due_at_monotonic = 0.0
    workflow.save_checkpoint()
    alert = (
        f"Experiment lease #{eid} (units={list(lease.units)}) retained as interrupted after "
        f"incomplete cleanup: {failure_detail}"
    )
    publish_runtime_hook_alert(workflow, alert)
    table.notify_queue()
    return False, failure_detail


async def teardown_owner_experiment_leases(
    table: ExperimentLeaseTable,
    owner_name: str,
    *,
    reason: str,
    requeue: bool = True,
) -> list[tuple[str, bool, str]]:
    """Run bounded teardown across every active hardware lease owned by `owner_name`."""
    owned_eids = [
        eid for eid, lease in list(table.active_leases.items()) if lease.owner == owner_name
    ]
    results: list[tuple[str, bool, str]] = []
    for idx, eid in enumerate(owned_eids):
        ok, summary = await teardown_experiment_lease(
            table,
            eid,
            reason=reason,
            requeue=requeue,
            preserve_shared_siblings=(idx + 1 < len(owned_eids)),
        )
        results.append((eid, ok, summary))
    return results


async def drain_active_experiment_leases(
    table: ExperimentLeaseTable,
    *,
    reason: str,
    requeue: bool,
) -> list[tuple[str, bool, str]]:
    """Concurrently tear down all remaining active experiment leases on terminal session stop."""
    active_eids = list(table.active_leases)
    if not active_eids:
        return []
    outcomes = await asyncio.gather(
        *(
            teardown_experiment_lease(
                table,
                eid,
                reason=reason,
                requeue=requeue,
                preserve_shared_siblings=False,
            )
            for eid in active_eids
        )
    )
    return [(eid, ok, summary) for eid, (ok, summary) in zip(active_eids, outcomes, strict=True)]


async def teardown_saved_checkpoint_leases(
    session_directory: Path,
    *,
    reason: str,
    retire: bool = False,
) -> list[tuple[str, bool, str]]:
    """Tear down persisted `checkpoint.json` `interrupted_runs` leases on explicit stop or delete."""
    ckpt_file = checkpoint_file_path(session_directory)
    if not ckpt_file.is_file():
        return []
    try:
        ckpt = load_checkpoint(session_directory)
    except (OSError, ValueError, TypeError, KeyError):
        return []
    if not ckpt.interrupted_runs:
        return []

    runtime_dir = session_directory / WorkflowConfig.RUNTIME_DIR_NAME
    active_items = list(ckpt.interrupted_runs.items())

    async def _teardown_one(eid: str, saved_pid: int | None, cleanup_cmd: str) -> tuple[bool, str]:
        local_dead = await terminate_local_pid_tree(saved_pid)
        if cleanup_cmd:
            cmd_ok, status_summary, _ = await run_lease_cleanup_command(
                session_directory,
                runtime_dir,
                eid,
                cleanup_cmd,
                reason=reason,
            )
        else:
            cmd_ok = True
            status_summary = (
                "local_pid_terminated" if saved_pid is not None else "no_tracked_process"
            )
        if local_dead and cmd_ok:
            return True, status_summary
        return (
            False,
            f"cleanup_incomplete ({reason}): local_pid_dead={local_dead}, {status_summary}",
        )

    outcomes = await asyncio.gather(
        *(_teardown_one(eid, saved.pid, saved.cleanup_command) for eid, saved in active_items)
    )
    has_pool_db = (session_directory / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file()
    pool = ExplorationPool(session_directory) if has_pool_db and not retire else None
    results: list[tuple[str, bool, str]] = []
    requeued_front: list[tuple[str, EvaluationMode]] = []
    for (eid, saved), (ok, summary) in zip(active_items, outcomes, strict=True):
        results.append((eid, ok, summary))
        if ok:
            ckpt.interrupted_runs.pop(eid, None)
            if pool is not None:
                with suppress(FileNotFoundError, OSError, ValueError):
                    if pool.get(eid).status == "experimenting":
                        pool.update(eid, status="queued_for_experiment")
                        requeued_front.append((eid, saved.evaluation_mode or "full"))
        else:
            saved.interrupted = True
            saved.last_cleanup_status = summary
    if requeued_front:
        requeued_ids = {eid for eid, _ in requeued_front}
        ckpt.queued_experiments = [
            *requeued_front,
            *(pair for pair in ckpt.queued_experiments if pair[0] not in requeued_ids),
        ]
    with suppress(OSError, ValueError):
        save_checkpoint(session_directory, ckpt)
    return results


def find_units_requiring_cleanup_command(
    unit_ids: Iterable[str],
    resource_units: Mapping[str, str],
    *,
    experiment_commands: Iterable[str] = (),
) -> list[str]:
    """Require cleanup for remote hosts and restored leases whose hosts are unknown."""
    normalized_units = [u.strip() for u in unit_ids if u and u.strip()]
    if not normalized_units:
        return []
    local_host = ""
    with suppress(OSError):
        local_host = socket.gethostname().split(".", 1)[0].strip().lower()

    commands_cross_host = any(OFF_BOX_COMMAND_RE.search(cmd) for cmd in experiment_commands if cmd)
    flagged: list[str] = []
    for uid in normalized_units:
        # Checkpoints retain the cleanup command but not withdrawn host descriptions.
        if uid not in resource_units:
            flagged.append(uid)
            continue
        desc = resource_units[uid]
        combined = f"{uid} {desc}"
        if (
            CLOUD_POOL_UNIT_RE.search(combined)
            or REMOTE_TRANSPORT_UNIT_RE.search(combined)
            or contains_remote_ipv4_address(combined)
        ):
            flagged.append(uid)
            continue
        named_hosts = {m.group(1).lower() for m in NAMED_REMOTE_HOST_RE.finditer(combined)}
        if named_hosts and any(host != local_host for host in named_hosts):
            flagged.append(uid)
            continue
        if commands_cross_host:
            flagged.append(uid)
    return flagged


async def teardown_kicked_explorer_slot_lease(
    table: ExperimentLeaseTable,
    *,
    active_item_id: str | None,
    explorer_member_name: str,
    kick_reason: str,
    preserve_node: bool = False,
) -> None:
    """Tear down any queued or running experiment lease held by an `ExplorerSlot` being kicked."""
    if not active_item_id or active_item_id == BASELINE_ID:
        return
    with suppress(FileNotFoundError):
        item = table.workflow.exploration_pool.get(active_item_id)
        if (
            active_item_id in table.active_leases
            or active_item_id in table.fifo_queue
            or item.status in ("queued_for_experiment", "experimenting")
        ):
            if preserve_node:
                table.workflow.exploration_pool.update(active_item_id, experiment_result=None)
                await teardown_experiment_lease(
                    table,
                    active_item_id,
                    reason=f"Watchdog preserve_node kick on {explorer_member_name}: {kick_reason}",
                    bounce_reason=(
                        f"Interrupted for clean Turn-1 continuation ({explorer_member_name}): "
                        f"{kick_reason}"
                    ),
                )
            else:
                await teardown_experiment_lease(
                    table,
                    active_item_id,
                    reason=f"Watchdog kick on {explorer_member_name}: {kick_reason}",
                    retire_reason=f"Watchdog circuit-breaker respawn: {kick_reason}",
                )


async def teardown_invalidated_node_lease(
    table: ExperimentLeaseTable,
    exploration_id: str,
    *,
    invalidation_reason: str,
) -> None:
    """Tear down any queued or running experiment lease before Watchdog invalidates `exploration_id`."""
    eid = exploration_id.strip().lstrip("#")
    if not eid or eid == BASELINE_ID:
        return
    with suppress(FileNotFoundError):
        item = table.workflow.exploration_pool.get(eid)
        if (
            eid in table.active_leases
            or eid in table.fifo_queue
            or item.status in ("queued_for_experiment", "experimenting")
        ):
            await teardown_experiment_lease(
                table,
                eid,
                reason=f"Watchdog invalidated node #{eid}: {invalidation_reason}",
                bounce_reason=(
                    f"Invalidated by Watchdog: {invalidation_reason}"
                    if item.status in ("queued_for_experiment", "experimenting")
                    else None
                ),
            )


async def verify_and_release_interrupted_lease(
    table: ExperimentLeaseTable,
    exploration_id: str,
    *,
    experimenter_name: str,
    verification_note: str,
    disposition: InterruptedLeaseDisposition = "requeue",
    run_cleanup_command: bool = True,
) -> dict[str, object]:
    """Verify local/remote process termination and release an interrupted hardware lease directly.

    Raises `ValueError` (converted to `ToolError` by `ExperimenterAgent.release_interrupted_lease`)
    whenever `verification_note` is empty, `#0` is asked to retire, `cleanup_command` fails while
    `run_cleanup_command=True`, or `lease.pid` remains alive locally.
    """
    workflow = table.workflow
    eid = exploration_id.strip()
    cleaned_note = verification_note.strip()
    if not cleaned_note:
        raise ValueError(
            "`verification_note` must state how you verified process and device cleanup."
        )
    if eid == BASELINE_ID and disposition == "retire":
        raise ValueError(
            "Baseline `#0` cannot be retired; use `disposition='requeue'` or `'bounce'`."
        )

    lease = table.active_leases.get(eid)
    still_leased_elsewhere = {
        u for other_id, other in table.active_leases.items() if other_id != eid for u in other.units
    }
    freed_units: list[str] = (
        [u for u in lease.units if u not in still_leased_elsewhere] if lease is not None else []
    )
    eval_mode: EvaluationMode = lease.evaluation_mode if lease is not None else "full"
    cleanup_status = "verified_by_experimenter"

    if lease is not None:
        sibling_leases = [
            other for other_id, other in table.active_leases.items() if other_id != eid
        ]
        cleanup_shared = bool(
            lease.cleanup_command
            and any(other.cleanup_command == lease.cleanup_command for other in sibling_leases)
        )
        pid_shared = bool(
            lease.pid is not None and any(other.pid == lease.pid for other in sibling_leases)
        )
        if run_cleanup_command and lease.cleanup_command and not cleanup_shared:
            cmd_ok, cmd_status, _ = await run_lease_cleanup_command(
                workflow.session_directory,
                workflow.runtime_directory,
                eid,
                lease.cleanup_command,
                reason=f"Experimenter release_interrupted_lease ({experimenter_name}): {cleaned_note}",
            )
            cleanup_status = cmd_status
            if not cmd_ok:
                lease.interrupted = True
                lease.last_cleanup_status = cmd_status
                workflow.save_checkpoint()
                raise ValueError(
                    f"Registered `cleanup_command` did not exit 0 ({cmd_status}). "
                    "Inspect the target host/session directly; once the remote process is "
                    "confirmed exited and units are clean, call `release_interrupted_lease` "
                    "with `run_cleanup_command=False` and record the verification evidence."
                )
        if lease.pid is not None and not pid_shared and is_pid_alive(lease.pid):
            local_dead = await terminate_local_pid_tree(lease.pid)
            if not local_dead:
                raise ValueError(
                    f"Local PID {lease.pid} for `#{eid}` is still alive; terminate it before "
                    f"releasing leased units {list(lease.units)}."
                )
        table.active_leases.pop(eid, None)
        table.deferred_until_queue_change.clear()

    with suppress(FileNotFoundError):
        item = workflow.exploration_pool.get(eid)
        if item.status in ("experimenting", "queued_for_experiment"):
            if disposition == "requeue":
                workflow.exploration_pool.update(eid, status="queued_for_experiment")
                table.enqueue_experiment(eid, evaluation_mode=eval_mode)
            elif disposition == "retire":
                table.return_queued_item(eid, reason=cleaned_note, retire=True)
            else:
                table.return_queued_item(eid, reason=cleaned_note, retire=False)

    workflow.save_checkpoint()
    workflow.explorers.wake_all()
    table.notify_queue()
    return {
        "released_exploration_id": eid,
        "freed_units": freed_units,
        "disposition": disposition,
        "cleanup_status": cleanup_status,
    }


# ------------------------------------------------------------------
# Read-only log path query and bounded cross-platform process cleanup
# ------------------------------------------------------------------


def lease_cleanup_log_path(runtime_directory: Path, exploration_id: str) -> Path:
    """Return `<session>/runtime/hooks/lease_cleanup-<id>.log`."""
    return (
        runtime_directory / HOOKS_DIR_NAME / f"lease_cleanup-{exploration_id.strip()}.log"
    ).resolve()


async def run_lease_cleanup_command(
    session_directory: Path,
    runtime_directory: Path,
    exploration_id: str,
    command: str,
    *,
    reason: str,
    timeout_seconds: float = LEASE_CLEANUP_TIMEOUT_SECONDS,
) -> tuple[bool, str, Path]:
    """Execute a lease's registered shell `cleanup_command` with hard timeout and atomic log capture."""
    eid = exploration_id.strip()
    log_path = lease_cleanup_log_path(runtime_directory, eid)
    session_dir_str = str(session_directory.resolve())
    env = {
        **os.environ,
        "PYTHONUTF8": "1",
        "FRSI_SESSION_DIR": session_dir_str,
        "FRSI_EXPLORATION_ID": eid,
    }
    timed_out = False
    exit_code: int | None = None
    output_text = ""
    launch_error = ""

    try:
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=session_dir_str,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
            start_new_session=(sys.platform != "win32"),
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        try:
            async with asyncio.timeout(timeout_seconds):
                raw_out, _ = await proc.communicate()
            output_text = raw_out.decode("utf-8", errors="replace")
            exit_code = proc.returncode
        except TimeoutError:
            timed_out = True
            await terminate_process_tree(proc, timeout=1.0)
            if proc.stdout is not None:
                with suppress(OSError, RuntimeError, TimeoutError):
                    async with asyncio.timeout(0.5):
                        partial = await proc.stdout.read()
                    output_text = partial.decode("utf-8", errors="replace")
            exit_code = proc.returncode
    except OSError as error:
        launch_error = str(error)

    log_lines = [
        f"exploration_id: {eid}",
        f"reason: {reason}",
        f"cleanup_command: {command}",
        f"timeout_seconds: {timeout_seconds}",
        f"timed_out: {timed_out}",
        f"exit_code: {exit_code}",
    ]
    if launch_error:
        log_lines.append(f"launch_error: {launch_error}")
    log_lines.append("--- output ---")
    log_lines.append(output_text.rstrip())
    write_private_text(log_path, "\n".join(log_lines).rstrip() + "\n")

    if launch_error:
        return False, f"launch_error ({launch_error}; log: {log_path})", log_path
    if timed_out:
        return (
            False,
            f"timed_out after {timeout_seconds:.0f}s (log: {log_path})",
            log_path,
        )
    if exit_code == 0:
        return True, f"cleanup_succeeded (exit 0; log: {log_path})", log_path
    return False, f"cleanup_exit_{exit_code} (log: {log_path})", log_path


async def terminate_local_pid_tree(
    pid: int | None,
    *,
    grace_seconds: float = 1.5,
) -> bool:
    """Terminate a detached local `pid` and its recursive children across macOS, Linux, and Windows.

    Returns `True` once `pid` is confirmed dead (or was `None` / already exited). Never signals the
    current ForeRSI host PID or process group.
    """
    host_pid = os.getpid()
    if pid is None or pid <= 0 or pid == host_pid:
        return True
    if not is_pid_alive(pid):
        return True

    seen_children: dict[int, psutil.Process] = {}
    root_proc: psutil.Process | None = None
    with suppress(psutil.Error, OSError):
        root_proc = psutil.Process(pid)
        for child in root_proc.children(recursive=True):
            if child.pid != host_pid:
                seen_children.setdefault(child.pid, child)

    is_safe_pgrp_leader = False
    if sys.platform != "win32":
        with suppress(ProcessLookupError, PermissionError, OSError):
            target_pgid = os.getpgid(pid)
            host_pgid = os.getpgid(host_pid)
            is_safe_pgrp_leader = target_pgid == pid and target_pgid != host_pgid

    if grace_seconds > 0:
        if sys.platform != "win32":
            if is_safe_pgrp_leader:
                with suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(pid, signal.SIGTERM)
            else:
                with suppress(ProcessLookupError, PermissionError, OSError):
                    os.kill(pid, signal.SIGTERM)
        elif root_proc is not None:
            with suppress(psutil.Error, OSError):
                root_proc.terminate()
        for child in seen_children.values():
            with suppress(psutil.Error, OSError):
                child.terminate()

        wait_targets = [
            *(list(seen_children.values())),
            *([root_proc] if root_proc is not None else []),
        ]
        if wait_targets:
            with suppress(psutil.Error, OSError):
                await asyncio.to_thread(psutil.wait_procs, wait_targets, timeout=grace_seconds)

    if is_pid_alive(pid) or any(is_pid_alive(cid) for cid in seen_children):
        if root_proc is not None:
            with suppress(psutil.Error, OSError):
                for child in root_proc.children(recursive=True):
                    if child.pid != host_pid:
                        seen_children.setdefault(child.pid, child)
        if sys.platform == "win32":
            with suppress(OSError):
                killer = await asyncio.create_subprocess_exec(
                    "taskkill",
                    "/T",
                    "/F",
                    "/PID",
                    str(pid),
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                    creationflags=BACKGROUND_PROCESS_FLAGS,
                )
                with suppress(TimeoutError, OSError):
                    async with asyncio.timeout(2.5):
                        await killer.wait()
        elif is_safe_pgrp_leader:
            with suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(pid, signal.SIGKILL)
        else:
            with suppress(ProcessLookupError, PermissionError, OSError):
                os.kill(pid, signal.SIGKILL)

        for child in seen_children.values():
            with suppress(psutil.Error, OSError):
                child.kill()
        wait_targets = [
            *(list(seen_children.values())),
            *([root_proc] if root_proc is not None else []),
        ]
        if wait_targets:
            with suppress(psutil.Error, OSError):
                await asyncio.to_thread(psutil.wait_procs, wait_targets, timeout=1.0)

    return not is_pid_alive(pid)


def is_pid_alive(pid: int | None) -> bool:
    """Return `True` when local `pid` exists and has not exited."""
    if pid is None or isinstance(pid, bool) or pid <= 0:
        return False
    # On Windows signal 0 is CTRL_C_EVENT and depends on the host console.
    try:
        return psutil.pid_exists(pid)
    except PermissionError:
        return True
    except (OSError, ValueError, OverflowError):
        return False


def contains_remote_ipv4_address(text: str) -> bool:
    """Return `True` when `text` contains a non-loopback IPv4 address outside software version strings."""
    for match in IPV4_CANDIDATE_RE.finditer(text):
        octets = tuple(int(group) for group in match.groups())
        if any(octet > 255 for octet in octets):
            continue
        if octets[0] in (0, 127) or octets == (255, 255, 255, 255) or octets[:2] == (169, 254):
            continue
        prefix = text[: match.start()]
        if SOFTWARE_VERSION_PREFIX_RE.search(prefix) or SCOPED_PACKAGE_AT_PREFIX_RE.search(prefix):
            continue
        return True
    return False

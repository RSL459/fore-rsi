# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""PTY-less `agy --print --output-format stream-json` background turn runner for Antigravity."""

from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.agent_runtimes.ephemeral import (
    spawn_headless_tree,
    terminate_ephemeral_tree,
    wait_for_leader_exit,
)

from .auth_gate import (
    ensure_agy_headless_auth,
    invalidate_agy_headless_auth,
    is_agy_session_auth_error,
)
from .native_status import RUNNER_DIR_ENV

if TYPE_CHECKING:
    from .runtime import AntigravityAgentRuntime

__all__ = [
    "build_agy_headless_command",
    "run_agy_headless_turn_loop",
    "stop_agy_headless_turn",
]


async def run_agy_headless_turn_loop(runtime: AntigravityAgentRuntime) -> None:
    """Drain queued and steered workflow turns via `agy --print --output-format stream-json`.

    Called by `AntigravityAgentRuntime.send_message` when `runtime.headless_active` is `True`.
    Holds `workflow_turn_active` across the full subprocess exit so `<uuid>.db` in
    `~/.gemini/antigravity*/conversations/` is released before the next turn or live TUI attach.

    Headless turn loop:
        select `queue` or `steers` --> `build_agy_headless_command` (`--conversation=<id>` if bound)
            --> `spawn_headless_tree` (0 PTYs, loads `.agents/mcp_config.json` & `hooks.json`)
            --> stream NDJSON (`init`, `step_update`, `result`) & persist `<member>.id`
            --> `wait_for_leader_exit` + `terminate_ephemeral_tree`
            --> settle `workflow_turn_active` once queues drain (or latch `runtime.failure`)
    """
    try:
        while not runtime.closed:
            async with runtime.changed:
                if runtime.failure is not None or (not runtime.has_ready_steers and not runtime.queue):
                    runtime.awaiting_turn_start = False
                    runtime.awaiting_start_deadline = None
                    runtime.active_turn = False
                    runtime.workflow_turn_active = False
                    runtime.completed_step_cancelled = False
                    runtime.changed.notify_all()
                    return
                prompt = runtime.begin_prompt("queue" if runtime.queue else "steer")
                runtime.active_turn = True
                runtime.workflow_turn_active = True
                runtime.awaiting_turn_start = False
                runtime.awaiting_start_deadline = None
                runtime.completed_step_cancelled = False
                runtime.headless_steer_preempted = False
                runtime.headless_awaiting_background = False
                runtime.headless_stop_error = None
                runtime.headless_in_flight_steps.clear()
                runtime.changed.notify_all()

            executable = runtime.headless_executable or await runtime.ensure_installed()
            runtime.headless_executable = executable
            command, env = build_agy_headless_command(runtime, executable, prompt)
            await ensure_agy_headless_auth(
                executable,
                env,
                cancel_check=lambda: runtime.closed or runtime.completed_step_cancelled,
                on_auth_state_change=lambda ok: runtime.notify_auth_required(not ok),
            )
            process, job = await spawn_headless_tree(
                command,
                cwd=Path.cwd(),
                env=env,
                stdin_mode=asyncio.subprocess.DEVNULL,
                stdout_mode=asyncio.subprocess.PIPE,
                stderr_mode=asyncio.subprocess.PIPE,
            )
            runtime.headless_process = process
            runtime.headless_job = job
            assert process.stdout is not None and process.stderr is not None
            stderr_task = asyncio.create_task(process.stderr.read())
            result_error: str | None = None
            try:
                result_error = await consume_agy_headless_stdout(runtime, process.stdout)
            except BaseException:
                await terminate_ephemeral_tree(process, job)
                raise
            finally:
                # Reap the process group completely so `<conversation_id>.db` unlocks immediately.
                await wait_for_leader_exit(process)
                await terminate_ephemeral_tree(process, job)
                err_bytes = await stderr_task
                with suppress(BaseException):
                    await process.wait()
                runtime.headless_process = None
                runtime.headless_job = None
                runtime.headless_awaiting_background = False
                runtime.headless_in_flight_steps.clear()
                runtime.pending_step_spawns = 0
                runtime.sync_owned_conversations()

            rc = process.returncode or 0
            async with runtime.changed:
                runtime.active_turn = False
                was_cancelled = runtime.completed_step_cancelled or runtime.headless_steer_preempted
                stop_error = runtime.pop_headless_stop_error()
                runtime.completed_step_cancelled = False
                runtime.headless_steer_preempted = False
                if not was_cancelled and not runtime.closed:
                    if result_error:
                        runtime.failure = result_error
                    elif stop_error:
                        runtime.failure = stop_error
                    elif rc != 0:
                        err_tail = err_bytes.decode("utf-8", errors="replace").strip()[-800:]
                        runtime.failure = (
                            f"Antigravity headless turn failed: {err_tail}"
                            if err_tail
                            else f"Antigravity headless turn exited with status {rc}"
                        )
                    elif runtime.pending_delivery is not None:
                        runtime.failure = "Antigravity exited before starting the turn."
                    if is_agy_session_auth_error(runtime.failure):
                        invalidate_agy_headless_auth(executable)
                        runtime.notify_auth_required(True)
                if runtime.failure is not None or (not runtime.has_ready_steers and not runtime.queue):
                    runtime.workflow_turn_active = False
                runtime.changed.notify_all()
            if runtime.on_model_selection_changed is not None:
                runtime.on_model_selection_changed()
    except Exception as error:
        runtime.sync_owned_conversations()
        async with runtime.changed:
            if not runtime.closed and runtime.failure is None:
                runtime.failure = str(error) or type(error).__name__
            runtime.awaiting_turn_start = False
            runtime.awaiting_start_deadline = None
            runtime.active_turn = False
            runtime.workflow_turn_active = False
            runtime.completed_step_cancelled = False
            runtime.headless_steer_preempted = False
            runtime.headless_awaiting_background = False
            runtime.headless_stop_error = None
            runtime.changed.notify_all()
        if runtime.on_model_selection_changed is not None:
            runtime.on_model_selection_changed()
    finally:
        async with runtime.changed:
            runtime.pending_delivery = None
            runtime.changed.notify_all()


async def stop_agy_headless_turn(runtime: AntigravityAgentRuntime) -> None:
    """Cancel any active headless `agy` turn runner and reap its subprocess tree."""
    task, runtime.headless_runner_task = runtime.headless_runner_task, None
    process, runtime.headless_process = runtime.headless_process, None
    job, runtime.headless_job = runtime.headless_job, None
    if process is not None:
        await terminate_ephemeral_tree(process, job)
    if task is not None and not task.done():
        task.cancel()
        with suppress(asyncio.CancelledError, BaseException):
            await task
    runtime.sync_owned_conversations()
    async with runtime.changed:
        runtime.headless_in_flight_steps.clear()
        runtime.headless_awaiting_background = False
        runtime.headless_steer_preempted = False
        runtime.headless_stop_error = None
        runtime.pending_step_spawns = 0
        if runtime.headless_active:
            runtime.queue.clear()
            runtime.awaiting_turn_start = False
            runtime.awaiting_start_deadline = None
            runtime.active_turn = False
            runtime.workflow_turn_active = False
            runtime.completed_step_cancelled = False
            runtime.changed.notify_all()


def build_agy_headless_command(
    runtime: AntigravityAgentRuntime,
    executable: Path,
    prompt: str,
) -> tuple[list[str], dict[str, str]]:
    """Build the `agy --print --output-format stream-json` argv and hook-enabled environment."""
    # Break import cycle with `.runtime`.
    from .runtime import resolve_agy_model_args, sanitize_composer_prompt

    runtime.prepare_member_customizations(system_prompt=runtime.effective_system_prompt())
    conv_id = runtime.native_session_id()
    safe_prompt = sanitize_composer_prompt(prompt)
    add_dir_args: list[str] = []
    for directory in dict.fromkeys(
        (*runtime.accessible_directories(), runtime.member_workspace.resolve())
    ):
        add_dir_args.extend(["--add-dir", str(directory)])
    command = [
        str(executable),
        *([f"--conversation={conv_id}"] if conv_id else []),
        f"--print={safe_prompt}",
        "--output-format",
        "stream-json",
        "--dangerously-skip-permissions",
        *add_dir_args,
        "--settings",
        str(runtime.settings_file.resolve()),
        *resolve_agy_model_args(runtime.agent_config.model, runtime.agent_config.effort),
    ]
    env = {
        **runtime.agy_environment(
            model=runtime.agent_config.model,
            context_window_tokens=runtime.agent_config.context_window_tokens,
            auto_compact_percent=runtime.agent_config.auto_compact_percent,
        ),
        **runtime.launch_environment(),
    }
    if os.name == "nt" and (runner_dir := env.get(RUNNER_DIR_ENV, "").strip()):
        current_path = env.get("PATH", "")
        existing = {os.path.normcase(entry) for entry in current_path.split(os.pathsep) if entry}
        if os.path.normcase(runner_dir) not in existing:
            env["PATH"] = f"{runner_dir}{os.pathsep}{current_path}" if current_path else runner_dir
    return command, env


HEADLESS_IDLE_STALL_TIMEOUT_SECONDS = 900.0


async def consume_agy_headless_stdout(
    runtime: AntigravityAgentRuntime,
    stdout: asyncio.StreamReader,
) -> str | None:
    """Parse NDJSON lines from `agy --print --output-format stream-json`, returning any error text."""
    result_error: str | None = None
    buffer = bytearray()
    last_activity_mono = time.monotonic()
    while True:
        try:
            chunk = await asyncio.wait_for(stdout.read(16384), timeout=30.0)
        except TimeoutError:
            if runtime.headless_in_flight_steps or runtime.native_active_subagents() > 0:
                last_activity_mono = time.monotonic()
                continue
            idle_elapsed = time.monotonic() - last_activity_mono
            if idle_elapsed >= HEADLESS_IDLE_STALL_TIMEOUT_SECONDS:
                raise TimeoutError(
                    f"Antigravity headless turn stalled with no stream or tool activity for {idle_elapsed:.0f}s."
                ) from None
            continue
        if not chunk:
            if buffer:
                err = await apply_agy_headless_stream_line(
                    runtime, buffer.decode("utf-8", errors="replace")
                )
                if err:
                    result_error = err
            return result_error
        last_activity_mono = time.monotonic()
        buffer.extend(chunk)
        while (nl := buffer.find(b"\n")) != -1:
            raw_line = bytes(buffer[:nl]).decode("utf-8", errors="replace")
            del buffer[: nl + 1]
            err = await apply_agy_headless_stream_line(runtime, raw_line)
            if err:
                result_error = err


async def apply_agy_headless_stream_line(
    runtime: AntigravityAgentRuntime,
    raw_line: str,
) -> str | None:
    """Update conversation binding, model selection, stream activity, and tool state from one event."""
    stripped = raw_line.strip()
    if not stripped.startswith("{"):
        return None
    try:
        event = json.loads(stripped)
    except ValueError:
        return None
    if not isinstance(event, dict):
        return None

    bind_stream_conversation_id(runtime, event.get("conversation_id"))
    kind = event.get("event")
    if kind == "init":
        async with runtime.changed:
            runtime.accept_prompt()
            runtime.changed.notify_all()
        init_obj = event.get("init")
        if isinstance(init_obj, dict) and isinstance(model := init_obj.get("model"), str) and model:
            runtime.record_model_selection(model, runtime.agent_config.effort)
        runtime.record_stream_activity(assistant_output=False)
        return None

    if kind == "step_update":
        step = event.get("step_update")
        if not isinstance(step, dict):
            return None
        bind_stream_conversation_id(runtime, step.get("conversation_id"))
        step_type = str(step.get("step_type") or "")
        state = str(step.get("state") or "").upper()
        if step_type in {"tool", "subagent"} or "subagent_info" in step:
            step_key = str(
                step["step_index"]
                if "step_index" in step
                else (step.get("tool_name") or step_type or "tool")
            )
            if state == "ACTIVE":
                runtime.headless_in_flight_steps.add(step_key)
            else:
                runtime.headless_in_flight_steps.discard(step_key)
            runtime.record_stream_activity(assistant_output=False)
        else:
            runtime.record_stream_activity(assistant_output=(step_type == "agent_response"))
        return None

    if kind == "result":
        res = event.get("result")
        if not isinstance(res, dict):
            return None
        bind_stream_conversation_id(runtime, res.get("conversation_id"))
        runtime.headless_in_flight_steps.clear()
        runtime.record_stream_activity(assistant_output=True)
        status = str(res.get("status") or "").strip().upper()
        if res.get("is_error") is True or (status and status != "SUCCESS") or res.get("error"):
            return str(
                res.get("error")
                or res.get("response")
                or f"Antigravity headless turn ended: {status or 'ERROR'}"
            ).strip()
    return None


def bind_stream_conversation_id(runtime: AntigravityAgentRuntime, raw_id: object) -> None:
    """Persist and own a newly reported `conversation_id` UUID from `stream-json` onto `runtime`."""
    runtime.bind_conversation_id(raw_id)

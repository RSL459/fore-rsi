# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Claude Code CLI runtime adapter streaming prompts and turn lifecycle events via `turn_events`."""

import asyncio
import json
import os
import shutil
import sys
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from uuid import UUID, uuid4

from mcp.server.mcpserver.exceptions import ToolError
from starlette.requests import Request
from starlette.responses import Response, StreamingResponse

from forersi.agent_runtimes.authentication import (
    CANCELLED_SIGN_IN,
    cached_account_auth_probe,
    prompt_login_choice,
    run_auth_probe,
    run_interactive_login,
)
from forersi.agent_runtimes.base_runtime import (
    AgentRuntime,
    MessageDeliveryMode,
    PromptStartTimeout,
)
from forersi.agent_runtimes.claude_code.context_window import (
    resolve_claude_launch_context,
)
from forersi.agent_runtimes.claude_code.record_file import (
    bind_session_transcript,
    is_bound_claude_transcript,
    prepare_claude_session,
    remove_project_link,
    session_directory,
)
from forersi.agent_runtimes.ephemeral import (
    DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
    EphemeralSubagentResult,
    run_headless_cli,
    spawn_headless_tree,
    terminate_ephemeral_tree,
    wait_for_leader_exit,
)
from forersi.agent_runtimes.installation import (
    find_installed_cli,
    get_or_install_cli,
    resolve_cli_executable,
)
from forersi.agent_runtimes.pricing import float_field, int_field
from forersi.agent_runtimes.tool_mcp import (
    AgentTool,
    ToolMcpHost,
)
from forersi.agent_runtimes.usage_store import decode_member_entry, encode_member_stem
from forersi.config import AgentConfig, ReasoningEffort
from forersi.utils.paths import stage_runtime_asset, write_private_text
from forersi.workflow_runtimes.session_location import owns_native_harness_storage

__all__ = [
    "ClaudeCodeAgentRuntime",
]


class ClaudeCodeAgentRuntime(AgentRuntime):
    """Drive one visible Claude Code TUI session over private `/inputs` and `/turn` HTTP routes.

    Each member mounts two custom Starlette routes alongside its MCP endpoint on `self.tool_mcp`:
    the bundled `turn_events` plugin opens a long-lived `GET /inputs` NDJSON stream to pull
    workflow prompts without touching the operator's prompt box, and posts `POST /turn` events
    (`session`, `start`, `complete`, `failed`) as Claude Code executes turns.

    Prompt stream & turn state machine:
        turn_events plugin --> GET /inputs (marks `connected = True`)
        send_message(mode) --> enqueue on `steers` (priority) or `queue` (idle-only)
                           --> `open_inputs` yields `{mode, text}` when `!pending_delivery`
                               and (`steers` non-empty or `active_turn is None`)
        POST /turn:
            +-- "session"  --> bind_session_transcript (link native transcript to workflow store)
            +-- "start"    --> set `active_turn`; if `workflow`, set `workflow_turn` & clear `pending_delivery`
            +-- "complete" --> clear matching turn; latch `failure` if reason not in {"answer", "steered"}
            +-- "failed"   --> latch `failure` and wake `wait_for_settle()`
    """

    harness_name = "claude"
    supports_ephemeral_subagent = True
    START_ACK_TIMEOUT_SECONDS = 30.0

    def __init__(
        self,
        agent_config: AgentConfig,
        workflow_directory: Path,
        *,
        workgroup_name: str,
        agent_name: str,
        tool_mcp_host: ToolMcpHost,
        tools: Sequence[AgentTool] = (),
        full_filesystem_access: bool = False,
        extra_directories: Sequence[Path] = (),
    ) -> None:
        """Mount `/inputs` and `/turn` routes on `self.tool_mcp` and initialize turn queues."""
        super().__init__(
            agent_config,
            workflow_directory,
            workgroup_name=workgroup_name,
            agent_name=agent_name,
            tool_mcp_host=tool_mcp_host,
            tools=tools,
            full_filesystem_access=full_filesystem_access,
            extra_directories=extra_directories,
        )
        self.tool_mcp.custom_route("/inputs", methods=["GET"])(self.open_inputs)
        self.tool_mcp.custom_route("/turn", methods=["POST"])(self.on_turn_event)
        self.profile_environment: dict[str, str] = {}
        self.conversation_id: str | None = None
        self.changed = asyncio.Condition()
        self.active_input_stream: object | None = None
        self.awaiting_start_deadline: float | None = None
        self.complete_step_requested = False
        self.active_turn: str | None = None
        self.workflow_turn: str | None = None
        self.launched_max_subagents: int | None = agent_config.max_subagents
        self.launched_context_settings: tuple[int, int] = (
            agent_config.context_window_tokens,
            agent_config.auto_compact_percent,
        )
        self.launched_tool_names: tuple[str, ...] = tuple(tool.__name__ for tool in self.tools)
        self.launched_directories: tuple[Path, ...] = self.accessible_directories()
        self.config_restart_pending = False
        self.headless_executable: Path | None = None
        self.headless_runner_task: asyncio.Task[None] | None = None
        self.headless_process: asyncio.subprocess.Process | None = None
        self.headless_job = None
        self.headless_in_flight_tool_ids: set[str] = set()
        self.headless_subagent_tool_ids: set[str] = set()
        self.interactive_subagent_turns: set[tuple[str, str]] = set()
        self.last_headless_result_error: str | None = None

    @property
    def connected(self) -> bool:
        """Return whether an active `turn_events` `/inputs` stream is attached."""
        return self.active_input_stream is not None

    # -------------------------------------------------------------------------
    # Pre-session CLI installation and interactive authentication
    # -------------------------------------------------------------------------

    @classmethod
    async def ensure_installed(cls) -> Path:
        """Resolve `$FORERSI_CLAUDE_EXECUTABLE` if set, or locate/install the official `claude` CLI.

        Called by `sessions.host` before session creation and by `AgentRuntime.start()`.
        """
        if launcher := os.environ.get("FORERSI_CLAUDE_EXECUTABLE"):
            executable = resolve_cli_executable(os.path.expanduser(launcher))
            if executable is None:
                raise FileNotFoundError(
                    f"FORERSI_CLAUDE_EXECUTABLE is not an executable: {launcher!r}"
                )
            return executable
        return await get_or_install_cli(
            cls.harness_name,
            Path.home() / ".local" / "bin" / ("claude.exe" if os.name == "nt" else "claude"),
            "https://claude.ai/install.ps1" if os.name == "nt" else "https://claude.ai/install.sh",
            shell="bash",
        )

    @classmethod
    async def ensure_authenticated(cls, executable: Path, *, model: str | None = None) -> None:
        """Check `claude auth status --json` and guide interactive login when signed out.

        Called by `sessions.host` on the foreground terminal before starting a session.
        """
        environment = (
            {"CLAUDE_CONFIG_DIR": os.environ["CLAUDE_CONFIG_DIR"]}
            if "CLAUDE_CONFIG_DIR" in os.environ
            else {}
        )
        if await cls.is_authenticated(executable, environment):
            return
        choice = await prompt_login_choice(
            "Claude Code is not signed in. Choose how to authenticate:",
            (
                "Sign in with Claude subscription",
                "Sign in with Anthropic Console (API billing)",
            ),
        )
        flag = "--claudeai" if choice == 0 else "--console"
        returncode = await run_interactive_login(
            [str(executable), "auth", "login", flag],
            environment=environment,
        )
        if returncode != 0 or not await cls.is_authenticated(executable, environment):
            raise SystemExit(CANCELLED_SIGN_IN)

    @classmethod
    async def can_open_standby(cls, *, model: str | None = None) -> bool:
        """Return non-interactively whether `claude` is installed and signed in."""
        if launcher := os.environ.get("FORERSI_CLAUDE_EXECUTABLE"):
            executable = resolve_cli_executable(os.path.expanduser(launcher))
        else:
            executable = find_installed_cli(
                cls.harness_name,
                Path.home() / ".local" / "bin" / ("claude.exe" if os.name == "nt" else "claude"),
            )
        if executable is None:
            return False
        environment = (
            {"CLAUDE_CONFIG_DIR": os.environ["CLAUDE_CONFIG_DIR"]}
            if "CLAUDE_CONFIG_DIR" in os.environ
            else {}
        )
        try:
            return await cls.is_authenticated(executable, environment)
        except (OSError, SystemExit):
            return False

    # -------------------------------------------------------------------------
    # Core member lifecycle (launch command, prompt dispatch, settlement)
    # -------------------------------------------------------------------------

    def build_launch_command(
        self,
        executable: Path,
        *,
        system_prompt: str | None = None,
    ) -> list[str]:
        """Prepare the member's session binding and return the replayable `claude` CLI command.

        Called by `AgentRuntime.start()`. Uses `--permission-mode dontAsk` while disallowing
        `EnterPlanMode`, `ExitPlanMode`, and `AskUserQuestion` (which exit `dontAsk` and block
        unattended turns), attaches the `turn_events` plugin, and passes role instructions via
        `FORERSI_ROLE_FILE`.
        """
        profile = (
            Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
            .expanduser()
            .resolve()
        )
        self.profile_environment = {}
        session_arguments, self.conversation_id = prepare_claude_session(
            self.get_agent_file_path(""), profile
        )
        resuming_in_place = "--resume" in session_arguments
        selected_model, auto_compact_window, context_env = resolve_claude_launch_context(
            profile,
            Path.cwd(),
            requested_model=self.agent_config.model,
            resuming_in_place=resuming_in_place,
            context_window_tokens=self.agent_config.context_window_tokens,
            auto_compact_percent=self.agent_config.auto_compact_percent,
        )
        self.profile_environment.update(context_env)

        disallowed_tools = ["EnterPlanMode", "ExitPlanMode", "AskUserQuestion"]
        if self.agent_config.max_subagents == 0:
            disallowed_tools.extend(["Task", "Agent"])
        self.launched_max_subagents = self.agent_config.max_subagents
        self.launched_context_settings = (
            self.agent_config.context_window_tokens,
            self.agent_config.auto_compact_percent,
        )
        self.launched_tool_names = tuple(tool.__name__ for tool in self.tools)
        self.launched_directories = self.accessible_directories()
        self.config_restart_pending = False
        options = [
            *session_arguments,
            "--permission-mode",
            self.claude_permission_mode(),
            *self.claude_add_dir_args(),
            # Plan mode and interactive question forms exit `dontAsk` and stall unattended turns.
            f"--disallowedTools={','.join(disallowed_tools)}",
            "--name",
            self.session_display_name,
            "--plugin-dir",
            str(
                stage_runtime_asset(
                    Path(__file__).resolve().with_name("turn_events"), "claude_code"
                )
            ),
        ]
        if selected_model is not None:
            options.extend(["--model", selected_model])
        if auto_compact_window is not None:
            options.extend(["--autocompact", str(auto_compact_window)])
        if self.agent_config.effort is not None:
            options.extend(["--effort", self.agent_config.effort])
        instructions = self.get_agent_file_path(".instructions.md")
        if system_prompt is not None:
            write_private_text(instructions, system_prompt)
        if instructions.is_file():
            self.profile_environment["FORERSI_ROLE_FILE"] = str(instructions)
        return [str(executable), *self.tool_mcp_args(), *options]

    def prepare_dormant_identity(self, *, system_prompt: str | None) -> None:
        """Allocate `.session` UUID and `.instructions.md` so `native_session_id` resolves while dormant."""
        profile = (
            Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
            .expanduser()
            .resolve()
        )
        self.profile_environment = {}
        _, self.conversation_id = prepare_claude_session(self.get_agent_file_path(""), profile)
        if system_prompt is not None:
            write_private_text(self.get_agent_file_path(".instructions.md"), system_prompt)

    async def open_headless_turn(self) -> bool:
        """Prepare PTY-less `claude -p --output-format stream-json` execution for background turns."""
        self.headless_executable = await self.ensure_installed()
        self.prepare_dormant_identity(system_prompt=self.effective_system_prompt())
        self.failure = None
        return True

    async def release_headless_for_pane_attach(self) -> None:
        """Stop any lingering headless Claude turn task before attaching an interactive TUI pane."""
        await self.stop_headless_turn()

    def build_headless_command(self, executable: Path) -> tuple[list[str], Path]:
        """Build a replayable `claude -p --output-format stream-json` command and return `(argv, profile)`."""
        profile = (
            Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
            .expanduser()
            .resolve()
        )
        self.profile_environment = {}
        session_arguments, self.conversation_id = prepare_claude_session(
            self.get_agent_file_path(""), profile
        )
        resuming_in_place = "--resume" in session_arguments
        selected_model, auto_compact_window, context_env = resolve_claude_launch_context(
            profile,
            Path.cwd(),
            requested_model=self.agent_config.model,
            resuming_in_place=resuming_in_place,
            context_window_tokens=self.agent_config.context_window_tokens,
            auto_compact_percent=self.agent_config.auto_compact_percent,
        )
        self.profile_environment.update(context_env)

        disallowed_tools = ["EnterPlanMode", "ExitPlanMode", "AskUserQuestion"]
        if self.agent_config.max_subagents == 0:
            disallowed_tools.extend(["Task", "Agent"])
        self.launched_max_subagents = self.agent_config.max_subagents
        self.launched_context_settings = (
            self.agent_config.context_window_tokens,
            self.agent_config.auto_compact_percent,
        )
        self.launched_tool_names = tuple(tool.__name__ for tool in self.tools)
        self.launched_directories = self.accessible_directories()
        self.config_restart_pending = False

        options = [
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            *session_arguments,
            "--permission-mode",
            self.claude_permission_mode(),
            *self.claude_add_dir_args(),
            f"--disallowedTools={','.join(disallowed_tools)}",
            "--name",
            self.session_display_name,
        ]
        if selected_model is not None:
            options.extend(["--model", selected_model])
        if auto_compact_window is not None:
            options.extend(["--autocompact", str(auto_compact_window)])
        if self.agent_config.effort is not None:
            options.extend(["--effort", self.agent_config.effort])
        instructions = self.get_agent_file_path(".instructions.md")
        if (prompt_text := self.effective_system_prompt()) is not None:
            write_private_text(instructions, prompt_text)
        if instructions.is_file():
            role_body = instructions.read_text(encoding="utf-8").strip()
            if role_body:
                options.extend(["--append-system-prompt", role_body])
        return [str(executable), *self.tool_mcp_args(), *options], profile

    async def run_headless_turn_loop(self) -> None:
        """Drain queued/steered prompts via headless `claude -p --output-format stream-json` runs.

        Headless turn loop:
            select `queue` or `steers` --> `build_headless_command` --> `spawn_headless_tree`
                --> feed prompt via stdin --> stream NDJSON events (`model`, `tool_use`, `result`)
                --> wait_for_leader_exit --> `sync_headless_transcript` (`bind_session_transcript`)
                --> notify `self.changed` until queues empty or failure latched
        """
        try:
            while not self.closed:
                async with self.changed:
                    if self.failure is not None or (not self.has_ready_steers and not self.queue):
                        self.awaiting_start_deadline = None
                        self.active_turn = None
                        self.workflow_turn = None
                        self.changed.notify_all()
                        return
                    prompt = self.begin_prompt("queue" if self.queue else "steer")
                    turn_id = f"headless-{uuid4().hex}"
                    self.active_turn = turn_id
                    self.workflow_turn = turn_id
                    self.complete_step_requested = False
                    self.headless_in_flight_tool_ids.clear()
                    self.headless_subagent_tool_ids.clear()
                    self.changed.notify_all()

                executable = self.headless_executable or await self.ensure_installed()
                self.headless_executable = executable
                command, profile = self.build_headless_command(executable)
                environment = {**os.environ, **self.launch_environment()}
                process, job = await spawn_headless_tree(
                    command,
                    cwd=Path.cwd(),
                    env=environment,
                    stdin_mode=asyncio.subprocess.PIPE,
                    stdout_mode=asyncio.subprocess.PIPE,
                    stderr_mode=asyncio.subprocess.PIPE,
                )
                self.headless_process = process
                self.headless_job = job
                assert process.stdout is not None and process.stderr is not None
                stderr_task = asyncio.create_task(process.stderr.read())
                try:
                    assert process.stdin is not None
                    # Preserve the CLI's own error when it closes stdin early.
                    with suppress(BrokenPipeError, ConnectionResetError):
                        process.stdin.write(prompt.encode("utf-8") + b"\n")
                        await process.stdin.drain()
                    process.stdin.close()
                    await self.consume_headless_stdout(process.stdout)
                except BaseException:
                    await terminate_ephemeral_tree(process, job)
                    raise
                finally:
                    # Reap child tree and bind `<uuid>.jsonl` into workflow storage after FD close.
                    await wait_for_leader_exit(process)
                    await terminate_ephemeral_tree(process, job)
                    err_bytes = await stderr_task
                    with suppress(BaseException):
                        await process.wait()
                    self.headless_process = None
                    self.headless_job = None
                    self.headless_in_flight_tool_ids.clear()
                    had_subs = bool(self.headless_subagent_tool_ids)
                    self.headless_subagent_tool_ids.clear()
                    if had_subs and self.on_model_selection_changed is not None:
                        self.on_model_selection_changed()
                    self.sync_headless_transcript(profile)

                rc = process.returncode or 0
                result_error = self.last_headless_result_error
                self.last_headless_result_error = None
                async with self.changed:
                    self.active_turn = None
                    self.workflow_turn = None
                    was_completed_step = self.complete_step_requested
                    self.complete_step_requested = False
                    if not was_completed_step and not self.closed:
                        if result_error:
                            self.failure = result_error
                        elif rc != 0:
                            err_tail = err_bytes.decode("utf-8", errors="replace").strip()[-800:]
                            self.failure = (
                                f"Claude Code headless turn failed: {err_tail}"
                                if err_tail
                                else f"Claude Code headless turn exited with status {rc}"
                            )
                        elif self.pending_delivery is not None:
                            self.failure = "Claude Code exited before starting the turn."
                    self.changed.notify_all()
        except Exception as error:
            async with self.changed:
                if not self.closed and self.failure is None:
                    self.failure = str(error) or type(error).__name__
                self.awaiting_start_deadline = None
                self.active_turn = None
                self.workflow_turn = None
                self.complete_step_requested = False
                self.changed.notify_all()
        finally:
            async with self.changed:
                self.pending_delivery = None
                self.awaiting_start_deadline = None
                self.changed.notify_all()

    async def consume_headless_stdout(self, stdout: asyncio.StreamReader) -> None:
        """Parse arbitrarily long NDJSON lines from `claude -p --output-format stream-json`."""
        self.last_headless_result_error: str | None = None
        buffer = bytearray()
        while True:
            chunk = await stdout.read(16384)
            if not chunk:
                if buffer:
                    await self.apply_headless_stream_line(buffer.decode("utf-8", errors="replace"))
                return
            buffer.extend(chunk)
            while (nl := buffer.find(b"\n")) != -1:
                raw_line = bytes(buffer[:nl]).decode("utf-8", errors="replace")
                del buffer[: nl + 1]
                await self.apply_headless_stream_line(raw_line)

    async def apply_headless_stream_line(self, raw_line: str) -> None:
        """Update model selection, stream activity, and in-flight tool state from one JSONL event."""
        stripped = raw_line.strip()
        if not stripped.startswith("{"):
            return
        try:
            event = json.loads(stripped)
        except ValueError:
            return
        if not isinstance(event, dict):
            return
        kind = event.get("type")
        if kind == "system":
            if event.get("subtype") == "init":
                async with self.changed:
                    self.accept_prompt()
                    self.awaiting_start_deadline = None
                    self.changed.notify_all()
            if isinstance(model := event.get("model"), str) and model:
                self.record_model_selection(model, self.agent_config.effort)
            self.record_stream_activity(assistant_output=False)
        elif kind == "assistant":
            msg = event.get("message")
            if isinstance(msg, dict):
                if isinstance(model := msg.get("model"), str) and model:
                    self.record_model_selection(model, self.agent_config.effort)
                content = msg.get("content")
                saw_tool = False
                sub_before = len(self.headless_subagent_tool_ids)
                if isinstance(content, list):
                    for idx, block in enumerate(content):
                        if isinstance(block, dict) and block.get("type") in (
                            "tool_use",
                            "server_tool_use",
                        ):
                            saw_tool = True
                            tool_id = str(block.get("id") or f"anon-{time.monotonic_ns()}-{idx}")
                            self.headless_in_flight_tool_ids.add(tool_id)
                            if block.get("name") in ("Task", "Agent"):
                                self.headless_subagent_tool_ids.add(tool_id)
                if (
                    self.on_model_selection_changed is not None
                    and len(self.headless_subagent_tool_ids) != sub_before
                ):
                    self.on_model_selection_changed()
                if saw_tool:
                    self.record_stream_activity(assistant_output=False)
                else:
                    self.record_stream_activity(assistant_output=True)
            else:
                self.record_stream_activity(assistant_output=True)
        elif kind == "user":
            msg = event.get("message")
            content = msg.get("content") if isinstance(msg, dict) else None
            matched_any = False
            sub_before = len(self.headless_subagent_tool_ids)
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") in (
                        "tool_result",
                        "mcp_tool_result",
                    ):
                        matched_any = True
                        if tool_id := str(block.get("tool_use_id") or ""):
                            self.headless_in_flight_tool_ids.discard(tool_id)
                            self.headless_subagent_tool_ids.discard(tool_id)
                        elif self.headless_in_flight_tool_ids:
                            popped = self.headless_in_flight_tool_ids.pop()
                            self.headless_subagent_tool_ids.discard(popped)
            if not matched_any and self.headless_in_flight_tool_ids:
                popped = self.headless_in_flight_tool_ids.pop()
                self.headless_subagent_tool_ids.discard(popped)
            if (
                self.on_model_selection_changed is not None
                and len(self.headless_subagent_tool_ids) != sub_before
            ):
                self.on_model_selection_changed()
            self.record_stream_activity(assistant_output=False)
        elif kind == "result":
            self.headless_in_flight_tool_ids.clear()
            if self.headless_subagent_tool_ids:
                self.headless_subagent_tool_ids.clear()
                if self.on_model_selection_changed is not None:
                    self.on_model_selection_changed()
            self.record_stream_activity(assistant_output=True)
            if event.get("is_error") is True:
                detail = str(event.get("result") or "Claude Code headless turn returned an error.")
                self.last_headless_result_error = detail
        if kind in ("assistant", "user", "result"):
            with suppress(OSError):
                self.snapshot_portable_storage(self.workflow_directory)

    def sync_headless_transcript(self, profile: Path) -> None:
        """Bind `<profile>/projects/*/<conversation_id>.jsonl` into workflow storage once written."""
        conv_id = self.conversation_id
        if conv_id is None:
            return
        member_base = self.get_agent_file_path("")
        owned = session_directory(member_base) / f"{conv_id}.jsonl"
        already_linked = False
        record = member_base.with_suffix(".session")
        if owned.is_file() and record.is_file():
            with suppress(OSError, ValueError):
                binding = json.loads(record.read_bytes())
                raw_link = binding.get("transcript_link") if isinstance(binding, dict) else None
                if isinstance(raw_link, str) and raw_link:
                    link_candidate = Path(raw_link)
                    already_linked = is_bound_claude_transcript(link_candidate, owned)
        if not already_linked:
            projects_root = profile / "projects"
            if projects_root.is_dir():
                for candidate in projects_root.glob(f"*/{conv_id}.jsonl"):
                    if candidate.is_file():
                        with suppress(OSError, ValueError):
                            bind_session_transcript(member_base, candidate)
                        break
        with suppress(OSError):
            self.snapshot_portable_storage(self.workflow_directory)

    async def stop_headless_turn(self) -> None:
        """Cancel any active headless Claude turn runner and reap its subprocess tree."""
        task, self.headless_runner_task = self.headless_runner_task, None
        process, self.headless_process = self.headless_process, None
        job, self.headless_job = self.headless_job, None
        if process is not None:
            await terminate_ephemeral_tree(process, job)
        if task is not None and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError, BaseException):
                await task
        async with self.changed:
            self.headless_in_flight_tool_ids.clear()
            self.headless_subagent_tool_ids.clear()
            if self.headless_active:
                self.queue.clear()
                self.pending_delivery = None
                self.awaiting_start_deadline = None
                self.active_turn = None
                self.workflow_turn = None
                self.changed.notify_all()

    def record_session_history(self, parsed: dict[str, object]) -> None:
        """Record materialized `parsed` session metadata in `.history-sessions` so usage stays monotonic."""
        session_id = parsed.get("id")
        if not (isinstance(session_id, str) and session_id.strip()):
            return
        owned_jsonl = (
            session_directory(self.get_agent_file_path("")) / f"{session_id.strip()}.jsonl"
        )
        if "transcript_link" not in parsed and not owned_jsonl.is_file():
            return
        history_file = self.get_agent_file_path(".history-sessions")
        existing = (
            [
                line.strip()
                for line in history_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if history_file.is_file()
            else []
        )
        encoded = json.dumps(parsed, separators=(",", ":"))
        if encoded not in existing:
            existing.append(encoded)
            write_private_text(history_file, "\n".join(existing) + "\n")

    async def reset_conversation(self) -> bool:
        """Archive `.session` while keeping prior `<uuid>.jsonl` transcripts for monotonic usage."""
        async with self.lifecycle, self.message_lock:
            await self.prepare_for_conversation_reset()
            session_file = self.get_agent_file_path(".session")
            had_session = session_file.is_file()
            if had_session:
                with suppress(OSError, ValueError):
                    parsed = json.loads(session_file.read_text(encoding="utf-8"))
                    if isinstance(parsed, dict) and parsed.get("id"):
                        self.record_session_history(parsed)
            session_file.unlink(missing_ok=True)
            self.conversation_id = None
            if self.workspace_id is not None and (had_session or not self.dormant):
                self.prepare_dormant_identity(system_prompt=self.effective_system_prompt())
                await self.suspend_to_dormant_pane()
            return had_session

    def refresh_agent_config(self) -> None:
        """Rewrite `.instructions.md` and schedule a resume restart if subagent or tool flags changed."""
        instructions = self.get_agent_file_path(".instructions.md")
        if instructions.is_file() and (prompt := self.effective_system_prompt()) is not None:
            write_private_text(instructions, prompt)
        current_tools = tuple(tool.__name__ for tool in self.tools)
        current_context = (
            self.agent_config.context_window_tokens,
            self.agent_config.auto_compact_percent,
        )
        if (
            (self.launched_max_subagents == 0) != (self.agent_config.max_subagents == 0)
            or self.launched_context_settings != current_context
            or self.launched_tool_names != current_tools
            or self.launched_directories != self.accessible_directories()
        ):
            self.config_restart_pending = True

    def claude_permission_mode(self) -> str:
        """Select `bypassPermissions` for full-access roles (unless POSIX root), else `dontAsk`."""
        is_posix_root = os.name != "nt" and hasattr(os, "geteuid") and os.geteuid() == 0
        if self.full_filesystem_access and not is_posix_root:
            return "bypassPermissions"
        return "dontAsk"

    def claude_add_dir_args(self) -> list[str]:
        """Return repeatable `--add-dir <dir>` arguments for all `accessible_directories()`."""
        args: list[str] = []
        for directory in self.accessible_directories():
            args.extend(["--add-dir", str(directory)])
        return args

    def launch_environment(self) -> dict[str, str]:
        """Return pane environment variables configuring MCP routing and model-aware compaction."""
        environment = {
            "FORERSI_MCP_ADDRESS_FILE": str(self.get_agent_file_path(".mcp-url")),
            "FORERSI_PYTHON": sys.executable,
        }
        if self.full_filesystem_access:
            environment["FORERSI_FULL_ACCESS"] = "1"
        if "CLAUDE_CONFIG_DIR" in os.environ:
            environment["CLAUDE_CONFIG_DIR"] = os.environ["CLAUDE_CONFIG_DIR"]
        return environment | self.profile_environment

    async def wait_for_dispatch_ready(self, agent: dict[str, object]) -> None:
        """Wait up to 30 seconds for the `turn_events` plugin to connect to `GET /inputs`.

        Called by `AgentRuntime.start()` after the terminal pane becomes ready.
        """
        try:
            async with asyncio.timeout(30), self.changed:
                await self.changed.wait_for(lambda: self.connected or self.failure is not None)
        except TimeoutError as error:
            raise RuntimeError(
                "Claude Code did not connect its ForeRSI turn plugin. Check the member terminal."
            ) from error
        if not self.connected:
            raise RuntimeError(self.failure)

    async def send_message(
        self,
        message: str,
        mode: MessageDeliveryMode = "queue",
        *,
        sender: str = "workflow",
    ) -> None:
        """Enqueue `message` on `self.steers` (`"steer"`) or `self.queue` (`"queue"`).

        Called by `BaseAgent.send_message`. Buffers prompts for the connected `open_inputs` stream
        in interactive mode or starts `run_headless_turn_loop` in PTY-less headless mode.
        """
        if mode not in {"queue", "steer"} or not message.strip():
            raise ValueError("Claude Code requires a nonempty queue or steer message.")
        if mode == "queue":
            await self.ensure_turn_ready()
            self.last_prompt_accepted = False
        async with self.changed:
            if mode == "steer" and (
                self.dormant
                or self.step_completed
                or self.failure is not None
                or (self.workflow_turn is None and not self.pending_delivery)
            ):
                raise RuntimeError("Claude Code member has no active workflow turn to steer.")
            if not self.headless_active and (not self.connected or self.terminal_id is None):
                raise RuntimeError("Claude Code's input channel is not connected.")
            if mode == "queue":
                self.failure = None
            self.enqueue_prompt(message, mode, sender)
            if self.headless_active and (
                self.headless_runner_task is None or self.headless_runner_task.done()
            ):
                self.pending_delivery = mode
                self.awaiting_start_deadline = time.monotonic() + self.START_ACK_TIMEOUT_SECONDS
                self.headless_runner_task = asyncio.create_task(self.run_headless_turn_loop())
            self.changed.notify_all()

    @property
    def start_ack_remaining(self) -> float | None:
        """Time left for the current prompt to start, or None when no start is due."""
        if self.awaiting_start_deadline is None:
            return None
        return max(0.0, self.awaiting_start_deadline - time.monotonic())

    async def wait_for_settle(self) -> None:
        """Wait until all queued/steered prompts have started and `self.workflow_turn` completes.

        Called by `BaseAgent.wait_for_settle`. Enforces `START_ACK_TIMEOUT_SECONDS` while a
        streamed prompt awaits `turn.start` (`self.pending_delivery`) so paused plugin prompts raise
        a descriptive `RuntimeError` instead of stalling forever, while letting active workflow
        and manual operator turns run without a wall-clock deadline.
        """
        async with self.changed:
            while True:
                if self.failure is not None:
                    failure, self.failure = self.failure, None
                    raise RuntimeError(failure)
                if not self.connected and not self.headless_active:
                    raise RuntimeError("Claude Code's input channel closed.")
                if (
                    not (self.headless_active and self.has_ready_steers)
                    and not self.has_pending_prompt
                    and self.workflow_turn is None
                ):
                    return
                remaining = self.start_ack_remaining
                if remaining == 0:
                    raise PromptStartTimeout(
                        "Claude Code did not start the workflow turn within "
                        f"{self.START_ACK_TIMEOUT_SECONDS:.0f}s; plugin input may be paused."
                    )
                try:
                    await asyncio.wait_for(self.changed.wait(), timeout=remaining)
                except TimeoutError:
                    continue

    def reset_step_completion(self) -> None:
        """Clear post-submission turn-completion flags before dispatching a new workflow turn."""
        super().reset_step_completion()
        self.complete_step_requested = False

    def has_active_foreground_work(self) -> bool:
        """Return whether a foreground tool invocation is active inside headless Claude Code."""
        return self.headless_active and bool(self.headless_in_flight_tool_ids)

    async def interrupt_completed_turn(self) -> None:
        """Abort the idle post-submission workflow turn in place once step deliverables commit."""
        if self.headless_active:
            process: asyncio.subprocess.Process | None = None
            job = None
            async with self.changed:
                if (
                    self.workflow_turn is not None
                    and not self.pending_delivery
                    and not self.headless_in_flight_tool_ids
                ):
                    self.complete_step_requested = True
                    process = self.headless_process
                    job = self.headless_job
                    self.changed.notify_all()
            if process is not None:
                await terminate_ephemeral_tree(process, job)
            return
        async with self.changed:
            if (
                self.connected
                and self.workflow_turn is not None
                and not self.pending_delivery
            ):
                self.complete_step_requested = True
                self.changed.notify_all()

    async def stop_agent_runtime(self, *, fast: bool = False) -> None:
        """Stop any headless runner, close `/inputs`, stop the TUI pane, and clear latched errors."""
        await self.stop_headless_turn()
        await self.disconnect()
        await super().stop_agent_runtime(fast=fast)
        self.failure = None

    @classmethod
    def has_saved_member(
        cls,
        workflow_directory: Path,
        workgroup_name: str,
        agent_name: str,
    ) -> bool:
        """Return whether this Claude member owns an active, stashed, or historical session binding."""
        base = cls.member_file_path(workflow_directory, workgroup_name, agent_name)
        if (
            base.with_suffix(".session").is_file()
            or base.with_suffix(".history-sessions").is_file()
        ):
            return True
        parent = base.parent
        return parent.is_dir() and any(parent.glob(f"{base.name}.scope-*.session"))

    def has_saved_conversation(self) -> bool:
        """Return whether this Claude member currently has a materialized `<uuid>.jsonl` to `--resume`."""
        return bool(self.conversation_files())

    async def is_healthy(self) -> bool:
        """Return whether the pane or headless channel is live and no CLI flag restart is pending."""
        if self.dormant:
            return await super().is_healthy()
        if self.config_restart_pending and self.active_turn is None and not self.pending_delivery:
            return False
        return (
            self.start_ack_remaining != 0
            and (self.headless_active or self.connected)
            and await super().is_healthy()
        )

    def native_session_id(self) -> str | None:
        """Return this member's Claude Code session UUID (live or persisted in `.session`)."""
        if self.conversation_id is None:
            record = self.get_agent_file_path(".session")
            if record.is_file():
                try:
                    parsed = json.loads(record.read_bytes())
                    raw = parsed.get("id") if isinstance(parsed, dict) else None
                    if isinstance(raw, str) and raw.strip():
                        self.conversation_id = str(UUID(raw.strip()))
                except (OSError, ValueError, TypeError):
                    pass
        return self.conversation_id

    def native_active_subagents(self) -> int:
        """Return the number of native Claude `Task`/`Agent` subagents currently running."""
        if self.closed or self.dormant:
            return 0
        if self.headless_active:
            return len(self.headless_subagent_tool_ids)
        return len({aid for aid, _ in self.interactive_subagent_turns if aid})

    def conversation_files(self) -> tuple[Path, ...]:
        """Return this member's workflow-owned `<conversation_id>.jsonl` transcript if present."""
        conv_id = self.native_session_id()
        if conv_id is None:
            return ()
        path = session_directory(self.get_agent_file_path("")) / f"{conv_id}.jsonl"
        return (path.resolve(),) if path.is_file() else ()

    @classmethod
    async def remove_workflow_storage(cls, workflow_directory: Path) -> None:
        """Unlink profile-level transcript links pointing into `workflow_directory`.

        Called by `WorkflowRunner.delete_workflow_session` during `forersi delete`.
        """
        if not owns_native_harness_storage(workflow_directory):
            return
        claude_directory = cls.harness_dir(workflow_directory)
        records_and_bindings: list[tuple[Path, dict[str, object]]] = []
        for record in claude_directory.glob("member-*.session"):
            parsed_member = decode_member_entry(record.name)
            anchor = (
                claude_directory
                / f"{encode_member_stem(parsed_member[0], parsed_member[1])}.session"
                if parsed_member is not None
                else record
            )
            with suppress(OSError, ValueError):
                parsed = json.loads(record.read_bytes())
                if isinstance(parsed, dict) and "id" in parsed:
                    records_and_bindings.append((anchor, parsed))
        for history_record in claude_directory.glob("member-*.history-sessions"):
            anchor = history_record.with_suffix(".session")
            with suppress(OSError):
                for raw_line in history_record.read_text(encoding="utf-8").splitlines():
                    if not raw_line.strip():
                        continue
                    with suppress(ValueError):
                        parsed = json.loads(raw_line)
                        if isinstance(parsed, dict) and "id" in parsed:
                            records_and_bindings.append((anchor, parsed))
        for record, binding in records_and_bindings:
            conversation = str(binding["id"])
            project_directory = session_directory(record)
            if "transcript_link" in binding:
                link_path = Path(str(binding["transcript_link"]))
                expected_target = project_directory / f"{conversation}.jsonl"
                owned_link = is_bound_claude_transcript(link_path, expected_target)
                remove_project_link(link_path, expected_target)
                try:
                    valid_uuid = str(UUID(conversation))
                except ValueError:
                    valid_uuid = ""
                if valid_uuid and owned_link:
                    subagent_root = link_path.parent / valid_uuid
                    if subagent_root.is_dir() and not subagent_root.is_symlink():
                        shutil.rmtree(subagent_root, ignore_errors=True)

    @classmethod
    def snapshot_portable_storage(cls, workflow_directory: Path) -> None:
        """Mirror unbound turn-1 headless transcripts and native subagent JSONLs into `workflow_directory`."""
        resolved_workflow = workflow_directory.resolve()
        if not owns_native_harness_storage(resolved_workflow):
            return
        claude_directory = cls.harness_dir(resolved_workflow)
        if not claude_directory.is_dir():
            return
        default_profile = Path(
            os.environ.get("CLAUDE_CONFIG_DIR") or (Path.home() / ".claude")
        ).expanduser()
        bindings_by_stem: list[tuple[str, dict[str, object], bool]] = []
        for record_file in sorted(claude_directory.glob("member-*.session")):
            member_stem = record_file.name.split(".scope-", 1)[0].removesuffix(".session")
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                parsed_binding = json.loads(record_file.read_text(encoding="utf-8"))
                if isinstance(parsed_binding, dict):
                    bindings_by_stem.append((member_stem, parsed_binding, False))
        for history_file in sorted(claude_directory.glob("member-*.history-sessions")):
            member_stem = history_file.name.removesuffix(".history-sessions")
            with suppress(OSError):
                for raw_line in history_file.read_text(encoding="utf-8").splitlines():
                    stripped_line = raw_line.strip()
                    if not stripped_line:
                        continue
                    with suppress(ValueError):
                        parsed_history = json.loads(stripped_line)
                        if isinstance(parsed_history, dict):
                            bindings_by_stem.append((member_stem, parsed_history, True))

        for member_stem, binding, is_history in bindings_by_stem:
            conversation_id = str(binding.get("id") or "").strip()
            if not conversation_id:
                continue
            raw_link = str(binding.get("transcript_link") or "").strip()
            # Relocated/copied history entries have `transcript_link` stripped; never re-probe
            # host `~/.claude` for them or we could mirror another live session's subagents/hardlinks.
            if is_history and not raw_link:
                continue
            owned_dir = claude_directory / "projects" / "agents" / member_stem
            owned_transcript = owned_dir / f"{conversation_id}.jsonl"
            if (
                raw_link
                and owned_transcript.is_file()
                and not is_bound_claude_transcript(Path(raw_link), owned_transcript)
            ):
                continue
            raw_profile = str(binding.get("native_profile") or "").strip()
            profile_dir = Path(raw_profile).expanduser() if raw_profile else default_profile
            native_candidates: list[Path] = []
            if raw_link:
                native_candidates.append(Path(raw_link))
            projects_root = profile_dir / "projects"
            if projects_root.is_dir():
                with suppress(OSError):
                    for candidate in sorted(projects_root.glob(f"*/{conversation_id}.jsonl")):
                        if candidate not in native_candidates:
                            native_candidates.append(candidate)
                    for subagent_root in sorted(projects_root.glob(f"*/{conversation_id}")):
                        synthetic_root = subagent_root.parent / f"{conversation_id}.jsonl"
                        if synthetic_root not in native_candidates:
                            native_candidates.append(synthetic_root)

            for native_transcript in native_candidates:
                foreign_native = False
                with suppress(OSError):
                    if native_transcript.is_symlink():
                        foreign_native = not native_transcript.resolve().is_relative_to(
                            resolved_workflow
                        )
                    elif (
                        native_transcript.is_file()
                        and owned_transcript.is_file()
                        and not is_bound_claude_transcript(native_transcript, owned_transcript)
                        and native_transcript.stat().st_nlink > 1
                    ):
                        foreign_native = True
                if foreign_native:
                    continue
                with suppress(OSError):
                    if (
                        native_transcript.is_file()
                        and not native_transcript.is_symlink()
                        and not is_bound_claude_transcript(native_transcript, owned_transcript)
                    ):
                        source_stat = native_transcript.stat()
                        should_copy_root = not owned_transcript.is_file() or (
                            owned_transcript.stat().st_size != source_stat.st_size
                            or owned_transcript.stat().st_mtime_ns < source_stat.st_mtime_ns
                        )
                        if should_copy_root:
                            owned_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                            shutil.copy2(native_transcript, owned_transcript)

                native_subagents = native_transcript.parent / conversation_id / "subagents"
                if not native_subagents.is_dir():
                    continue
                owned_subagents = owned_dir / conversation_id / "subagents"
                with suppress(OSError):
                    for subagent_file in sorted(native_subagents.glob("*.jsonl")):
                        if not subagent_file.is_file() or subagent_file.is_symlink():
                            continue
                        target_subagent = owned_subagents / subagent_file.name
                        if target_subagent.is_file() and (
                            target_subagent.resolve() == subagent_file.resolve()
                            or os.path.samefile(target_subagent, subagent_file)
                        ):
                            continue
                        subagent_stat = subagent_file.stat()
                        if (
                            target_subagent.is_file()
                            and target_subagent.stat().st_size == subagent_stat.st_size
                            and target_subagent.stat().st_mtime_ns >= subagent_stat.st_mtime_ns
                        ):
                            continue
                        owned_subagents.mkdir(mode=0o700, parents=True, exist_ok=True)
                        shutil.copy2(subagent_file, target_subagent)

    @classmethod
    def reconcile_relocated_storage(cls, workflow_directory: Path) -> None:
        """Archive relocated `member-*.session` bindings whose native profile or transcript differs."""
        claude_directory = cls.harness_dir(workflow_directory)
        if not claude_directory.is_dir():
            return
        local_profile = str(
            Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
            .expanduser()
            .resolve()
        )
        resolved_workflow = workflow_directory.resolve()
        for history_file in sorted(claude_directory.glob("member-*.history-sessions")):
            member_stem = history_file.name.removesuffix(".history-sessions")
            cleaned_lines: list[str] = []
            mutated_history = False
            try:
                raw_history_lines = history_file.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            for raw_line in raw_history_lines:
                stripped_line = raw_line.strip()
                if not stripped_line:
                    continue
                try:
                    parsed_entry = json.loads(stripped_line)
                except ValueError:
                    cleaned_lines.append(stripped_line)
                    continue
                if isinstance(parsed_entry, dict) and "transcript_link" in parsed_entry:
                    raw_history_link = str(parsed_entry.get("transcript_link") or "").strip()
                    history_id = str(parsed_entry.get("id") or "").strip()
                    keep_history_link = False
                    if raw_history_link:
                        history_candidate = Path(raw_history_link)
                        expected_history_owned = (
                            claude_directory
                            / "projects"
                            / "agents"
                            / member_stem
                            / f"{history_id}.jsonl"
                            if history_id
                            else None
                        )
                        with suppress(OSError):
                            if history_candidate.is_absolute():
                                if history_candidate.is_symlink():
                                    keep_history_link = history_candidate.resolve().is_relative_to(
                                        resolved_workflow
                                    )
                                elif expected_history_owned is not None:
                                    keep_history_link = is_bound_claude_transcript(
                                        history_candidate, expected_history_owned
                                    )
                    if not keep_history_link:
                        parsed_entry.pop("transcript_link", None)
                        parsed_entry.pop("native_profile", None)
                        mutated_history = True
                        cleaned_lines.append(json.dumps(parsed_entry, ensure_ascii=False))
                        continue
                cleaned_lines.append(stripped_line)
            if mutated_history:
                with suppress(OSError):
                    write_private_text(history_file, "\n".join(cleaned_lines) + "\n")

        for record_file in sorted(claude_directory.glob("member-*.session")):
            try:
                binding = json.loads(record_file.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                continue
            if not isinstance(binding, dict):
                continue
            conversation_id = str(binding.get("id") or "").strip()
            saved_profile = str(binding.get("native_profile") or "").strip()
            raw_link = str(binding.get("transcript_link") or "").strip()
            expected_owned = (
                session_directory(
                    claude_directory / f"{record_file.name.split('.scope-', 1)[0]}"
                    if ".scope-" in record_file.name
                    else record_file
                )
                / f"{conversation_id}.jsonl"
            )
            link_valid = False
            if raw_link and saved_profile == local_profile and expected_owned.is_file():
                link_candidate = Path(raw_link)
                if link_candidate.is_absolute():
                    link_valid = is_bound_claude_transcript(link_candidate, expected_owned)
            if link_valid:
                continue
            member_stem = record_file.name.split(".scope-", 1)[0].removesuffix(".session")
            history_file = claude_directory / f"{member_stem}.history-sessions"
            if conversation_id:
                existing_ids: set[str] = set()
                existing_lines: list[str] = []
                if history_file.is_file():
                    with suppress(OSError):
                        for raw_line in history_file.read_text(encoding="utf-8").splitlines():
                            stripped_line = raw_line.strip()
                            if not stripped_line:
                                continue
                            existing_lines.append(stripped_line)
                            with suppress(ValueError):
                                parsed_history = json.loads(stripped_line)
                                if isinstance(parsed_history, dict) and isinstance(
                                    parsed_history.get("id"), str
                                ):
                                    existing_ids.add(parsed_history["id"])
                if conversation_id not in existing_ids:
                    existing_lines.append(json.dumps({"id": conversation_id}, ensure_ascii=False))
                with suppress(OSError):
                    write_private_text(history_file, "\n".join(existing_lines) + "\n")
            with suppress(OSError):
                record_file.unlink(missing_ok=True)

    # -------------------------------------------------------------------------
    # Custom HTTP routes (`/inputs`, `/turn`) and MCP / auth helpers
    # -------------------------------------------------------------------------

    async def open_inputs(self, request: Request) -> Response:
        """Stream NDJSON `{mode, text}` prompts to this member's `turn_events` plugin.

        Mounted at `GET /inputs` on `self.tool_mcp`. Rejects duplicate connections with HTTP 409,
        binds a unique `stream_token` so a closing prior stream after `reconnect()` cannot clobber
        a newly attached stream, holds ordinary `"queue"` messages until `self.active_turn is None`
        (so manual foreground turns finish uninterrupted), and calls `disconnect(stream_token)` on
        exit.

        Stream delivery flow:
            `GET /inputs` --> bind `stream_token` (409 if already attached)
                --> wait for `!pending_delivery` & (`complete_step_requested` | `steers` | idle `queue`)
                --> emit NDJSON `{mode, text}` --> on EOF/cancel: `disconnect(stream_token)`
        """
        if self.active_input_stream is not None:
            return Response(status_code=409)
        stream_token = object()
        self.active_input_stream = stream_token

        def input_ready() -> bool:
            if self.active_input_stream is not stream_token:
                return True
            if self.pending_delivery is not None:
                return False
            return (
                self.complete_step_requested
                or (self.workflow_turn is not None and self.has_ready_steers)
                or (self.active_turn is None and bool(self.queue))
            )

        async def inputs() -> AsyncIterator[bytes]:
            try:
                async with self.changed:
                    self.changed.notify_all()
                while self.active_input_stream is stream_token:
                    async with self.changed:
                        await self.changed.wait_for(input_ready)
                        if self.active_input_stream is not stream_token:
                            return
                        if self.complete_step_requested:
                            self.complete_step_requested = False
                            if self.workflow_turn is None or self.has_ready_steers:
                                continue
                            line = json.dumps({"mode": "complete_step", "text": ""}) + "\n"
                        else:
                            steering = self.workflow_turn is not None and self.has_ready_steers
                            text = self.begin_prompt("steer" if steering else "queue")
                            self.awaiting_start_deadline = (
                                time.monotonic() + self.START_ACK_TIMEOUT_SECONDS
                            )
                            self.changed.notify_all()
                            line = json.dumps({"mode": self.pending_delivery, "text": text}) + "\n"
                    yield line.encode()
            finally:
                await self.disconnect(stream_token)

        return StreamingResponse(inputs(), media_type="application/x-ndjson")

    async def on_turn_event(self, request: Request) -> Response:
        """Process native session, model, and turn notifications from the Claude mod.

        Mounted at `POST /turn` on `self.tool_mcp`. Distinguishes automated workflow turns
        (`event["workflow"] == True`) from manual operator turns typed directly into the TUI, so
        manual turns reserve `active_turn` without satisfying or failing `wait_for_settle()`.
        """
        event = await request.json()
        if event["session_id"] != self.conversation_id:
            return Response(status_code=409)
        kind = event.get("event")
        if kind == "model":
            model = event.get("model")
            previous_model, effort = self.model_selection()
            if self.live_model_selection is not None and model != previous_model:
                effort = None
            self.record_model_selection(model, effort)
            return Response(status_code=200)
        sub_before = self.native_active_subagents()
        async with self.changed:
            if kind == "session":
                bind_session_transcript(self.get_agent_file_path(""), Path(event["transcript"]))
            elif kind == "subagent_start":
                agent_id = str(event.get("agentId") or "")
                turn_id = str(event.get("turnId") or "turn")
                if agent_id:
                    self.interactive_subagent_turns.add((agent_id, turn_id))
            elif kind == "subagent_complete":
                agent_id = str(event.get("agentId") or "")
                turn_id = str(event.get("turnId") or "turn")
                self.interactive_subagent_turns.discard((agent_id, turn_id))
            elif kind == "start":
                self.active_turn = event["turnId"]
                if event["workflow"]:
                    self.workflow_turn = self.active_turn
                    self.accept_prompt()
                    self.awaiting_start_deadline = None
            elif kind == "complete":
                turn = event["turnId"]
                if self.active_turn == turn:
                    self.active_turn = None
                if self.workflow_turn == turn:
                    self.workflow_turn = None
                    self.complete_step_requested = False
                    if event["reason"] not in {"answer", "steered", "completed_step"}:
                        self.failure = f"Claude Code turn ended: {event['reason']}"
            elif kind == "failed":
                self.failure = event["error"]
                self.pending_delivery = None
                self.awaiting_start_deadline = None
                self.active_turn = None
                self.workflow_turn = None
                self.complete_step_requested = False
                self.interactive_subagent_turns.clear()
            self.changed.notify_all()
        if (
            self.on_model_selection_changed is not None
            and self.native_active_subagents() != sub_before
        ):
            self.on_model_selection_changed()
        if kind in ("subagent_complete", "complete", "failed"):
            with suppress(OSError):
                await asyncio.to_thread(self.snapshot_portable_storage, self.workflow_directory)
        return Response(status_code=200)

    async def disconnect(self, stream_token: object | None = None) -> None:
        """Detach the matching stream, preserve unsent steers, and wake all turn waiters.

        When `stream_token` is supplied by `open_inputs`, leaves state untouched if a newer
        reconnected stream has already replaced it.
        """
        had_subs = False
        async with self.changed:
            if stream_token is not None and self.active_input_stream is not stream_token:
                return
            had_subs = bool(self.interactive_subagent_turns)
            self.interactive_subagent_turns.clear()
            self.active_input_stream = None
            self.queue.clear()
            self.complete_step_requested = False
            self.pending_delivery = None
            self.awaiting_start_deadline = None
            self.active_turn = self.workflow_turn = None
            self.changed.notify_all()
        if had_subs and self.on_model_selection_changed is not None:
            self.on_model_selection_changed()

    def tool_mcp_args(self) -> list[str]:
        """Build `--mcp-config` and `--allowedTools` flags for this member's ForeRSI role tools.

        Auto-allows only `mcp__forersi__*` role tools while preserving user-configured MCP servers
        and explicit ask/deny rules in the operator's Claude profile.
        """
        if not self.tools:
            return []
        config = {"mcpServers": {"forersi": self.tool_stdio_server()}}
        role_tools = ",".join(f"mcp__forersi__{tool.__name__}" for tool in self.tools)
        return [
            f"--mcp-config={json.dumps(config, ensure_ascii=False)}",
            f"--allowedTools={role_tools}",
        ]

    @classmethod
    async def is_authenticated(cls, executable: Path, environment: dict[str, str]) -> bool:
        """Return whether `claude auth status --json` reports `loggedIn: true`."""

        async def probe() -> bool:
            returncode, stdout, _ = await run_auth_probe(
                [str(executable), "auth", "status", "--json"],
                environment=environment,
            )
            if returncode != 0:
                return False
            start = stdout.find("{")
            end = stdout.rfind("}")
            if start == -1 or end == -1 or end < start:
                return False
            try:
                return json.loads(stdout[start : end + 1]).get("loggedIn") is True
            except json.JSONDecodeError:
                return False

        if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
            return await probe()
        config_dir = Path(
            environment.get("CLAUDE_CONFIG_DIR")
            or os.environ.get("CLAUDE_CONFIG_DIR")
            or (Path.home() / ".claude")
        ).expanduser()
        watched = (
            config_dir / "settings.json",
            config_dir / ".claude.json",
            Path.home() / ".claude.json",
        )
        return await cached_account_auth_probe("claude", executable, watched, probe)

    @classmethod
    async def run_ephemeral_subagent(
        cls,
        executable: Path,
        *,
        prompt: str,
        cwd: Path,
        model: str | None = None,
        effort: ReasoningEffort | None = None,
        timeout_seconds: float | None = DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
        full_filesystem_access: bool = False,
        extra_directories: Sequence[Path] = (),
    ) -> EphemeralSubagentResult:
        """Execute `claude -p --output-format json --no-session-persistence`."""
        disallowed = ["EnterPlanMode", "ExitPlanMode", "AskUserQuestion", "Task", "Agent"]
        is_posix_root = os.name != "nt" and hasattr(os, "geteuid") and os.geteuid() == 0
        permission_mode = (
            "bypassPermissions" if full_filesystem_access and not is_posix_root else "dontAsk"
        )
        add_dir_args: list[str] = []
        for directory in dict.fromkeys(
            Path(item).expanduser().resolve() for item in extra_directories if Path(item).exists()
        ):
            add_dir_args.extend(["--add-dir", str(directory)])
        cmd = [
            str(executable),
            "-p",
            "--output-format",
            "json",
            "--no-session-persistence",
            "--permission-mode",
            permission_mode,
            *add_dir_args,
            f"--disallowedTools={','.join(disallowed)}",
        ]
        if model is not None:
            cmd.extend(["--model", model])
        if effort is not None:
            cmd.extend(["--effort", effort])
        stdout, stderr, code, timed_out = await run_headless_cli(
            cmd,
            cwd=cwd,
            stdin_text=prompt,
            env=dict(os.environ),
            timeout_seconds=timeout_seconds,
        )
        if timed_out:
            try:
                parsed = parse_claude_ephemeral_json(stdout, fallback_model=model)
            except ToolError:
                parsed = EphemeralSubagentResult(
                    harness="claude", model=model, output=(stdout or stderr).strip()
                )
            return replace(parsed, timed_out=True)
        parsed = parse_claude_ephemeral_json(stdout, fallback_model=model)
        if code != 0 and not parsed.output:
            detail = (stderr or stdout).strip()[-1200:] or f"exit status {code}"
            raise ToolError(f"Ephemeral `claude -p` failed: {detail}")
        return parsed


def parse_claude_ephemeral_json(
    stdout: str,
    *,
    fallback_model: str | None = None,
) -> EphemeralSubagentResult:
    """Extract final result text, model, tokens, and USD cost from `claude -p --output-format json`."""
    raw_text = stdout.strip()
    parsed: dict[str, object] | None = None
    for candidate in (raw_text, *(reversed(raw_text.splitlines()))):
        stripped = candidate.strip()
        if not stripped.startswith("{"):
            continue
        try:
            loaded = json.loads(stripped)
        except ValueError:
            continue
        if isinstance(loaded, dict):
            parsed = loaded
            break
    if parsed is None:
        return EphemeralSubagentResult(harness="claude", model=fallback_model, output=raw_text)

    if parsed.get("is_error") is True:
        raise ToolError(
            f"Ephemeral `claude -p` returned an error: {parsed.get('result') or raw_text}"
        )

    detected_model = fallback_model
    if isinstance(model_usage := parsed.get("modelUsage"), dict) and model_usage:
        first_model = next(iter(model_usage))
        if isinstance(first_model, str) and first_model:
            detected_model = first_model
    elif isinstance(parsed.get("model"), str) and parsed["model"]:
        detected_model = str(parsed["model"])

    usage = parsed.get("usage") if isinstance(parsed.get("usage"), dict) else {}
    assert isinstance(usage, dict)
    raw_cost = (
        float_field(parsed, "total_cost_usd")
        if isinstance(parsed.get("total_cost_usd"), (int, float))
        else None
    )
    result_text = str(parsed.get("result") or "").strip()
    return EphemeralSubagentResult(
        harness="claude",
        model=detected_model,
        output=result_text,
        input_tokens=int_field(usage, "input_tokens"),
        cache_read_tokens=int_field(usage, "cache_read_input_tokens"),
        cache_write_tokens=int_field(usage, "cache_creation_input_tokens"),
        output_tokens=int_field(usage, "output_tokens"),
        provider_cost_usd=raw_cost if raw_cost and raw_cost > 0.0 else None,
    )

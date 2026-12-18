# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Native Antigravity CLI (`agy`) runtime adapter for headless turns and visible TUI panes."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Collection, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response

from forersi.agent_runtimes.authentication import (
    CANCELLED_SIGN_IN,
    cached_account_auth_probe,
    prompt_login_choice,
    prompt_secret,
    run_auth_probe,
    run_interactive_login,
)
from forersi.agent_runtimes.base_runtime import (
    AgentRuntime,
    MessageDeliveryMode,
)
from forersi.agent_runtimes.context_window import resolve_model_context_window
from forersi.agent_runtimes.ephemeral import (
    DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
    EphemeralSubagentResult,
    terminate_ephemeral_tree,
)
from forersi.agent_runtimes.installation import (
    find_installed_cli,
    get_or_install_cli,
    resolve_cli_executable,
)

if TYPE_CHECKING:
    from forersi.agent_runtimes.windows_job import WindowsProcessJob
from forersi.agent_runtimes.tool_mcp import AgentTool, ToolMcpHost
from forersi.config import AgentConfig, ReasoningEffort, WorkflowConfig
from forersi.utils.paths import write_private_text
from forersi.utils.terminal import run_terminal
from forersi.workflow_runtimes.session_location import owns_native_harness_storage

from .acp import check_auth_method
from .auth_gate import is_agy_models_table_output, write_agy_auth_stamp
from .ephemeral import delete_agy_conversations, run_agy_ephemeral_subagent
from .headless import run_agy_headless_turn_loop, stop_agy_headless_turn
from .native_status import (
    agy_python_command,
    stage_agy_script,
    status_line_environment,
    status_line_settings,
)
from .record_file import (
    AGY_BRAIN_STORES,
    agy_member_conversations_dir,
    bind_agy_member_conversations,
    is_link_or_junction,
    link_directory,
    read_agy_foreign_host_ids,
    remove_agy_brain_entry,
    snapshot_agy_member_conversations,
)
from .transcript_view import decode_transcript_arg
from .usage import (
    AGY_SUBAGENT_CREATED_RE,
    discover_agy_descendant_ids,
    find_agy_transcript,
)

__all__ = [
    "SETTLED_COMPOSER_STATES",
    "AntigravityAgentRuntime",
    "resolve_agy_model_args",
    "sanitize_composer_prompt",
]

PLACEHOLDER_PREFIXES = (
    "Auto mode:",
    "Describe your next",
    "Ask anything",
    "Type a message",
)
ANSI_DIM_COMPOSER_RE = re.compile(r">\s*(?:\x1b\[[0-9;]*[2m]|\x1b\[90m|\x1b\[38;5;24\dm)")
AGY_MESSAGE_SENT_RE = re.compile(r'Message sent to "([0-9a-fA-F-]{36})"')
AGY_SYSTEM_SENDER_RE = re.compile(r"\bsender=([0-9a-fA-F-]{36})\b")
SETTLED_COMPOSER_STATES = frozenset({"idle", "error"})


class AntigravityAgentRuntime(AgentRuntime):
    """Drive one native Antigravity CLI (`agy`) member via headless `stream-json` or TUI pane.

    Each member prepares an isolated `<member>.workspace/.agents/` customization tree (exposing its
    private MCP tool server, `always_on` role rule, and `PreInvocation`/`PreToolUse`/`Stop` hooks)
    plus a session-scoped `<member>.settings.json` status-line reporter. Unviewed background turns
    run PTY-lessly via `agy --print --output-format stream-json`, while focused or entry panes
    launch the interactive `agy` TUI via `agy_launch.py`.

    Startup and turn lifecycle:
        AgentRuntime.open_runtime():
            +-- non-entry dormant --> stage `.workspace/.agents` & mount zero-PTY dormant pane
            +-- entry / focused   --> `open_conversation()` --> launch `agy` TUI (`agy_launch.py`)
                                  --> `wait_for_terminal_ready` --> `wait_for_dispatch_ready`
        ensure_turn_ready() (unviewed dormant member):
            `open_headless_turn()` --> `run_agy_headless_turn_loop` (`agy --print --output-format stream-json`)
        send_message(mode) --> enqueue on `steers` (mid-turn) or `queue` (idle-only)
            --> `dispatch_prompts()` checks composer has no human draft --> `agent prompt`
        POST /turn (`PreInvocation`, `PreToolUse`, `Stop`) + POST /status (`native_status.py`)
            --> track workflow vs manual operator turns, deny unattended interactive prompts,
                enforce joint `max_subagents`, and settle turns cleanly
    """

    harness_name = "agy"
    supports_ephemeral_subagent = True
    START_ACK_TIMEOUT_SECONDS = 60.0
    DISPATCH_READY_TIMEOUT_SECONDS = 150.0
    MCP_WARMUP_RETRY_INTERVAL_SECONDS = 20.0
    BACKGROUND_TASK_WAIT_TIMEOUT_SECONDS = 1800.0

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
        """Mount `/status` and `/turn` routes on `self.tool_mcp` and initialize turn state."""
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
        self.tool_mcp.custom_route("/status", methods=["POST"])(self.on_status_event)
        self.tool_mcp.custom_route("/turn", methods=["POST"])(self.on_turn_event)
        self.server_name = ""
        self.conversation_id: str | None = None
        self.transcript_published = False
        self.expected_launch_id: str | None = None
        self.member_workspace = self.get_agent_file_path(".workspace")
        self.settings_file = self.get_agent_file_path(".settings.json")
        self.status_file = self.get_agent_file_path(".status.json")
        self.id_file = self.get_agent_file_path(".id")
        self.user_statusline_command: str | None = None

        self.changed = asyncio.Condition()
        self.dispatcher_task: asyncio.Task[None] | None = None
        self.status_ready = False
        self.mcp_ready = not bool(self.tools)
        self.agent_state = "initializing"
        self.pending_input_count = 0
        self.tool_confirmation_pending = False
        self.active_turn = False
        self.pre_invocation_seen = False
        self.idle_since: float | None = None
        self.error_since: float | None = None
        self.workflow_turn_active = False
        self.awaiting_turn_start = False
        self.awaiting_start_deadline: float | None = None
        self.awaiting_background_tasks = False
        self.background_wait_deadline: float | None = None
        self.background_wait_started_wall = 0.0
        self.background_wait_started_mono = 0.0
        self.subagent_cursor_path: Path | None = None
        self.subagent_cursor_ino = 0
        self.subagent_cursor_offset = 0
        self.session_spawned_subagents = 0
        self.known_subagent_ids: set[str] = set()
        self.running_subagent_ids: set[str] = set()
        self.latest_planner_step_index = -1
        self.pending_step_spawns = 0
        self.pending_step_anchor = -1
        self.last_child_mtime_check_mono = 0.0
        self.cached_child_mtime = 0.0
        self.completed_step_cancelled = False
        self.last_recorded_cost_usd: float | None = None
        self.cost_by_conversation: dict[str, float] | None = None
        self.headless_executable: Path | None = None
        self.headless_runner_task: asyncio.Task[None] | None = None
        self.launched_directories: tuple[Path, ...] = self.accessible_directories()
        self.config_restart_pending = False
        self.headless_process: asyncio.subprocess.Process | None = None
        self.headless_job: WindowsProcessJob | None = None
        self.headless_in_flight_steps: set[str] = set()
        self.headless_stop_error: str | None = None
        self.headless_awaiting_background = False
        self.headless_steer_preempted = False

    # -------------------------------------------------------------------------
    # Pre-session CLI installation, authentication, and workspace trust
    # -------------------------------------------------------------------------

    @classmethod
    async def ensure_installed(cls) -> Path:
        """Locate the `agy` launcher on `PATH` or in its user install directory, installing if absent."""
        windows = os.name == "nt"
        return await get_or_install_cli(
            "agy",
            cls.default_installed_path(),
            "https://antigravity.google/cli/install." + ("ps1" if windows else "sh"),
            shell="bash",
        )

    @classmethod
    async def can_open_standby(cls, *, model: str | None = None) -> bool:
        """Return non-interactively whether `agy` is installed and authenticated for standby."""
        executable = find_installed_cli("agy", cls.default_installed_path())
        if executable is None:
            return False
        try:
            if os.environ.get("AGY_ADC_AUTH", "").lower() == "true":
                return await check_auth_method(executable, os.environ, method_id="agent-platform")
            if os.environ.get("GEMINI_API_KEY"):
                return await check_auth_method(executable, os.environ, method_id="gemini-api-key")
            return await cls.has_account_login(executable)
        except (OSError, TimeoutError, RuntimeError, SystemExit):
            return False

    @staticmethod
    def default_installed_path() -> Path:
        """Return the default user installation path for the `agy` launcher."""
        if os.name == "nt":
            return (
                Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
                / "agy/bin/agy.exe"
            )
        return Path.home() / ".local/bin/agy"

    @classmethod
    async def ensure_authenticated(cls, executable: Path, *, model: str | None = None) -> None:
        """Verify Antigravity credentials on the foreground terminal before starting a session.

        Called by `sessions.host` before launching `forersi-terminal`. Folder trust prompts are
        handled natively inside the focused `Coordinator` entry pane inside the ForeRSI workspace
        rather than spawning a standalone pre-session `agy` TUI.
        """
        if os.environ.get("AGY_ADC_AUTH", "").lower() == "true":
            if not await check_auth_method(executable, os.environ, method_id="agent-platform"):
                gcloud = resolve_cli_executable("gcloud")
                if gcloud is None:
                    raise SystemExit(
                        "forersi: AGY_ADC_AUTH=true requires Google Cloud Application Default Credentials. "
                        "Install gcloud and run 'gcloud auth application-default login', or unset AGY_ADC_AUTH."
                    )
                await prompt_login_choice(
                    "Antigravity ADC authentication (AGY_ADC_AUTH=true) is not configured:",
                    ("Sign in with gcloud auth application-default login",),
                )
                if (
                    await run_interactive_login(
                        [str(gcloud), "auth", "application-default", "login"]
                    )
                    != 0
                ):
                    raise SystemExit(CANCELLED_SIGN_IN)
                if not await check_auth_method(executable, os.environ, method_id="agent-platform"):
                    raise SystemExit(CANCELLED_SIGN_IN)
        elif os.environ.get("GEMINI_API_KEY"):
            if not await check_auth_method(executable, os.environ, method_id="gemini-api-key"):
                raise SystemExit("forersi: Antigravity rejected GEMINI_API_KEY authentication.")
        elif not await cls.has_account_login(executable):
            if cls.configured_model_provider() == "gemini":
                os.environ["GEMINI_API_KEY"] = await prompt_secret(
                    "Antigravity settings.json selects modelProvider='gemini'. Enter GEMINI_API_KEY: "
                )
                if not await check_auth_method(executable, os.environ, method_id="gemini-api-key"):
                    raise SystemExit(CANCELLED_SIGN_IN)
            else:
                choice = await prompt_login_choice(
                    "Antigravity is not signed in. Choose how to authenticate:",
                    (
                        "Sign in with Google / Gemini Enterprise account",
                        "Enter GEMINI_API_KEY for this session",
                    ),
                )
                if choice == 0:
                    if await run_interactive_login([str(executable), "acp", "--login"]) != 0:
                        raise SystemExit(CANCELLED_SIGN_IN)
                    if not await cls.has_account_login(executable):
                        raise SystemExit(CANCELLED_SIGN_IN)
                else:
                    os.environ["GEMINI_API_KEY"] = await prompt_secret("GEMINI_API_KEY: ")
                    if not await check_auth_method(
                        executable, os.environ, method_id="gemini-api-key"
                    ):
                        raise SystemExit(CANCELLED_SIGN_IN)

    # -------------------------------------------------------------------------
    # Core member lifecycle (workspace preparation, dispatch, teardown)
    # -------------------------------------------------------------------------

    @staticmethod
    def agy_environment(
        *,
        model: str | None = None,
        context_window_tokens: int = AgentConfig.CONTEXT_WINDOW_TOKENS,
        auto_compact_percent: int = AgentConfig.AUTO_COMPACT_PERCENT,
    ) -> dict[str, str]:
        """Return clean `os.environ` with ForeRSI's model-clamped token-budget auto-compaction default."""
        environment = {
            key: value for key, value in os.environ.items() if not key.startswith("ANTIGRAVITY_")
        }
        effective_window = (
            resolve_model_context_window(model, target=context_window_tokens)
            or context_window_tokens
        )
        compact_tokens = effective_window * auto_compact_percent // 100
        environment.setdefault("AGY_CLI_AUTO_COMPACT_OVERRIDE", str(compact_tokens))
        return environment

    async def open_conversation(self) -> None:
        """Prepare member-scoped `.agents` customizations, reset turn state, and start dispatcher."""
        if not self.server_name:
            self.server_name = self.ensure_mcp_server_name()
        if self.id_file.is_file():
            self.conversation_id = str(UUID(self.id_file.read_text(encoding="utf-8").strip()))
        self.transcript_published = False
        self.sync_owned_conversations()
        self.expected_launch_id = self.conversation_id
        self.status_file.unlink(missing_ok=True)
        self.prepare_member_customizations(system_prompt=self.system_prompt_text)
        self.reset_subagent_session_watermark()

        async with self.changed:
            self.status_ready = False
            self.mcp_ready = not bool(self.tools)
            self.agent_state = "initializing"
            self.pending_input_count = 0
            self.tool_confirmation_pending = False
            self.active_turn = False
            self.pre_invocation_seen = False
            self.idle_since = None
            self.error_since = None
            self.workflow_turn_active = False
            self.awaiting_turn_start = False
            self.awaiting_start_deadline = None
            self.awaiting_background_tasks = False
            self.background_wait_deadline = None
            self.background_wait_started_wall = 0.0
            self.background_wait_started_mono = 0.0
            self.pending_step_spawns = 0
            self.completed_step_cancelled = False
            self.failure = None
            self.changed.notify_all()

        if self.dispatcher_task is None or self.dispatcher_task.done():
            self.dispatcher_task = asyncio.create_task(self.dispatch_prompts())

    def build_launch_command(
        self,
        executable: Path,
        *,
        system_prompt: str | None = None,
    ) -> list[str]:
        """Build the replayable command launching native `agy` inside this member's terminal pane."""
        self.prepare_member_customizations(system_prompt=system_prompt)
        launcher = stage_agy_script("agy_launch.py")
        accessible_dirs = self.accessible_directories()
        self.launched_directories = accessible_dirs
        self.config_restart_pending = False
        add_dir_args: list[str] = []
        for directory in dict.fromkeys((*accessible_dirs, self.member_workspace.resolve())):
            add_dir_args.extend(["--add-dir", str(directory)])
        command = [
            sys.executable,
            "-I",
            "-S",
            str(launcher),
            str(self.id_file.resolve()),
            str(executable),
            "--dangerously-skip-permissions",
            *add_dir_args,
            "--settings",
            str(self.settings_file.resolve()),
        ]
        command.extend(resolve_agy_model_args(self.agent_config.model, self.agent_config.effort))
        return command

    def launch_environment(self) -> dict[str, str]:
        """Return pane environment variables configuring compaction, status reporting, and hooks."""
        effective_window = (
            resolve_model_context_window(
                self.agent_config.model,
                target=self.agent_config.context_window_tokens,
            )
            or self.agent_config.context_window_tokens
        )
        compact_tokens = effective_window * self.agent_config.auto_compact_percent // 100
        environment = {
            "HERDR_AGENT": self.harness_name,
            "AGY_CLI_AUTO_COMPACT_OVERRIDE": os.environ.get(
                "AGY_CLI_AUTO_COMPACT_OVERRIDE", str(compact_tokens)
            ),
            "FORERSI_AGY_TURN_HOOK": str(stage_agy_script("turn_events.py")),
            **status_line_environment(
                self.status_file,
                id_file=self.id_file,
                mcp_address_file=self.get_agent_file_path(".mcp-url"),
                user_statusline=self.user_statusline_command,
            ),
        }
        return environment

    async def wait_for_dispatch_ready(self, agent: dict[str, object]) -> None:
        """Wait for `agy` `idle` readiness and warm up its workspace MCP server via `/mcp`.

        Called by `BaseRuntime.start()` and `reconnect()` before `send_message()` accepts prompts.

        Readiness flow:
            poll `status_file` / `/status` until `agent_state == "idle"`
                --> `has_listed_tools`?
                    +-- Yes --> mark `mcp_ready`
                    +-- No  --> submit `/mcp` (`--require-idle`) --> wait `tools/list` --> `esc` --> `mcp_ready`
        """
        status_deadline = (
            None if self.is_entry_pane else time.monotonic() + self.DISPATCH_READY_TIMEOUT_SECONDS
        )
        while True:
            self.sync_status_from_disk()
            async with self.changed:
                if self.failure is not None:
                    raise RuntimeError(self.failure)
                if self.status_ready:
                    break
                if status_deadline is not None:
                    remaining = status_deadline - time.monotonic()
                    if remaining <= 0:
                        raise RuntimeError(
                            "Antigravity TUI did not report idle readiness within "
                            f"{self.DISPATCH_READY_TIMEOUT_SECONDS:.0f} seconds."
                        )
                    wait_slice = min(0.25, remaining)
                else:
                    wait_slice = 0.25
                with suppress(TimeoutError):
                    await asyncio.wait_for(self.changed.wait(), timeout=wait_slice)
            if self.is_entry_pane and await self.get_agent() is None:
                raise RuntimeError("Antigravity entry pane exited before becoming ready.")

        if self.mcp_ready:
            return
        # Stage: `agy` lazily connects `.agents/mcp_config.json` servers only when `/mcp` or a
        # turn opens `mcp_manager`. Trigger `/mcp` -> `tools/list` -> `esc` at zero token cost so
        # Turn 1 always sees every ForeRSI role tool.
        target = str(agent["terminal_id"])
        mcp_deadline = time.monotonic() + self.DISPATCH_READY_TIMEOUT_SECONDS
        opened_overlay = False
        next_mcp_nudge = time.monotonic()
        if not self.tool_mcp_host.has_listed_tools(self.tool_mcp):
            try:
                await self.tool_mcp_host.wait_for_tools_listed(self.tool_mcp, timeout=1.0)
            except TimeoutError:
                await self.submit_idle_prompt(target, "/mcp", timeout=15.0)
                opened_overlay = True
                next_mcp_nudge = time.monotonic() + self.MCP_WARMUP_RETRY_INTERVAL_SECONDS
        try:
            while not self.tool_mcp_host.has_listed_tools(self.tool_mcp):
                self.sync_status_from_disk()
                async with self.changed:
                    if self.failure is not None:
                        raise RuntimeError(self.failure)
                    if self.closed:
                        raise RuntimeError("Antigravity member closed before loading MCP tools.")
                now = time.monotonic()
                remaining = mcp_deadline - now
                if remaining <= 0:
                    raise RuntimeError(
                        "Antigravity did not load ForeRSI MCP tools within "
                        f"{self.DISPATCH_READY_TIMEOUT_SECONDS:.0f} seconds."
                    )
                if await self.get_agent() is None:
                    raise RuntimeError("Antigravity exited before loading ForeRSI MCP tools.")
                if now >= next_mcp_nudge and remaining > 5.0:
                    if opened_overlay:
                        await run_terminal(
                            ["agent", "send-keys", target, "esc"],
                            self.terminal_session_name,
                            capture_output=True,
                        )
                        await asyncio.sleep(0.35)
                    with suppress(RuntimeError, TimeoutError):
                        await self.submit_idle_prompt(target, "/mcp", timeout=8.0)
                        opened_overlay = True
                    next_mcp_nudge = time.monotonic() + self.MCP_WARMUP_RETRY_INTERVAL_SECONDS
                with suppress(TimeoutError):
                    await self.tool_mcp_host.wait_for_tools_listed(
                        self.tool_mcp, timeout=min(0.25, max(0.05, mcp_deadline - time.monotonic()))
                    )
            await asyncio.sleep(0.2)
        finally:
            if opened_overlay:
                await run_terminal(
                    ["agent", "send-keys", target, "esc"],
                    self.terminal_session_name,
                    capture_output=True,
                )
                await asyncio.sleep(0.25)
        async with self.changed:
            self.mcp_ready = True
            self.changed.notify_all()

    async def submit_idle_prompt(
        self,
        target: str,
        prompt_text: str,
        *,
        timeout: float = 10.0,
    ) -> None:
        """Submit `prompt_text` with `--require-idle` once PTY quiescence catches up with `native_status`.

        Called by `wait_for_dispatch_ready` (`/mcp`). `native_status.py` posts
        `agent_state == "idle"` immediately from `agy`'s statusline render, whereas
        `forersi-terminal` clears `agent_busy` after PTY output quiescence (~0.5-1.5s). Polls
        only while `native_status` confirms the member remains idle, failing immediately if a turn
        starts, confirmation is pending, or the terminal reports a non-busy error.
        """
        deadline = time.monotonic() + timeout
        while True:
            self.sync_status_from_disk()
            async with self.changed:
                if self.failure is not None:
                    raise RuntimeError(self.failure)
                if (
                    self.closed
                    or self.active_turn
                    or self.workflow_turn_active
                    or self.awaiting_turn_start
                    or self.awaiting_background_tasks
                    or self.pending_input_count > 0
                    or self.tool_confirmation_pending
                    or self.agent_state not in SETTLED_COMPOSER_STATES
                ):
                    raise RuntimeError(
                        f"Cannot submit {prompt_text!r}: Antigravity member is not idle "
                        f"(state={self.agent_state!r})."
                    )
            try:
                await run_terminal(
                    ["agent", "prompt", target, prompt_text, "--require-idle"],
                    self.terminal_session_name,
                    capture_output=True,
                )
                return
            except subprocess.CalledProcessError as error:
                combined = f"{error.stdout or ''}\n{error.stderr or ''}".strip()
                transient_quiescence = "agent_busy" in combined or "agent_not_ready" in combined
                if transient_quiescence and time.monotonic() < deadline:
                    await asyncio.sleep(0.2)
                    continue
                raise RuntimeError(
                    f"Failed to submit {prompt_text!r} to Antigravity pane {target}: "
                    f"{combined or error}"
                ) from error

    def prepare_dormant_identity(self, *, system_prompt: str | None) -> None:
        """Materialize `.agents/` rules/hooks and read any saved `.id` UUID before dormant mount."""
        if not self.server_name:
            self.server_name = self.ensure_mcp_server_name()
        if self.id_file.is_file():
            with suppress(OSError, ValueError):
                self.conversation_id = str(UUID(self.id_file.read_text(encoding="utf-8").strip()))
        self.sync_owned_conversations()
        self.prepare_member_customizations(
            system_prompt=system_prompt if system_prompt is not None else self.system_prompt_text
        )

    async def open_headless_turn(self) -> bool:
        """Prepare PTY-less `agy --print --output-format stream-json` execution for background turns."""
        self.headless_executable = await self.ensure_installed()
        self.prepare_dormant_identity(system_prompt=self.effective_system_prompt())
        self.reset_subagent_session_watermark()
        self.failure = None
        return True

    async def release_headless_for_pane_attach(self) -> None:
        """Stop any active headless `agy` turn runner before attaching an interactive TUI pane."""
        await stop_agy_headless_turn(self)

    def record_history_id(self, conversation_id: str) -> None:
        """Append `conversation_id` into `.history-ids` once so usage stays monotonic."""
        history_file = self.get_agent_file_path(".history-ids")
        existing_lines: list[str] = []
        if history_file.is_file():
            with suppress(OSError):
                existing_lines = [
                    line.strip()
                    for line in history_file.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
        if conversation_id not in existing_lines:
            existing_lines.append(conversation_id)
            write_private_text(history_file, "\n".join(existing_lines) + "\n")

    async def reset_conversation(self) -> bool:
        """Archive the active `.id` into `.history-ids` so the next turn opens a clean session."""
        async with self.lifecycle, self.message_lock:
            current_id = self.native_session_id()
            await self.prepare_for_conversation_reset()
            self.sync_owned_conversations(current_id)
            archived = False
            if current_id is not None:
                self.record_history_id(current_id)
                archived = True
            self.id_file.unlink(missing_ok=True)
            self.status_file.unlink(missing_ok=True)
            self.conversation_id = None
            self.transcript_published = False
            self.expected_launch_id = None
            self.reset_subagent_session_watermark()
            if self.workspace_id is not None and (archived or not self.dormant):
                await self.suspend_to_dormant_pane()
            return archived

    async def wait_for_operator_turn(self) -> None:
        """Wait for any running manual operator turn to settle before arming workflow step tools."""
        await super().wait_for_operator_turn()
        if self.dormant or self.headless_active:
            return
        async with self.changed:
            while (
                not self.closed
                and not self.workflow_turn_active
                and (
                    self.active_turn
                    or self.awaiting_background_tasks
                    or self.agent_state in {"working", "tool_use", "reviewing"}
                    or self.pending_input_count > 0
                )
            ):
                await self.changed.wait()

    async def send_message(
        self,
        message: str,
        mode: MessageDeliveryMode = "queue",
        *,
        sender: str = "workflow",
    ) -> None:
        """Enqueue `message` for `"queue"` (idle-only) or `"steer"` (mid-turn) native delivery."""
        if mode not in ("queue", "steer") or not message.strip():
            raise ValueError("Expected a nonempty queue or steer message.")
        if mode == "queue":
            await self.ensure_turn_ready()
            self.last_prompt_accepted = False
        preempt_proc: asyncio.subprocess.Process | None = None
        preempt_job: WindowsProcessJob | None = None
        async with self.changed:
            if mode == "steer" and (self.dormant or self.step_completed or self.failure is not None):
                raise RuntimeError("Antigravity member has no active workflow turn to steer.")
            if self.headless_active:
                if (
                    mode == "steer"
                    and not self.workflow_turn_active
                    and not self.awaiting_turn_start
                ):
                    raise RuntimeError("Antigravity member has no active workflow turn to steer.")
                if mode == "queue":
                    self.failure = None
                self.enqueue_prompt(message, mode, sender)
                if (
                    mode == "steer"
                    and self.headless_process is not None
                    and self.headless_awaiting_background
                    and not self.headless_in_flight_steps
                    and self.native_active_subagents() == 0
                ):
                    # Wake a turn sitting idle in `Stop(fullyIdle=false)` waiting on a background command.
                    self.headless_awaiting_background = False
                    self.headless_steer_preempted = True
                    preempt_proc = self.headless_process
                    preempt_job = self.headless_job
                elif self.headless_runner_task is None or self.headless_runner_task.done():
                    self.awaiting_turn_start = True
                    self.awaiting_start_deadline = time.monotonic() + self.START_ACK_TIMEOUT_SECONDS
                    self.headless_runner_task = asyncio.create_task(
                        run_agy_headless_turn_loop(self)
                    )
                self.changed.notify_all()
            else:
                if (
                    self.closed
                    or self.terminal_id is None
                    or not self.status_ready
                    or not self.mcp_ready
                ):
                    raise RuntimeError("Antigravity workflow dispatch requires a live TUI member.")
                if mode == "steer" and not self.workflow_turn_active:
                    raise RuntimeError("Antigravity member has no active workflow turn to steer.")
                if mode == "queue":
                    self.failure = None
                self.enqueue_prompt(message, mode, sender)
                self.changed.notify_all()
        if preempt_proc is not None:
            await terminate_ephemeral_tree(preempt_proc, preempt_job)

    def pop_headless_stop_error(self) -> str | None:
        """Return and clear any headless `Stop` hook error recorded for the active turn."""
        error, self.headless_stop_error = self.headless_stop_error, None
        return error

    async def wait_for_settle(self) -> None:
        """Wait until all queued/steered workflow prompts have started and settled cleanly.

        Settle state machine:
            `failure` or `closed`                      --> raise `RuntimeError`
            `headless_active` & queues/turns empty     --> return
            `awaiting_background_tasks` & `step_completed` --> clear wait & `workflow_turn_active`
            `awaiting_background_tasks` >= 1800s       --> clear readiness & raise timeout `RuntimeError`
            queues empty & `!workflow_turn_active` & `!active_turn` & `idle` --> return
        """
        try:
            while True:
                if not self.headless_active:
                    self.sync_status_from_disk()
                async with self.changed:
                    if self.failure is not None:
                        if self.pending_delivery == "queue":
                            self.pending_delivery = None
                        failure, self.failure = self.failure, None
                        raise RuntimeError(failure)
                    if self.closed or (not self.headless_active and self.terminal_id is None):
                        raise RuntimeError("Antigravity member closed before settling its turn.")
                    if self.headless_active:
                        if (
                            not self.has_ready_steers
                            and not self.has_pending_prompt
                            and not self.awaiting_turn_start
                            and not self.workflow_turn_active
                            and not self.active_turn
                        ):
                            break
                        if self.awaiting_turn_start and self.awaiting_start_deadline is not None:
                            remaining = self.awaiting_start_deadline - time.monotonic()
                            if remaining <= 0:
                                self.awaiting_turn_start = False
                                self.awaiting_start_deadline = None
                                self.workflow_turn_active = False
                                self.changed.notify_all()
                                raise RuntimeError(
                                    "Antigravity did not start the headless workflow turn within "
                                    f"{self.START_ACK_TIMEOUT_SECONDS:.0f}s."
                                )
                            with suppress(TimeoutError):
                                await asyncio.wait_for(self.changed.wait(), timeout=remaining)
                        else:
                            await self.changed.wait()
                        continue
                    if (
                        self.awaiting_background_tasks
                        and not self.active_turn
                        and not self.has_ready_steers
                        and self.pending_input_count == 0
                    ):
                        if self.step_completed or self.completed_step_cancelled:
                            self.awaiting_background_tasks = False
                            self.background_wait_deadline = None
                            self.workflow_turn_active = False
                            self.completed_step_cancelled = False
                            self.changed.notify_all()
                        else:
                            if self.background_wait_deadline is not None:
                                _, _, child_mtime = self.inspect_subagent_state(
                                    include_child_mtime=True
                                )
                                if (
                                    child_mtime > 0.0
                                    and child_mtime >= self.background_wait_started_wall - 1.0
                                ):
                                    child_mono = self.background_wait_started_mono + max(
                                        0.0, child_mtime - self.background_wait_started_wall
                                    )
                                    self.background_wait_deadline = max(
                                        self.background_wait_deadline,
                                        child_mono + self.BACKGROUND_TASK_WAIT_TIMEOUT_SECONDS,
                                    )
                            if (
                                self.background_wait_deadline is not None
                                and time.monotonic() >= self.background_wait_deadline
                            ):
                                self.awaiting_background_tasks = False
                                self.background_wait_deadline = None
                                self.workflow_turn_active = False
                                self.completed_step_cancelled = False
                                self.status_ready = False
                                self.mcp_ready = False
                                self.changed.notify_all()
                                raise RuntimeError(
                                    "Antigravity background task did not wake the workflow turn within "
                                    f"{self.BACKGROUND_TASK_WAIT_TIMEOUT_SECONDS:.0f}s."
                                )
                    if (
                        not self.has_pending_prompt
                        and not self.awaiting_turn_start
                        and not self.workflow_turn_active
                        and not self.active_turn
                        and self.agent_state in SETTLED_COMPOSER_STATES
                        and self.pending_input_count == 0
                    ):
                        break
                    if self.awaiting_turn_start and self.awaiting_start_deadline is not None:
                        remaining = self.awaiting_start_deadline - time.monotonic()
                        if remaining <= 0:
                            self.pending_delivery = None
                            self.awaiting_turn_start = False
                            self.awaiting_start_deadline = None
                            self.workflow_turn_active = False
                            self.status_ready = False
                            self.mcp_ready = False
                            self.changed.notify_all()
                            raise RuntimeError(
                                "Antigravity did not start the workflow turn within "
                                f"{self.START_ACK_TIMEOUT_SECONDS:.0f}s."
                            )
                        timeout = min(0.5, remaining)
                    elif self.awaiting_background_tasks and self.background_wait_deadline is not None:
                        remaining = max(0.0, self.background_wait_deadline - time.monotonic())
                        timeout = min(0.5, remaining)
                    elif self.idle_since is not None or self.error_since is not None:
                        timeout = 0.25
                    else:
                        timeout = 1.0
                    with suppress(TimeoutError):
                        await asyncio.wait_for(self.changed.wait(), timeout=timeout)
        finally:
            with suppress(OSError):
                await asyncio.to_thread(self.snapshot_portable_storage, self.workflow_directory)

    def has_active_foreground_work(self) -> bool:
        """Return whether native `agy` is running an active invocation or foreground tool call."""
        if self.headless_active:
            return bool(self.headless_in_flight_steps) or self.native_active_subagents() > 0
        self.sync_status_from_disk()
        return (
            self.active_turn
            or self.pending_input_count > 0
            or self.agent_state in {"working", "tool_use", "reviewing"}
        )

    async def interrupt_completed_turn(self) -> None:
        """Settle a completed `agy` turn once native execution is idle without cancelling active work."""
        if self.headless_active:
            process: asyncio.subprocess.Process | None = None
            job: WindowsProcessJob | None = None
            async with self.changed:
                if (
                    self.workflow_turn_active
                    and not self.awaiting_turn_start
                    and not self.has_pending_prompt
                    and not self.headless_in_flight_steps
                    and self.native_active_subagents() == 0
                ):
                    self.completed_step_cancelled = True
                    process = self.headless_process
                    job = self.headless_job
                    self.changed.notify_all()
            if process is not None:
                await terminate_ephemeral_tree(process, job)
            return

        self.sync_status_from_disk()
        async with self.changed:
            if (
                self.terminal_id is None
                or not self.workflow_turn_active
                or self.awaiting_turn_start
                or self.has_pending_prompt
                or self.active_turn
                or self.pending_input_count > 0
                or self.agent_state in {"working", "tool_use", "reviewing"}
            ):
                return
            if self.agent_state in SETTLED_COMPOSER_STATES:
                self.awaiting_background_tasks = False
                self.background_wait_deadline = None
                self.background_wait_started_wall = 0.0
                self.background_wait_started_mono = 0.0
                self.workflow_turn_active = False
                self.completed_step_cancelled = False
                self.changed.notify_all()
                return
            self.completed_step_cancelled = True
            target = self.terminal_id
        await run_terminal(
            ["agent", "send-keys", target, "esc"],
            self.terminal_session_name,
            capture_output=True,
        )

    async def stop_agent_runtime(self, *, fast: bool = False) -> None:
        """Cancel dispatch before taking its lock to clean up the runner and live pane."""
        dispatcher, self.dispatcher_task = self.dispatcher_task, None
        if dispatcher is not None:
            dispatcher.cancel()
            await asyncio.gather(dispatcher, return_exceptions=True)
        await stop_agy_headless_turn(self)

        async with self.changed:
            self.status_ready = False
            self.mcp_ready = False
            self.queue.clear()
            self.pending_delivery = None
            self.awaiting_turn_start = False
            self.awaiting_start_deadline = None
            self.awaiting_background_tasks = False
            self.background_wait_deadline = None
            self.background_wait_started_wall = 0.0
            self.background_wait_started_mono = 0.0
            self.pending_step_spawns = 0
            self.active_turn = False
            self.workflow_turn_active = False
            self.failure = None
            self.changed.notify_all()

        agent = await self.get_agent()
        if agent is None:
            self.sync_owned_conversations()
            return
        target = str(agent["terminal_id"])
        await run_terminal(
            ["agent", "send-keys", target, "esc", "ctrl+d", "ctrl+d"],
            self.terminal_session_name,
            capture_output=True,
        )
        timeout_ms = "1500" if fast else "30000"
        try:
            await run_terminal(
                ["agent", "wait", target, "--until-stopped", "--timeout", timeout_ms],
                self.terminal_session_name,
                capture_output=True,
            )
        except subprocess.CalledProcessError:
            if not fast:
                raise
            with suppress(subprocess.CalledProcessError):
                await run_terminal(
                    ["pane", "remove", "--key", self.pane_key, "--terminal-id", target],
                    self.terminal_session_name,
                    capture_output=True,
                )
        self.sync_owned_conversations()

    @classmethod
    def has_saved_member(
        cls,
        workflow_directory: Path,
        workgroup_name: str,
        agent_name: str,
    ) -> bool:
        """Return whether this Antigravity member owns an active, stashed, or historical conversation."""
        id_path = cls.member_file_path(workflow_directory, workgroup_name, agent_name, ".id")
        conv_dir = agy_member_conversations_dir(id_path)
        base = id_path.with_suffix("")
        parent = base.parent
        return (
            id_path.is_file()
            or cls.member_file_path(
                workflow_directory, workgroup_name, agent_name, ".history-ids"
            ).is_file()
            or (conv_dir.is_dir() and any(conv_dir.iterdir()))
            or (parent.is_dir() and any(parent.glob(f"{base.name}.scope-*.id")))
        )

    def has_saved_conversation(self) -> bool:
        """Return whether this Antigravity member currently has an active `.id` to `--resume`."""
        return self.id_file.is_file() or self.conversation_id is not None

    async def is_healthy(self) -> bool:
        """Return whether the native `agy` terminal pane, headless runner, or dormant state is healthy."""
        if self.dormant or self.headless_active:
            return await super().is_healthy()
        if (
            self.config_restart_pending
            and not self.active_turn
            and not self.workflow_turn_active
            and not self.queue
        ):
            return False
        return self.status_ready and self.mcp_ready and await super().is_healthy()

    def native_session_id(self) -> str | None:
        """Return this member's Antigravity `conversation_id` UUID (live or persisted in `.id`)."""
        if self.conversation_id is None and self.id_file.is_file():
            with suppress(OSError, ValueError):
                self.conversation_id = str(UUID(self.id_file.read_text(encoding="utf-8").strip()))
        return self.conversation_id

    def native_active_subagents(self) -> int:
        """Return the number of active native `agy` subagents tracked in `transcript.jsonl`."""
        if self.closed or self.dormant:
            return 0
        _, active_on_disk, _ = self.inspect_subagent_state(include_child_mtime=False)
        return active_on_disk + self.pending_step_spawns

    def sync_owned_conversations(
        self,
        *extra_ids: str | None,
        in_flight: bool = False,
    ) -> None:
        """Bind native `brain/<uuid>` trees into `<session>/runtime/harnesses/agy/conversations/`."""
        bind_agy_member_conversations(
            self.id_file,
            self.conversation_id,
            *extra_ids,
            in_flight=in_flight,
        )

    def bind_conversation_id(self, raw_id: object) -> bool:
        """Normalize, persist, and immediately link a newly reported `conversation_id` UUID."""
        if not isinstance(raw_id, str) or not raw_id.strip():
            return False
        try:
            normalized = str(UUID(raw_id.strip()))
        except ValueError:
            return False
        changed = normalized != self.conversation_id
        if changed:
            self.conversation_id = normalized
            self.transcript_published = False
            write_private_text(self.id_file, normalized + "\n")
        if changed or not self.transcript_published:
            self.sync_owned_conversations(in_flight=self.workflow_turn_active or self.active_turn)
            has_owned_transcript = any(
                transcript_path.is_relative_to(self.workflow_directory)
                for transcript_path in self.conversation_files()
            )
            if has_owned_transcript:
                self.transcript_published = True
            if (changed or has_owned_transcript) and self.on_model_selection_changed is not None:
                self.on_model_selection_changed()
        return changed

    def conversation_files(self) -> tuple[Path, ...]:
        """Return workflow-owned (or first-turn native) `transcript.jsonl` for `conversation_id`."""
        conversation_id = self.native_session_id()
        if conversation_id is None:
            return ()
        transcript_path = find_agy_transcript(
            conversation_id,
            agy_dir=self.id_file.parent,
            member_stem=self.id_file.stem,
        )
        return (transcript_path,) if transcript_path is not None else ()

    @classmethod
    async def remove_workflow_storage(cls, workflow_directory: Path) -> None:
        """Delete `.db`/`.pb` conversation stores, `brain/<uuid>` trees, summaries, and `frsi_*` MCP caches."""
        if not owns_native_harness_storage(workflow_directory):
            return
        agy_directory = cls.harness_dir(workflow_directory)
        native_root = Path.home() / ".gemini"
        session_ids: set[str] = set()
        for record in agy_directory.glob("member-*.id"):
            try:
                session_ids.add(str(UUID(record.read_text(encoding="utf-8").strip())))
            except (OSError, ValueError):
                continue
        for history_record in agy_directory.glob("member-*.history-ids"):
            with suppress(OSError):
                for raw_line in history_record.read_text(encoding="utf-8").splitlines():
                    with suppress(ValueError):
                        session_ids.add(str(UUID(raw_line.strip())))
        conv_root = agy_directory / "conversations"
        if conv_root.is_dir():
            for owned_entry in conv_root.glob("*/*"):
                with suppress(ValueError):
                    session_ids.add(str(UUID(owned_entry.name)))

        checkpoint_path = (
            workflow_directory
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
            / "checkpoint.json"
        )
        if checkpoint_path.is_file():
            with suppress(OSError, ValueError):
                raw_ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))
                retired = raw_ckpt.get("retired_records") if isinstance(raw_ckpt, dict) else None
                if isinstance(retired, dict):
                    for paths in retired.values():
                        if not isinstance(paths, list):
                            continue
                        for raw_path in paths:
                            if not isinstance(raw_path, str):
                                continue
                            parts = Path(raw_path).parts
                            if "brain" in parts:
                                idx = parts.index("brain")
                                if idx + 1 < len(parts):
                                    with suppress(ValueError):
                                        session_ids.add(str(UUID(parts[idx + 1])))
                            if "conversations" in parts:
                                idx = parts.index("conversations")
                                if idx + 2 < len(parts):
                                    with suppress(ValueError):
                                        session_ids.add(str(UUID(parts[idx + 2])))

        resolved_workflow = workflow_directory.resolve()
        foreign_ids = cls.read_foreign_host_ids(agy_directory)
        owned_session_ids = {
            conversation_id
            for conversation_id in session_ids
            if not cls.is_brain_owned_outside_workflow(
                conversation_id,
                resolved_workflow,
                native_root,
                foreign_host_ids=foreign_ids,
            )
        }
        delete_agy_conversations(owned_session_ids, agy_dir=agy_directory)

        name_file = agy_directory / "mcp-name"
        if name_file.is_file():
            try:
                mcp_name = name_file.read_text(encoding="utf-8").strip()
            except OSError:
                mcp_name = ""
            if mcp_name.startswith("frsi_") and "/" not in mcp_name and "\\" not in mcp_name:
                for store in ("antigravity-cli", "antigravity"):
                    shutil.rmtree(native_root / store / "mcp" / mcp_name, ignore_errors=True)

    @staticmethod
    def read_foreign_host_ids(agy_directory: Path) -> set[str]:
        """Read host-owned `conversation_id`s recorded during same-machine session relocation."""
        return read_agy_foreign_host_ids(agy_directory)

    @staticmethod
    def is_brain_owned_outside_workflow(
        conversation_id: str,
        resolved_workflow: Path,
        native_root: Path,
        *,
        foreign_host_ids: Collection[str] = (),
    ) -> bool:
        """Return whether `~/.gemini/*/brain/<conversation_id>` belongs to another live workflow."""
        if conversation_id in foreign_host_ids:
            return True
        for store_name in AGY_BRAIN_STORES:
            native_brain = native_root / store_name / "brain" / conversation_id
            if not (is_link_or_junction(native_brain) and native_brain.exists()):
                continue
            try:
                resolved_target = native_brain.resolve(strict=True)
            except OSError:
                continue
            if not resolved_target.is_relative_to(resolved_workflow):
                return True
        return False

    @classmethod
    def snapshot_portable_storage(cls, workflow_directory: Path) -> None:
        """Mirror unlinked `~/.gemini/*/brain/<uuid>` root and subagent logs into `<session>/runtime/harnesses/agy/`."""
        # Break import cycle with `usage_store` -> `agent_runtimes`.
        from forersi.agent_runtimes.usage_store import decode_member_entry, encode_member_stem

        agy_directory = cls.harness_dir(workflow_directory)
        if not agy_directory.is_dir():
            return
        member_stems: set[str] = set()
        with suppress(OSError):
            for entry in agy_directory.iterdir():
                if not entry.is_file():
                    continue
                parsed = decode_member_entry(entry.name)
                if parsed is None or parsed[2] is None:
                    continue
                if parsed[2] in ("id", "history-ids") or parsed[2].endswith(".id"):
                    member_stems.add(encode_member_stem(parsed[0], parsed[1]))
        for stem in sorted(member_stems):
            snapshot_agy_member_conversations(agy_directory / f"{stem}.id")

    @classmethod
    def reconcile_relocated_storage(cls, workflow_directory: Path) -> None:
        """Link relocated `conversations/<member>/<uuid>` trees and archive missing or foreign IDs."""
        agy_directory = cls.harness_dir(workflow_directory)
        if not agy_directory.is_dir():
            return
        resolved_workflow = workflow_directory.resolve()
        native_root = Path.home() / ".gemini"
        foreign_ids = cls.read_foreign_host_ids(agy_directory)
        with suppress(OSError):
            (agy_directory / "mcp-name").unlink(missing_ok=True)

        def mark_if_foreign_live_brain(conversation_id: str) -> None:
            for store_name in AGY_BRAIN_STORES:
                native_brain = native_root / store_name / "brain" / conversation_id
                if not native_brain.exists():
                    continue
                try:
                    resolved_target = native_brain.resolve(strict=True)
                except OSError:
                    continue
                if not resolved_target.is_relative_to(resolved_workflow):
                    foreign_ids.add(conversation_id)

        owned_conversations: list[tuple[str, Path]] = []
        conversations_root = agy_directory / "conversations"
        if conversations_root.is_dir():
            for owned_conversation in sorted(conversations_root.glob("member-*/*")):
                if not owned_conversation.is_dir():
                    continue
                with suppress(ValueError):
                    valid_uuid = str(UUID(owned_conversation.name))
                    mark_if_foreign_live_brain(valid_uuid)
                    owned_conversations.append((valid_uuid, owned_conversation))

        conversation_stores = [
            native_root / store_name / "conversations" for store_name in AGY_BRAIN_STORES
        ]
        for id_file in sorted(agy_directory.glob("member-*.id")):
            try:
                conversation_id = id_file.read_text(encoding="utf-8").strip()
            except OSError:
                continue
            if not conversation_id:
                continue
            mark_if_foreign_live_brain(conversation_id)
            has_local_database = any(
                (store_path / f"{conversation_id}{suffix}").is_file()
                for store_path in conversation_stores
                for suffix in (".db", ".pb")
            )
            owned_by_other = cls.is_brain_owned_outside_workflow(
                conversation_id,
                resolved_workflow,
                native_root,
                foreign_host_ids=foreign_ids,
            )
            if has_local_database and not owned_by_other:
                continue
            member_stem = id_file.name.split(".scope-", 1)[0].removesuffix(".id")
            history_file = agy_directory / f"{member_stem}.history-ids"
            existing_history: list[str] = []
            if history_file.is_file():
                with suppress(OSError):
                    existing_history = [
                        line.strip()
                        for line in history_file.read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    ]
            if conversation_id not in existing_history:
                existing_history.append(conversation_id)
            with suppress(OSError):
                write_private_text(history_file, "\n".join(existing_history) + "\n")
                id_file.unlink(missing_ok=True)

        for history_record in sorted(agy_directory.glob("member-*.history-ids")):
            with suppress(OSError):
                for raw_line in history_record.read_text(encoding="utf-8").splitlines():
                    with suppress(ValueError):
                        mark_if_foreign_live_brain(str(UUID(raw_line.strip())))

        checkpoint_path = (
            workflow_directory
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
            / "checkpoint.json"
        )
        if checkpoint_path.is_file():
            with suppress(OSError, ValueError):
                raw_checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
                retired = (
                    raw_checkpoint.get("retired_records")
                    if isinstance(raw_checkpoint, dict)
                    else None
                )
                if isinstance(retired, dict):
                    for paths in retired.values():
                        if not isinstance(paths, list):
                            continue
                        for raw_path in paths:
                            if not isinstance(raw_path, str):
                                continue
                            parts = Path(raw_path).parts
                            for marker, offset in (("brain", 1), ("conversations", 2)):
                                if marker in parts:
                                    marker_index = parts.index(marker)
                                    if marker_index + offset < len(parts):
                                        with suppress(ValueError):
                                            mark_if_foreign_live_brain(
                                                str(UUID(parts[marker_index + offset]))
                                            )

        seed_roots: list[str] = []
        for id_entry in sorted(agy_directory.glob("member-*.id")):
            with suppress(OSError, ValueError):
                seed_roots.append(str(UUID(id_entry.read_text(encoding="utf-8").strip())))
        for history_entry in sorted(agy_directory.glob("member-*.history-ids")):
            with suppress(OSError):
                for raw_line in history_entry.read_text(encoding="utf-8").splitlines():
                    with suppress(ValueError):
                        seed_roots.append(str(UUID(raw_line.strip())))
        for subagent_id in discover_agy_descendant_ids(seed_roots, agy_dir=agy_directory):
            with suppress(ValueError):
                mark_if_foreign_live_brain(str(UUID(subagent_id)))

        if foreign_ids:
            with suppress(OSError):
                write_private_text(
                    agy_directory / ".foreign-host-ids",
                    "\n".join(sorted(foreign_ids)) + "\n",
                )

        # Link relocated non-foreign `conversations/<member>/<uuid>` trees only after all foreign
        # IDs are discovered so a same-host copy never creates cross-store symlinks for Session A.
        for valid_uuid, owned_conversation in owned_conversations:
            if valid_uuid in foreign_ids:
                continue
            for store_name in AGY_BRAIN_STORES:
                if store_name != "antigravity-cli" and not (native_root / store_name).is_dir():
                    continue
                native_brain = native_root / store_name / "brain" / valid_uuid
                if is_link_or_junction(native_brain) and not native_brain.exists():
                    remove_agy_brain_entry(native_brain)
                if native_brain.exists() or is_link_or_junction(native_brain):
                    continue
                with suppress(OSError):
                    native_brain.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    link_directory(native_brain, owned_conversation)

    # -------------------------------------------------------------------------
    # Private prompt dispatcher, `/status` & `/turn` routes, and config helpers
    # -------------------------------------------------------------------------

    async def dispatch_prompts(self) -> None:
        """Deliver queued and mid-turn steering prompts to native `agy` via `forersi-terminal`.

        Dispatch loop:
            wait for `status_ready` & `mcp_ready` & (`steers` or idle `queue`)
                +-- active steer --> `agent prompt <target> <steer>` mid-turn
                +-- operator draft in composer --> sleep 0.4s & re-check without clobbering
                +-- idle `queue` --> arm `workflow_turn_active` & `awaiting_turn_start` --> `agent prompt`
        """
        def queue_ready() -> bool:
            return (
                bool(self.queue)
                and not self.workflow_turn_active
                and not self.active_turn
                and self.agent_state in SETTLED_COMPOSER_STATES
                and self.pending_input_count == 0
            )

        def claim(mode: MessageDeliveryMode) -> str:
            prompt = self.begin_prompt(mode)
            self.completed_step_cancelled = False
            self.awaiting_background_tasks = False
            self.background_wait_deadline = None
            self.workflow_turn_active = True
            self.awaiting_turn_start = True
            if mode == "queue":
                self.awaiting_start_deadline = time.monotonic() + self.START_ACK_TIMEOUT_SECONDS
            self.changed.notify_all()
            return prompt

        while not self.closed:
            async with self.changed:
                await self.changed.wait_for(
                    lambda: self.closed
                    or (
                        self.status_ready
                        and self.mcp_ready
                        and self.terminal_id is not None
                        and not self.awaiting_turn_start
                        and ((self.workflow_turn_active and self.has_ready_steers) or queue_ready())
                    )
                )
                if self.closed or self.terminal_id is None:
                    return
                target = self.terminal_id
                steering = self.workflow_turn_active
                if steering:
                    raw_message = claim("steer")

            if not steering:
                if await self.has_operator_composer_draft(target):
                    await asyncio.sleep(0.4)
                    continue
                async with self.changed:
                    if self.closed or self.awaiting_turn_start or not queue_ready():
                        continue
                    raw_message = claim("queue")

            # The PTY can synchronously call back into a hook that needs self.changed.
            args = ["agent", "prompt", target, sanitize_composer_prompt(raw_message)]
            if not steering:
                args.append("--require-idle")
            try:
                await run_terminal(args, self.terminal_session_name, capture_output=True)
            except (OSError, subprocess.CalledProcessError) as error:
                detail = str(error)
                if isinstance(error, subprocess.CalledProcessError):
                    detail = f"{error.stdout or ''}\n{error.stderr or ''}".strip() or detail
                busy = not steering and "agent_busy" in detail
                async with self.changed:
                    self.pending_delivery = None
                    self.awaiting_turn_start = False
                    self.awaiting_start_deadline = None
                    self.workflow_turn_active = False
                    if busy:
                        self.queue.appendleft(raw_message)
                    else:
                        self.failure = f"Failed to submit prompt to Antigravity: {detail}"
                    self.changed.notify_all()
                if busy:
                    await asyncio.sleep(0.25)
                continue
            if steering:
                async with self.changed:
                    self.accept_prompt()
                    # If Stop won the race, the submitted steer starts the next invocation.
                    self.awaiting_turn_start = self.workflow_turn_active and not self.active_turn
                    if self.awaiting_turn_start:
                        self.awaiting_start_deadline = time.monotonic() + self.START_ACK_TIMEOUT_SECONDS
                    self.changed.notify_all()

    def acknowledge_turn_start(self) -> None:
        """Only the PTY can confirm a steer while the previous invocation is ending."""
        if not self.headless_active and self.pending_delivery == "steer":
            return
        self.awaiting_turn_start = False
        self.awaiting_start_deadline = None
        self.accept_prompt()

    async def has_operator_composer_draft(self, target: str) -> bool:
        """Return `True` if a human operator has unsubmitted text in `agy`'s `>` composer."""
        if not self.is_entry_pane:
            return False
        try:
            result = await run_terminal(
                ["agent", "read", target, "--source", "visible", "--lines", "14", "--ansi"],
                self.terminal_session_name,
                capture_output=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return False
        raw_lines = (result.stdout or "").splitlines()
        ansi_strip = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
        plain_lines = [ansi_strip.sub("", line).strip() for line in raw_lines]
        for idx in range(len(plain_lines) - 1, 1, -1):
            if plain_lines[idx] and set(plain_lines[idx]) == {"─"}:
                if set(plain_lines[idx - 2]) != {"─"} or not plain_lines[idx - 1].startswith(">"):
                    continue
                draft = plain_lines[idx - 1][1:].strip()
                if not draft or draft.startswith(PLACEHOLDER_PREFIXES):
                    return False
                return not bool(ANSI_DIM_COMPOSER_RE.search(raw_lines[idx - 1]))
        return False

    async def on_status_event(self, request: Request) -> Response:
        """Ingest a live status-line snapshot posted by `native_status.py` (`POST /status`)."""
        try:
            snapshot = await request.json()
        except (ClientDisconnect, ValueError):
            return Response(status_code=204)
        if isinstance(snapshot, dict):
            async with self.changed:
                self.apply_status_snapshot(snapshot)
                self.changed.notify_all()
        return Response(status_code=204)

    def sync_status_from_disk(self) -> None:
        """Read `<member>.status.json` so readiness/settle checks never miss an early startup frame."""
        if not self.status_file.is_file():
            return
        try:
            snapshot = json.loads(self.status_file.read_bytes())
        except (OSError, json.JSONDecodeError):
            return
        if isinstance(snapshot, dict):
            self.apply_status_snapshot(snapshot)

    def apply_status_snapshot(self, snapshot: dict[str, object]) -> None:
        """Reconcile `snapshot` from `native_status.py` into member readiness, turn, and cost state."""
        self.bind_conversation_id(snapshot.get("conversation_id"))

        new_state = str(snapshot.get("agent_state") or "").strip()
        if not new_state:
            return
        prior_state = self.agent_state
        self.agent_state = new_state
        raw_pending = snapshot.get("pending_input_count", 0)
        self.pending_input_count = (
            int(raw_pending)
            if isinstance(raw_pending, int | float | str) and raw_pending != ""
            else 0
        )
        self.tool_confirmation_pending = bool(snapshot.get("tool_confirmation_pending", False))
        self.record_model_selection(snapshot.get("model"), snapshot.get("effort"))

        cost_val = snapshot.get("cost_usd")
        if isinstance(cost_val, int | float) and cost_val > 0:
            self.record_status_cost(float(cost_val))

        if new_state == "idle" and (
            self.expected_launch_id is None or self.conversation_id == self.expected_launch_id
        ):
            self.status_ready = True

        if new_state in {"working", "tool_use", "reviewing"}:
            self.idle_since = None
            self.error_since = None
            if self.awaiting_background_tasks and prior_state == "idle":
                self.active_turn = True
                self.awaiting_background_tasks = False
                self.background_wait_deadline = None
            self.record_stream_activity(assistant_output=(new_state == "working"))
            if self.awaiting_turn_start:
                self.acknowledge_turn_start()
        elif new_state == "idle":
            self.error_since = None
            now = time.monotonic()
            if prior_state in {"working", "tool_use", "reviewing"} and self.idle_since is None:
                self.idle_since = now
            # Prefer `Stop` hook when `PreInvocation` fired so `terminationReason` errors and
            # `fullyIdle: false` background-task waits are never swallowed; fall back to `idle`
            # settling only for slash commands or after a 2s grace.
            grace_elapsed = not self.pre_invocation_seen or (
                self.idle_since is not None and (now - self.idle_since) >= 2.0
            )
            if (
                not self.awaiting_turn_start
                and not self.awaiting_background_tasks
                and self.pending_input_count == 0
                and (prior_state in {"working", "tool_use", "reviewing"} or self.active_turn)
                and grace_elapsed
            ):
                self.active_turn = False
                self.pre_invocation_seen = False
                if self.workflow_turn_active and not self.has_ready_steers:
                    self.workflow_turn_active = False
                    self.completed_step_cancelled = False
                self.sync_owned_conversations()
                if self.on_model_selection_changed is not None:
                    self.on_model_selection_changed()
        elif new_state == "error" and self.workflow_turn_active:
            now = time.monotonic()
            if self.error_since is None:
                self.error_since = now
            # Prefer `Stop` hook for 1.5s when `PreInvocation` ran so upstream HTTP/gRPC error
            # details (e.g. `NOT_FOUND (code 404)` or quota limits) are not replaced by a generic string.
            if not self.pre_invocation_seen or (now - self.error_since) >= 1.5:
                if self.failure is None:
                    self.failure = (
                        "Antigravity reported an execution error during the workflow turn."
                    )
                self.awaiting_turn_start = False
                self.awaiting_start_deadline = None
                self.awaiting_background_tasks = False
                self.background_wait_deadline = None
                self.active_turn = False
                self.pre_invocation_seen = False
                self.error_since = None
                self.workflow_turn_active = False
                self.sync_owned_conversations()
                if self.on_model_selection_changed is not None:
                    self.on_model_selection_changed()

        if self.tool_confirmation_pending and self.workflow_turn_active and not self.is_entry_pane:
            self.failure = (
                "Antigravity paused on an interactive tool confirmation during an unattended step."
            )
            self.awaiting_turn_start = False
            self.awaiting_start_deadline = None
            self.awaiting_background_tasks = False
            self.background_wait_deadline = None
            self.background_wait_started_wall = 0.0
            self.background_wait_started_mono = 0.0
            self.pending_step_spawns = 0
            self.active_turn = False
            self.workflow_turn_active = False
            self.sync_owned_conversations()
            if self.on_model_selection_changed is not None:
                self.on_model_selection_changed()

    async def on_turn_event(self, request: Request) -> Response:
        """Process `PreInvocation`, `PreToolUse`, and `Stop` hook payloads (`POST /turn`).

        Hook event transitions:
            `PreInvocation` --> `active_turn = True`, clear `awaiting_turn_start` & `awaiting_background_tasks`
            `PreToolUse`    --> deny interactive question tools during unattended turns, allow all else
            `Stop`          --> `active_turn = False`
                                +-- rejected reason --> latch `self.failure` & clear `workflow_turn_active`
                                +-- `!fullyIdle` & `!step_completed` --> arm `awaiting_background_tasks`
                                +-- settled / `step_completed` --> `workflow_turn_active = False`
        """
        payload = await request.json()
        if not isinstance(payload, dict):
            return JSONResponse({})
        event_name = str(payload.get("hookEventName") or "")
        async with self.changed:
            self.bind_conversation_id(payload.get("conversationId"))

            if event_name == "PreInvocation":
                self.acknowledge_turn_start()
                self.pending_step_spawns = 0
                self.record_stream_activity(assistant_output=False)
                if self.headless_active:
                    self.headless_awaiting_background = False
                    injected: list[dict[str, object]] = []
                    if not self.completed_step_cancelled and self.has_ready_steers:
                        injected = [
                            {"systemMessage": {"systemMessage": text.strip()}}
                            for text in self.drain_unconsumed_steers()
                        ]
                        self.changed.notify_all()
                    if self.on_model_selection_changed is not None:
                        self.on_model_selection_changed()
                    if injected:
                        return JSONResponse({"injectSteps": injected})
                    return JSONResponse({})
                self.active_turn = True
                self.pre_invocation_seen = True
                self.awaiting_background_tasks = False
                self.background_wait_deadline = None
                self.idle_since = None
                self.error_since = None
                self.changed.notify_all()
                if self.on_model_selection_changed is not None:
                    self.on_model_selection_changed()
                return JSONResponse({})

            if event_name == "PreToolUse":
                tool_call = payload.get("toolCall")
                tool_name = str(tool_call.get("name") or "") if isinstance(tool_call, dict) else ""
                self.record_stream_activity(assistant_output=False)
                if self.server_name and tool_name.startswith(
                    (
                        f"mcp_{self.server_name}_",
                        f"mcp__{self.server_name}__",
                        f"{self.server_name}:",
                        f"{self.server_name}/",
                    )
                ):
                    return JSONResponse({"decision": "allow"})
                if (
                    tool_name in {"invoke_subagent", "browser_subagent"}
                    and (max_sub := self.agent_config.max_subagents) is not None
                ):
                    if max_sub <= 0:
                        return JSONResponse(
                            {
                                "decision": "deny",
                                "reason": (
                                    "Subagents are disabled for this role (`max_subagents=0`); "
                                    "complete the work directly in this session."
                                ),
                            }
                        )
                    _, active_on_disk, _ = self.inspect_subagent_state(include_child_mtime=False)
                    if self.latest_planner_step_index != self.pending_step_anchor:
                        self.pending_step_spawns = 0
                        self.pending_step_anchor = self.latest_planner_step_index
                    ephemeral_active = (
                        self.ephemeral_subagent_count()
                        if self.ephemeral_subagent_count is not None
                        else 0
                    )
                    active_total = active_on_disk + self.pending_step_spawns + ephemeral_active
                    if active_total >= max_sub:
                        return JSONResponse(
                            {
                                "decision": "deny",
                                "reason": (
                                    f"Role subagent limit reached ({active_total}/{max_sub} active "
                                    f"subagents; `max_subagents={max_sub}`). Wait for an active "
                                    "subagent to finish before invoking another."
                                ),
                            }
                        )
                    self.pending_step_spawns += 1
                    if self.on_model_selection_changed is not None:
                        self.on_model_selection_changed()
                    return JSONResponse({"decision": "allow"})
                if self.workflow_turn_active and tool_name in {
                    "ask_question",
                    "ask_permission",
                    "ask_custom_permission",
                    "ask_user",
                    "ask_user_question",
                }:
                    return JSONResponse(
                        {
                            "decision": "deny",
                            "reason": (
                                "Interactive question and permission forms are unavailable during "
                                "automated workflow turns; proceed autonomously or use team tools."
                            ),
                        }
                    )
                return JSONResponse({"decision": "allow"})

            if event_name == "Stop":
                reason = str(payload.get("terminationReason") or "")
                error_detail = str(payload.get("error") or "").strip()
                fully_idle = payload.get("fullyIdle") is not False
                accepted = reason in {
                    "",
                    "NO_TOOL_CALL",
                    "INJECTED_RESPONSE",
                    "MAX_INVOCATIONS",
                } or (self.completed_step_cancelled and reason == "USER_CANCELED")
                self.pending_step_spawns = 0
                self.record_stream_activity(assistant_output=True)
                if self.headless_active:
                    # Stage: `Stop` marks the end of the foreground model invocation (any remaining
                    # `ACTIVE` tool steps are backgrounded `run_command`/`schedule` tasks), while
                    # `run_agy_headless_turn_loop` owns `active_turn` and `workflow_turn_active`
                    # until the `agy --print` subprocess exits and unlocks `<conversation_id>.db`.
                    self.headless_in_flight_steps.clear()
                    if (
                        accepted
                        and reason in {"", "NO_TOOL_CALL", "INJECTED_RESPONSE"}
                        and not self.completed_step_cancelled
                        and self.has_ready_steers
                    ):
                        steered_msgs = [text.strip() for text in self.drain_unconsumed_steers()]
                        self.headless_awaiting_background = False
                        self.changed.notify_all()
                        if self.on_model_selection_changed is not None:
                            self.on_model_selection_changed()
                        return JSONResponse(
                            {"decision": "continue", "reason": "\n\n".join(steered_msgs)}
                        )
                    self.headless_awaiting_background = bool(
                        accepted
                        and not fully_idle
                        and not self.step_completed
                        and not self.completed_step_cancelled
                    )
                    if not accepted and not self.headless_steer_preempted:
                        self.headless_stop_error = (
                            error_detail or f"Antigravity turn ended: {reason}."
                        )
                    if self.on_model_selection_changed is not None:
                        self.on_model_selection_changed()
                    return JSONResponse({})
                self.active_turn = False
                self.pre_invocation_seen = False
                self.idle_since = None
                self.error_since = None
                if accepted:
                    self.acknowledge_turn_start()
                else:
                    self.awaiting_turn_start = False
                    self.awaiting_start_deadline = None
                if fully_idle:
                    self.sync_owned_conversations()
                if self.workflow_turn_active:
                    if not accepted:
                        self.failure = error_detail or f"Antigravity turn ended: {reason}."
                        self.awaiting_background_tasks = False
                        self.background_wait_deadline = None
                        self.workflow_turn_active = False
                        self.completed_step_cancelled = False
                    elif (
                        self.awaiting_turn_start
                        or self.has_ready_steers
                        or self.pending_input_count > 0
                    ):
                        self.awaiting_background_tasks = False
                        self.background_wait_deadline = None
                    elif (
                        not fully_idle
                        and not self.step_completed
                        and not self.completed_step_cancelled
                    ):
                        # Stage: `agy` backgrounds commands exceeding `WaitMsBeforeAsync` (10s) and
                        # prompts the model to pause its invocation until reactive task wakeup.
                        now_mono = time.monotonic()
                        self.awaiting_background_tasks = True
                        self.background_wait_started_wall = time.time()
                        self.background_wait_started_mono = now_mono
                        self.background_wait_deadline = (
                            now_mono + self.BACKGROUND_TASK_WAIT_TIMEOUT_SECONDS
                        )
                    else:
                        self.awaiting_background_tasks = False
                        self.background_wait_deadline = None
                        self.workflow_turn_active = False
                        self.completed_step_cancelled = False
                self.changed.notify_all()
                if self.on_model_selection_changed is not None:
                    self.on_model_selection_changed()
                return JSONResponse({})

        return JSONResponse({})

    def prepare_member_customizations(self, *, system_prompt: str | None) -> None:
        """Materialize member-private `.agents/` files (`mcp_config.json`, rules, `hooks.json`) and settings."""
        if not self.server_name:
            self.server_name = self.ensure_mcp_server_name()
        agents_root = self.member_workspace / ".agents"
        agents_root.mkdir(mode=0o700, parents=True, exist_ok=True)

        mcp_path = agents_root / "mcp_config.json"
        if self.tools:
            write_private_text(
                mcp_path,
                json.dumps(
                    {"mcpServers": {self.server_name: self.tool_stdio_server()}},
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
            )
        else:
            mcp_path.unlink(missing_ok=True)

        effective_prompt = self.effective_system_prompt(system_prompt)
        rules_dir = agents_root / "rules"
        (rules_dir / "fore-rsi-role.md").unlink(missing_ok=True)
        rule_path = rules_dir / "forersi-role.md"
        if effective_prompt:
            write_private_text(
                rule_path,
                f"---\ntrigger: always_on\n---\n\n{effective_prompt.strip()}\n",
            )
        elif self.tools:
            rule_path.unlink(missing_ok=True)

        hook_command = agy_python_command("FORERSI_AGY_TURN_HOOK")
        matcher = (
            "ask_question|ask_permission|ask_custom_permission|ask_user|ask_user_question|"
            "invoke_subagent|browser_subagent|"
            f"mcp_{self.server_name}_.*|mcp__{self.server_name}__.*"
        )
        hooks_config = {
            "forersi": {
                "PreInvocation": [{"type": "command", "command": hook_command, "timeout": 15}],
                "PreToolUse": [
                    {
                        "matcher": matcher,
                        "hooks": [{"type": "command", "command": hook_command, "timeout": 15}],
                    }
                ],
                "Stop": [{"type": "command", "command": hook_command, "timeout": 15}],
            }
        }
        write_private_text(agents_root / "hooks.json", json.dumps(hooks_config, indent=2) + "\n")

        user_sl_cmd, user_stack_default = self.read_user_statusline_config()
        self.user_statusline_command = user_sl_cmd
        stack_default = user_stack_default if user_sl_cmd else True
        settings: dict[str, object] = status_line_settings(stack_with_default=stack_default) | {
            "agentMode": "",
            "editorMode": "default",
            "artifactReviewPolicy": "always-proceed",
            "queuedMessages": "send-immediately",
            "allowNonWorkspaceAccess": True,
        }
        if (
            os.environ.get("GEMINI_API_KEY")
            and os.environ.get("AGY_ADC_AUTH", "").lower() != "true"
        ):
            settings["modelProvider"] = "gemini"
        write_private_text(self.settings_file, json.dumps(settings, ensure_ascii=False) + "\n")

    def refresh_agent_config(self) -> None:
        """Update `.agents/rules/forersi-role.md` and schedule pane restart when accessible directories change."""
        if self.launched_directories != self.accessible_directories():
            self.config_restart_pending = True
        agents_root = self.member_workspace / ".agents"
        if not agents_root.is_dir():
            return
        rule_path = agents_root / "rules" / "forersi-role.md"
        if effective_prompt := self.effective_system_prompt():
            write_private_text(
                rule_path,
                f"---\ntrigger: always_on\n---\n\n{effective_prompt.strip()}\n",
            )
        else:
            rule_path.unlink(missing_ok=True)

    def reset_subagent_session_watermark(self) -> None:
        """Advance the live subagent cursor past pre-restart transcript history on launch/resume."""
        self.session_spawned_subagents = 0
        self.known_subagent_ids.clear()
        self.running_subagent_ids.clear()
        self.latest_planner_step_index = -1
        self.pending_step_spawns = 0
        self.pending_step_anchor = -1
        self.last_child_mtime_check_mono = 0.0
        self.cached_child_mtime = 0.0
        files = self.conversation_files()
        if not files:
            self.subagent_cursor_path = None
            self.subagent_cursor_ino = 0
            self.subagent_cursor_offset = 0
            return
        primary = files[0]
        try:
            st = primary.stat()
        except OSError:
            self.subagent_cursor_path = None
            self.subagent_cursor_ino = 0
            self.subagent_cursor_offset = 0
            return
        self.subagent_cursor_path = primary
        self.subagent_cursor_ino = st.st_ino
        self.subagent_cursor_offset = st.st_size

    def inspect_subagent_state(
        self, *, include_child_mtime: bool = False
    ) -> tuple[int, int, float]:
        """Incrementally scan newly appended `transcript.jsonl` bytes for active subagent state."""
        files = self.conversation_files()
        if files:
            primary = files[0]
            try:
                st = primary.stat()
            except OSError:
                st = None
            if st is not None:
                same_migrated_transcript = (
                    self.subagent_cursor_path is not None
                    and len(self.subagent_cursor_path.parents) > 2
                    and len(primary.parents) > 2
                    and self.subagent_cursor_path.parents[2].name == primary.parents[2].name
                    and st.st_size >= self.subagent_cursor_offset
                )
                if same_migrated_transcript:
                    self.subagent_cursor_path = primary
                    self.subagent_cursor_ino = st.st_ino
                elif (
                    self.subagent_cursor_path != primary
                    or self.subagent_cursor_ino != st.st_ino
                    or st.st_size < self.subagent_cursor_offset
                ):
                    self.subagent_cursor_path = primary
                    self.subagent_cursor_ino = st.st_ino
                    self.subagent_cursor_offset = 0
                    self.session_spawned_subagents = 0
                    self.known_subagent_ids.clear()
                    self.running_subagent_ids.clear()
                    self.latest_planner_step_index = -1
                    self.pending_step_spawns = 0
                    self.pending_step_anchor = -1
                if st.st_size > self.subagent_cursor_offset:
                    try:
                        with primary.open("rb") as stream:
                            stream.seek(self.subagent_cursor_offset)
                            chunk = stream.read()
                    except OSError:
                        chunk = b""
                    last_nl = chunk.rfind(b"\n")
                    if last_nl != -1:
                        complete = chunk[: last_nl + 1]
                        self.subagent_cursor_offset += len(complete)
                        for raw_line in complete.decode("utf-8", errors="replace").splitlines():
                            stripped = raw_line.strip()
                            if not stripped:
                                continue
                            try:
                                entry = json.loads(stripped)
                            except json.JSONDecodeError:
                                continue
                            if not isinstance(entry, dict):
                                continue
                            self.apply_subagent_transcript_entry(entry)

        if not include_child_mtime or not self.known_subagent_ids:
            return (self.session_spawned_subagents, len(self.running_subagent_ids), 0.0)

        now_mono = time.monotonic()
        if (now_mono - self.last_child_mtime_check_mono) >= 2.0:
            self.last_child_mtime_check_mono = now_mono
            latest_mtime = 0.0
            agy_dir = self.id_file.parent
            all_children = dict.fromkeys(
                (
                    *self.known_subagent_ids,
                    *discover_agy_descendant_ids(self.known_subagent_ids, agy_dir=agy_dir),
                )
            )
            for cid in all_children:
                if (
                    child_tp := find_agy_transcript(
                        cid, agy_dir=agy_dir, member_stem=self.id_file.stem
                    )
                ) is not None:
                    try:
                        latest_mtime = max(latest_mtime, child_tp.stat().st_mtime)
                    except OSError:
                        continue
            self.cached_child_mtime = latest_mtime
        return (
            self.session_spawned_subagents,
            len(self.running_subagent_ids),
            self.cached_child_mtime,
        )

    def apply_subagent_transcript_entry(self, entry: dict[str, object]) -> None:
        """Update live subagent tracking counters from one newly appended `transcript.jsonl` row."""
        entry_type = entry.get("type")
        content = entry.get("content")
        if entry_type == "GENERIC" and isinstance(content, str):
            if "Created the following subagent:" in content:
                for raw_cid in AGY_SUBAGENT_CREATED_RE.findall(content):
                    cid = raw_cid.lower()
                    self.session_spawned_subagents += 1
                    self.known_subagent_ids.add(cid)
                    self.running_subagent_ids.add(cid)
                    self.pending_step_spawns = max(0, self.pending_step_spawns - 1)
            elif 'Message sent to "' in content:
                for raw_cid in AGY_MESSAGE_SENT_RE.findall(content):
                    cid = raw_cid.lower()
                    if cid in self.known_subagent_ids:
                        self.running_subagent_ids.add(cid)
        elif entry_type == "SYSTEM_MESSAGE" and isinstance(content, str):
            for raw_cid in AGY_SYSTEM_SENDER_RE.findall(content):
                self.running_subagent_ids.discard(raw_cid.lower())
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
                    self.running_subagent_ids.clear()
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
                                self.running_subagent_ids.discard(
                                    decode_transcript_arg(killed).lower()
                                )

    def record_status_cost(self, total_usd: float) -> None:
        """Persist cumulative USD cost across active and rotated `agy` conversations to `<member>.cost.json`."""
        amount = round(max(0.0, total_usd), 6)
        if amount <= 0:
            return
        cost_path = self.get_agent_file_path(".cost.json")
        if self.cost_by_conversation is None:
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
                            seed_key = self.conversation_id or "_prior"
                            loaded[seed_key] = round(float(raw["amount"]), 6)
            self.cost_by_conversation = loaded
        conv_key = (self.native_session_id() or self.conversation_id or "_active").lower()
        prior = self.cost_by_conversation.get(conv_key, 0.0)
        if amount <= prior and self.last_recorded_cost_usd is not None:
            return
        self.cost_by_conversation[conv_key] = max(prior, amount)
        total_amount = round(sum(self.cost_by_conversation.values()), 6)
        if total_amount == self.last_recorded_cost_usd:
            return
        self.last_recorded_cost_usd = total_amount
        write_private_text(
            cost_path,
            json.dumps(
                {
                    "amount": total_amount,
                    "currency": "USD",
                    "by_conversation": self.cost_by_conversation,
                }
            )
            + "\n",
        )

    def ensure_mcp_server_name(self) -> str:
        """Allocate or read one compact workflow-wide MCP server identifier (`frsi_<6hex>`)."""
        name_file = self.harness_directory / "mcp-name"
        if name_file.is_file() and (existing := name_file.read_text(encoding="utf-8").strip()):
            return existing
        name = f"frsi_{uuid4().hex[:6]}"
        write_private_text(name_file, name + "\n")
        return name

    @staticmethod
    def read_user_statusline_config() -> tuple[str | None, bool]:
        """Return `(command, stack_with_default)` if user configured an active `statusLine` in `settings.json`."""
        settings_path = Path.home() / ".gemini" / "antigravity-cli" / "settings.json"
        if not settings_path.is_file():
            return None, False
        try:
            raw = json.loads(settings_path.read_bytes()).get("statusLine")
        except (OSError, json.JSONDecodeError):
            return None, False
        if not isinstance(raw, dict) or raw.get("enabled", True) is False:
            return None, False
        command = raw.get("command")
        if not isinstance(command, str) or not command.strip():
            return None, False
        cleaned = command.strip()
        if "FORERSI_AGY_STATUSLINE" in cleaned or "native_status.py" in cleaned:
            return None, False
        return cleaned, bool(raw.get("stack_with_default", False))

    @classmethod
    async def has_account_login(cls, executable: Path) -> bool:
        """Return whether `agy models` succeeds with at least one tabular model row."""
        gemini_dir = Path.home() / ".gemini"
        agy_dir = gemini_dir / "antigravity-cli"
        watched = (
            agy_dir / "settings.json",
            agy_dir / "antigravity_state.pbtxt",
            agy_dir / "jetski_state.pbtxt",
            gemini_dir / "antigravity" / "antigravity_state.pbtxt",
            gemini_dir / "jetski-standalone-oauth-token-unified",
        )

        async def probe() -> bool:
            returncode, stdout, stderr = await run_auth_probe([str(executable), "models"])
            ok = is_agy_models_table_output(returncode, stdout, stderr)
            if ok:
                write_agy_auth_stamp(executable, status="ok")
            return ok

        return await cached_account_auth_probe("agy", executable, watched, probe)

    @staticmethod
    def configured_model_provider() -> str | None:
        """Read `modelProvider` from `~/.gemini/antigravity-cli/settings.json` if configured."""
        settings_path = Path.home() / ".gemini" / "antigravity-cli" / "settings.json"
        if not settings_path.is_file():
            return None
        try:
            provider = json.loads(settings_path.read_bytes()).get("modelProvider")
        except (OSError, json.JSONDecodeError):
            return None
        return provider if isinstance(provider, str) else None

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
        """Execute `agy --print --output-format json` and clean up transient host conversations."""
        _ = full_filesystem_access
        model_args = resolve_agy_model_args(model, effort)
        resolved_model = (
            model_args[model_args.index("--model") + 1] if "--model" in model_args else model
        )
        return await run_agy_ephemeral_subagent(
            executable,
            prompt=prompt,
            cwd=cwd,
            model=resolved_model,
            model_args=model_args,
            environment=cls.agy_environment(),
            timeout_seconds=timeout_seconds,
            extra_directories=extra_directories,
        )


AGY_SUFFIXED_EFFORT_FAMILIES: dict[str, frozenset[str]] = {
    "gemini-4-neon": frozenset({"low", "medium", "high", "xhigh"}),
    "gemini-4-hydrogen": frozenset({"low", "medium", "high", "xhigh"}),
    "gemini-4-carbon": frozenset({"low", "medium", "high"}),
    "claude-opus-5-5": frozenset({"low", "medium", "high"}),
    "claude-sonnet-5-5": frozenset({"low", "medium", "high"}),
}
AGY_EFFORT_SUFFIXES = ("-low", "-medium", "-high", "-xhigh")


def resolve_agy_model_args(model: str | None, effort: str | None) -> list[str]:
    """Build `agy` `--model` / `--effort` flags, mapping suffixed tier families cleanly."""
    clean_model = (model or "").strip()
    clean_effort = (effort or "").strip().lower()
    if clean_model in AGY_SUFFIXED_EFFORT_FAMILIES:
        supported = AGY_SUFFIXED_EFFORT_FAMILIES[clean_model]
        tier = clean_effort
        if tier in {"max", "xhigh"} and "xhigh" not in supported:
            tier = "high"
        elif tier == "max":
            tier = "xhigh"
        if tier not in supported:
            tier = "high" if "high" in supported else "medium"
        return ["--model", f"{clean_model}-{tier}"]
    if clean_model.endswith(AGY_EFFORT_SUFFIXES):
        return ["--model", clean_model]
    args: list[str] = []
    if clean_model:
        args.extend(["--model", clean_model])
    if clean_effort:
        args.extend(["--effort", clean_effort])
    return args


def sanitize_composer_prompt(message: str) -> str:
    """Prevent workflow prompts starting with `/` or `@` from triggering TUI slash/mention menus."""
    stripped = message.lstrip(" ")
    if stripped.startswith(("/", "@")):
        return " " + stripped
    return message

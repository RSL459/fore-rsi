# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Native Antigravity CLI (`agy`) runtime adapter for headless turns and visible TUI panes."""

from __future__ import annotations

import asyncio
import os
import re
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

from forersi.agent_runtimes.account_profiles import (
    describe_session_auth,
    select_ephemeral_session_api_key,
    session_key_launch_overrides,
)
from forersi.agent_runtimes.base_runtime import (
    AgentRuntime,
    MessageDeliveryMode,
)
from forersi.agent_runtimes.context_window import resolve_auto_compact_tokens
from forersi.agent_runtimes.ephemeral import (
    DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
    EphemeralSubagentResult,
    terminate_ephemeral_tree,
)
from forersi.agent_runtimes.installation import get_or_install_cli

if TYPE_CHECKING:
    from forersi.agent_runtimes.windows_job import WindowsProcessJob
from forersi.agent_runtimes.tool_mcp import AgentTool, ToolMcpHost
from forersi.config import AgentConfig, ReasoningEffort
from forersi.utils.paths import append_unique_lines, write_private_text
from forersi.utils.terminal import run_terminal
from forersi.workflow_runtimes.session_location import is_isolated_session_cwd

from .auth_gate import (
    can_open_agy_standby,
    default_agy_installed_path,
    ensure_agy_cli_authenticated,
    has_agy_account_login,
    invalidate_agy_headless_auth,
    latest_local_agy_oauth_mtime,
    run_agy_interactive_sign_in,
)
from .customizations import (
    agy_base_environment,
    ensure_agy_mcp_server_name,
    materialize_agy_member_workspace,
    refresh_agy_member_rules_and_skills,
    resolve_agy_model_args,
    sanitize_composer_prompt,
)
from .ephemeral import run_agy_ephemeral_subagent
from .headless import run_agy_headless_turn_loop, stop_agy_headless_turn
from .native_status import (
    stage_agy_script,
    status_line_environment,
)
from .record_file import (
    agy_member_conversations_dir,
    bind_agy_member_conversations,
    reconcile_agy_relocated_storage,
    remove_agy_workflow_storage,
    snapshot_agy_active_conversation,
    snapshot_agy_portable_storage,
)
from .usage import (
    AgySubagentCursor,
    find_agy_transcript,
    record_agy_conversation_cost,
)
from .webhook_events import (
    ACTIVE_TURN_STATES,
    SETTLED_COMPOSER_STATES,
    mount_agy_webhook_routes,
    sync_agy_status_from_disk,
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
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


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
        extra_directories: Sequence[Path] = (),
        agent_working_directory: Path | None = None,
        context_scope_root: Path | None = None,
    ) -> None:
        """Mount `/status` and `/turn` routes on `self.tool_mcp` and initialize turn state."""
        super().__init__(
            agent_config,
            workflow_directory,
            workgroup_name=workgroup_name,
            agent_name=agent_name,
            tool_mcp_host=tool_mcp_host,
            tools=tools,
            extra_directories=extra_directories,
            agent_working_directory=agent_working_directory,
            context_scope_root=context_scope_root,
        )
        mount_agy_webhook_routes(self)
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
        self.subagents = AgySubagentCursor()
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
        self.kick_in_progress = False
        self.tui_preempt_steer_pending = False
        self.tui_preempt_cancelled = False
        self.active_process_started_wall: float = 0.0
        self._last_reloaded_oauth_mtime: float = 0.0

    # -------------------------------------------------------------------------
    # Pre-session CLI installation, authentication, and workspace trust
    # -------------------------------------------------------------------------

    @classmethod
    async def ensure_installed(cls) -> Path:
        """Locate the `agy` launcher on `PATH` or in its user install directory, installing if absent."""
        windows = os.name == "nt"
        return await get_or_install_cli(
            "agy",
            default_agy_installed_path(),
            "https://antigravity.google/cli/install." + ("ps1" if windows else "sh"),
            shell="bash",
        )

    @classmethod
    async def can_open_standby(
        cls,
        *,
        model: str | None = None,
        session_dir: Path | None = None,
    ) -> bool:
        """Return non-interactively whether `agy` is installed and authenticated for standby."""
        return await can_open_agy_standby(model=model, session_dir=session_dir)

    @classmethod
    async def ensure_authenticated(
        cls,
        executable: Path,
        *,
        model: str | None = None,
        session_dir: Path | None = None,
    ) -> None:
        """Verify Antigravity credentials on the foreground terminal before starting a session."""
        await ensure_agy_cli_authenticated(executable, model=model, session_dir=session_dir)

    @classmethod
    async def interactive_sign_in(
        cls,
        executable: Path,
        *,
        environment: dict[str, str],
        model: str | None = None,
    ) -> bool:
        """Run single-instance `agy acp --login` on the foreground TTY and warm `agy models`."""
        _ = model
        return await run_agy_interactive_sign_in(executable, environment=environment)

    @classmethod
    def session_gemini_api_keys(cls, session_dir: Path | None = None) -> tuple[str, ...]:
        """Return healthy operator-authorized Gemini API keys for `session_dir` (`task_pool_workflow` bridge)."""
        snap = describe_session_auth("antigravity", session_dir)
        return tuple(entry.secret for entry in snap.healthy_keys) if snap.mode == "api_key" else ()

    # -------------------------------------------------------------------------
    # Core member lifecycle (workspace preparation, dispatch, teardown)
    # -------------------------------------------------------------------------

    @staticmethod
    def agy_environment(
        *,
        model: str | None = None,
        auto_compact_tokens: int = AgentConfig.AUTO_COMPACT_TOKENS,
    ) -> dict[str, str]:
        """Return clean `os.environ` with ForeRSI's model-clamped auto-compaction trigger default."""
        return agy_base_environment(model=model, auto_compact_tokens=auto_compact_tokens)

    def effective_auto_compact_tokens(self) -> int:
        """Return `AGY_CLI_AUTO_COMPACT_OVERRIDE` when set, else the model-clamped compact budget."""
        raw_override = os.environ.get("AGY_CLI_AUTO_COMPACT_OVERRIDE", "").strip()
        if raw_override.isdigit() and int(raw_override) > 0:
            return int(raw_override)
        return super().effective_auto_compact_tokens()

    def effective_working_directory(self) -> Path:
        """Use `<member>.workspace` as `cwd` under isolated `session-cwds/` so `agy` discovers `.agents/skills.json`."""
        if is_isolated_session_cwd(self.agent_working_directory):
            self.member_workspace.mkdir(mode=0o700, parents=True, exist_ok=True)
            return self.member_workspace.resolve()
        return self.agent_working_directory

    async def open_conversation(self) -> None:
        """Prepare member-scoped `.agents` customizations, reset turn state, and start dispatcher."""
        self.active_process_started_wall = time.time()
        if not self.server_name:
            self.server_name = self.ensure_mcp_server_name()
        if self.id_file.is_file():
            self.conversation_id = str(UUID(self.id_file.read_text(encoding="utf-8").strip()))
        self.transcript_published = False
        self.sync_owned_conversations()
        self.expected_launch_id = self.conversation_id
        self.status_file.unlink(missing_ok=True)
        self.prepare_member_customizations(system_prompt=self.system_prompt_text)
        self.subagents.reset_watermark(self.conversation_files())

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
            self.subagents.pending_step_spawns = 0
            self.completed_step_cancelled = False
            self.failure = None
            self.changed.notify_all()

        if self.dispatcher_task is None or self.dispatcher_task.done():
            self.dispatcher_task = asyncio.create_task(self.dispatch_prompts())

    def on_session_credentials_updated(self) -> None:
        """Rewrite `<member>.settings.json` (`modelProvider`) when dormant credentials change."""
        if self.member_workspace.is_dir():
            self.prepare_member_customizations(system_prompt=self.system_prompt_text)

    async def try_reload_mid_turn_credentials(self) -> bool:
        """Refresh `agy` auth without pausing when session keys or local Keychain OAuth switched."""
        if await super().try_reload_mid_turn_credentials():
            self.active_process_started_wall = time.time()
            return True
        if self.closed or self.resolve_member_api_key_entry() is not None:
            return False
        if os.environ.get("AGY_ADC_AUTH", "").strip().lower() == "true":
            return False
        if self.active_process_started_wall <= 0.0:
            return False

        oauth_mtime = latest_local_agy_oauth_mtime()
        if oauth_mtime <= max(self.active_process_started_wall, self._last_reloaded_oauth_mtime):
            return False

        executable = self.headless_executable or await self.ensure_installed()
        self.headless_executable = executable
        self._last_reloaded_oauth_mtime = oauth_mtime
        invalidate_agy_headless_auth(executable)
        if not await has_agy_account_login(executable):
            return False

        self.active_process_started_wall = time.time()
        self.notify_auth_required(False)
        if not self.dormant and not self.headless_active:
            self.config_restart_pending = True
            self.profile_reload_pending = True
            return await self.reconnect(initial_state=self.current_pane_state)
        self.prepare_dormant_identity(system_prompt=self.effective_system_prompt())
        self.acknowledge_profile_reload()
        return True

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
        for directory in dict.fromkeys(
            (*accessible_dirs, self.agent_working_directory, self.member_workspace.resolve())
        ):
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

    def launch_environment(self) -> dict[str, str | None]:
        """Return pane environment variables configuring compaction, auth passthrough, status, and hooks."""
        compact_tokens = resolve_auto_compact_tokens(
            self.agent_config.model,
            target=self.agent_config.auto_compact_tokens,
        )
        adc_auth = os.environ.get("AGY_ADC_AUTH", "").strip()
        return {
            "HERDR_AGENT": self.harness_name,
            **self.member_session_key_overrides(),
            "AGY_ADC_AUTH": adc_auth or None,
            "AGY_CLI_AUTO_COMPACT_OVERRIDE": os.environ.get(
                "AGY_CLI_AUTO_COMPACT_OVERRIDE", str(compact_tokens)
            ),
            "FORERSI_AGY_TURN_HOOK": str(stage_agy_script("turn_events.py")),
            "FORERSI_AGY_SETTINGS_FILE": str(self.settings_file.resolve()),
            **status_line_environment(
                self.status_file,
                id_file=self.id_file,
                mcp_address_file=self.get_agent_file_path(".mcp-url"),
                user_statusline=self.user_statusline_command,
            ),
        }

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
            sync_agy_status_from_disk(self)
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
                sync_agy_status_from_disk(self)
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
            sync_agy_status_from_disk(self)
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
        self.subagents.reset_watermark(self.conversation_files())
        self.failure = None
        return True

    async def release_headless_for_pane_attach(self) -> None:
        """Stop any active headless `agy` turn runner before attaching an interactive TUI pane."""
        await stop_agy_headless_turn(self)

    def record_history_id(self, conversation_id: str) -> None:
        """Append `conversation_id` into `.history-ids` once so usage stays monotonic."""
        append_unique_lines(self.get_agent_file_path(".history-ids"), (conversation_id,))

    async def archive_active_conversation(self) -> bool:
        """Archive the active `.id` into `.history-ids` so the next turn opens a clean session."""
        return self.archive_active_id_file(self.native_session_id())

    def archive_active_id_file(self, current_id: str | None = None) -> bool:
        """Sync owned conversations, append `current_id` to `.history-ids`, and unlink `.id`."""
        resolved_id = current_id if current_id is not None else self.native_session_id()
        self.sync_owned_conversations(resolved_id)
        with suppress(OSError):
            self.snapshot_active_conversation()
        archived = False
        if resolved_id is not None:
            self.record_history_id(resolved_id)
            archived = True
        self.id_file.unlink(missing_ok=True)
        self.status_file.unlink(missing_ok=True)
        self.conversation_id = None
        self.transcript_published = False
        self.expected_launch_id = None
        self.subagents.reset_watermark(self.conversation_files())
        return archived

    async def preempt_and_steer(
        self,
        message: str,
        *,
        sender: str = "workflow",
    ) -> bool:
        """Preempt active `agy` foreground tools/subagents (headless or TUI) and inject `message`."""
        if not message.strip():
            raise ValueError("Antigravity preempt_and_steer requires a non-empty message.")
        async with self.preempt_lock:
            preempt_proc: asyncio.subprocess.Process | None = None
            preempt_job: WindowsProcessJob | None = None
            async with self.changed:
                if self.closed or self.dormant or self.step_completed or self.failure is not None:
                    raise RuntimeError("Antigravity member has no active workflow turn to preempt.")
                if self.headless_active:
                    if not self.workflow_turn_active and not self.awaiting_turn_start:
                        raise RuntimeError(
                            "Antigravity member has no active headless workflow turn to preempt."
                        )
                    self.enqueue_prompt(message, "steer", sender)
                    if (
                        self.headless_process is not None
                        and self.headless_process.returncode is None
                    ):
                        self.headless_awaiting_background = False
                        self.headless_steer_preempted = True
                        preempt_proc = self.headless_process
                        preempt_job = self.headless_job
                    elif self.headless_runner_task is None or self.headless_runner_task.done():
                        self.awaiting_turn_start = True
                        self.awaiting_start_deadline = (
                            time.monotonic() + self.START_ACK_TIMEOUT_SECONDS
                        )
                        self.headless_runner_task = asyncio.create_task(
                            run_agy_headless_turn_loop(self)
                        )
                else:
                    if (
                        self.terminal_id is None
                        or not self.status_ready
                        or not self.mcp_ready
                        or not self.workflow_turn_active
                    ):
                        raise RuntimeError(
                            "Antigravity member has no active TUI workflow turn to preempt."
                        )
                    self.tui_preempt_steer_pending = True
                    self.enqueue_prompt(message, "steer", sender)
                self.changed.notify_all()
            if preempt_proc is not None and preempt_proc.returncode is None:
                await terminate_ephemeral_tree(preempt_proc, preempt_job)
            return True

    async def kick_and_archive_conversation(self) -> bool:
        """Kill any active `agy` process tree out-of-band, archive `.id`, and reset pane/permits atomically."""
        async with self.preempt_lock:
            had_in_flight_turn = (
                self.turn_in_progress
                or self.active_turn
                or self.workflow_turn_active
                or self.awaiting_turn_start
                or self.has_pending_prompt
            )
            current_id = self.native_session_id()
            finalized = False
            async with self.changed:
                self.kick_in_progress = True
            try:
                if (
                    self.headless_active
                    or self.headless_process is not None
                    or (
                        self.headless_runner_task is not None
                        and not self.headless_runner_task.done()
                    )
                ):
                    await stop_agy_headless_turn(self)
                elif not self.dormant:
                    with suppress(OSError, subprocess.CalledProcessError, RuntimeError):
                        await self.stop_agent_runtime(fast=True)
                archived = self.archive_active_id_file(current_id)
                await self.finalize_kicked_pane_and_permits()
                finalized = True
                return archived
            finally:
                if not finalized:
                    await self.finalize_kicked_pane_and_permits()
                async with self.changed:
                    self.kick_in_progress = False
                    self.failure = (
                        "Antigravity workflow turn terminated by kick_and_respawn."
                        if had_in_flight_turn
                        else None
                    )
                    self.active_turn = False
                    self.workflow_turn_active = False
                    self.awaiting_turn_start = False
                    self.awaiting_start_deadline = None
                    self.awaiting_background_tasks = False
                    self.background_wait_deadline = None
                    self.tui_preempt_steer_pending = False
                    self.tui_preempt_cancelled = False
                    self.changed.notify_all()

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
                    or self.agent_state in ACTIVE_TURN_STATES
                    or self.pending_input_count > 0
                )
            ):
                await self.changed.wait()

    def is_operator_turn_busy(self) -> bool:
        """Return whether Antigravity is currently executing a workflow or interactive operator turn."""
        if not self.dormant and not self.headless_active:
            sync_agy_status_from_disk(self)
        return (
            super().is_operator_turn_busy()
            or self.active_turn
            or self.awaiting_background_tasks
            or self.agent_state in ACTIVE_TURN_STATES
            or self.pending_input_count > 0
        )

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
            if mode == "steer" and (
                self.dormant or self.step_completed or self.failure is not None
            ):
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
                    and self.headless_process.returncode is None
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
        if preempt_proc is not None and preempt_proc.returncode is None:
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
                    sync_agy_status_from_disk(self)
                async with self.changed:
                    if self.kick_in_progress:
                        await self.changed.wait()
                        continue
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
                                _, _, child_mtime = self.subagents.inspect(
                                    self.conversation_files(),
                                    id_file=self.id_file,
                                    include_child_mtime=True,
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
                        not self.has_ready_steers
                        and not self.has_pending_prompt
                        and not self.awaiting_turn_start
                        and not self.workflow_turn_active
                        and not self.active_turn
                        and not self.tui_preempt_cancelled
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
                    elif (
                        self.awaiting_background_tasks and self.background_wait_deadline is not None
                    ):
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
                await asyncio.to_thread(self.snapshot_active_conversation)

    def has_active_foreground_work(self) -> bool:
        """Return whether native `agy` is running an active invocation or foreground tool call."""
        if self.headless_active:
            return bool(self.headless_in_flight_steps) or self.native_active_subagents() > 0
        sync_agy_status_from_disk(self)
        return (
            self.active_turn
            or self.pending_input_count > 0
            or self.agent_state in ACTIVE_TURN_STATES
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
                    live_proc = self.headless_process
                    if live_proc is not None and live_proc.returncode is None:
                        self.completed_step_cancelled = True
                        process = live_proc
                        job = self.headless_job
                    elif self.headless_runner_task is None or self.headless_runner_task.done():
                        self.active_turn = False
                        self.workflow_turn_active = False
                        self.headless_awaiting_background = False
                        self.completed_step_cancelled = False
                    self.changed.notify_all()
            if process is not None and process.returncode is None:
                await terminate_ephemeral_tree(process, job)
            return

        sync_agy_status_from_disk(self)
        async with self.changed:
            if (
                self.terminal_id is None
                or not self.workflow_turn_active
                or self.awaiting_turn_start
                or self.has_pending_prompt
                or self.active_turn
                or self.pending_input_count > 0
                or self.agent_state in ACTIVE_TURN_STATES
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
            self.subagents.pending_step_spawns = 0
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
        with suppress(OSError):
            return (
                id_path.is_file()
                or cls.member_file_path(
                    workflow_directory, workgroup_name, agent_name, ".history-ids"
                ).is_file()
                or (conv_dir.is_dir() and any(conv_dir.iterdir()))
                or (parent.is_dir() and any(parent.glob(f"{base.name}.scope-*.id")))
            )
        return False

    def has_saved_conversation(self) -> bool:
        """Return whether this Antigravity member currently has an active `.id` to `--resume`."""
        return self.id_file.is_file() or self.conversation_id is not None

    async def is_healthy(self) -> bool:
        """Return whether the native `agy` terminal pane, headless runner, or dormant state is healthy."""
        if self.dormant or self.headless_active:
            return await super().is_healthy()
        self.sync_profile_reload_if_needed()
        if (
            (self.config_restart_pending or self.profile_reload_pending)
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
        _, active_on_disk, _ = self.subagents.inspect(
            self.conversation_files(),
            id_file=self.id_file,
            include_child_mtime=False,
        )
        return active_on_disk + self.subagents.pending_step_spawns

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

    def snapshot_active_conversation(self) -> None:
        """Mirror only this member's active Antigravity conversation and its subagents."""
        snapshot_agy_active_conversation(self.id_file, self.conversation_id)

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
        remove_agy_workflow_storage(workflow_directory, cls.harness_dir(workflow_directory))

    @classmethod
    def snapshot_portable_storage(cls, workflow_directory: Path) -> None:
        """Mirror unlinked `~/.gemini/*/brain/<uuid>` root and subagent logs into `<session>/runtime/harnesses/agy/`."""
        snapshot_agy_portable_storage(cls.harness_dir(workflow_directory))

    @classmethod
    def reconcile_relocated_storage(cls, workflow_directory: Path) -> None:
        """Link relocated `conversations/<member>/<uuid>` trees and archive missing or foreign IDs."""
        reconcile_agy_relocated_storage(workflow_directory, cls.harness_dir(workflow_directory))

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
                    lambda: (
                        self.closed
                        or (
                            self.status_ready
                            and self.mcp_ready
                            and self.terminal_id is not None
                            and not self.awaiting_turn_start
                            and (
                                (self.workflow_turn_active and self.has_ready_steers)
                                or queue_ready()
                            )
                        )
                    )
                )
                if self.closed or self.terminal_id is None:
                    return
                target = self.terminal_id
                steering = self.workflow_turn_active
                preempt_esc = False
                if steering:
                    preempt_esc = self.tui_preempt_steer_pending
                    self.tui_preempt_steer_pending = False
                    if preempt_esc:
                        self.tui_preempt_cancelled = True
                    raw_message = claim("steer")

            if not steering:
                if await self.has_operator_composer_draft(target):
                    await asyncio.sleep(0.4)
                    continue
                async with self.changed:
                    if self.closed or self.awaiting_turn_start or not queue_ready():
                        continue
                    raw_message = claim("queue")

            if steering and preempt_esc:
                with suppress(OSError, subprocess.CalledProcessError):
                    await run_terminal(
                        ["agent", "send-keys", target, "esc"],
                        self.terminal_session_name,
                        capture_output=True,
                    )
                esc_deadline = time.monotonic() + 1.0
                while time.monotonic() < esc_deadline and not self.closed:
                    sync_agy_status_from_disk(self)
                    if not self.active_turn and self.agent_state in SETTLED_COMPOSER_STATES:
                        break
                    await asyncio.sleep(0.05)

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
                    self.tui_preempt_cancelled = False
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
                    self.tui_preempt_cancelled = False
                    self.accept_prompt()
                    # If Stop won the race, the submitted steer starts the next invocation.
                    self.awaiting_turn_start = self.workflow_turn_active and not self.active_turn
                    if self.awaiting_turn_start:
                        self.awaiting_start_deadline = (
                            time.monotonic() + self.START_ACK_TIMEOUT_SECONDS
                        )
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
        plain_lines = [ANSI_ESCAPE_RE.sub("", line).strip() for line in raw_lines]
        for idx in range(len(plain_lines) - 1, 1, -1):
            if plain_lines[idx] and set(plain_lines[idx]) == {"─"}:
                if set(plain_lines[idx - 2]) != {"─"} or not plain_lines[idx - 1].startswith(">"):
                    continue
                draft = plain_lines[idx - 1][1:].strip()
                if not draft or draft.startswith(PLACEHOLDER_PREFIXES):
                    return False
                return not bool(ANSI_DIM_COMPOSER_RE.search(raw_lines[idx - 1]))
        return False

    def prepare_member_customizations(self, *, system_prompt: str | None) -> None:
        """Materialize member-private `.agents/` files (`mcp_config.json`, rules, `hooks.json`) and settings."""
        if not self.server_name:
            self.server_name = ensure_agy_mcp_server_name(self.harness_directory)
        self.user_statusline_command = materialize_agy_member_workspace(
            member_workspace=self.member_workspace,
            settings_file=self.settings_file,
            agent_working_directory=self.agent_working_directory,
            server_name=self.server_name,
            has_tools=bool(self.tools),
            stdio_server_descriptor=self.tool_stdio_server(),
            skill_directories=self.skill_directories,
            effective_prompt=self.effective_system_prompt(system_prompt),
            use_gemini_api_key=(self.resolve_member_api_key_entry() is not None),
        )

    def refresh_agent_config(self) -> None:
        """Update `.agents/rules/forersi-role.md` and schedule pane restart when dirs or keys change."""
        if self.launched_directories != self.accessible_directories():
            self.config_restart_pending = True
        self.sync_profile_reload_if_needed()
        refresh_agy_member_rules_and_skills(
            self.member_workspace,
            skill_directories=self.skill_directories,
            effective_prompt=self.effective_system_prompt(),
        )

    def ensure_mcp_server_name(self) -> str:
        """Allocate or read one compact workflow-wide MCP server identifier (`frsi_<6hex>`)."""
        return ensure_agy_mcp_server_name(self.harness_directory)

    def record_status_cost(self, total_usd: float) -> None:
        """Persist cumulative USD cost across active and rotated `agy` conversations to `<member>.cost.json`."""
        self.cost_by_conversation, self.last_recorded_cost_usd = record_agy_conversation_cost(
            self.get_agent_file_path(".cost.json"),
            conversation_key=(self.native_session_id() or self.conversation_id or "_active"),
            total_usd=total_usd,
            cost_by_conversation=self.cost_by_conversation,
            last_recorded_cost_usd=self.last_recorded_cost_usd,
        )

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
        extra_directories: Sequence[Path] = (),
        skill_directories: Sequence[Path] = (),
        read_only: bool = False,
        auto_compact_tokens: int = AgentConfig.AUTO_COMPACT_TOKENS,
        context_scope_root: Path | None = None,
    ) -> EphemeralSubagentResult:
        """Execute `agy --print --output-format json` and clean up transient host conversations."""
        model_args = resolve_agy_model_args(model, effort)
        resolved_model = (
            model_args[model_args.index("--model") + 1] if "--model" in model_args else model
        )
        effective_prompt = (
            sanitize_composer_prompt(prompt) if (not read_only and skill_directories) else prompt
        )
        environment = agy_base_environment(
            model=resolved_model,
            auto_compact_tokens=auto_compact_tokens,
        )
        if os.environ.get("AGY_ADC_AUTH", "").strip().lower() != "true":
            auth_mode, key_entry, session_dir = select_ephemeral_session_api_key(
                "antigravity",
                (context_scope_root, cwd, *extra_directories),
                shard_seed=f"{cwd}:{prompt[:256]}",
                default_model=resolved_model,
            )
            for key, val in session_key_launch_overrides(
                "antigravity",
                session_dir,
                entry=key_entry,
                auth_mode=auth_mode,
            ).items():
                if val is None:
                    environment.pop(key, None)
                else:
                    environment[key] = val
        return await run_agy_ephemeral_subagent(
            executable,
            prompt=effective_prompt,
            cwd=cwd,
            model=resolved_model,
            model_args=model_args,
            environment=environment,
            timeout_seconds=timeout_seconds,
            extra_directories=extra_directories,
            skill_directories=() if read_only else skill_directories,
            read_only=read_only,
        )

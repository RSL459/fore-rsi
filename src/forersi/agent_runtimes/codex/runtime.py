# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Codex CLI runtime adapter coordinating a member-local `app-server` and attached TUI pane."""

import asyncio
import json
import os
import platform
import re
import sqlite3
import subprocess
import tomllib
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from mcp.server.mcpserver.exceptions import ToolError
from websockets.exceptions import WebSocketException

from forersi.agent_runtimes.account_profiles import (
    apply_harness_profile_environment,
    default_harness_config_dir,
    describe_session_auth,
    harness_launch_environment_overrides,
    materialize_session_key_home,
    resolve_profile_config_dir,
    select_ephemeral_session_api_key,
    session_key_launch_overrides,
)
from forersi.agent_runtimes.authentication import (
    CANCELLED_SIGN_IN,
    prompt_login_choice,
    prompt_secret,
    run_interactive_login,
    run_isolated_or_default_sign_in,
)
from forersi.agent_runtimes.base_runtime import (
    LOOPBACK_MCP_TIMEOUT_SECONDS,
    AgentRuntime,
    MessageDeliveryMode,
)
from forersi.agent_runtimes.codex.app_server import (
    CodexAppServer,
    CodexAppServerError,
    codex_context_config_overrides,
    configured_codex_model,
    read_codex_effective_config,
    resolve_codex_auto_compact_tokens,
)
from forersi.agent_runtimes.codex.threads import (
    CodexThread,
    archive_member_thread,
    find_mirrored_codex_rollouts,
    member_record_files,
    member_thread_id,
    open_thread_index,
    reconcile_codex_relocated_storage,
    register_subagent_thread,
    remove_codex_workflow_storage,
    resolve_recorded_codex_home,
    snapshot_codex_member_thread,
    snapshot_codex_portable_storage,
)
from forersi.agent_runtimes.ephemeral import (
    DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
    EphemeralSubagentResult,
    iter_jsonl_dicts,
    run_headless_cli,
)
from forersi.agent_runtimes.installation import find_installed_cli, get_or_install_cli
from forersi.agent_runtimes.pricing import int_field
from forersi.agent_runtimes.tool_mcp import AgentTool, ToolMcpHost
from forersi.config import AgentConfig, ReasoningEffort
from forersi.workflow_runtimes.skills import stage_merged_codex_home

__all__ = [
    "CodexAgentRuntime",
    "unwrap_windows_codex_shim",
]

SHIM_CODEX_PACKAGE_RE = re.compile(
    r'(?:"([^"\r\n]*?@openai[\\/]+codex)(?:[\\/][^"\r\n]*)?"|'
    r"([^\s\"'\r\n]*?@openai[\\/]+codex)(?:[\\/][^\s\"'\r\n]*)?)",
    re.IGNORECASE,
)


class CodexAgentRuntime(AgentRuntime):
    """Run one workflow member against a private `codex app-server` with an attached TUI pane.

    ForeRSI spawns a dedicated authenticated loopback `codex app-server` per active member so
    MCP role tools, developer instructions, and turn events stay isolated to that member. Once
    the thread is created or resumed and named on the server, the visible pane attaches via
    `codex --remote <ws_url> resume <thread_id>`.

    Member startup & turn lifecycle:
        AgentRuntime.open_runtime() --> open_conversation()
            --> launch `CodexAppServer` with `-c mcp_servers.forersi.*` and developer instructions
            --> server.open_member() --> register thread in SQLite index
            --> name thread & persist empty history
            --> attach TUI pane (`codex --remote ... resume <thread_id>`)
        send_message(mode) --> register_input(client_id) --> `thread/queue/add` or `turn/start`
        wait_for_settle()  --> wait until `CodexAppServer` clears all `pending_inputs`
        stop_agent_runtime --> stop the TUI pane --> close `CodexAppServer` and its process tree
    """

    harness_name = "codex"
    supports_ephemeral_subagent = True
    DISPATCH_TIMEOUT_SECONDS = 30.0
    NON_INTERACTIVE_SETTINGS = (
        "-c",
        "features.default_mode_request_user_input=false",
        "-c",
        "features.send_message_to_user_async=false",
        "-c",
        "tools.experimental_request_user_input.enabled=false",
        "-c",
        "include_collaboration_mode_instructions=false",
    )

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
        """Initialize empty `app_server` and `thread` handles for this workflow member."""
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
        self.app_server: CodexAppServer | None = None
        self.thread: CodexThread | None = None
        self.saved_thread_id: str | None = None
        self.pending_subagent_thread_ids: set[str] = set()
        self.launched_max_subagents: int | None = agent_config.max_subagents
        self.launched_context_settings: int = agent_config.auto_compact_tokens
        self.launched_auto_compact_tokens: int | None = None
        self.last_native_config: dict[str, Any] | None = None
        self.last_codex_home: Path | None = None
        self.launched_system_prompt: str | None = None
        self.launched_directories: tuple[Path, ...] = self.accessible_directories()
        self.launched_skill_directories: tuple[Path, ...] = self.skill_directories
        self.config_restart_pending = False

    # -------------------------------------------------------------------------
    # Pre-session CLI installation and interactive authentication
    # -------------------------------------------------------------------------

    @classmethod
    async def ensure_installed(cls) -> Path:
        """Locate the `codex` binary on `PATH` or in its user install directory, installing if missing.

        Called by `sessions.host`, `start_app_server()`, and `remove_workflow_storage()`.
        """
        if executable := cls.find_executable():
            return executable
        installed = cls.default_bin_directory() / ("codex.exe" if os.name == "nt" else "codex")
        fallback = await get_or_install_cli(
            cls.harness_name,
            installed,
            (
                "https://chatgpt.com/codex/install.ps1"
                if os.name == "nt"
                else "https://chatgpt.com/codex/install.sh"
            ),
            environment={"CODEX_NON_INTERACTIVE": "1"},
        )
        return cls.find_executable() or fallback

    @classmethod
    async def can_open_standby(
        cls,
        *,
        model: str | None = None,
        session_dir: Path | None = None,
    ) -> bool:
        """Return non-interactively whether `codex` is installed and authenticated."""
        executable = cls.find_executable()
        if executable is None:
            return False
        try:
            if (
                keys_ok := await cls.check_session_api_keys_ready(
                    model=model, session_dir=session_dir
                )
            ) is not None:
                return keys_ok
            explicit_oauth = (
                describe_session_auth("codex", session_dir, default_model=model).mode == "oauth"
            )
            return await cls.is_authenticated(
                executable,
                ignore_ambient_api_key=explicit_oauth,
            )
        except (
            OSError,
            ValueError,
            TimeoutError,
            WebSocketException,
            CodexAppServerError,
            SystemExit,
        ):
            return False

    @classmethod
    def default_bin_directory(cls) -> Path:
        """Return the default user installation directory for the `codex` executable."""
        if "CODEX_INSTALL_DIR" in os.environ:
            return Path(os.environ["CODEX_INSTALL_DIR"])
        if os.name == "nt":
            return (
                Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
                / "Programs"
                / "OpenAI"
                / "Codex"
                / "bin"
            )
        return Path.home() / ".local" / "bin"

    @classmethod
    def find_executable(cls) -> Path | None:
        """Resolve the native CLI for startup, standby checks, and native-thread cleanup.

        Windows npm/pnpm/Yarn shims invoke `cmd.exe`, whose 8,191-char limit and quote parsing
        corrupt `-c developer_instructions=...` and `-c mcp_servers.forersi.*`. Unwrap package
        manager shims to their bundled `codex.exe`, then prefer a native `codex.exe` on `PATH`
        before falling back to a standalone `.cmd`/`.bat` wrapper.
        """
        installed = cls.default_bin_directory() / ("codex.exe" if os.name == "nt" else "codex")
        executable = find_installed_cli(cls.harness_name, installed)
        if executable is None or os.name != "nt" or executable.suffix.lower() == ".exe":
            return executable
        if native := unwrap_windows_codex_shim(executable):
            return native
        return find_installed_cli("codex.exe", installed) or executable

    @classmethod
    async def ensure_authenticated(
        cls,
        executable: Path,
        *,
        model: str | None = None,
        session_dir: Path | None = None,
    ) -> None:
        """Probe Codex account/provider readiness and run `codex login` if unauthenticated."""
        if await cls.verify_session_api_keys_or_exit(model=model, session_dir=session_dir):
            return
        explicit_oauth = (
            describe_session_auth("codex", session_dir, default_model=model).mode == "oauth"
        )
        if await cls.is_authenticated(executable, ignore_ambient_api_key=explicit_oauth):
            return
        if not await run_isolated_or_default_sign_in(
            "codex",
            lambda env: cls.interactive_sign_in(executable, environment=env, model=model),
        ):
            raise SystemExit(CANCELLED_SIGN_IN)

    @classmethod
    async def interactive_sign_in(
        cls,
        executable: Path,
        *,
        environment: dict[str, str],
        model: str | None = None,
    ) -> bool:
        """Run interactive `codex login` (browser, device code, or API key) inside `environment`."""
        _ = model
        headless = bool(
            environment.get("SSH_CONNECTION")
            or environment.get("SSH_TTY")
            or (
                platform.system() == "Linux"
                and not environment.get("DISPLAY")
                and not environment.get("WAYLAND_DISPLAY")
            )
        )
        choice = await prompt_login_choice(
            "Choose how to authenticate Codex:",
            (
                "Sign in with ChatGPT (browser)",
                "Sign in with ChatGPT (device code)",
                "Sign in with OpenAI API key",
            ),
            default_index=1 if headless else 0,
        )
        if choice == 2:
            api_key = await prompt_secret("OpenAI API key: ")
            return_code = await run_interactive_login(
                [str(executable), "login", "--with-api-key"],
                environment=environment,
                stdin_text=f"{api_key}\n",
            )
        else:
            command = [str(executable), "login", *(["--device-auth"] if choice == 1 else [])]
            return_code = await run_interactive_login(command, environment=environment)
        target_home = Path(environment["CODEX_HOME"]) if "CODEX_HOME" in environment else None
        return return_code == 0 and await cls.is_authenticated(executable, codex_home=target_home)

    # -------------------------------------------------------------------------
    # Core member lifecycle (thread open, dispatch, app-server teardown)
    # -------------------------------------------------------------------------

    async def open_conversation(self) -> None:
        """Start the member-private app-server, then create or resume its Codex thread.

        Called by `open_runtime()`, `attach_live_pane_runtime()`, and `open_headless_turn()` while
        `self.lifecycle` is held, closing `self.app_server` immediately if thread binding fails.
        Shielding `bind_conversation` guarantees a newly allocated native thread ID is always
        recorded in `open_thread_index()` even if startup is cancelled mid-flight.
        """
        if self.app_server is not None:
            raise RuntimeError("This runtime already owns a Codex app-server.")
        try:
            server = await self.start_app_server()
            existing = member_thread_id(self.workflow_directory, self.get_agent_file_path(".id"))
            opening = asyncio.create_task(self.bind_conversation(server, existing))
            try:
                await asyncio.shield(opening)
            except asyncio.CancelledError:
                await opening
                raise
        except BaseException:
            await self.close_app_server()
            raise

    async def start_app_server(self) -> CodexAppServer:
        """Launch this member's `CodexAppServer` with its MCP bridge and developer instructions."""
        if self.app_server is not None:
            raise RuntimeError("This runtime already owns a Codex app-server.")
        writable_roots = [str(directory) for directory in self.accessible_directories()]
        server = self.app_server = CodexAppServer(
            on_activity=lambda assistant: self.record_stream_activity(assistant_output=assistant),
            on_prompt_accepted=self.mark_prompt_accepted,
            on_model_selection=self.record_model_selection,
            on_subagent_changed=self.notify_subagent_activity,
            on_subagent_thread=self.record_subagent_thread,
            writable_roots=writable_roots,
        )
        key_entry = self.resolve_member_api_key_entry()
        profile_home = (
            materialize_session_key_home("codex", self.workflow_directory, key_entry)
            if key_entry is not None
            else resolve_profile_config_dir("codex")
        )
        member_home_root = (
            self.harness_dir(self.workflow_directory) / "homes" / self.get_agent_file_path("").name
        )
        isolated_home = stage_merged_codex_home(
            profile_home,
            member_home_root,
            self.skill_directories,
            isolate_skills=True,
        )
        default_home = default_harness_config_dir("codex")
        settings = [
            *self.NON_INTERACTIVE_SETTINGS,
            "-c",
            "allow_symlinked_codex_home=true",
            *self.permission_settings(),
            *self.subagent_settings(),
            *self.tool_mcp_args(),
        ]
        if (
            "CODEX_SQLITE_HOME" not in os.environ
            and isolated_home.resolve() != default_home.resolve()
        ):
            default_home.mkdir(mode=0o700, parents=True, exist_ok=True)
            settings.extend(["-c", f"sqlite_home={json.dumps(str(default_home))}"])
        if (effective_prompt := self.effective_system_prompt()) is not None:
            settings.extend(["-c", f"developer_instructions={json.dumps(effective_prompt)}"])
        self.launched_max_subagents = self.agent_config.max_subagents
        self.launched_context_settings = self.agent_config.auto_compact_tokens
        self.launched_system_prompt = effective_prompt
        self.launched_directories = self.accessible_directories()
        self.launched_skill_directories = self.skill_directories
        self.acknowledge_profile_reload()
        await server.start(
            await self.ensure_installed(),
            settings,
            codex_home=str(isolated_home),
            cwd=self.agent_working_directory,
            skill_roots=self.skill_directories,
            env_overrides=self.member_session_key_overrides(),
        )
        return server

    def permission_settings(self) -> list[str]:
        """Return native Codex `-c` writable-root overrides for this member."""
        writable_roots = [str(directory) for directory in self.accessible_directories()]
        if not writable_roots:
            return []
        return [
            "-c",
            f"sandbox_workspace_write.writable_roots={json.dumps(writable_roots)}",
        ]

    def subagent_settings(self) -> list[str]:
        """Return native Codex `-c` overrides enforcing `self.agent_config.max_subagents`."""
        limit = self.agent_config.max_subagents
        if limit is None:
            return []
        if limit <= 0:
            return [
                "-c",
                "features.multi_agent=false",
                "-c",
                "features.multi_agent_v2=false",
            ]
        return ["-c", f"agents.max_threads={limit}"]

    def build_launch_command(
        self,
        executable: Path,
        *,
        system_prompt: str | None = None,
    ) -> list[str]:
        """Return the `codex --remote ... resume <thread_id>` argv attaching the TUI to `app_server`."""
        if (
            self.app_server is None
            or self.app_server.url is None
            or self.app_server.thread_id is None
        ):
            raise RuntimeError("Open the Codex member's thread before attaching the TUI.")
        return [
            str(executable),
            *self.NON_INTERACTIVE_SETTINGS,
            "--remote",
            self.app_server.url,
            "--remote-auth-token-env",
            CodexAppServer.TOKEN_ENV,
            "resume",
            self.app_server.thread_id,
        ]

    def on_session_credentials_updated(self) -> None:
        """Clear cached native `app-server` config when dormant credentials change."""
        self.launched_auto_compact_tokens = None
        self.last_native_config = None
        self.last_codex_home = None

    def refresh_agent_config(self) -> None:
        """Schedule an `app_server` restart on the next idle boundary when subagent, compaction, directory, prompt, or account profile changes."""
        if self.sync_profile_reload_if_needed():
            self.on_session_credentials_updated()
        current_context = self.agent_config.auto_compact_tokens
        if self.launched_context_settings != current_context:
            self.launched_auto_compact_tokens = None
        if self.app_server is not None and (
            self.launched_max_subagents != self.agent_config.max_subagents
            or self.launched_context_settings != current_context
            or self.launched_system_prompt != self.effective_system_prompt()
            or self.launched_directories != self.accessible_directories()
            or self.launched_skill_directories != self.skill_directories
        ):
            self.config_restart_pending = True

    def launch_environment(self) -> dict[str, str | None]:
        """Pass `CODEX_HOME`, session key or isolated profile overrides, and the WebSocket token."""
        if self.app_server is None:
            raise RuntimeError("Start the Codex app-server before attaching the TUI.")
        return {
            **harness_launch_environment_overrides("codex"),
            **self.member_session_key_overrides(),
            "CODEX_HOME": str(self.app_server.codex_home),
            CodexAppServer.TOKEN_ENV: self.app_server.token,
        }

    async def open_headless_turn(self) -> bool:
        """Start `CodexAppServer` directly without spawning a `codex --remote` PTY client."""
        if self.app_server is not None and self.app_server.connection is None:
            await self.close_app_server()
        if self.app_server is None:
            await self.open_conversation()
        return True

    async def archive_active_conversation(self) -> bool:
        """Archive the active Codex thread and clear in-memory thread handles."""
        archived = archive_member_thread(
            self.workflow_directory,
            self.get_agent_file_path(".id"),
        )
        self.thread = None
        self.saved_thread_id = None
        self.launched_auto_compact_tokens = None
        return archived

    async def preempt_and_steer(
        self,
        message: str,
        *,
        sender: str = "workflow",
    ) -> bool:
        """Interrupt active Codex foreground tools/subagents over RPC and start a steered turn."""
        _ = sender
        if not message.strip():
            raise ValueError("Codex preempt_and_steer requires a non-empty message.")
        async with self.preempt_lock:
            server = self.app_server
            if self.closed or self.dormant or server is None or not self.turn_active:
                raise RuntimeError("Codex member has no active workflow turn to preempt.")
            await server.preempt_and_steer_turn(message)
            return True

    async def kick_and_archive_conversation(self) -> bool:
        """Kill `codex app-server` and its child tool/subagent tree out-of-band and archive thread."""
        async with self.preempt_lock:
            try:
                with suppress(OSError):
                    await asyncio.to_thread(self.snapshot_active_thread)
                if not self.headless_active and not self.dormant:
                    with suppress(OSError, subprocess.CalledProcessError, RuntimeError):
                        await super().stop_agent_runtime(fast=True)
                await self.close_app_server()
                return await self.archive_active_conversation()
            finally:
                await self.finalize_kicked_pane_and_permits()

    async def send_message(
        self,
        message: str,
        mode: MessageDeliveryMode = "queue",
        *,
        sender: str = "workflow",
    ) -> None:
        """Register and submit a `"queue"` or `"steer"` message over `self.app_server`."""
        if mode not in {"queue", "steer"}:
            raise ValueError(f"Unsupported Codex message delivery mode: {mode!r}")
        if self.dormant and mode == "steer":
            raise RuntimeError("Codex member has no active workflow turn to steer.")
        if mode == "queue":
            # EOF may arrive after the previous wait_for_settle returned.
            if self.app_server is not None and self.app_server.connection is None:
                await self.recover_idle_server(self.app_server)
            await self.ensure_turn_ready()
            self.last_prompt_accepted = False
        server = self.app_server
        if server is None:
            raise RuntimeError("Start the Codex member before sending a message.")
        try:
            async with server.register_input() as client_id, self.message_lock:
                if not self.headless_active and await self.get_agent() is None:
                    raise RuntimeError("The Codex member is no longer running.")
                if mode == "steer":
                    # The workflow already bounds steering and queues undelivered notices.
                    await server.submit_message(client_id, message, mode)
                    return
                # An interrupted private worker may have a paused native queue.
                direct = (
                    self.headless_active
                    and len(server.pending_inputs) == 1
                    and not server.in_flight_items
                )
                async with asyncio.timeout(self.DISPATCH_TIMEOUT_SECONDS):
                    await server.submit_message(client_id, message, "start" if direct else "queue")
        except BaseException as error:
            if mode == "queue":
                timed_out = isinstance(error, TimeoutError)
                await asyncio.shield(self.recover_idle_server(server, timed_out=timed_out))
                if timed_out:
                    raise CodexAppServerError("Codex worker dispatch timed out.") from None
            raise

    async def recover_idle_server(self, server: CodexAppServer, *, timed_out: bool = False) -> None:
        """Release idle headless workers or let the workflow reconnect an unresponsive pane."""
        async with self.lifecycle, self.message_lock:
            if (
                self.app_server is not server
                or self.closed
                or server.pending_inputs
                or server.in_flight_items
                or server.active_subagents_count()
            ):
                return
            if self.headless_active:
                await self.suspend_to_dormant_pane()
            elif timed_out:
                await self.close_app_server()

    @property
    def has_pending_prompt(self) -> bool:
        """Keep notices attached while a registered input has no native turn ID."""
        return self.app_server is not None and None in self.app_server.pending_inputs.values()

    @property
    def turn_active(self) -> bool:
        """Return whether `CodexAppServer` currently has queued or running workflow/operator items."""
        return self.turn_in_progress or (
            self.app_server is not None
            and (bool(self.app_server.pending_inputs) or bool(self.app_server.in_flight_items))
        )

    def mark_prompt_accepted(self) -> None:
        """Record that `CodexAppServer` committed the queued user message into its native thread."""
        self.last_prompt_accepted = True

    async def wait_for_settle(self) -> None:
        """Wait until `self.app_server` observes completion of all registered workflow inputs."""
        server = self.app_server
        if server is None:
            raise RuntimeError("Submit a Codex message before waiting for settle.")
        try:
            await server.wait_for_settle()
        finally:
            # Disarm the submitted step before copying its rollout. Another input may
            # arrive while the workflow still has its lingering-turn helper running.
            if self.app_server is server:
                self.reset_step_completion()
            with suppress(OSError):
                await asyncio.to_thread(self.snapshot_active_thread)
            if self.headless_active and server.connection is None:
                await self.recover_idle_server(server)

    def has_active_foreground_work(self) -> bool:
        """Return whether `CodexAppServer` currently has an in-flight tool or command item."""
        return self.app_server is not None and bool(self.app_server.in_flight_items)

    def is_operator_turn_busy(self) -> bool:
        """Return whether Codex is executing a workflow turn or an interactive manual operator turn."""
        return super().is_operator_turn_busy() or (
            self.app_server is not None and self.app_server.has_manual_active_turn()
        )

    async def wait_for_operator_turn(self) -> None:
        """Wait for any running manual operator turn on `CodexAppServer` to settle."""
        await super().wait_for_operator_turn()
        if self.dormant or self.headless_active or self.app_server is None:
            return
        await self.app_server.wait_for_manual_turns()

    async def interrupt_completed_turn(self) -> None:
        """Interrupt an idle post-submission Codex turn in place via `turn/interrupt`."""
        if self.app_server is not None:
            await self.app_server.interrupt_completed_turns()

    async def stop_agent_runtime(self, *, fast: bool = False) -> None:
        """Stop the attached TUI pane, then close the member `CodexAppServer` and its tool processes.

        Runs on close, reconnect, and failed-start rollback; the thread stays on disk for resume.
        """
        try:
            await super().stop_agent_runtime(fast=fast)
        finally:
            await self.close_app_server()

    async def close_app_server(self) -> None:
        """Detach the server before shutdown so later dispatches cannot reuse it."""
        server, self.app_server = self.app_server, None
        if server is not None:
            await server.close()

    @classmethod
    def has_saved_member(
        cls,
        workflow_directory: Path,
        workgroup_name: str,
        agent_name: str,
    ) -> bool:
        """Return whether this Codex member owns an active, stashed, or archived native thread."""
        record = cls.member_file_path(workflow_directory, workgroup_name, agent_name, ".id")
        with suppress(OSError, sqlite3.Error, ValueError):
            if member_thread_id(workflow_directory, record) is not None:
                return True
        base = record.with_suffix("")
        parent = base.parent
        with suppress(OSError):
            if parent.is_dir():
                if (
                    any(parent.glob(f"{base.name}.scope-*.id"))
                    or (parent / f"{base.name}.history-ids").is_file()
                ):
                    return True
                sessions_mirror = parent / "sessions"
                if record.is_file() and sessions_mirror.is_dir():
                    saved_id = record.read_text(encoding="utf-8", errors="replace").strip()
                    if saved_id and find_mirrored_codex_rollouts(sessions_mirror, (saved_id,)):
                        return True
        with suppress(OSError, sqlite3.Error), open_thread_index() as index:
            row = index.execute(
                "SELECT 1 FROM codex_thread_history WHERE workflow = ? AND member = ? LIMIT 1",
                (str(workflow_directory), record.name),
            ).fetchone()
            return row is not None
        return False

    def has_saved_conversation(self) -> bool:
        """Return whether this Codex member currently has an active thread in `codex_threads`."""
        try:
            record = self.get_agent_file_path(".id")
            return member_thread_id(self.workflow_directory, record) is not None
        except ValueError:
            return False

    async def is_healthy(self) -> bool:
        """Return whether `CodexAppServer`'s WebSocket and pane (or dormant state) are healthy."""
        if self.dormant:
            return await super().is_healthy()
        self.sync_profile_reload_if_needed()
        if self.config_restart_pending and not self.turn_active:
            return False
        if self.headless_active:
            return self.app_server is not None and self.app_server.connection is not None
        return (
            self.app_server is not None
            and self.app_server.connection is not None
            and await super().is_healthy()
        )

    def native_session_id(self) -> str | None:
        """Return this member's Codex `thread_id` (live on `self.thread` or persisted in `.id`)."""
        if self.thread is not None:
            self.saved_thread_id = self.thread.id
            return self.thread.id
        if self.saved_thread_id is not None:
            return self.saved_thread_id
        record = self.get_agent_file_path(".id")
        if not record.is_file():
            return None
        try:
            resolved = member_thread_id(self.workflow_directory, record)
        except (OSError, ValueError, sqlite3.Error):
            return None
        if resolved is not None:
            self.saved_thread_id = resolved
        return resolved

    def native_active_subagents(self) -> int:
        """Return the number of native Codex subagent threads currently running inside `app_server`."""
        if self.closed or self.dormant or self.app_server is None:
            return 0
        return self.app_server.active_subagents_count()

    def notify_subagent_activity(self) -> None:
        """Publish updated live subagent counts when native Codex subagent threads start or finish."""
        if self.on_model_selection_changed is not None:
            self.on_model_selection_changed()

    def record_subagent_thread(self, subagent_thread_id: str) -> None:
        """Persist a native child subagent `thread_id` under this member for usage and cleanup."""
        if self.thread is None:
            self.pending_subagent_thread_ids.add(subagent_thread_id)
            return
        with suppress(OSError, sqlite3.Error):
            register_subagent_thread(
                self.workflow_directory,
                self.get_agent_file_path(".id"),
                subagent_thread_id,
                self.thread,
            )

    def conversation_files(self) -> tuple[Path, ...]:
        """Return rollout files belonging exclusively to this member's Codex thread(s)."""
        if self.thread is not None:
            return self.thread.record_files()
        try:
            return member_record_files(self.workflow_directory, self.get_agent_file_path(".id"))
        except (OSError, sqlite3.Error, ValueError):
            return ()

    def record_model_selection(self, model: object, effort: object = None) -> None:
        """Invalidate cached `app-server` compact budget when the active Codex model changes live."""
        prior_model = self.live_model_selection[0] if self.live_model_selection else None
        cleaned = model.strip() if isinstance(model, str) else ""
        if (
            cleaned
            and not (cleaned.startswith("<") and cleaned.endswith(">"))
            and cleaned != prior_model
        ):
            self.launched_auto_compact_tokens = None
        super().record_model_selection(model, effort)

    def effective_auto_compact_tokens(self) -> int:
        """Return Codex's effective auto-compaction threshold from `config/read`, or the target."""
        if self.launched_auto_compact_tokens is not None:
            return self.launched_auto_compact_tokens
        if self.last_native_config is not None:
            codex_home = self.last_codex_home or resolve_profile_config_dir("codex")
            active_model = configured_codex_model(
                self.last_native_config, self.model_selection()[0]
            )
            return resolve_codex_auto_compact_tokens(
                self.last_native_config,
                codex_home,
                active_model,
                auto_compact_tokens=self.agent_config.auto_compact_tokens,
            )
        return super().effective_auto_compact_tokens()

    @classmethod
    async def remove_workflow_storage(cls, workflow_directory: Path) -> None:
        """Delete native Codex threads owned by `workflow_directory` in reverse creation order."""
        executable = cls.find_executable()

        async def delete_group(
            home: str,
            sqlite_home: str,
            log_dir: str | None,
            thread_ids: Sequence[str],
        ) -> None:
            assert executable is not None
            resolved_target = resolve_recorded_codex_home(home, sqlite_home)
            if not resolved_target.is_dir():
                return
            server = CodexAppServer()
            settings = ["-c", f"sqlite_home={json.dumps(sqlite_home)}"]
            if log_dir is not None:
                settings.extend(["-c", f"log_dir={json.dumps(log_dir)}"])
            try:
                await server.start(executable, settings, codex_home=str(resolved_target))
                for thread_id in thread_ids:
                    try:
                        await server.request("thread/delete", {"threadId": thread_id})
                    except CodexAppServerError as error:
                        if str(error) != f"thread not found: {thread_id}":
                            raise
            finally:
                await server.close()

        await remove_codex_workflow_storage(
            workflow_directory,
            delete_external_threads=delete_group if executable is not None else None,
        )

    # -------------------------------------------------------------------------
    # Thread binding, MCP configuration, and credential probe helpers
    # -------------------------------------------------------------------------

    async def bind_conversation(
        self,
        server: CodexAppServer,
        existing: str | None,
    ) -> None:
        """Open and register the native thread, then persist it before attaching the TUI pane.

        Called under the startup cancellation shield by `open_conversation`. Registration precedes
        history persistence so cleanup retains ownership if preparing an empty thread fails.

        Binding flow:
            open thread --> register ownership --> name and persist history --> attach-ready
        """
        thread = await server.open_member(
            thread_id=existing,
            model=self.agent_config.model,
            effort=self.agent_config.effort,
            auto_compact_tokens=self.agent_config.auto_compact_tokens,
            working_directory=self.agent_working_directory,
        )
        self.last_native_config = server.native_config
        self.last_codex_home = server.codex_home
        self.launched_auto_compact_tokens = server.last_auto_compact_tokens
        if existing is None:
            try:
                thread.register(self.workflow_directory, self.get_agent_file_path(".id"))
            except Exception:
                await server.request("thread/delete", {"threadId": thread.id})
                raise
        else:
            thread.register(
                self.workflow_directory,
                self.get_agent_file_path(".id"),
                replace_existing=True,
            )
        self.thread = thread
        if self.pending_subagent_thread_ids:
            queued_ids = tuple(self.pending_subagent_thread_ids)
            self.pending_subagent_thread_ids.clear()
            for child_thread_id in queued_ids:
                self.record_subagent_thread(child_thread_id)
        await server.prepare_thread(thread, self.session_display_name)

    def tool_mcp_args(self) -> list[str]:
        """Build `-c mcp_servers.forersi.*` overrides without modifying the user's `config.toml`."""
        options: list[str] = []
        for key, value in self.tool_stdio_server().items():
            options.extend(
                [
                    "-c",
                    f"mcp_servers.forersi.{key}={json.dumps(value, ensure_ascii=False)}",
                ]
            )
        if self.tools:
            options.extend(
                [
                    "-c",
                    f"mcp_servers.forersi.tool_timeout_sec={LOOPBACK_MCP_TIMEOUT_SECONDS}",
                ]
            )
        return options

    def snapshot_active_thread(self) -> None:
        """Mirror only this member's active Codex thread and its subagents into workflow storage."""
        snapshot_codex_member_thread(
            self.workflow_directory,
            self.harness_dir(self.workflow_directory),
            self.get_agent_file_path(".id"),
            active_thread=self.thread,
            pending_subagent_ids=self.pending_subagent_thread_ids,
        )

    @classmethod
    def snapshot_portable_storage(cls, workflow_directory: Path) -> None:
        """Snapshot external Codex rollout JSONL files and thread history into `workflow_directory`."""
        snapshot_codex_portable_storage(workflow_directory, cls.harness_dir(workflow_directory))

    @classmethod
    def reconcile_relocated_storage(cls, workflow_directory: Path) -> None:
        """Reconcile relocated `member-*.id` files against `codex_threads` and local rollout files."""
        reconcile_codex_relocated_storage(workflow_directory, cls.harness_dir(workflow_directory))

    @classmethod
    async def is_authenticated(
        cls,
        executable: Path,
        *,
        codex_home: Path | None = None,
        ignore_ambient_api_key: bool = False,
    ) -> bool:
        """Check local Codex credentials/config first, falling back to a short-lived `CodexAppServer`."""
        profile_home = codex_home if codex_home is not None else resolve_profile_config_dir("codex")
        profile_home.mkdir(mode=0o700, parents=True, exist_ok=True)
        local_status = check_local_codex_auth(
            profile_home, ignore_ambient_api_key=ignore_ambient_api_key
        )
        if local_status is not None:
            return local_status
        server = CodexAppServer()
        try:
            await server.start(
                executable,
                [],
                codex_home=str(profile_home),
                env_overrides={"OPENAI_API_KEY": None} if ignore_ambient_api_key else None,
            )
            config = (await server.request("config/read", {"cwd": str(Path.cwd())}))["config"]
            provider_name = config.get("model_provider")
            if isinstance(provider_name, str):
                providers = config.get("model_providers") or {}
                env_key = (
                    (providers.get(provider_name) or {}).get("env_key")
                    if isinstance(providers, dict)
                    else None
                )
                if isinstance(env_key, str) and env_key and not os.environ.get(env_key):
                    raise SystemExit(
                        f"forersi: Codex model provider {provider_name!r} "
                        f"requires environment variable {env_key}."
                    )
            account = await server.request("account/read", {"refreshToken": False})
            return not account.get("requiresOpenaiAuth") or account.get("account") is not None
        finally:
            await server.close()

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
        """Execute `codex exec --ephemeral --json` without persisting host threads."""
        resolved_cwd = cwd.resolve()
        resolved_scope = (context_scope_root or resolved_cwd).expanduser().resolve()
        effective_skills = (
            ()
            if read_only
            else tuple(
                dict.fromkeys(
                    Path(d).expanduser().resolve()
                    for d in skill_directories
                    if Path(d).expanduser().is_dir()
                )
            )
        )
        add_dir_args: list[str] = []
        for item in dict.fromkeys(
            (
                *(Path(d).expanduser().resolve() for d in extra_directories if Path(d).exists()),
                *effective_skills,
            )
        ):
            if item != resolved_cwd:
                add_dir_args.extend(["--add-dir", str(item)])
        sandbox_mode = "read-only" if read_only else "danger-full-access"
        auth_mode, key_entry, session_dir = select_ephemeral_session_api_key(
            "codex",
            (context_scope_root, cwd, *extra_directories),
            shard_seed=f"{cwd}:{prompt[:256]}",
            default_model=model,
        )
        codex_home = (
            materialize_session_key_home("codex", session_dir, key_entry)
            if key_entry is not None
            else resolve_profile_config_dir("codex")
        )
        key_overrides = session_key_launch_overrides(
            "codex", session_dir, entry=key_entry, auth_mode=auth_mode
        )
        default_home = default_harness_config_dir("codex")
        native = await read_codex_effective_config(
            executable,
            codex_home=codex_home,
            cwd=resolved_cwd,
        )
        context_overrides = codex_context_config_overrides(
            native,
            codex_home,
            configured_codex_model(native, model),
            auto_compact_tokens=auto_compact_tokens,
        )
        context_args: list[str] = []
        for key, value in context_overrides.items():
            context_args.extend(["-c", f"{key}={value}"])
        scoped_dirs = [
            directory
            for directory in (resolved_cwd, *resolved_cwd.parents)
            if directory.is_relative_to(resolved_scope)
        ]
        if not any((directory / ".git").exists() for directory in scoped_dirs) and not any(
            (directory / doc_name).is_file()
            for directory in scoped_dirs
            for doc_name in ("AGENTS.md", "AGENTS.override.md")
        ):
            context_args.extend(["-c", "project_doc_max_bytes=0"])
        with TemporaryDirectory(prefix="forersi-codex-sub-") as tmp:
            tmp_path = Path(tmp)
            last_msg_file = tmp_path / "last_message.txt"
            env_overrides: dict[str, str | None] = dict(key_overrides)
            merged_home = stage_merged_codex_home(
                codex_home,
                tmp_path,
                effective_skills,
                isolate_skills=True,
            )
            env_overrides["CODEX_HOME"] = str(merged_home)
            context_args.extend(["-c", "allow_symlinked_codex_home=true"])
            if "CODEX_SQLITE_HOME" not in os.environ and default_home.exists():
                context_args.extend(["-c", f"sqlite_home={json.dumps(str(default_home))}"])
            cmd = [
                str(executable),
                "exec",
                "--ephemeral",
                "--json",
                "--skip-git-repo-check",
                "-C",
                str(cwd),
                *add_dir_args,
                "-s",
                sandbox_mode,
                "-o",
                str(last_msg_file),
                "-c",
                "features.multi_agent=false",
                "-c",
                "features.multi_agent_v2=false",
                *cls.NON_INTERACTIVE_SETTINGS,
                *context_args,
            ]
            if model is not None:
                cmd.extend(["-m", model])
            if effort is not None:
                cmd.extend(["-c", f"model_reasoning_effort={json.dumps(effort)}"])
            cmd.append("-")
            stdout, stderr, code, timed_out = await run_headless_cli(
                cmd,
                cwd=cwd,
                stdin_text=prompt,
                env=apply_harness_profile_environment("codex", extra_overrides=env_overrides),
                timeout_seconds=timeout_seconds,
            )
            last_msg = (
                last_msg_file.read_text(encoding="utf-8", errors="replace").strip()
                if last_msg_file.is_file()
                else ""
            )
        parsed = parse_codex_ephemeral_jsonl(stdout, fallback_model=model, fallback_text=last_msg)
        if timed_out:
            return replace(parsed, timed_out=True)
        if code != 0 and not parsed.output:
            detail = (stderr or stdout).strip()[-1200:] or f"exit status {code}"
            raise ToolError(f"Ephemeral `codex exec` failed: {detail}")
        return parsed


def unwrap_windows_codex_shim(executable: Path, *, machine: str | None = None) -> Path | None:
    """Resolve the bundled native `codex.exe` behind a Windows npm, pnpm, or Yarn `.cmd`/`.bat` shim.

    Called by `CodexAgentRuntime.find_executable()`. Inspects both the sibling `node_modules`
    layout next to `executable` and any `@openai/codex` package root referenced inside the batch
    shim (resolving pnpm/Yarn junctions so sibling `@openai/codex-win32-*` packages are found).
    Returns `None` when `executable` is a standalone wrapper without a bundled `codex.exe`.
    """
    raw_arch = (machine if machine is not None else platform.machine()).lower()
    architecture = "arm64" if raw_arch in {"arm64", "aarch64"} else "x64"
    triple = "aarch64" if architecture == "arm64" else "x86_64"

    raw_packages: list[Path] = [executable.parent / "node_modules" / "@openai" / "codex"]
    if executable.suffix.lower() in {".cmd", ".bat"} and executable.is_file():
        with suppress(OSError):
            shim_text = executable.read_text(encoding="utf-8", errors="ignore")[:16384]
            shim_dir = f"{executable.parent}{os.sep}"
            for match in SHIM_CODEX_PACKAGE_RE.finditer(shim_text):
                raw_ref = match.group(1) or match.group(2)
                if not raw_ref:
                    continue
                expanded = re.sub(
                    r"%(?:~dp0|dp0%)[\\/]*",
                    lambda _: shim_dir,
                    raw_ref,
                    flags=re.IGNORECASE,
                )
                expanded = os.path.expandvars(expanded).replace("\\", "/")
                candidate = Path(expanded)
                if not candidate.is_absolute():
                    candidate = executable.parent / candidate
                raw_packages.append(Path(os.path.normpath(candidate)))

    package_dirs: list[Path] = []
    for package_path in raw_packages:
        if package_path not in package_dirs:
            package_dirs.append(package_path)
        with suppress(OSError):
            resolved = package_path.resolve()
            if resolved not in package_dirs:
                package_dirs.append(resolved)

    for package_dir in package_dirs:
        module_roots = [package_dir / "node_modules"]
        if package_dir.parent.name.lower() == "@openai":
            module_roots.append(package_dir.parent.parent)
        for root in module_roots:
            native = (
                root
                / "@openai"
                / f"codex-win32-{architecture}"
                / "vendor"
                / f"{triple}-pc-windows-msvc"
                / "bin"
                / "codex.exe"
            )
            if native.is_file():
                return native.absolute()
        for vendor_subdir in ("bin", "codex"):
            vendor_exe = (
                package_dir / "vendor" / f"{triple}-pc-windows-msvc" / vendor_subdir / "codex.exe"
            )
            if vendor_exe.is_file():
                return vendor_exe.absolute()
    return None


def parse_codex_ephemeral_jsonl(
    stdout: str,
    *,
    fallback_model: str | None = None,
    fallback_text: str = "",
) -> EphemeralSubagentResult:
    """Extract final assistant text and normalized token counts from `codex exec --json` stdout."""
    detected_model = fallback_model
    messages: list[str] = []
    input_tokens = 0
    cache_read_tokens = 0
    cache_write_tokens = 0
    output_tokens = 0
    for event in iter_jsonl_dicts(stdout):
        event_type = event.get("type")
        if isinstance(raw_model := event.get("model"), str) and raw_model:
            detected_model = raw_model
        if event_type == "item.completed" and isinstance(item := event.get("item"), dict):
            if item.get("type") in ("agent_message", "message") and isinstance(
                item_text := item.get("text"), str
            ):
                messages.append(item_text.strip())
        elif event_type == "turn.completed" and isinstance(usage := event.get("usage"), dict):
            raw_input_tokens = int_field(usage, "input_tokens")
            cached_read = int_field(usage, "cached_input_tokens")
            cached_write = int_field(usage, "cache_write_input_tokens")
            input_tokens += max(0, raw_input_tokens - cached_read - cached_write)
            cache_read_tokens += max(0, cached_read)
            cache_write_tokens += max(0, cached_write)
            output_tokens += max(0, int_field(usage, "output_tokens"))
        elif (
            event_type == "event_msg"
            and isinstance(payload := event.get("payload"), dict)
            and payload.get("type") == "agent_message"
            and isinstance(message_text := payload.get("message"), str)
        ):
            messages.append(message_text.strip())

    final_text = fallback_text.strip() or (
        "\n\n".join(message for message in messages if message) if messages else ""
    )
    return EphemeralSubagentResult(
        harness="codex",
        model=detected_model,
        output=final_text,
        input_tokens=input_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        output_tokens=output_tokens,
    )


def check_local_codex_auth(
    codex_home: Path | None = None,
    *,
    ignore_ambient_api_key: bool = False,
) -> bool | None:
    """Inspect `$CODEX_HOME/{config.toml,auth.json}` directly when unambiguous; return `None` to fall back."""
    resolved_home = codex_home if codex_home is not None else resolve_profile_config_dir("codex")
    if (Path.cwd() / ".codex" / "config.toml").is_file():
        return None
    config: dict[str, object] = {}
    config_file = resolved_home / "config.toml"
    if config_file.is_file():
        try:
            config = tomllib.loads(config_file.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            return None

    provider_name = config.get("model_provider")
    if isinstance(provider_name, str) and provider_name != "openai":
        providers = config.get("model_providers")
        provider_cfg = providers.get(provider_name) if isinstance(providers, dict) else None
        if not isinstance(provider_cfg, dict):
            return None
        env_key = provider_cfg.get("env_key")
        if isinstance(env_key, str) and env_key:
            if not os.environ.get(env_key):
                raise SystemExit(
                    f"forersi: Codex model provider {provider_name!r} "
                    f"requires environment variable {env_key}."
                )
            return True
        if provider_cfg.get("requires_openai_auth") is False:
            return True

    is_default_home = True
    with suppress(OSError):
        is_default_home = resolved_home.resolve() == default_harness_config_dir("codex").resolve()
    if (
        is_default_home
        and not ignore_ambient_api_key
        and os.environ.get("OPENAI_API_KEY", "").strip()
    ):
        return True
    if not is_default_home and not (resolved_home / "auth.json").is_file():
        return False
    if config.get("cli_auth_credentials_store") == "keyring":
        return None
    auth_file = resolved_home / "auth.json"
    if not auth_file.is_file():
        return None
    try:
        auth = json.loads(auth_file.read_bytes())
    except (OSError, ValueError):
        return None
    if not isinstance(auth, dict):
        return None
    api_key = auth.get("OPENAI_API_KEY")
    if isinstance(api_key, str) and api_key.strip():
        return True
    tokens = auth.get("tokens")
    if isinstance(tokens, dict) and any(
        isinstance(tokens.get(k), str) and tokens[k].strip()
        for k in ("access_token", "refresh_token", "id_token")
    ):
        return True
    return None

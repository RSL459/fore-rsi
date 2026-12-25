# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Native Pi CLI runtime adapter driving turns over a private authenticated IPC extension."""

import asyncio
import json
import os
import secrets
import shutil
import signal
import socket
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from typing import NotRequired, TypedDict
from uuid import uuid4

import httpx2
from starlette.requests import ClientDisconnect, Request
from starlette.responses import Response

from forersi.agent_runtimes.account_profiles import (
    PI_AMBIENT_KEY_ENV_VARS,
    adapt_pi_google_model_provider,
    apply_harness_profile_environment,
    default_harness_config_dir,
    describe_session_auth,
    harness_launch_environment_overrides,
    has_local_pi_credentials,
    maybe_prefer_healthy_pi_oauth_profile,
    resolve_profile_config_dir,
    select_ephemeral_session_api_key,
    session_key_launch_overrides,
)
from forersi.agent_runtimes.authentication import (
    CANCELLED_SIGN_IN,
    run_auth_probe,
    run_interactive_login,
    run_isolated_or_default_sign_in,
)
from forersi.agent_runtimes.base_runtime import (
    AgentRuntime,
    MessageDeliveryMode,
)
from forersi.agent_runtimes.ephemeral import (
    DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
    EphemeralSubagentError,
    EphemeralSubagentResult,
    iter_ndjson_objects,
    run_headless_cli,
    spawn_headless_tree,
    terminate_ephemeral_tree,
    unpriced_budget_model_error,
)
from forersi.agent_runtimes.installation import find_installed_cli, get_or_install_cli
from forersi.agent_runtimes.pi.ephemeral import PiEphemeralStreamAccumulator
from forersi.agent_runtimes.pricing import load_pricing_overrides
from forersi.agent_runtimes.tool_mcp import AgentTool, ToolMcpHost
from forersi.config import AgentConfig, ReasoningEffort
from forersi.utils.paths import replace_path, stage_runtime_asset, write_private_text
from forersi.utils.terminal import terminal_executable
from forersi.workflow_runtimes.session_location import CONTEXT_SCOPE_ROOT_ENV

__all__ = [
    "PI_AMBIENT_KEY_ENV_VARS",
    "PiAgentRuntime",
    "has_local_pi_credentials",
]


class IpcEndpoint(TypedDict):
    """Bearer capability token, private token file, and `0700` Unix socket or loopback port."""

    token: str
    token_file: str
    socket_dir: NotRequired[str]
    socket_path: NotRequired[str]
    port: NotRequired[int]


class PiAgentRuntime(AgentRuntime):
    """Run one workflow member inside a native Pi TUI pane with private IPC turn control.

    Pi loads two ForeRSI TypeScript extensions in the member pane: `tool_mcp.ts` (connecting
    role tools via `.mcp-url`) and `ipc.ts` (hosting an authenticated Unix-socket or loopback
    HTTP endpoint). Prompts and settlement checks flow over `ipc.ts` without touching the TUI
    editor buffer.

    Turn dispatch & settlement handshake:
        send_message(text, mode)
            --> bind_live_session (verify terminal transcript == IPC `/state` transcript)
            --> POST /message {message, mode} --> record sequence `pending_settled_seq = after`
        wait_for_settle()
            --> GET /settled?after=<seq>
                +-- HTTP headers (<=30s deadline) --> confirms Pi is alive and running the turn
                +-- HTTP JSON body (unbounded read) --> arrives when `agent_settled` fires
                    +-- input_required / aborted --> raise RuntimeError
                    +-- settled cleanly          --> clear `pending_settled_seq` --> DONE
    """

    harness_name = "pi"
    supports_ephemeral_subagent = True
    supports_ephemeral_budget = True
    # Bounds native startup and HTTP header acknowledgement, never model or benchmark duration.
    readiness_timeout_seconds = 30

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
        """Initialize member storage paths and IPC endpoint state."""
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
        self.ipc_endpoint: IpcEndpoint | None = None
        self.pending_settled_seq: int | None = None
        self.session_id: str | None = None
        self.live_auto_compact_tokens: int | None = None
        self.launched_auto_compact_tokens: int = agent_config.auto_compact_tokens
        self.headless_process: asyncio.subprocess.Process | None = None
        self.headless_job = None
        self.preempt_restart_event: asyncio.Event | None = None
        self.kicked_in_flight = False
        self.remote_compacting = False
        self.remote_idle = True
        self.remote_active_tools = 0
        self.last_editor_change_unix_ms: int | None = None
        self.tool_mcp.custom_route("/model", methods=["POST"])(self.on_model_event)
        self.session_directory = self.get_agent_file_path("").resolve()

    # -------------------------------------------------------------------------
    # Pre-session CLI installation and interactive authentication
    # -------------------------------------------------------------------------

    @classmethod
    async def ensure_installed(cls) -> Path:
        """Locate the `pi` launcher on `PATH` or under `~/.pi/agent/bin`, installing if absent.

        Called by `sessions.host` before session creation and by `AgentRuntime.start()`.
        """
        return await get_or_install_cli(
            cls.harness_name,
            default_harness_config_dir("pi") / "bin" / ("pi.cmd" if os.name == "nt" else "pi"),
            "https://pi.dev/install.ps1" if os.name == "nt" else "https://pi.dev/install.sh",
        )

    @classmethod
    async def ensure_authenticated(
        cls,
        executable: Path,
        *,
        model: str | None = None,
        session_dir: Path | None = None,
    ) -> None:
        """Verify Pi provider credentials and launch Pi's native provider selector if missing.

        Called by `sessions.host` on the foreground terminal before starting a session.

        Authentication flow:
            check_credentials(model)
                +-- ready     --> return
                +-- not_ready --> run `login.ts` provider/method selector TUI
                              --> choice written?
                                  +-- No  --> print ambient-credential instructions (if provider known) --> abort
                                  +-- Yes --> run `pi auth login <provider> [--api-key]`
                                          --> re-verify `check_credentials` --> return or abort
        """
        if await cls.verify_session_api_keys_or_exit(model=model, session_dir=session_dir):
            return
        auth_mode = describe_session_auth("pi", session_dir, default_model=model).mode
        extra = session_key_launch_overrides("pi", session_dir, entry=None, auth_mode=auth_mode)
        environment = apply_harness_profile_environment("pi", extra_overrides=extra)
        ready, provider = await cls.check_credentials(
            executable, model=model, environment=environment
        )
        if ready:
            return
        if not await run_isolated_or_default_sign_in(
            "pi",
            lambda env: cls.interactive_sign_in(
                executable, environment=env, model=model, provider=provider
            ),
        ):
            raise SystemExit(CANCELLED_SIGN_IN)

    @classmethod
    async def interactive_sign_in(
        cls,
        executable: Path,
        *,
        environment: dict[str, str],
        model: str | None = None,
        provider: str | None = None,
        direct_provider_login: bool = False,
    ) -> bool:
        """Open Pi's `login.ts` provider picker (or direct `pi auth login`) inside `environment`."""
        if direct_provider_login and provider is not None:
            if (
                await run_interactive_login(
                    [str(executable), "auth", "login", provider],
                    environment=environment,
                )
                != 0
            ):
                return False
            check_target = f"{provider}/{model}" if model and "/" not in model else model
            if check_target is not None:
                ready, _ = await cls.check_credentials(
                    executable, model=check_target, environment=environment
                )
                return ready
            _, stdout, _ = await run_auth_probe(
                [
                    str(executable),
                    "auth",
                    "check",
                    "--provider",
                    provider,
                    "--no-refresh",
                    "--json",
                ],
                environment={**environment, "PI_OFFLINE": "1"},
            )
            with suppress(json.JSONDecodeError):
                return json.loads(stdout).get("status") == "ready"
            return False

        with TemporaryDirectory(prefix="forersi-pi-login-") as directory:
            choice_file = Path(directory) / "choice.json"
            selector_command = [
                str(executable),
                "--offline",
                "--no-session",
                "--no-approve",
                "--no-tools",
                "--no-mcp",
                "--no-skills",
                "--no-prompt-templates",
                "--no-context-files",
                "--no-extensions",
                "--extension",
                str(stage_runtime_asset(Path(__file__).resolve().with_name("login.ts"), "pi")),
                "--forersi-login-output",
                str(choice_file),
            ]
            if provider is not None:
                selector_command.extend(["--forersi-login-provider", provider])
            if await run_interactive_login(selector_command, environment=environment) != 0:
                return False
            if not choice_file.is_file():
                if provider is not None:
                    await run_interactive_login(
                        [str(executable), "auth", "login", provider],
                        environment=environment,
                    )
                return False
            choice = json.loads(choice_file.read_bytes())

        login_command = [str(executable), "auth", "login", str(choice["provider"])]
        if choice.get("api_key"):
            login_command.append("--api-key")
        if await run_interactive_login(login_command, environment=environment) != 0:
            return False
        ready, _ = await cls.check_credentials(executable, model=model, environment=environment)
        return ready

    @classmethod
    async def can_open_standby(
        cls,
        *,
        model: str | None = None,
        session_dir: Path | None = None,
    ) -> bool:
        """Return non-interactively whether `pi` is installed and has configured credentials."""
        executable = find_installed_cli(
            cls.harness_name,
            default_harness_config_dir("pi") / "bin" / ("pi.cmd" if os.name == "nt" else "pi"),
        )
        if executable is None:
            return False
        try:
            if (
                keys_ok := await cls.check_session_api_keys_ready(
                    model=model, session_dir=session_dir
                )
            ) is not None:
                return keys_ok
            auth_mode = describe_session_auth("pi", session_dir, default_model=model).mode
            maybe_prefer_healthy_pi_oauth_profile(model=model)
            extra = session_key_launch_overrides("pi", session_dir, entry=None, auth_mode=auth_mode)
            environment = apply_harness_profile_environment("pi", extra_overrides=extra)
            ready, _ = await cls.check_credentials(executable, model=model, environment=environment)
            return ready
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
        headless: bool = False,
    ) -> list[str]:
        """Build the replayable `pi` command wiring IPC, terminal state hooks, tools, and prompts.

        Called by `AgentRuntime.open_runtime()` (`headless=False`) and `open_headless_turn()`
        (`headless=True`). Allocates a fresh `0700` Unix socket directory and `0600` bearer-token
        file per start so secrets never appear in `argv` or `session.json`, binding directly to
        `session.jsonl` inside this member's isolated `--session-dir`.
        """
        self.harness_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.cleanup_ipc_endpoint()
        endpoint = self.ipc_endpoint = self.create_ipc_endpoint()
        integrations = Path(__file__).resolve().parent
        stage_runtime_asset(integrations / "context_window.ts", "pi")
        ipc_extension = stage_runtime_asset(integrations / "ipc.ts", "pi")
        self.launched_auto_compact_tokens = self.agent_config.auto_compact_tokens
        launch_arguments = [
            "--name",
            self.session_display_name,
            "--exclude-tools",
            "ask_question,ask_user,ask_user_question,question,questionnaire,request_user_input,enter_plan_mode,exit_plan_mode",
            "--extension",
            str(ipc_extension),
            "--forersi-auto-compact-tokens",
            str(self.agent_config.auto_compact_tokens),
        ]
        if "socket_path" in endpoint:
            launch_arguments.extend(["--forersi-ipc-socket", endpoint["socket_path"]])
        else:
            launch_arguments.extend(["--forersi-ipc-port", str(endpoint["port"])])
        launch_arguments.extend(["--forersi-ipc-token-file", endpoint["token_file"]])
        if self.resolve_member_api_key_entry() is None:
            maybe_prefer_healthy_pi_oauth_profile(model=self.agent_config.model)
        effective_env = apply_harness_profile_environment(
            "pi",
            extra_overrides=self.launch_environment(),
        )
        if headless:
            launch_arguments.extend(["--mode", "rpc"])
        else:
            # Pi deduplicates extensions by path; reuse the user's installed terminal hook if present.
            hook = (
                Path(
                    effective_env.get("PI_CODING_AGENT_DIR") or resolve_profile_config_dir("pi")
                ).resolve()
                / "extensions"
                / "herdr-agent-state.ts"
            )
            if not hook.is_file():
                hook = terminal_executable().with_name(hook.name)
            launch_arguments.extend(["--extension", str(hook)])

        # Pi's native session picker scans `--session-dir`; isolate each member's directory.
        launch_arguments.extend(
            ["--session-dir", str(self.session_directory), "--session", str(self.record_file)]
        )
        for skill_dir in dict.fromkeys(self.skill_directories):
            if skill_dir.is_dir():
                launch_arguments.extend(["--skill", str(skill_dir)])
        effective_model = adapt_pi_google_model_provider(
            self.agent_config.model,
            environment=effective_env,
        )
        if effective_model is not None:
            launch_arguments.extend(["--model", effective_model])
        if self.agent_config.effort is not None:
            launch_arguments.extend(["--thinking", self.agent_config.effort])
        instructions = self.get_agent_file_path(".instructions.md")
        if system_prompt is not None:
            write_private_text(instructions, system_prompt)
        if instructions.is_file():
            launch_arguments.extend(["--append-system-prompt", str(instructions)])
        self.acknowledge_profile_reload()
        return [str(executable), *launch_arguments, *self.tool_mcp_args()]

    async def open_headless_turn(self) -> bool:
        """Start a PTY-less `pi --mode rpc` daemon bound to `ipc.ts` and `tool_mcp.ts`."""
        if self.headless_process is not None and self.headless_process.returncode is None:
            return True
        await self.stop_headless_process()
        executable = await self.ensure_installed()
        self.prepare_dormant_identity(system_prompt=self.effective_system_prompt())
        command = self.build_launch_command(
            executable,
            system_prompt=self.effective_system_prompt(),
            headless=True,
        )
        environment = apply_harness_profile_environment(
            "pi", extra_overrides=self.launch_environment()
        )
        self.headless_process, self.headless_job = await spawn_headless_tree(
            command,
            cwd=self.agent_working_directory,
            env=environment,
            stdin_mode=asyncio.subprocess.PIPE,
            stdout_mode=asyncio.subprocess.DEVNULL,
            stderr_mode=asyncio.subprocess.DEVNULL,
        )
        last_error: BaseException | None = None
        try:
            async with asyncio.timeout(self.readiness_timeout_seconds):
                while True:
                    if self.headless_process.returncode is not None:
                        raise RuntimeError(
                            f"Headless Pi process exited before IPC readiness "
                            f"(code={self.headless_process.returncode})."
                        )
                    try:
                        await self.bind_live_session(None, connect_retries=3)
                        return True
                    except (RuntimeError, OSError, httpx2.HTTPError) as error:
                        last_error = error
                        await asyncio.sleep(0.05)
        except BaseException as exc:
            await self.stop_headless_process()
            self.cleanup_ipc_endpoint()
            if isinstance(exc, TimeoutError) and last_error is not None:
                raise RuntimeError(f"Headless Pi IPC did not become ready: {last_error}") from exc
            raise

    async def release_headless_for_pane_attach(self) -> None:
        """Shut down the headless `pi --mode rpc` daemon cleanly before interactive PTY attach."""
        await self.stop_headless_process()
        self.cleanup_ipc_endpoint()

    async def stop_headless_process(self) -> None:
        """Flush and terminate any running headless `pi --mode rpc` process tree."""
        process, self.headless_process = self.headless_process, None
        job, self.headless_job = self.headless_job, None
        if process is None:
            return
        if process.stdin is not None:
            with suppress(OSError):
                process.stdin.close()
        if process.returncode is None and os.name != "nt":
            with suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(process.pid, signal.SIGTERM)
            with suppress(TimeoutError, OSError):
                async with asyncio.timeout(0.5):
                    await process.wait()
        await terminate_ephemeral_tree(process, job)
        with suppress(BaseException):
            await process.wait()

    def prepare_dormant_identity(self, *, system_prompt: str | None) -> None:
        """Persist `.instructions.md` and member session directory before mounting a dormant pane."""
        self.harness_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.session_directory.mkdir(parents=True, mode=0o700, exist_ok=True)
        if system_prompt is not None:
            write_private_text(self.get_agent_file_path(".instructions.md"), system_prompt)

    async def archive_active_conversation(self) -> bool:
        """Move `session.jsonl` to `archive-<hex>.jsonl` and clear cached session watermarks."""
        self.session_id = None
        self.live_auto_compact_tokens = None
        record = self.session_directory / "session.jsonl"
        if not record.is_file():
            return False
        archive_path = self.session_directory / f"archive-{uuid4().hex}.jsonl"
        await asyncio.to_thread(replace_path, record, archive_path)
        return True

    async def preempt_and_steer(
        self,
        message: str,
        *,
        sender: str = "workflow",
    ) -> bool:
        """Abort Pi's active mid-turn stream/tool in place (or restart RPC on same `.jsonl`) and steer."""
        _ = sender
        if not message.strip():
            raise ValueError("Pi preempt_and_steer requires a non-empty message.")
        async with self.preempt_lock:
            if self.closed or self.dormant or self.pending_settled_seq is None:
                raise RuntimeError("Pi member has no active workflow turn to preempt.")
            if self.ipc_endpoint is not None:
                try:
                    async with asyncio.timeout(1.5), self.ipc_client() as client:
                        response = await client.post("/preempt", json={"message": message})
                        if response.status_code == 409:
                            raise RuntimeError(response.json()["error"])
                        response.raise_for_status()
                        after = response.json().get("after")
                        if isinstance(after, int) and self.pending_settled_seq is not None:
                            self.pending_settled_seq = min(self.pending_settled_seq, after)
                        return True
                except (OSError, TimeoutError, httpx2.HTTPError):
                    if not self.headless_active:
                        raise

            if not self.headless_active:
                raise RuntimeError("Pi TUI IPC endpoint is unavailable for preemption.")
            restart_gate = asyncio.Event()
            self.preempt_restart_event = restart_gate
            try:
                await self.stop_headless_process()
                self.cleanup_ipc_endpoint()
                await self.open_headless_turn()
                async with self.ipc_client() as client:
                    response = await client.post(
                        "/message",
                        json={"message": message, "mode": "queue"},
                    )
                    response.raise_for_status()
                    self.pending_settled_seq = int(response.json()["after"])
            finally:
                self.preempt_restart_event = None
                restart_gate.set()
            return True

    async def kick_and_archive_conversation(self) -> bool:
        """Kill any active Pi process tree out-of-band and archive `session.jsonl`."""
        async with self.preempt_lock:
            self.kicked_in_flight = self.turn_in_progress or self.pending_settled_seq is not None
            self.pending_settled_seq = None
            try:
                if self.headless_active or self.headless_process is not None:
                    await self.stop_headless_process()
                    self.cleanup_ipc_endpoint()
                elif not self.dormant:
                    await self.stop_agent_runtime(fast=True)
                else:
                    self.cleanup_ipc_endpoint()
                return await self.archive_active_conversation()
            finally:
                await self.finalize_kicked_pane_and_permits()

    def on_session_credentials_updated(self) -> None:
        """Clear cached Pi compaction budget when dormant credentials change."""
        self.live_auto_compact_tokens = None

    def refresh_agent_config(self) -> None:
        """Rewrite `.instructions.md` and schedule reconnect when compaction or profile changes."""
        if self.sync_profile_reload_if_needed():
            self.on_session_credentials_updated()
        instructions = self.get_agent_file_path(".instructions.md")
        if instructions.is_file() and (prompt := self.effective_system_prompt()) is not None:
            write_private_text(instructions, prompt)
        if self.launched_auto_compact_tokens != self.agent_config.auto_compact_tokens:
            self.live_auto_compact_tokens = None
            self.config_restart_pending = True

    def launch_environment(self) -> dict[str, str | None]:
        """Expose `PI_CODING_AGENT_DIR`, session key overrides, context scope, and entry flag."""
        return {
            **harness_launch_environment_overrides("pi"),
            **self.member_session_key_overrides(),
            CONTEXT_SCOPE_ROOT_ENV: str(self.context_scope_root),
            "FORERSI_PI_INTERACTIVE_ENTRY": "1" if self.is_entry_pane else "0",
        }

    def _update_cached_ipc_state(self, state: Mapping[str, object]) -> None:
        """Synchronize cached compaction, idle, tool, and editor-change state from `GET /state`."""
        self.remote_compacting = bool(state.get("compacting"))
        if isinstance(raw_idle := state.get("idle"), bool):
            self.remote_idle = raw_idle
        if isinstance(raw_tools := state.get("active_tools"), int) and not isinstance(
            raw_tools, bool
        ):
            self.remote_active_tools = max(0, raw_tools)
        raw_editor_ms = state.get("last_editor_change_unix_ms")
        if (
            isinstance(raw_editor_ms, int)
            and not isinstance(raw_editor_ms, bool)
            and raw_editor_ms > 0
        ):
            self.last_editor_change_unix_ms = raw_editor_ms

    def has_active_foreground_work(self) -> bool:
        """Return whether Pi is actively running a foreground tool or context compaction."""
        return self.remote_compacting or self.remote_active_tools > 0

    async def refresh_foreground_work_state(self) -> None:
        """Re-poll `GET /state` while compaction or foreground tools keep `/complete-step` deferred."""
        if (
            not (self.remote_compacting or self.remote_active_tools > 0)
            or self.ipc_endpoint is None
            or self.closed
        ):
            return
        with suppress(OSError, TimeoutError, httpx2.HTTPError, ValueError):
            async with asyncio.timeout(2.0), self.ipc_client() as client:
                response = await client.get("/state")
                if response.status_code == 200 and isinstance(state := response.json(), dict):
                    self._update_cached_ipc_state(state)

    def is_operator_turn_busy(self) -> bool:
        """Return whether Pi is running a workflow turn, manual operator turn, or compaction."""
        return super().is_operator_turn_busy() or self.remote_compacting or not self.remote_idle

    async def latest_operator_input_unix_ms(self) -> int | None:
        """Return the latest human PTY keystroke or Pi TUI editor-text change epoch timestamp (`ms`)."""
        pane_ms = await super().latest_operator_input_unix_ms()
        if (
            not self.closed
            and not self.dormant
            and not self.headless_active
            and self.ipc_endpoint is not None
        ):
            with suppress(OSError, TimeoutError, httpx2.HTTPError, ValueError):
                async with asyncio.timeout(2.0), self.ipc_client() as client:
                    response = await client.get("/state")
                    if response.status_code == 200 and isinstance(state := response.json(), dict):
                        self._update_cached_ipc_state(state)
        editor_ms = self.last_editor_change_unix_ms
        if pane_ms is not None and editor_ms is not None:
            return max(pane_ms, editor_ms)
        return editor_ms if editor_ms is not None else pane_ms

    async def wait_for_operator_turn(self) -> None:
        """Wait for any running manual operator turn or compaction in the interactive Pi pane."""
        await super().wait_for_operator_turn()
        if (
            self.dormant
            or self.headless_active
            or self.ipc_endpoint is None
            or self.pending_settled_seq is not None
        ):
            return
        while not self.closed and self.pending_settled_seq is None:
            try:
                async with asyncio.timeout(3.0), self.ipc_client() as client:
                    response = await client.get("/state")
                    if response.status_code != 200:
                        return
                    state = response.json()
            except (OSError, TimeoutError, httpx2.HTTPError, ValueError):
                return
            if isinstance(state, dict):
                self._update_cached_ipc_state(state)
            if self.remote_idle and not self.remote_compacting:
                return
            await asyncio.sleep(0.25)

    async def wait_for_dispatch_ready(self, agent: dict[str, object]) -> None:
        """Wait for Pi's `ipc.ts` socket and `herdr-agent-state.ts` session report to agree.

        Called at the end of `AgentRuntime.open_runtime()`. Terminal prompt readiness can fire
        slightly before `session_start` extensions bind `ipc.sock` and report `agent_session` to
        the terminal server, so this handshake refreshes `agent` until both channels agree on the
        active `.jsonl` transcript.
        """
        last_error: RuntimeError | None = None
        try:
            async with asyncio.timeout(self.readiness_timeout_seconds):
                current = agent
                while True:
                    try:
                        await self.bind_live_session(current, connect_retries=7)
                        return
                    except RuntimeError as error:
                        last_error = error
                        await asyncio.sleep(0.05)
                        refreshed = await self.get_agent()
                        if refreshed is None:
                            raise
                        current = refreshed
        except TimeoutError as error:
            if last_error is not None:
                raise last_error from error
            raise

    async def send_message(
        self,
        message: str,
        mode: MessageDeliveryMode = "queue",
        *,
        sender: str = "workflow",
    ) -> None:
        """POST `message` (`"queue"` or `"steer"`) to `ipc.ts` and record its settlement sequence.

        Called by `BaseAgent.send_message`. Re-verifies transcript identity via `bind_live_session`
        under `self.message_lock` before dispatching so prompts never land on a switched session.
        """
        if mode not in {"queue", "steer"}:
            raise ValueError(f"Unsupported Pi message delivery mode: {mode!r}")
        if self.dormant and mode == "steer":
            raise RuntimeError("Pi member has no active workflow turn to steer.")
        if mode == "queue":
            self.kicked_in_flight = False
            await self.ensure_turn_ready()
            self.last_prompt_accepted = False
        async with self.message_lock:
            if mode == "steer" and self.pending_settled_seq is None:
                raise RuntimeError("Pi member has no active workflow turn to steer.")
            if self.headless_active:
                if self.headless_process is None or self.headless_process.returncode is not None:
                    raise RuntimeError("Headless Pi process is no longer running.")
                await self.bind_live_session(None)
            else:
                agent = await self.get_agent()
                if agent is None:
                    raise RuntimeError("Start the Pi member before sending a message.")
                await self.bind_live_session(agent)
            async with self.ipc_client() as client:
                response = await client.post("/message", json={"message": message, "mode": mode})
                if response.status_code == 409:
                    raise RuntimeError(response.json()["error"])
                response.raise_for_status()
                self.pending_settled_seq = response.json()["after"]
                if mode == "queue":
                    self.last_prompt_accepted = True

    @property
    def turn_active(self) -> bool:
        """Return whether a Pi turn is currently preparing, in flight, or queued."""
        return (
            self.turn_in_progress or self.pending_settled_seq is not None or self.has_pending_prompt
        )

    async def wait_for_settle(self) -> None:
        """Wait until `ipc.ts` reports that all turns up to `pending_settled_seq` have settled.

        Called by `BaseAgent.wait_for_settle`. `ipc.ts` flushes HTTP response headers immediately
        upon accepting `/settled` (bounded by `readiness_timeout_seconds`) and streams the JSON
        body only when `agent_settled` fires, so long tool calls or benchmarks never time out.
        """
        if self.pending_settled_seq is None:
            if self.kicked_in_flight:
                self.kicked_in_flight = False
                raise RuntimeError("Pi workflow turn terminated by kick_and_respawn.")
            raise RuntimeError("Submit a Pi message before waiting for settle.")
        while (after := self.pending_settled_seq) is not None:
            restart_gate = self.preempt_restart_event
            if restart_gate is not None:
                await restart_gate.wait()
                continue
            try:
                async with self.ipc_client() as client:
                    timeout = httpx2.Timeout(**(client.timeout.as_dict() | {"read": None}))
                    request = client.build_request(
                        "GET", "/settled", params={"after": after}, timeout=timeout
                    )
                    async with asyncio.timeout(self.readiness_timeout_seconds):
                        response = await client.send(request, stream=True)
                    try:
                        response.raise_for_status()
                        await response.aread()
                        result = response.json()
                    finally:
                        await response.aclose()
            except (OSError, httpx2.HTTPError) as error:
                if self.preempt_restart_event is not None:
                    await self.preempt_restart_event.wait()
                    continue
                if self.kicked_in_flight:
                    self.kicked_in_flight = False
                    raise RuntimeError(
                        "Pi workflow turn terminated by kick_and_respawn."
                    ) from error
                raise
            async with self.message_lock:
                if self.kicked_in_flight:
                    self.kicked_in_flight = False
                    self.pending_settled_seq = None
                    raise RuntimeError("Pi workflow turn terminated by kick_and_respawn.")
                if self.pending_settled_seq == after:
                    self.pending_settled_seq = None
                    self.remote_compacting = False
                    self.remote_active_tools = 0
                    self.remote_idle = True
                    if problem := result.get("input_required"):
                        raise RuntimeError(problem)
                    if error := result.get("error"):
                        raise RuntimeError(error)
                    if result["aborted"]:
                        raise RuntimeError("Pi's workflow turn was aborted.")
                    return

    async def interrupt_completed_turn(self) -> None:
        """Settle an idle post-submission Pi turn in place via `POST /complete-step`."""
        if self.ipc_endpoint is None or self.pending_settled_seq is None:
            return
        async with self.ipc_client() as client:
            response = await client.post("/complete-step")
            response.raise_for_status()
            payload = response.json()
        if isinstance(payload, dict):
            self.remote_compacting = bool(payload.get("compacting"))
            raw_tools = payload.get("active_tools")
            if isinstance(raw_tools, int) and not isinstance(raw_tools, bool):
                self.remote_active_tools = max(0, raw_tools)
            else:
                self.remote_active_tools = 0

    async def stop_agent_runtime(self, *, fast: bool = False) -> None:
        """Stop the Pi pane or headless daemon and remove its private IPC socket and token file."""
        try:
            await self.stop_headless_process()
            await super().stop_agent_runtime(fast=fast)
        finally:
            self.cleanup_ipc_endpoint()

    @classmethod
    def has_saved_member(
        cls,
        workflow_directory: Path,
        workgroup_name: str,
        agent_name: str,
    ) -> bool:
        """Return whether this Pi member owns an active, stashed, or archived `.jsonl` conversation."""
        directory = cls.member_file_path(workflow_directory, workgroup_name, agent_name)
        try:
            if not directory.is_dir():
                return False
            for entry in directory.iterdir():
                with suppress(OSError):
                    if (
                        entry.is_file()
                        and entry.suffix == ".jsonl"
                        and (
                            entry.name == "session.jsonl"
                            or entry.name.startswith("scope-")
                            or entry.name.startswith("archive-")
                        )
                    ):
                        return True
        except OSError:
            return False
        return False

    def has_saved_conversation(self) -> bool:
        """Return whether this Pi member currently has an active `session.jsonl` to resume in place."""
        return self.record_file.is_file()

    def record_model_selection(
        self,
        model: object,
        effort: object = None,
        *,
        auto_compact_tokens: int | None = None,
    ) -> None:
        """Update cached Pi compaction threshold alongside the active model selection."""
        prior_selection = self.live_model_selection
        prior_model = prior_selection[0] if prior_selection else None
        prior_compact = self.live_auto_compact_tokens
        cleaned = model.strip() if isinstance(model, str) else ""
        if auto_compact_tokens is not None:
            self.live_auto_compact_tokens = auto_compact_tokens
        elif (
            cleaned
            and not (cleaned.startswith("<") and cleaned.endswith(">"))
            and cleaned != prior_model
        ):
            self.live_auto_compact_tokens = None
        super().record_model_selection(model, effort)
        if (
            self.live_auto_compact_tokens != prior_compact
            and self.live_model_selection == prior_selection
            and self.on_model_selection_changed is not None
        ):
            self.on_model_selection_changed()

    def effective_auto_compact_tokens(self) -> int:
        """Return the live Pi extension's reported compaction threshold, or the configured target."""
        if self.live_auto_compact_tokens is not None:
            return self.live_auto_compact_tokens
        return super().effective_auto_compact_tokens()

    async def on_model_event(self, request: Request) -> Response:
        """Accept a model selection from this member's Pi extension over its private endpoint."""
        try:
            selection = await request.json()
        except (ClientDisconnect, ValueError):
            return Response(status_code=400)
        if not isinstance(selection, dict):
            return Response(status_code=400)
        raw_compact = selection.get("autoCompactTokens")
        compact = (
            raw_compact
            if isinstance(raw_compact, int)
            and not isinstance(raw_compact, bool)
            and raw_compact > 0
            else None
        )
        self.record_model_selection(
            selection.get("model"),
            selection.get("effort"),
            auto_compact_tokens=compact,
        )
        return Response(status_code=204)

    async def is_healthy(self) -> bool:
        """Return whether the Pi pane (or headless RPC daemon) and its `ipc.ts` `/state` are live."""
        if self.dormant:
            return await super().is_healthy()
        self.sync_profile_reload_if_needed()
        if self.config_restart_pending and not self.turn_active:
            return False
        if self.ipc_endpoint is None or not await super().is_healthy():
            return False
        if self.headless_active and (
            self.headless_process is None or self.headless_process.returncode is not None
        ):
            return False
        try:
            async with asyncio.timeout(5), self.ipc_client() as client:
                response = await client.get("/state")
                if response.status_code != 200:
                    return False
                with suppress(ValueError):
                    if isinstance(state := response.json(), dict):
                        self._update_cached_ipc_state(state)
                return True
        except (OSError, TimeoutError, httpx2.HTTPError):
            return False

    def native_session_id(self) -> str | None:
        """Return this member's bound Pi session ID (live or `.jsonl` session header)."""
        if self.session_id is not None:
            return self.session_id
        for path in self.conversation_files():
            try:
                with path.open("r", encoding="utf-8", errors="replace") as handle:
                    for raw_line in handle:
                        stripped = raw_line.strip()
                        if not stripped:
                            continue
                        parsed = json.loads(stripped)
                        if (
                            isinstance(parsed, dict)
                            and parsed.get("type") == "session"
                            and isinstance(sid := parsed.get("id"), str)
                            and sid.strip()
                        ):
                            self.session_id = sid.strip()
                            return self.session_id
                        break
            except (OSError, json.JSONDecodeError):
                continue
        return None

    def conversation_files(self) -> tuple[Path, ...]:
        """Return this member's bound `.jsonl` transcript once materialized."""
        path = self.record_file
        return (path.resolve(),) if path.is_file() else ()

    @property
    def record_file(self) -> Path:
        """Return the `.jsonl` transcript path for this member."""
        return self.session_directory / "session.jsonl"

    # -------------------------------------------------------------------------
    # Private IPC transport, transcript verification, and credential helpers
    # -------------------------------------------------------------------------

    async def bind_live_session(
        self,
        agent: dict[str, object] | None,
        *,
        connect_retries: int = 0,
    ) -> None:
        """Verify that `ipc.ts` (and any attached terminal pane) agree on this member's `.jsonl` file."""
        async with self.ipc_client(connect_retries=connect_retries) as client:
            response = await client.get("/state")
            response.raise_for_status()
            state = response.json()
        record = Path(state["record_file"]).resolve()
        if agent is not None:
            session = agent.get("agent_session")
            if (
                not isinstance(session, dict)
                or session.get("kind") != "path"
                or Path(session["value"]).resolve() != record
            ):
                raise RuntimeError("Pi's terminal and IPC did not report the same transcript.")

        if record != self.record_file.resolve():
            raise RuntimeError(f"Pi is using another member's transcript: {record}")
        if isinstance(live_id := state.get("session_id"), str) and live_id.strip():
            self.session_id = live_id.strip()
        raw_compact = state.get("auto_compact_tokens")
        if isinstance(raw_compact, int) and not isinstance(raw_compact, bool) and raw_compact > 0:
            self.live_auto_compact_tokens = raw_compact
        if isinstance(state, dict):
            self._update_cached_ipc_state(state)

    def create_ipc_endpoint(self) -> "IpcEndpoint":
        """Allocate a `0600` bearer-token file plus a short `0700` Unix socket or loopback port.

        Called by `build_launch_command()` on each start or reconnect. Placing `ipc.sock` inside
        `mkdtemp(prefix="frsi-pi-")` keeps its path well below macOS's 104-byte `sun_path` limit
        regardless of deep project/cache paths, while writing the bearer token to a private file
        keeps secrets out of `argv` (`ps`) and `session.json` on every OS.
        """
        token = secrets.token_urlsafe(32)
        token_file = self.get_agent_file_path(".ipc-token")
        write_private_text(token_file, token)
        endpoint: IpcEndpoint = {"token": token, "token_file": str(token_file)}
        if os.name != "nt":
            socket_dir = mkdtemp(prefix="frsi-pi-")
            socket_path = str(Path(socket_dir) / "ipc.sock")
            if len(os.fsencode(socket_path)) >= 104 and Path("/tmp").is_dir():
                shutil.rmtree(socket_dir, ignore_errors=True)
                socket_dir = mkdtemp(prefix="frsi-pi-", dir="/tmp")
                socket_path = str(Path(socket_dir) / "ipc.sock")
            if len(os.fsencode(socket_path)) < 104:
                endpoint["socket_dir"] = socket_dir
                endpoint["socket_path"] = socket_path
                return endpoint
            shutil.rmtree(socket_dir, ignore_errors=True)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            endpoint["port"] = listener.getsockname()[1]
        return endpoint

    def cleanup_ipc_endpoint(self) -> None:
        """Remove this member's temporary IPC socket directory and `.ipc-token` file."""
        self.remote_compacting = False
        self.remote_active_tools = 0
        self.remote_idle = True
        endpoint, self.ipc_endpoint = self.ipc_endpoint, None
        self.get_agent_file_path(".ipc-token").unlink(missing_ok=True)
        if endpoint is None:
            return
        if socket_path := endpoint.get("socket_path"):
            Path(socket_path).unlink(missing_ok=True)
        if socket_dir := endpoint.get("socket_dir"):
            shutil.rmtree(socket_dir, ignore_errors=True)

    def ipc_client(self, *, connect_retries: int = 0) -> httpx2.AsyncClient:
        """Construct an `httpx2.AsyncClient` authenticated with this member's IPC bearer token."""
        endpoint = self.ipc_endpoint
        if endpoint is None:
            raise RuntimeError("Pi IPC endpoint is not initialized.")
        socket_path = endpoint.get("socket_path")
        transport = httpx2.AsyncHTTPTransport(
            uds=socket_path, retries=connect_retries, trust_env=False
        )
        base_url = "http://pi" if socket_path else f"http://127.0.0.1:{endpoint['port']}"
        return httpx2.AsyncClient(
            base_url=base_url,
            transport=transport,
            trust_env=False,
            headers={"Authorization": f"Bearer {endpoint['token']}"},
        )

    def tool_mcp_args(self) -> list[str]:
        """Return CLI arguments loading `tool_mcp.ts` pointed at the member's `.mcp-url` file."""
        integrations = Path(__file__).resolve().parent
        stage_runtime_asset(integrations / "context_window.ts", "pi")
        extension = stage_runtime_asset(integrations / "tool_mcp.ts", "pi")
        return [
            "--extension",
            str(extension),
            "--forersi-mcp-file",
            str(self.get_agent_file_path(".mcp-url")),
        ]

    @classmethod
    async def check_credentials(
        cls,
        executable: Path,
        *,
        model: str | None,
        environment: dict[str, str],
    ) -> tuple[bool, str | None]:
        """Probe offline whether Pi has valid credentials, returning `(ready, required_provider)`."""
        model = adapt_pi_google_model_provider(model, environment=environment)
        if model is not None:
            _, stdout, stderr = await run_auth_probe(
                [str(executable), "auth", "check", "--model", model, "--no-refresh", "--json"],
                environment={**environment, "PI_OFFLINE": "1"},
            )
            try:
                status = json.loads(stdout)
            except json.JSONDecodeError:
                detail = (stderr or stdout).strip() or f"Pi could not resolve model {model!r}."
                raise SystemExit(f"forersi: {detail}") from None
            if status.get("status") == "ready":
                return True, None
            if (
                status.get("status") == "not_ready"
                and status.get("reason") == "credentials_not_configured"
            ):
                provider = status.get("provider")
                return False, provider if isinstance(provider, str) else None
            # `pi auth check --no-refresh` uses an empty `InMemoryCodingAgentModelsStore` without
            # loading `~/.pi/agent/models-store.json` or `models.json`, returning `invalid_state`
            # for bare multi-provider models and on-disk `provider/model` slugs alike.
            if status.get("status") == "invalid" and status.get("reason") == "invalid_state":
                if "/" in model:
                    provider_prefix, raw_model_id = model.split("/", 1)
                    provider_clean = provider_prefix.strip()
                    base_model = (
                        raw_model_id.rsplit(":", 1)[0] if ":" in raw_model_id else raw_model_id
                    ).strip()
                    if base_model:
                        list_rc, list_out, _ = await run_auth_probe(
                            [str(executable), "--offline", "--list-models", base_model],
                            environment=environment,
                        )
                        if list_rc == 0 and pi_list_models_matches(
                            list_out,
                            base_model=base_model,
                            provider=provider_clean,
                        ):
                            return True, None
                    if provider_clean:
                        _, prov_out, _ = await run_auth_probe(
                            [
                                str(executable),
                                "auth",
                                "check",
                                "--provider",
                                provider_clean,
                                "--no-refresh",
                                "--json",
                            ],
                            environment={**environment, "PI_OFFLINE": "1"},
                        )
                        with suppress(json.JSONDecodeError):
                            prov_status = json.loads(prov_out)
                            if prov_status.get("status") == "ready":
                                return True, None
                            if (
                                prov_status.get("status") == "not_ready"
                                and prov_status.get("reason") == "credentials_not_configured"
                            ):
                                return False, provider_clean
                else:
                    base_model = model.rsplit(":", 1)[0] if ":" in model else model
                    list_rc, list_out, list_err = await run_auth_probe(
                        [str(executable), "--offline", "--list-models", base_model],
                        environment=environment,
                    )
                    if list_rc != 0:
                        detail = (
                            list_err or list_out
                        ).strip() or f"Pi could not resolve model {model!r}."
                        raise SystemExit(f"forersi: {detail}")
                    return pi_list_models_matches(list_out, base_model=base_model), None
            detail = (
                stderr or stdout
            ).strip() or f"Pi credentials for model {model!r} are invalid."
            raise SystemExit(f"forersi: {detail}")

        if has_local_pi_credentials(environment):
            return True, None

        returncode, stdout, stderr = await run_auth_probe(
            [str(executable), "--offline", "--list-models"],
            environment=environment,
        )
        if returncode != 0:
            detail = (stderr or stdout).strip() or "Pi could not list configured models."
            raise SystemExit(f"forersi: {detail}")
        has_models = bool(stdout.strip()) and not stdout.lstrip().startswith("No models available.")
        return has_models, None

    @classmethod
    async def resolve_ephemeral_model(
        cls,
        executable: Path,
        *,
        model: str | None = None,
        timeout_seconds: float | None = None,
        context_scope_root: Path | None = None,
    ) -> str | None:
        """Query offline `pi --mode rpc` `get_state` for the authoritative `provider/id` model.

        Called by `AgentRuntime.run_ephemeral_subagent_with_failover` before launching a
        `--budget`-capped subagent so Pi itself evaluates `settings.json` (`enabledModels`
        wildcards and `defaultProvider`/`defaultModel`), custom `models.json` catalogs, and
        fuzzy `--model` patterns with zero network calls and zero token spend.
        """
        auth_mode, key_entry, session_dir = select_ephemeral_session_api_key(
            "pi",
            (context_scope_root, Path.cwd()),
            shard_seed="resolve_ephemeral_model",
            default_model=model,
        )
        key_overrides = session_key_launch_overrides(
            "pi",
            session_dir,
            entry=key_entry,
            auth_mode=auth_mode,
        )
        environment = apply_harness_profile_environment("pi", extra_overrides=key_overrides)
        clean_model = adapt_pi_google_model_provider(model, environment=environment)
        probe_timeout = (
            min(15.0, max(0.1, timeout_seconds)) if timeout_seconds is not None else 15.0
        )
        command = [
            str(executable),
            "--offline",
            "--mode",
            "rpc",
            "--no-session",
            "--no-tools",
            "--no-mcp",
            "--no-skills",
            "--no-prompt-templates",
            "--no-context-files",
            "--no-extensions",
        ]
        if clean_model is not None:
            command.extend(["--model", clean_model])

        process, job = await spawn_headless_tree(
            command,
            cwd=Path.cwd(),
            env=environment,
            stdin_mode=asyncio.subprocess.PIPE,
            stdout_mode=asyncio.subprocess.PIPE,
            stderr_mode=asyncio.subprocess.DEVNULL,
        )
        try:
            async with asyncio.timeout(probe_timeout):
                if process.stdin is not None:
                    with suppress(BrokenPipeError, ConnectionResetError, OSError):
                        process.stdin.write(b'{"id":"1","type":"get_state"}\n')
                        await process.stdin.drain()
                assert process.stdout is not None
                async for event in iter_ndjson_objects(process.stdout):
                    if event.get("type") != "response" or event.get("command") != "get_state":
                        continue
                    if not event.get("success"):
                        return None
                    data = event.get("data")
                    model_obj = data.get("model") if isinstance(data, dict) else None
                    if not isinstance(model_obj, dict):
                        return None
                    raw_id = model_obj.get("id")
                    raw_provider = model_obj.get("provider")
                    model_id = raw_id.strip() if isinstance(raw_id, str) else ""
                    provider = raw_provider.strip() if isinstance(raw_provider, str) else ""
                    if not model_id or model_id == "unknown":
                        return None
                    if (
                        provider
                        and provider != "unknown"
                        and not model_id.startswith(f"{provider}/")
                    ):
                        return f"{provider}/{model_id}"
                    return model_id
        finally:
            if process.stdin is not None:
                with suppress(OSError):
                    process.stdin.close()
            try:
                await asyncio.shield(terminate_ephemeral_tree(process, job))
                with suppress(BaseException):
                    async with asyncio.timeout(1.0):
                        await process.wait()
                if process.stdin is not None:
                    with suppress(BaseException):
                        async with asyncio.timeout(0.5):
                            await process.stdin.wait_closed()
            finally:
                if job is not None:
                    job.close()
        if clean_model is not None and not any(ch in clean_model for ch in ("*", "?", "[")):
            return clean_model
        return None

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
        max_cost_usd: float | None = None,
        auto_compact_tokens: int = AgentConfig.AUTO_COMPACT_TOKENS,
        context_scope_root: Path | None = None,
    ) -> EphemeralSubagentResult:
        """Execute `pi -p --mode json --no-session --no-approve --no-mcp`."""
        excluded = [
            "ask_question",
            "ask_user",
            "ask_user_question",
            "question",
            "questionnaire",
            "request_user_input",
            "enter_plan_mode",
            "exit_plan_mode",
            "subagent",
        ]
        has_extra_dirs = any(Path(item).exists() for item in extra_directories)
        isolation_flags: list[str] = []
        if read_only:
            isolation_flags.extend(["--no-skills", "--no-prompt-templates", "--no-context-files"])
            tool_flags = ["--tools", "read,grep,find,ls"] if has_extra_dirs else ["--no-tools"]
        else:
            tool_flags = ["--exclude-tools", ",".join(excluded)]
            for skill_dir in dict.fromkeys(
                Path(item).expanduser().resolve()
                for item in skill_directories
                if Path(item).expanduser().is_dir()
            ):
                isolation_flags.extend(["--skill", str(skill_dir)])
        context_extension = stage_runtime_asset(
            Path(__file__).resolve().with_name("context_window.ts"), "pi"
        )
        cmd = [
            str(executable),
            "-p",
            "--mode",
            "json",
            "--no-session",
            "--no-approve",
            "--no-mcp",
            "--no-extensions",
            "--extension",
            str(context_extension),
            "--forersi-auto-compact-tokens",
            str(auto_compact_tokens),
            *isolation_flags,
            *tool_flags,
        ]
        scope_root = (context_scope_root or cwd).expanduser().resolve()
        auth_mode, key_entry, session_dir = select_ephemeral_session_api_key(
            "pi",
            (context_scope_root, cwd, *extra_directories),
            shard_seed=f"{cwd}:{prompt[:256]}",
            default_model=model,
        )
        key_overrides = session_key_launch_overrides(
            "pi",
            session_dir,
            entry=key_entry,
            auth_mode=auth_mode,
        )
        environment = apply_harness_profile_environment(
            "pi",
            extra_overrides={CONTEXT_SCOPE_ROOT_ENV: str(scope_root), **key_overrides},
        )
        effective_model = adapt_pi_google_model_provider(model, environment=environment)
        if effective_model is not None:
            cmd.extend(["--model", effective_model])
        if effort is not None:
            cmd.extend(["--thinking", effort])
        accumulator = PiEphemeralStreamAccumulator(
            fallback_model=effective_model,
            max_cost_usd=max_cost_usd,
            pricing_overrides=load_pricing_overrides(),
        )
        stdout, stderr, code, timed_out = await run_headless_cli(
            cmd,
            cwd=cwd,
            stdin_text=prompt,
            env=environment,
            timeout_seconds=timeout_seconds,
            stop_on_stdout_line=accumulator.observe_line,
        )
        if accumulator.unpriced_model is not None and max_cost_usd is not None:
            raise unpriced_budget_model_error(repr(accumulator.unpriced_model))
        parsed = accumulator.build_result(stdout)
        if parsed.budget_exceeded:
            return parsed
        if timed_out:
            return replace(parsed, timed_out=True)
        if accumulator.last_error or (code != 0 and not parsed.output):
            detail = (
                accumulator.last_error
                or (stderr or stdout).strip()[-1200:]
                or f"exit status {code}"
            )
            raise EphemeralSubagentError(
                f"Ephemeral `pi -p` failed: {detail}",
                partial_result=parsed,
            )
        return parsed


def pi_list_models_matches(
    stdout: str,
    *,
    base_model: str,
    provider: str | None = None,
) -> bool:
    """Return whether `pi --offline --list-models` output lists `base_model` (and `provider` when given)."""
    stripped = stdout.lstrip()
    if not stripped or stripped.startswith(("No models available.", "No models matching ")):
        return False
    if provider is None:
        return True
    provider_lower = provider.strip().lower()
    model_lower = base_model.strip().lower()
    for line in stripped.splitlines():
        parts = line.split()
        if len(parts) < 2 or (parts[0].lower() == "provider" and parts[1].lower() == "model"):
            continue
        if parts[0].lower() == provider_lower and parts[1].lower() == model_lower:
            return True
    return False

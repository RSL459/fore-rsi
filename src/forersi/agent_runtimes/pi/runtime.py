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
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from typing import NotRequired, TypedDict
from uuid import uuid4

import httpx2
from mcp.server.mcpserver.exceptions import ToolError
from starlette.requests import ClientDisconnect, Request
from starlette.responses import Response

from forersi.agent_runtimes.account_profiles import (
    PI_AMBIENT_KEY_ENV_VARS,
    has_local_pi_credentials,
)
from forersi.agent_runtimes.authentication import (
    CANCELLED_SIGN_IN,
    run_auth_probe,
    run_interactive_login,
)
from forersi.agent_runtimes.base_runtime import (
    AgentRuntime,
    MessageDeliveryMode,
)
from forersi.agent_runtimes.ephemeral import (
    DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
    EphemeralSubagentResult,
    run_headless_cli,
    spawn_headless_tree,
    terminate_ephemeral_tree,
)
from forersi.agent_runtimes.installation import find_installed_cli, get_or_install_cli
from forersi.agent_runtimes.pricing import int_field
from forersi.agent_runtimes.tool_mcp import AgentTool, ToolMcpHost
from forersi.config import AgentConfig, ReasoningEffort
from forersi.utils.paths import replace_path, stage_runtime_asset, write_private_text
from forersi.utils.terminal import terminal_executable

__all__ = [
    "PI_AMBIENT_KEY_ENV_VARS",
    "PiAgentRuntime",
    "has_local_pi_credentials",
]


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
        full_filesystem_access: bool = False,
        extra_directories: Sequence[Path] = (),
    ) -> None:
        """Initialize member storage paths and IPC endpoint state."""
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
        self.ipc_endpoint: IpcEndpoint | None = None
        self.pending_settled_seq: int | None = None
        self.session_id: str | None = None
        self.headless_process: asyncio.subprocess.Process | None = None
        self.headless_job = None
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
            pi_agent_directory() / "bin" / ("pi.cmd" if os.name == "nt" else "pi"),
            "https://pi.dev/install.ps1" if os.name == "nt" else "https://pi.dev/install.sh",
        )

    @classmethod
    async def ensure_authenticated(cls, executable: Path, *, model: str | None = None) -> None:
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
        environment = (
            {"PI_CODING_AGENT_DIR": str(pi_agent_directory())}
            if os.environ.get("PI_CODING_AGENT_DIR")
            else {}
        )
        ready, provider = await cls.check_credentials(
            executable, model=model, environment=environment
        )
        if ready:
            return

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
                raise SystemExit(CANCELLED_SIGN_IN)
            if not choice_file.is_file():
                if provider is not None:
                    # Ambient-credential providers print setup instructions via `pi auth login`.
                    await run_interactive_login(
                        [str(executable), "auth", "login", provider],
                        environment=environment,
                    )
                raise SystemExit(CANCELLED_SIGN_IN)
            choice = json.loads(choice_file.read_bytes())

        login_command = [str(executable), "auth", "login", str(choice["provider"])]
        if choice.get("api_key"):
            login_command.append("--api-key")
        if await run_interactive_login(login_command, environment=environment) != 0:
            raise SystemExit(CANCELLED_SIGN_IN)
        ready, _ = await cls.check_credentials(executable, model=model, environment=environment)
        if not ready:
            raise SystemExit(CANCELLED_SIGN_IN)

    @classmethod
    async def can_open_standby(cls, *, model: str | None = None) -> bool:
        """Return non-interactively whether `pi` is installed and has configured credentials."""
        executable = find_installed_cli(
            cls.harness_name,
            pi_agent_directory() / "bin" / ("pi.cmd" if os.name == "nt" else "pi"),
        )
        if executable is None:
            return False
        environment = (
            {"PI_CODING_AGENT_DIR": str(pi_agent_directory())}
            if os.environ.get("PI_CODING_AGENT_DIR")
            else {}
        )
        try:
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
        launch_arguments = [
            "--name",
            self.session_display_name,
            "--exclude-tools",
            "ask_question,ask_user,ask_user_question,question,questionnaire,request_user_input,enter_plan_mode,exit_plan_mode",
            "--extension",
            str(ipc_extension),
            "--forersi-context-window",
            str(self.agent_config.context_window_tokens),
            "--forersi-auto-compact-percent",
            str(self.agent_config.auto_compact_percent),
        ]
        if "socket_path" in endpoint:
            launch_arguments.extend(["--forersi-ipc-socket", endpoint["socket_path"]])
        else:
            launch_arguments.extend(["--forersi-ipc-port", str(endpoint["port"])])
        launch_arguments.extend(["--forersi-ipc-token-file", endpoint["token_file"]])
        if headless:
            launch_arguments.extend(["--mode", "rpc"])
        else:
            # Pi deduplicates extensions by path; reuse the user's installed terminal hook if present.
            hook = pi_agent_directory() / "extensions" / "herdr-agent-state.ts"
            if not hook.is_file():
                hook = terminal_executable().with_name(hook.name)
            launch_arguments.extend(["--extension", str(hook)])

        # Pi's native session picker scans `--session-dir`; isolate each member's directory.
        launch_arguments.extend(
            ["--session-dir", str(self.session_directory), "--session", str(self.record_file)]
        )

        if self.agent_config.model is not None:
            launch_arguments.extend(["--model", self.agent_config.model])
        if self.agent_config.effort is not None:
            launch_arguments.extend(["--thinking", self.agent_config.effort])
        instructions = self.get_agent_file_path(".instructions.md")
        if system_prompt is not None:
            write_private_text(instructions, system_prompt)
        if instructions.is_file():
            launch_arguments.extend(["--append-system-prompt", str(instructions)])
        return [str(executable), *self.tool_mcp_args(), *launch_arguments]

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
        environment = {**os.environ, **self.launch_environment()}
        self.headless_process, self.headless_job = await spawn_headless_tree(
            command,
            cwd=Path.cwd(),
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
            with suppress(Exception):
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

    async def reset_conversation(self) -> bool:
        """Archive the active Pi `session.jsonl` so the next turn opens a clean conversation."""
        async with self.lifecycle, self.message_lock:
            await self.prepare_for_conversation_reset()
            archived = False
            self.session_id = None
            record = self.session_directory / "session.jsonl"
            if record.is_file():
                archive_path = self.session_directory / f"archive-{uuid4().hex}.jsonl"
                await asyncio.to_thread(replace_path, record, archive_path)
                archived = True
            if self.workspace_id is not None and (archived or not self.dormant):
                await self.suspend_to_dormant_pane()
            return archived

    def refresh_agent_config(self) -> None:
        """Rewrite `.instructions.md` when `max_subagents` changes on a live/parked Pi member."""
        instructions = self.get_agent_file_path(".instructions.md")
        if instructions.is_file() and (prompt := self.effective_system_prompt()) is not None:
            write_private_text(instructions, prompt)

    def launch_environment(self) -> dict[str, str]:
        """Expose `PI_CODING_AGENT_DIR` and allow interactive trust prompts only on the entry pane."""
        environment = {"FORERSI_PI_INTERACTIVE_ENTRY": "1" if self.is_entry_pane else "0"}
        if os.environ.get("PI_CODING_AGENT_DIR"):
            environment["PI_CODING_AGENT_DIR"] = str(pi_agent_directory())
        return environment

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

    async def wait_for_settle(self) -> None:
        """Wait until `ipc.ts` reports that all turns up to `pending_settled_seq` have settled.

        Called by `BaseAgent.wait_for_settle`. `ipc.ts` flushes HTTP response headers immediately
        upon accepting `/settled` (bounded by `readiness_timeout_seconds`) and streams the JSON
        body only when `agent_settled` fires, so long tool calls or benchmarks never time out.
        """
        if self.pending_settled_seq is None:
            raise RuntimeError("Submit a Pi message before waiting for settle.")
        async with self.ipc_client() as client:
            timeout = httpx2.Timeout(**(client.timeout.as_dict() | {"read": None}))
            while (after := self.pending_settled_seq) is not None:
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
                async with self.message_lock:
                    if self.pending_settled_seq == after:
                        self.pending_settled_seq = None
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
        if not directory.is_dir():
            return False
        return any(
            entry.is_file()
            and entry.suffix == ".jsonl"
            and (
                entry.name == "session.jsonl"
                or entry.name.startswith("scope-")
                or entry.name.startswith("archive-")
            )
            for entry in directory.iterdir()
        )

    def has_saved_conversation(self) -> bool:
        """Return whether this Pi member currently has an active `session.jsonl` to resume in place."""
        return self.record_file.is_file()

    async def on_model_event(self, request: Request) -> Response:
        """Accept a model selection from this member's Pi extension over its private endpoint."""
        try:
            selection = await request.json()
        except (ClientDisconnect, ValueError):
            return Response(status_code=400)
        if not isinstance(selection, dict):
            return Response(status_code=400)
        self.record_model_selection(selection.get("model"), selection.get("effort"))
        return Response(status_code=204)

    async def is_healthy(self) -> bool:
        """Return whether the Pi pane (or headless RPC daemon) and its `ipc.ts` `/state` are live."""
        if self.dormant:
            return await super().is_healthy()
        if self.ipc_endpoint is None or not await super().is_healthy():
            return False
        if self.headless_active and (
            self.headless_process is None or self.headless_process.returncode is not None
        ):
            return False
        try:
            async with asyncio.timeout(5), self.ipc_client() as client:
                return (await client.get("/state")).status_code == 200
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
        extension = stage_runtime_asset(Path(__file__).resolve().with_name("tool_mcp.ts"), "pi")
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
        """Execute `pi -p --mode json --no-session --no-approve --no-mcp`."""
        _ = (full_filesystem_access, extra_directories)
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
        cmd = [
            str(executable),
            "-p",
            "--mode",
            "json",
            "--no-session",
            "--no-approve",
            "--no-mcp",
            "--no-extensions",
            "--exclude-tools",
            ",".join(excluded),
        ]
        if model is not None:
            cmd.extend(["--model", model])
        if effort is not None:
            cmd.extend(["--thinking", effort])
        cmd.extend(["--", prompt])
        stdout, stderr, code, timed_out = await run_headless_cli(
            cmd, cwd=cwd, stdin_text=None, timeout_seconds=timeout_seconds
        )
        parsed = parse_pi_ephemeral_jsonl(stdout, fallback_model=model)
        if timed_out:
            return replace(parsed, timed_out=True)
        if code != 0 and not parsed.output:
            detail = (stderr or stdout).strip()[-1200:] or f"exit status {code}"
            raise ToolError(f"Ephemeral `pi -p` failed: {detail}")
        return parsed


def parse_pi_ephemeral_jsonl(
    stdout: str,
    *,
    fallback_model: str | None = None,
) -> EphemeralSubagentResult:
    """Extract assistant output text and usage from `pi -p --mode json` stdout."""
    detected_model = fallback_model
    texts: list[str] = []
    inp = 0
    cr = 0
    cw = 0
    out = 0
    cost_sum = 0.0
    saw_json = False
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict):
            continue
        saw_json = True
        msg = record.get("message")
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            if isinstance(msg.get("model"), str) and msg["model"]:
                prov = msg.get("provider")
                detected_model = (
                    f"{prov}/{msg['model']}"
                    if isinstance(prov, str) and prov and "/" not in msg["model"]
                    else str(msg["model"])
                )
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                texts.append(content.strip())
            elif isinstance(content, list):
                chunks = [
                    str(part.get("text") or "").strip()
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                ]
                if any(chunks):
                    texts.append("\n".join(c for c in chunks if c))
            if isinstance(usage := msg.get("usage"), dict):
                inp += max(0, int_field(usage, "input"))
                cr += max(0, int_field(usage, "cacheRead"))
                cw += max(0, int_field(usage, "cacheWrite"))
                out += max(0, int_field(usage, "output"))
                if isinstance(cost_obj := usage.get("cost"), dict) and isinstance(
                    cost_obj.get("total"), (int, float)
                ):
                    cost_sum += max(0.0, float(cost_obj["total"]))

    final_output = texts[-1] if texts else ("" if saw_json else stdout.strip())
    return EphemeralSubagentResult(
        harness="pi",
        model=detected_model,
        output=final_output,
        input_tokens=inp,
        cache_read_tokens=cr,
        cache_write_tokens=cw,
        output_tokens=out,
        provider_cost_usd=cost_sum if cost_sum > 0.0 else None,
    )


class IpcEndpoint(TypedDict):
    """Bearer capability token, private token file, and `0700` Unix socket or loopback port."""

    token: str
    token_file: str
    socket_dir: NotRequired[str]
    socket_path: NotRequired[str]
    port: NotRequired[int]


def pi_agent_directory() -> Path:
    """Return Pi's active profile directory (`$PI_CODING_AGENT_DIR` or `~/.pi/agent`)."""
    if override := os.environ.get("PI_CODING_AGENT_DIR"):
        return Path(override).expanduser().absolute()
    return Path.home() / ".pi" / "agent"

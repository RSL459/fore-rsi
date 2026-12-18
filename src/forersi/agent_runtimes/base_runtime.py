# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Base lifecycle, terminal-pane coordination, and rollback contract for native agent runtimes."""

import asyncio
import json
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import AsyncExitStack, suppress
from pathlib import Path
from typing import ClassVar, Literal, TypedDict
from urllib.parse import quote

from loguru import logger

from forersi.agent_runtimes.ephemeral import (
    DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
    EphemeralSubagentResult,
)
from forersi.agent_runtimes.pane_activation import get_pane_activation_manager
from forersi.agent_runtimes.tool_mcp import (
    AgentTool,
    ToolMcpHost,
    create_tool_mcp,
)
from forersi.config import AgentConfig, ReasoningEffort, WorkflowConfig
from forersi.utils.paths import prune_covered_directories
from forersi.utils.terminal import (
    PaneLocation,
    call_terminal_rpc,
    ensure_terminal_pane,
    report_terminal_metadata,
    run_terminal,
    terminal_executable,
)

type MessageDeliveryMode = Literal["queue", "steer"]

AGENT_STATE_METADATA_KEY = "forersi_state"

__all__ = [
    "AGENT_STATE_METADATA_KEY",
    "AgentRuntime",
    "InboxMessage",
    "MessageDeliveryMode",
    "PromptStartTimeout",
    "member_pane_key",
]


class InboxMessage(TypedDict):
    """Workflow notice with its original sender, including during native delivery."""

    sender: str
    message: str


class PromptStartTimeout(RuntimeError):
    """The caller stopped waiting for a start that the runtime can still acknowledge."""


class AgentRuntime(ABC):
    """Manage one workflow member's native CLI conversation, MCP endpoint, and terminal pane.

    Owned by `BaseAgent` and coordinated during startup/shutdown by `AgentScheduler` and
    `Workgroup`. Construction binds configuration, identity, and an in-memory `MCPServer`
    without spawning processes; `start()` acquires all live execution resources, and `close()`
    releases the pane and tool route while preserving saved conversation transcripts on disk.
    `close()` is final: a closed runtime never starts or reconnects again.
    """

    harness_name: ClassVar[str]
    supports_ephemeral_subagent: ClassVar[bool] = False
    TERMINAL_READY_TIMEOUT_MS: ClassVar[int] = 90_000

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
        """Bind member identity, MCP tool definitions, and storage paths without starting processes.

        Called by `create_agent_runtime` during `BaseAgent` initialization. Initializes independent
        locks for lifecycle transitions (`lifecycle`), serialized prompt dispatch (`message_lock`),
        and ordered sidebar badge updates (`pane_state_lock`).
        """
        self.workgroup_name = workgroup_name
        self.agent_name = agent_name
        self.pane_key = member_pane_key(workgroup_name, agent_name)
        self.terminal_session_name = workflow_directory.name
        # Native session pickers list conversations across workflows; prefix with session and workgroup.
        self.session_display_name = f"{self.terminal_session_name}/{workgroup_name}/{agent_name}"
        self.workflow_directory = workflow_directory
        self.full_filesystem_access = bool(full_filesystem_access)
        self.extra_directories: tuple[Path, ...] = tuple(
            dict.fromkeys(Path(directory).expanduser().resolve() for directory in extra_directories)
        )
        self.terminal_id: str | None = None
        self.agent_config = agent_config
        self.live_model_selection: tuple[str, str | None] | None = None
        self.on_model_selection_changed: Callable[[], None] | None = None
        self.on_auth_required_changed: Callable[[bool], None] | None = None
        self.on_entry_pane_activated: Callable[[], None] | None = None
        self.ephemeral_subagent_count: Callable[[], int] | None = None
        self.tool_mcp_host = tool_mcp_host
        self.tools = tuple(tools)
        self.tool_mcp = create_tool_mcp(self.tools)
        self.harness_directory = self.harness_dir(workflow_directory)
        self.pane_id: str | None = None
        self.workspace_id: str | None = None
        self.is_entry_pane = False
        self.system_prompt_text: str | None = None
        self.message_lock = asyncio.Lock()
        self.pane_state_lock = asyncio.Lock()
        self.lifecycle = asyncio.Lock()
        self.failed_pane_id: str | None = None
        self.failure: str | None = None
        self.queue: deque[str] = deque()
        self.steers: deque[InboxMessage] = deque()
        self.pending_delivery: MessageDeliveryMode | None = None
        self.last_prompt_accepted = True
        self.closed = False
        self.dormant = False
        self.headless_active = False
        self.turn_in_progress = False
        self.awaiting_background_tasks = False
        self.current_pane_state = "ready"
        self.step_completed = False
        self.step_completed_at: float | None = None
        self.last_stream_activity_at = 0.0
        self.last_assistant_activity_at = 0.0
        self.step_completed_event = asyncio.Event()
        self.last_headless_preview_at = 0.0
        self.headless_preview_dirty = False
        self.headless_preview_task: asyncio.Task[None] | None = None
        self.config_restart_pending = False

    # -------------------------------------------------------------------------
    # Core workflow lifecycle (startup, turn dispatch, settlement, teardown)
    # -------------------------------------------------------------------------

    async def start(
        self,
        workspace_id: str,
        *,
        initial_state: str,
        is_entry: bool = False,
        focus_pane: bool | None = None,
        dormant: bool = False,
        system_prompt: str | None = None,
    ) -> None:
        """Open this member's native conversation, launch its pane, and wait until dispatch-ready.

        Called by `AgentScheduler.create_agent` once a role/model slot is granted. Serialized by
        `self.lifecycle`; refuses to run after `close()`.
        """
        async with self.lifecycle:
            if self.closed:
                raise RuntimeError("This runtime was closed and cannot start again.")
            await self.open_runtime(
                workspace_id,
                initial_state=initial_state,
                is_entry=is_entry,
                focus_pane=focus_pane,
                dormant=dormant,
                system_prompt=system_prompt,
            )

    async def open_runtime(
        self,
        workspace_id: str,
        *,
        initial_state: str,
        is_entry: bool,
        focus_pane: bool | None,
        dormant: bool = False,
        system_prompt: str | None,
    ) -> None:
        """Acquire the MCP route, native conversation, and pane while `self.lifecycle` is held.

        Called by `start()` and `reconnect()`. If any stage raises or is cancelled,
        `rollback_failed_start` tears down protocol connections, newly created panes, and
        published MCP routes before re-raising.

        Startup sequence:
            remove_failed_pane
                +-- dormant | (!is_entry & !focus_pane) --> publish MCP + prepare_dormant_identity + mount_dormant_pane
                +-- interactive start                   --> ensure_installed --> publish MCP --> open_conversation()
                                                            --> build_launch_command --> launch_agent_pane (shielded)
                                                            --> [focus_pane / is_entry] focus pane
                                                            --> wait_for_terminal_ready --> wait_for_dispatch_ready
                    (on any BaseException --> rollback_failed_start --> re-raise)
        """
        if self.terminal_id is not None and not self.dormant:
            raise RuntimeError("This runtime already controls a terminal.")
        headless_only = not workspace_id
        self.workspace_id = workspace_id
        self.is_entry_pane = False if headless_only else is_entry
        self.current_pane_state = initial_state
        if system_prompt is not None:
            self.system_prompt_text = system_prompt

        # Step 1: Remove any pane left by an aborted startup and mount standby/non-entry/headless members dormant.
        await self.remove_failed_pane()
        if headless_only or dormant or not self.is_entry_pane:
            try:
                await self.tool_mcp_host.publish(
                    self.tool_mcp,
                    address_file=self.get_agent_file_path(".mcp-url"),
                )
                self.prepare_dormant_identity(system_prompt=self.effective_system_prompt())
                if headless_only:
                    self.pane_id = None
                    self.terminal_id = None
                else:
                    pane = await self.mount_dormant_pane(workspace_id, initial_state=initial_state)
                    self.pane_id, self.terminal_id = pane["pane_id"], pane["terminal_id"]
                    if self.is_entry_pane:
                        await report_terminal_metadata(
                            self.terminal_session_name,
                            "workspace",
                            pane["workspace_id"],
                            {"forersi_entry": pane["terminal_id"]},
                        )
                    get_pane_activation_manager(self.terminal_session_name).register(self)
                self.dormant = True
                self.headless_active = False
                self.failed_pane_id = None
                self.config_restart_pending = False
                return
            except BaseException:
                await self.rollback_failed_start()
                raise

        executable = await self.ensure_installed()

        try:
            # Step 2: Expose this member's MCP tools on loopback and write its `.mcp-url` file.
            await self.tool_mcp_host.publish(
                self.tool_mcp,
                address_file=self.get_agent_file_path(".mcp-url"),
            )

            # Step 3: Initialize or resume the member's native conversation.
            await self.open_conversation()

            # Step 4: Build the replayable CLI command and claim the terminal pane under a
            # cancellation shield so `pane_id` and `terminal_id` are bound atomically.
            command = self.build_launch_command(
                executable, system_prompt=self.effective_system_prompt()
            )
            claim = asyncio.create_task(
                self.launch_agent_pane(workspace_id, command, initial_state, is_entry)
            )
            try:
                pane = await asyncio.shield(claim)
            except asyncio.CancelledError as cancellation:
                try:
                    await claim
                except Exception as error:
                    raise cancellation from error
                raise

            # Step 5: Focus the entry pane before waiting so workspace-trust or hook-review
            # dialogs are immediately visible to the human operator.
            if focus_pane if focus_pane is not None else is_entry:
                rpc_focused = await call_terminal_rpc(
                    self.terminal_session_name,
                    "agent.focus",
                    {"target": pane["terminal_id"]},
                )
                if rpc_focused is None:
                    await run_terminal(
                        ["agent", "focus", pane["terminal_id"]],
                        self.terminal_session_name,
                        capture_output=True,
                    )

            # Step 6: Wait for both the native CLI pane and the workflow input channel.
            agent = await self.wait_for_terminal_ready(pane, is_entry=is_entry)
            await self.wait_for_dispatch_ready(agent)
            self.dormant = False
            self.headless_active = False
            self.failed_pane_id = None
            get_pane_activation_manager(self.terminal_session_name).register(self)
        except BaseException:
            await self.rollback_failed_start()
            raise

    def prepare_dormant_identity(self, *, system_prompt: str | None) -> None:
        """Persist lightweight member ID/instruction files before mounting a zero-PTY dormant pane."""

    async def open_headless_turn(self) -> bool:
        """Start a PTY-less background turn backend if supported by this harness, returning `True`."""
        return False

    async def release_headless_for_pane_attach(self) -> None:
        """Stop any single-writer headless process before attaching an interactive CLI pane."""

    def has_live_pane_process(self) -> bool:
        """Return whether an interactive PTY/CLI process is currently attached to `self.pane_id`."""
        return self.terminal_id is not None and not self.dormant and not self.headless_active

    async def ensure_turn_ready(self) -> None:
        """Wake a dormant member and hold a headless or PTY permit before dispatching a prompt."""
        manager = get_pane_activation_manager(self.terminal_session_name)
        async with self.lifecycle:
            if self.closed:
                raise RuntimeError("This runtime was closed and cannot execute a turn.")
            self.turn_in_progress = True
            try:
                if not self.dormant:
                    if self.headless_active:
                        if not self.is_entry_pane:
                            await manager.acquire_headless_turn_permit(self)
                        return
                    if not self.is_entry_pane and self.has_live_pane_process():
                        await manager.acquire_turn_permit(self)
                    return
                if self.workspace_id is None:
                    raise RuntimeError("Start the runtime before dispatching a workflow turn.")
                if not self.is_entry_pane:
                    await manager.acquire_headless_turn_permit(self)
                    try:
                        if await self.open_headless_turn():
                            self.dormant = False
                            self.headless_active = True
                            if self.workspace_id and manager.is_pane_viewed(self.pane_id):
                                with suppress(Exception):
                                    pane = await self.mount_dormant_pane(
                                        self.workspace_id,
                                        initial_state=self.current_pane_state,
                                    )
                                    self.pane_id, self.terminal_id = (
                                        pane["pane_id"],
                                        pane["terminal_id"],
                                    )
                            return
                    except BaseException:
                        manager.release_turn_permit(self)
                        raise
                    manager.release_turn_permit(self)
                if not self.workspace_id:
                    raise RuntimeError(
                        f"{self.harness_name!r} does not support headless execution without a terminal workspace."
                    )
                if not self.is_entry_pane:
                    await manager.acquire_turn_permit(self)
                try:
                    await self.attach_live_pane_runtime()
                except BaseException:
                    manager.release_turn_permit(self)
                    raise
            except BaseException:
                self.turn_in_progress = False
                raise

    async def attach_live_pane_runtime(self) -> None:
        """Attach the native interactive CLI in place onto `self.pane_key` while holding `lifecycle`."""
        if self.workspace_id is None:
            raise RuntimeError("Workspace identity is missing for pane activation.")
        was_headless = self.headless_active
        if was_headless:
            await self.release_headless_for_pane_attach()
        executable = await self.ensure_installed()
        await self.open_conversation()
        command = self.build_launch_command(
            executable, system_prompt=self.effective_system_prompt()
        )
        promoted_entry = self.is_entry_pane and self.current_pane_state == "paused"
        if promoted_entry:
            self.current_pane_state = "ready"
        pane = await self.launch_agent_pane(
            self.workspace_id,
            command,
            self.current_pane_state,
            self.is_entry_pane,
        )
        self.dormant = False
        self.headless_active = False
        try:
            agent = await self.wait_for_terminal_ready(pane, is_entry=self.is_entry_pane)
            await self.wait_for_dispatch_ready(agent)
        except BaseException:
            if promoted_entry:
                self.current_pane_state = "paused"
            try:
                await self.suspend_to_dormant_pane()
            finally:
                self.dormant = True
            raise
        self.failed_pane_id = None
        if promoted_entry and self.on_entry_pane_activated is not None:
            self.on_entry_pane_activated()
        get_pane_activation_manager(self.terminal_session_name).register(self)

    async def activate_for_viewer(self) -> None:
        """Wake the entry Coordinator CLI on focus, or refresh a background member's transcript pane."""
        if self.closed or self.workspace_id is None or self.has_live_pane_process():
            return
        async with self.lifecycle:
            if self.closed or self.workspace_id is None or self.has_live_pane_process():
                return
            if not self.is_entry_pane:
                pane = await self.mount_dormant_pane(
                    self.workspace_id, initial_state=self.current_pane_state
                )
                self.pane_id, self.terminal_id = pane["pane_id"], pane["terminal_id"]
                get_pane_activation_manager(self.terminal_session_name).register(self)
                return
            await self.attach_live_pane_runtime()

    async def suspend_if_idle(self) -> None:
        """Stop any idle background turn runner and render `self.pane_id` as a zero-PTY transcript view."""
        if (
            self.closed
            or not self.workspace_id
            or self.is_entry_pane
            or self.dormant
            or self.turn_in_progress
            or self.lifecycle.locked()
            or self.message_lock.locked()
        ):
            return
        async with self.lifecycle, self.message_lock:
            if (
                self.closed
                or not self.workspace_id
                or self.is_entry_pane
                or self.dormant
                or self.turn_in_progress
                or self.current_pane_state not in {"sleeping", "paused", "retired", "failed"}
            ):
                return
            await self.suspend_to_dormant_pane()

    async def suspend_to_dormant_pane(self) -> None:
        """Suspend this member in place to zero-PTY dormant mode while holding `lifecycle`."""
        manager = get_pane_activation_manager(self.terminal_session_name)
        try:
            if self.workspace_id:
                if self.headless_active:
                    self.headless_active = False
                    await self.stop_agent_runtime(fast=True)
                    pane = await self.mount_dormant_pane(
                        self.workspace_id, initial_state=self.current_pane_state
                    )
                    self.pane_id, self.terminal_id = pane["pane_id"], pane["terminal_id"]
                    self.dormant = True
                else:
                    pane = await self.mount_dormant_pane(
                        self.workspace_id, initial_state=self.current_pane_state
                    )
                    self.pane_id, self.terminal_id = pane["pane_id"], pane["terminal_id"]
                    self.dormant = True
                    self.headless_active = False
                    await self.stop_agent_runtime(fast=True)
                manager.register(self)
            elif not self.dormant:
                self.headless_active = False
                await self.stop_agent_runtime(fast=True)
                self.dormant = True
        finally:
            manager.release_turn_permit(self)

    async def prepare_for_conversation_reset(self) -> None:
        """Stop any active headless runner or live PTY before rotating member session files."""
        if self.headless_active:
            try:
                self.headless_active = False
                await self.stop_agent_runtime(fast=True)
            finally:
                get_pane_activation_manager(self.terminal_session_name).release_turn_permit(self)
        elif not self.dormant:
            await self.suspend_to_dormant_pane()

        self.pending_delivery = None

    async def reset_conversation(self) -> bool:
        """Archive the active native conversation so the next turn starts from clean zero context."""
        return False

    async def wait_for_operator_turn(self) -> None:
        """Wait for any human-submitted turn to settle before arming the next workflow step.

        Called by `BaseAgent.send_message` prior to mutating `step_tool_calls`. Overridden by
        backends (such as Antigravity) where operator turns share the same runtime process.
        """
        if self.current_pane_state not in {"retired", "failed"}:
            await self.ensure_turn_ready()

    @abstractmethod
    async def send_message(
        self,
        message: str,
        mode: MessageDeliveryMode = "queue",
        *,
        sender: str = "workflow",
    ) -> None:
        """Deliver `message` to the native conversation via `"queue"` or `"steer"` mode.

        Called by `BaseAgent.send_message` after prepending queued workflow notices. Implementations
        must deliver `message` through a private control channel without clobbering any human draft
        in the interactive prompt editor.
        """

    def enqueue_prompt(self, message: str, mode: MessageDeliveryMode, sender: str) -> None:
        """Keep the sender with a buffered steer until the native runtime takes it."""
        if mode == "steer":
            self.steers.append({"sender": sender, "message": message})
        else:
            self.queue.append(message)

    @property
    def has_pending_prompt(self) -> bool:
        """Keep notices with their dispatch until the runtime accepts or releases it."""
        return bool(self.queue) or self.pending_delivery is not None

    @property
    def has_unsettled_steers(self) -> bool:
        """Include instructions in transit until the native handoff succeeds."""
        return bool(self.steers)

    @property
    def has_ready_steers(self) -> bool:
        """Dispatch only unclaimed instructions for an unfinished, healthy step."""
        return (
            self.has_unsettled_steers
            and self.pending_delivery != "steer"
            and not self.step_completed
            and self.failure is None
        )

    def begin_prompt(self, mode: MessageDeliveryMode) -> str:
        """Claim one prompt for native delivery.

        The workflow owns retries of ordinary prompts. Keep a steer at the front
        of its buffer until the runtime acknowledges delivery.
        """
        self.pending_delivery = mode
        return self.queue.popleft() if mode == "queue" else self.steers[0]["message"]

    def accept_prompt(self) -> None:
        """Commit the current handoff without changing ownership of later messages.

        Only a queued prompt carries inbox notices. A steer acknowledges just
        the instruction at the front of the buffer.
        """
        if self.pending_delivery == "steer":
            self.steers.popleft()
        elif self.pending_delivery == "queue":
            self.last_prompt_accepted = True
        self.pending_delivery = None

    def clear_steers(self) -> None:
        """Release all buffered instructions, including any in transit when a session ends."""
        if self.pending_delivery == "steer":
            self.pending_delivery = None
        self.steers.clear()

    def drain_unconsumed_steers(self) -> list[str]:
        """Transfer remaining instructions in order once the first handoff is resolved."""
        if self.pending_delivery == "steer":
            return []
        pending = [notice["message"] for notice in self.steers]
        self.clear_steers()
        return pending

    @abstractmethod
    async def wait_for_settle(self) -> None:
        """Block until the native conversation finishes processing all submitted workflow inputs.

        Called by `BaseAgent.wait_for_settle`. Implementations must raise `RuntimeError` (or a
        backend subclass) if the turn aborts, disconnects, or stalls on an unattended prompt.
        """
        ...

    def reset_step_completion(self) -> None:
        """Clear post-submission turn-completion tracking at the start of a new workflow prompt."""
        self.step_completed = False
        self.step_completed_at = None
        self.last_stream_activity_at = 0.0
        self.last_assistant_activity_at = 0.0
        self.step_completed_event.clear()

    def record_stream_activity(self, *, assistant_output: bool = False) -> None:
        """Record arrival of a live output or tool-progress event from the native CLI runtime."""
        now = time.monotonic()
        self.last_stream_activity_at = now
        if assistant_output:
            self.last_assistant_activity_at = now
        if (
            self.headless_active
            and self.turn_in_progress
            and not self.closed
            and bool(self.workspace_id)
            and get_pane_activation_manager(self.terminal_session_name).is_pane_viewed(self.pane_id)
        ):
            self.headless_preview_dirty = True
            if self.headless_preview_task is None or self.headless_preview_task.done():
                self.headless_preview_task = asyncio.create_task(
                    self.refresh_viewed_headless_pane()
                )

    async def refresh_viewed_headless_pane(self) -> None:
        """Stream coalesced live transcript updates into a viewed headless agent pane (~2.5 Hz)."""
        while self.headless_preview_dirty and not self.closed:
            elapsed = time.monotonic() - self.last_headless_preview_at
            if elapsed < 0.4:
                await asyncio.sleep(0.4 - elapsed)
            if (
                self.closed
                or not self.headless_active
                or not self.turn_in_progress
                or self.workspace_id is None
                or not get_pane_activation_manager(self.terminal_session_name).is_pane_viewed(
                    self.pane_id
                )
            ):
                self.headless_preview_dirty = False
                return
            self.headless_preview_dirty = False
            self.last_headless_preview_at = time.monotonic()
            with suppress(Exception):
                pane = await self.mount_dormant_pane(
                    self.workspace_id,
                    initial_state=self.current_pane_state,
                )
                self.pane_id, self.terminal_id = pane["pane_id"], pane["terminal_id"]

    def notify_step_completed(self) -> None:
        """Mark that all required workflow MCP submissions for the active step have been committed."""
        if not self.step_completed:
            self.step_completed = True
            self.step_completed_at = time.monotonic()
            self.step_completed_event.set()

    def has_active_foreground_work(self) -> bool:
        """Return whether a foreground tool call is still executing inside the native CLI."""
        return False

    def latest_stream_activity(
        self, *, started_wall: float, started_mono: float
    ) -> tuple[float, float]:
        """Return `(latest_any_activity, latest_transcript_or_assistant_activity)` monotonic timestamps."""
        latest_any = self.last_stream_activity_at
        latest_output = self.last_assistant_activity_at
        if latest_any > 0.0:
            return latest_any, latest_output
        with suppress(OSError, RuntimeError, ValueError):
            for path in self.conversation_files():
                mtime = path.stat().st_mtime
                if mtime >= started_wall - 1.0:
                    mapped = started_mono + max(0.0, mtime - started_wall)
                    latest_any = max(latest_any, mapped)
                    if tail_has_closing_assistant_reply(path):
                        latest_output = max(latest_output, mapped)
        return latest_any, latest_output

    async def interrupt_completed_turn(self) -> None:
        """Settle a lingering native turn in place once its workflow step is complete and idle."""

    async def settle_lingering_completed_turn(self) -> None:
        """Interrupt an orphaned native turn in place once post-submission output goes quiescent.

        Normal turns finish naturally on their own (`wait_for_settle` wins first and cancels this
        task). When a backgrounded non-daemon child task keeps a native CLI turn open after the
        required MCP deliverable succeeded, all foreground tool calls finished, and the model's
        closing reply stopped streaming, calls `interrupt_completed_turn()` so the session settles
        cleanly in place without restarting the CLI process.
        """
        started_wall = time.time()
        started_mono = time.monotonic()
        await self.step_completed_event.wait()
        while not self.closed:
            await asyncio.sleep(0.5)
            completed_at = self.step_completed_at
            if not self.step_completed or completed_at is None:
                await self.step_completed_event.wait()
                continue
            if self.has_active_foreground_work():
                continue
            now = time.monotonic()
            latest_any, latest_output = self.latest_stream_activity(
                started_wall=started_wall, started_mono=started_mono
            )
            post_reply_quiescent = latest_output > completed_at + 0.25 and (now - latest_any) >= 4.0
            no_reply_wedged = (now - max(completed_at, latest_any)) >= 30.0
            if post_reply_quiescent or no_reply_wedged:
                logger.info(
                    "{} settling lingering native turn in place after completed step",
                    self.session_display_name,
                )
                with suppress(Exception):
                    await self.interrupt_completed_turn()
                await asyncio.sleep(5.0)

    async def close(self, *, fast: bool = False) -> None:
        """Stop the running agent process and unpublish its MCP route while keeping saved transcripts.

        Called by `BaseAgent.close` during workgroup teardown or session shutdown (`fast=True`).
        Acquires both `self.lifecycle` and `self.message_lock` so no concurrent prompt dispatch or
        `reconnect()` can race teardown, and latches `self.closed` so neither can reopen the
        member afterwards.
        """
        async with self.lifecycle, self.message_lock:
            self.closed = True
            await self.release_runtime(fast=fast)

    @classmethod
    def has_saved_member(
        cls,
        workflow_directory: Path,
        workgroup_name: str,
        agent_name: str,
    ) -> bool:
        """Return whether `cls` owns any active, stashed, or archived conversation for `(workgroup_name, agent_name)`."""
        return False

    @classmethod
    def saved_member_mtime(
        cls,
        workflow_directory: Path,
        workgroup_name: str,
        agent_name: str,
    ) -> float:
        """Return the latest filesystem modification timestamp across this member's harness entries."""
        base = cls.member_file_path(workflow_directory, workgroup_name, agent_name)
        parent = base.parent
        if not parent.is_dir():
            return 0.0
        latest = 0.0
        prefix = base.name
        for entry in parent.iterdir():
            if entry.name == prefix or entry.name.startswith(f"{prefix}."):
                try:
                    latest = max(latest, entry.stat().st_mtime)
                    if entry.is_dir():
                        for child in entry.iterdir():
                            latest = max(latest, child.stat().st_mtime)
                except OSError:
                    continue
        return latest

    def has_saved_conversation(self) -> bool:
        """Return whether this member currently has an active persisted conversation to resume in place."""
        return self.has_saved_member(self.workflow_directory, self.workgroup_name, self.agent_name)

    async def is_healthy(self) -> bool:
        """Return whether this member's terminal pane and control transport are still live."""
        if self.closed:
            return False
        if self.dormant or self.headless_active:
            return self.pane_id is not None or self.workspace_id == ""
        try:
            return await self.get_agent() is not None
        except (OSError, subprocess.CalledProcessError, ValueError):
            return False

    async def reconnect(self, *, initial_state: str) -> bool:
        """Restart a disconnected member runtime in place from a saved conversation or an unaccepted first prompt.

        Called by `BaseAgent` during transient network/process recovery. Teardown and reopen run
        under one `self.lifecycle` acquisition, so a concurrent `close()` either waits for the
        restart and then tears it down, or wins first and makes this call raise. Reopens the
        persisted conversation inside `self.workspace_id` without stealing focus. Returns `True`
        if reconnected, or `False` when there is no safe way to restart.

        Restart flow:
            lifecycle --> closed? raise --> no workspace or retryable prompt/session? return False
                      --> [message_lock] release_runtime(fast=True) --> open_runtime(...) --> True
        """
        async with self.lifecycle:
            if self.closed:
                raise RuntimeError("This runtime was closed and cannot reconnect.")
            if self.workspace_id is None or (
                self.last_prompt_accepted and not self.has_saved_conversation()
            ):
                return False
            was_dormant = self.dormant
            async with self.message_lock:
                await self.release_runtime(fast=True)
            await self.open_runtime(
                self.workspace_id,
                initial_state=initial_state,
                is_entry=self.is_entry_pane,
                focus_pane=False,
                system_prompt=self.system_prompt_text,
                dormant=(not self.is_entry_pane) or was_dormant,
            )
            return True

    @classmethod
    async def can_open_standby(cls, *, model: str | None = None) -> bool:
        """Return non-interactively whether this backend CLI is installed and authenticated."""
        return False

    async def publish_agent_state_to_pane(self, state: str) -> None:
        """Publish `state` to the terminal sidebar badge and schedule idle hibernation if unviewed.

        Called by `BaseAgent.set_state`. Serialized by `self.pane_state_lock` so rapid transitions
        (`running` -> `sleeping` -> `retired`) arrive at the terminal server in exact order.
        """
        async with self.pane_state_lock:
            self.current_pane_state = state
            if state in {"ready", "sleeping", "paused", "retired", "failed"}:
                self.turn_in_progress = False
            if self.pane_id is None:
                return
            try:
                await report_terminal_metadata(
                    self.terminal_session_name,
                    "pane",
                    self.pane_id,
                    {AGENT_STATE_METADATA_KEY: state},
                )
            except (OSError, subprocess.CalledProcessError) as error:
                logger.warning(
                    "Could not publish {} state {} to pane {}: {}",
                    self.agent_name,
                    state,
                    self.pane_id,
                    error,
                )
        if bool(self.workspace_id) and state in {
            "ready",
            "sleeping",
            "paused",
            "retired",
            "failed",
        }:
            if self.is_entry_pane:
                get_pane_activation_manager(self.terminal_session_name).release_turn_permit(self)
            elif state != "ready":
                get_pane_activation_manager(self.terminal_session_name).notify_member_idle(self)

    def native_session_id(self) -> str | None:
        """Return this member's native CLI conversation, thread, or session identifier if bound."""
        return None

    def native_active_subagents(self) -> int:
        """Return the number of native CLI subagents currently running inside this runtime."""
        return 0

    def notify_auth_required(self, required: bool) -> None:
        """Report whether this member's CLI backend currently requires interactive sign-in."""
        if self.on_auth_required_changed is not None:
            self.on_auth_required_changed(required)

    def model_selection(self) -> tuple[str | None, str | None]:
        """Return the native pane's reported model and effort, falling back to launch settings."""
        return self.live_model_selection or (self.agent_config.model, self.agent_config.effort)

    def record_model_selection(self, model: object, effort: object = None) -> None:
        """Publish a changed native selection without modifying the scheduler's allocation."""
        if not isinstance(model, str) or not model.strip():
            return
        reported_effort = effort.strip() if isinstance(effort, str) else ""
        selection = (model.strip(), reported_effort or None)
        if selection != self.live_model_selection:
            self.live_model_selection = selection
            if self.on_model_selection_changed is not None:
                self.on_model_selection_changed()

    def conversation_files(self) -> tuple[Path, ...]:
        """Return resolved on-disk transcript files owned by this member, or `()` if unavailable."""
        return ()

    @classmethod
    async def remove_workflow_storage(cls, workflow_directory: Path) -> None:
        """Delete backend-owned external conversation records registered to `workflow_directory`.

        Called by `WorkflowRunner.delete_workflow_session` before deleting `workflow_directory`
        on `forersi delete`. Backends storing data outside `workflow_directory` override this hook.
        """

    # -------------------------------------------------------------------------
    # Backend adapter hooks implemented or overridden by concrete runtimes
    # -------------------------------------------------------------------------

    @classmethod
    @abstractmethod
    async def ensure_installed(cls) -> Path:
        """Locate the backend's native CLI executable, installing it if missing.

        Called during pre-session setup (`sessions.host`) and inside `open_runtime()`. Returns an
        absolute `Path` to the executable launcher.
        """
        ...

    @classmethod
    @abstractmethod
    async def ensure_authenticated(cls, executable: Path, *, model: str | None = None) -> None:
        """Verify credentials for `executable` (and optional `model`), running interactive login if needed.

        Called by `sessions.host` on the foreground TTY before spawning the detached workflow host.
        Raises `SystemExit` if authentication or required workspace setup is cancelled.
        """
        ...

    async def open_conversation(self) -> None:
        """Prepare a fresh or resumed native conversation before launching the member's pane.

        Called by `open_runtime()` while `self.lifecycle` is held and MCP tools are already
        published. Backends that open conversations directly via CLI flags may leave this as a no-op.
        """

    @abstractmethod
    def build_launch_command(
        self,
        executable: Path,
        *,
        system_prompt: str | None = None,
    ) -> list[str]:
        """Return the replayable argv command line used by the terminal server to run this pane.

        Called by `open_runtime()` after conversation preparation. Because the terminal server replays
        this command if a pane is restarted, arguments must reference stable discovery files rather
        than ephemeral ports.
        """
        ...

    def effective_system_prompt(self, system_prompt: str | None = None) -> str | None:
        """Return `system_prompt` (or `self.system_prompt_text`) with any `max_subagents` policy appended."""
        base = system_prompt if system_prompt is not None else self.system_prompt_text
        if base is not None and "\n\nSubagent policy: " in base:
            base = base.split("\n\nSubagent policy: ", 1)[0]
        elif base is not None and base.startswith("Subagent policy: "):
            base = ""
        limit = self.agent_config.max_subagents
        if limit is None:
            return base or None
        if limit == 0:
            policy = (
                "Subagent policy: Do not invoke native CLI subagents or `delegate_subagent` "
                "(`max_subagents=0`); carry out all research, coding, and verification directly "
                "in this session."
            )
        else:
            policy = (
                f"Subagent policy: Up to `max_subagents={limit}` concurrent subagents are "
                f"available (via native CLI subagents or `delegate_subagent`); decide freely "
                f"when to use them. Keep native CLI subagents on your assigned role model "
                f"(default/`inherit`) unless the task explicitly authorizes another model."
            )
        return f"{base.rstrip()}\n\n{policy}" if base and base.strip() else policy

    def accessible_directories(self) -> tuple[Path, ...]:
        """Return minimal deduplicated resolved directories exposed to the CLI runtime via `--add-dir`."""
        resolved_workflow = self.workflow_directory.resolve()
        candidates = [
            directory
            for directory in (resolved_workflow, *self.extra_directories)
            if directory == resolved_workflow or directory.exists()
        ]
        return prune_covered_directories(candidates)

    def set_extra_directories(self, directories: Sequence[Path]) -> None:
        """Update `extra_directories` and notify `refresh_agent_config()` when effective coverage changes."""
        normalized = prune_covered_directories(directories)
        previous_accessible = self.accessible_directories()
        if normalized != self.extra_directories:
            self.extra_directories = normalized
            if self.accessible_directories() != previous_accessible:
                self.refresh_agent_config()

    def refresh_agent_config(self) -> None:
        """Sync on-disk role/instruction files when `self.agent_config` is updated mid-session."""

    def launch_environment(self) -> Mapping[str, str]:
        """Return extra environment variables persisted on this member's terminal pane.

        Called by `get_pane()` when creating or ensuring the terminal pane.
        """
        return {}

    async def wait_for_dispatch_ready(self, agent: dict[str, object]) -> None:
        """Wait until the backend's private workflow input channel is connected and bound.

        Called at the end of `open_runtime()` after `wait_for_terminal_ready()` confirms the TUI is live.
        """

    async def stop_agent_runtime(self, *, fast: bool = False) -> None:
        """Exit the live CLI in this member's pane without submitting any buffered operator draft.

        Called by `release_runtime()` and `rollback_failed_start()`. During shutdown (`fast=True`),
        bounds the graceful `Ctrl+C` wait to 1.5 seconds and removes the pane immediately if a running
        tool call prevents the CLI from exiting promptly. Backends that own a protocol process or
        private endpoint outside the pane extend this hook to release it.
        """
        agent = await self.get_agent()
        if agent is None:
            return
        await run_terminal(
            ["agent", "send-keys", agent["terminal_id"], "ctrl+c", "ctrl+c"],
            self.terminal_session_name,
            capture_output=True,
        )
        timeout_ms = "1500" if fast else "30000"
        try:
            await run_terminal(
                ["agent", "wait", agent["terminal_id"], "--until-stopped", "--timeout", timeout_ms],
                self.terminal_session_name,
                capture_output=True,
            )
        except subprocess.CalledProcessError:
            if not fast:
                raise
            with suppress(subprocess.CalledProcessError):
                await run_terminal(
                    [
                        "pane",
                        "remove",
                        "--key",
                        self.pane_key,
                        "--terminal-id",
                        agent["terminal_id"],
                    ],
                    self.terminal_session_name,
                    capture_output=True,
                )

    # -------------------------------------------------------------------------
    # Shared MCP stdio bridge, member file paths, pane management, and rollback
    # -------------------------------------------------------------------------

    def tool_stdio_server(self) -> dict[str, object]:
        """Return the `{command, args}` descriptor for the isolated `tool_stdio.py` MCP bridge.

        Consumed by backends (Codex, Claude Code, Antigravity) whose native CLIs speak MCP over
        stdio. Runs Python with `-I -S` and resolves the live HTTP port from `.mcp-url` per request.
        """
        bridge = terminal_executable().with_name("tool_stdio.py")
        return {
            "command": sys.executable,
            "args": ["-I", "-S", str(bridge), str(self.get_agent_file_path(".mcp-url"))],
        }

    @classmethod
    def harness_dir(cls, workflow_directory: Path) -> Path:
        """Return `<workflow>/runtime/harnesses/<harness>` owning this backend's local files."""
        return (
            workflow_directory
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.HARNESSES_DIR_NAME
            / cls.harness_name
        )

    @classmethod
    def member_file_path(
        cls,
        workflow_directory: Path,
        workgroup_name: str,
        agent_name: str,
        suffix: str = "",
    ) -> Path:
        """Return `<workflow>/runtime/harnesses/<harness>/member-<group_hex>-<agent_hex><suffix>`."""
        group = workgroup_name.encode().hex()
        member = agent_name.encode().hex()
        return cls.harness_dir(workflow_directory) / f"member-{group}-{member}{suffix}"

    @classmethod
    def snapshot_portable_storage(cls, workflow_directory: Path) -> None:
        """Snapshot external CLI conversation transcripts into `workflow_directory` for portability."""
        _ = workflow_directory

    @classmethod
    def reconcile_relocated_storage(cls, workflow_directory: Path) -> None:
        """Reconcile or archive host-local native CLI bindings after `workflow_directory` moves."""
        _ = workflow_directory

    def get_agent_file_path(self, suffix: str) -> Path:
        """Return a collision-free path under `self.harness_directory` for `(workgroup, agent)`.

        Hex-encoding both names preserves case distinctions on macOS/Windows filesystems and avoids
        path-separator hazards from arbitrary workgroup or agent identifiers.
        """
        return self.member_file_path(
            self.workflow_directory, self.workgroup_name, self.agent_name, suffix
        )

    async def mount_dormant_pane(
        self,
        workspace_id: str,
        *,
        initial_state: str,
    ) -> PaneLocation:
        """Create or update this member's zero-PTY dormant sidebar pane with its saved transcript."""
        from forersi.agent_runtimes.saved_transcript import (
            format_dormant_member_transcript,
            normalize_transcript_model_label,
            workgroup_order,
        )

        pane_metadata = {
            "forersi_group": self.workgroup_name,
            "forersi_group_order": workgroup_order(self.workgroup_name),
            "forersi_member": self.agent_name,
            AGENT_STATE_METADATA_KEY: initial_state,
        }
        model_name, effort_name = self.model_selection()
        model_label = normalize_transcript_model_label(model_name, effort_name)
        live_headless = (
            self.headless_active and self.turn_in_progress and initial_state == "running"
        )
        rendered = await asyncio.to_thread(
            format_dormant_member_transcript,
            self.workflow_directory,
            self.workgroup_name,
            self.agent_name,
            model_label=model_label,
            live_headless=live_headless,
        )
        pane = await ensure_terminal_pane(
            self.terminal_session_name,
            key=self.pane_key,
            working_directory=Path.cwd(),
            workspace_id=workspace_id,
            label=f"{self.workgroup_name}/{self.agent_name}",
            tokens=pane_metadata,
            dormant=True,
            dormant_text=rendered,
        )
        if pane.get("created"):
            self.failed_pane_id = pane["terminal_id"]
        return pane

    async def launch_agent_pane(
        self,
        workspace_id: str,
        command: Sequence[str],
        initial_state: str,
        is_entry: bool,
    ) -> PaneLocation:
        """Ensure the member's terminal pane and start its CLI process as one shielded unit.

        Called by `open_runtime()` inside `asyncio.shield` so `self.pane_id`, `self.terminal_id`, and
        `self.failed_pane_id` stay synchronized with the terminal server if cancelled mid-flight.
        """
        pane = await self.get_pane(workspace_id, command, initial_state=initial_state)
        await self.start_agent_in_pane(pane, command, is_entry)
        return pane

    async def get_pane(
        self,
        workspace_id: str,
        command: Sequence[str],
        *,
        initial_state: str,
    ) -> PaneLocation:
        """Create or reuse this member's keyed terminal pane and publish its initial sidebar tokens.

        Records `self.failed_pane_id` whenever a brand-new pane is created so
        `rollback_failed_start` can remove an orphaned pane if startup fails before completion.
        """
        from forersi.agent_runtimes.saved_transcript import workgroup_order

        pane_metadata = {
            "forersi_group": self.workgroup_name,
            "forersi_group_order": workgroup_order(self.workgroup_name),
            "forersi_member": self.agent_name,
            AGENT_STATE_METADATA_KEY: initial_state,
        }
        pane = await ensure_terminal_pane(
            self.terminal_session_name,
            key=self.pane_key,
            working_directory=Path.cwd(),
            workspace_id=workspace_id,
            command=command,
            label=f"{self.workgroup_name}/{self.agent_name}",
            tokens=pane_metadata,
            environment=self.launch_environment(),
        )
        if pane.get("created"):
            self.failed_pane_id = pane["terminal_id"]
        return pane

    async def start_agent_in_pane(
        self,
        pane: PaneLocation,
        command: Sequence[str],
        is_entry: bool,
    ) -> None:
        """Spawn `command` inside `pane`, bind `pane_id`/`terminal_id`, and tag workspace entry."""
        target = pane["terminal_id"]
        rpc_started = await call_terminal_rpc(
            self.terminal_session_name,
            "agent.start",
            {
                "name": target,
                "kind": self.harness_name,
                "pane_id": pane["pane_id"],
                "managed_executable": command[0],
                "args": list(command[1:]),
            },
        )
        if rpc_started is None:
            await run_terminal(
                [
                    "agent",
                    "start",
                    target,
                    "--kind",
                    self.harness_name,
                    "--pane",
                    pane["pane_id"],
                    "--managed-executable",
                    command[0],
                    "--no-wait",
                    "--",
                    *command[1:],
                ],
                self.terminal_session_name,
                capture_output=True,
            )
        self.pane_id, self.terminal_id = pane["pane_id"], target
        if is_entry:
            await report_terminal_metadata(
                self.terminal_session_name,
                "workspace",
                pane["workspace_id"],
                {"forersi_entry": target},
            )

    async def wait_for_terminal_ready(
        self,
        pane: PaneLocation,
        *,
        is_entry: bool,
    ) -> dict[str, object]:
        """Wait for the terminal server to confirm the native CLI in `pane` is interactive-ready."""
        target = pane["terminal_id"]
        wait_params: dict[str, object] = {"target": target, "until_ready": True}
        if not is_entry:
            wait_params["timeout_ms"] = self.TERMINAL_READY_TIMEOUT_MS
        rpc_res = await call_terminal_rpc(
            self.terminal_session_name,
            "agent.wait",
            wait_params,
        )
        if rpc_res is not None:
            raw_agent = rpc_res.get("agent")
            agent: dict[str, object] = raw_agent if isinstance(raw_agent, dict) else {}
        else:
            timeout = [] if is_entry else ["--timeout", str(self.TERMINAL_READY_TIMEOUT_MS)]
            result = await run_terminal(
                ["agent", "wait", target, "--until-ready", *timeout],
                self.terminal_session_name,
                capture_output=True,
            )
            parsed_agent = json.loads(result.stdout)["result"]["agent"]
            agent = parsed_agent if isinstance(parsed_agent, dict) else {}
        if (agent.get("terminal_id"), agent.get("name"), agent.get("agent")) != (
            target,
            target,
            self.harness_name,
        ):
            raise RuntimeError(f"{self.harness_name} no longer owns pane {pane['pane_id']}.")
        return agent

    async def get_agent(self) -> dict | None:
        """Return the live terminal agent descriptor in O(1) if `self.terminal_id` owns its pane."""
        if self.terminal_id is None or self.dormant or self.headless_active:
            return None
        try:
            rpc_res = await call_terminal_rpc(
                self.terminal_session_name,
                "agent.get",
                {"target": self.terminal_id},
            )
        except subprocess.CalledProcessError:
            return None
        if rpc_res is not None:
            agent = rpc_res.get("agent")
            if (
                isinstance(agent, dict)
                and agent.get("terminal_id") == self.terminal_id == agent.get("name")
                and agent.get("agent") == self.harness_name
            ):
                return agent
            return None
        try:
            result = await run_terminal(
                ["agent", "get", self.terminal_id],
                self.terminal_session_name,
                capture_output=True,
            )
        except subprocess.CalledProcessError:
            return None
        agent = json.loads(result.stdout)["result"]["agent"]
        if (
            agent["terminal_id"] == self.terminal_id == agent.get("name")
            and agent.get("agent") == self.harness_name
        ):
            return agent
        return None

    async def remove_failed_pane(self) -> None:
        """Remove a newly created terminal pane left behind by an incomplete `open_runtime()` attempt."""
        if self.failed_pane_id is not None:
            rpc_removed = await call_terminal_rpc(
                self.terminal_session_name,
                "pane.remove",
                {"key": self.pane_key, "terminal_id": self.failed_pane_id},
            )
            if rpc_removed is None:
                await run_terminal(
                    [
                        "pane",
                        "remove",
                        "--key",
                        self.pane_key,
                        "--terminal-id",
                        self.failed_pane_id,
                    ],
                    self.terminal_session_name,
                    capture_output=True,
                )
            self.failed_pane_id = None

    async def release_runtime(self, *, fast: bool) -> None:
        """Stop the native CLI, remove its closed pane, and unpublish this member's MCP route."""
        get_pane_activation_manager(self.terminal_session_name).unregister(self)
        target = self.terminal_id
        try:
            await self.remove_failed_pane()
            if not self.dormant:
                await self.stop_agent_runtime(fast=fast)
            if target is not None:
                with suppress(OSError, subprocess.CalledProcessError):
                    rpc_removed = await call_terminal_rpc(
                        self.terminal_session_name,
                        "pane.remove",
                        {"key": self.pane_key, "terminal_id": target},
                    )
                    if rpc_removed is None:
                        await run_terminal(
                            ["pane", "remove", "--key", self.pane_key, "--terminal-id", target],
                            self.terminal_session_name,
                            capture_output=True,
                        )
            self.pane_id = self.terminal_id = None
            self.dormant = False
            self.headless_active = False
            self.config_restart_pending = False
        finally:
            await self.tool_mcp_host.unpublish(self.tool_mcp)

    async def rollback_failed_start(self) -> None:
        """Tear down partial runtime state, failed panes, and MCP routes after `open_runtime` fails.

        Executes cleanup in reverse acquisition order: stops any partially opened agent runtime or
        protocol connection, removes any newly created pane, unpublishes the MCP route, and clears
        `pane_id` / `terminal_id`. The caller re-raises the original startup error; a secondary
        cleanup failure is logged rather than replacing it.
        """
        try:
            async with AsyncExitStack() as rollback:
                rollback.push_async_callback(self.tool_mcp_host.unpublish, self.tool_mcp)
                rollback.push_async_callback(self.remove_failed_pane)
                # A backend protocol connection can already exist even when pane creation fails.
                await self.stop_agent_runtime()
        except Exception as cleanup_error:
            logger.opt(exception=cleanup_error).warning(
                "Could not fully roll back {} after a failed start: {}",
                self.agent_name,
                cleanup_error,
            )
        finally:
            get_pane_activation_manager(self.terminal_session_name).release_turn_permit(self)
            self.pane_id = self.terminal_id = None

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
        """Execute a one-shot headless non-interactive subagent turn without persisting sessions."""
        _ = (
            executable,
            prompt,
            cwd,
            model,
            effort,
            timeout_seconds,
            full_filesystem_access,
            extra_directories,
        )
        raise NotImplementedError(
            f"{cls.harness_name!r} does not expose a headless ephemeral subagent mode."
        )


def tail_has_closing_assistant_reply(path: Path, *, max_bytes: int = 32768) -> bool:
    """Return True when the latest message in JSONL transcript `path` is a tool-free assistant reply."""
    with path.open("rb") as handle:
        size = handle.seek(0, 2)
        offset = max(0, size - max_bytes)
        handle.seek(offset)
        chunk = handle.read().decode("utf-8", errors="ignore")
    lines = chunk.splitlines()
    if offset > 0 and lines:
        lines = lines[1:]
    for raw in reversed(lines):
        raw = raw.strip()
        if not raw:
            continue
        try:
            entry = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        msg = entry.get("message") if isinstance(entry.get("message"), dict) else entry
        role = msg.get("role") or entry.get("type")
        if role in ("user", "toolResult"):
            return False
        if role not in ("assistant", "agent"):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return bool(content.strip())
        if isinstance(content, list):
            if any(
                isinstance(block, dict)
                and block.get("type") in ("tool_use", "toolCall", "server_tool_use")
                for block in content
            ):
                return False
            return any(
                (isinstance(block, str) and block.strip())
                or (isinstance(block, dict) and str(block.get("text") or "").strip())
                for block in content
            )
        return False
    return False


def member_pane_key(workgroup_name: str, agent_name: str) -> str:
    """Return the canonical managed pane key shared across live, dormant, and saved member views."""
    return f"forersi.agent/{quote(workgroup_name, safe='')}/{quote(agent_name, safe='')}"

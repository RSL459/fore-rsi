# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Base agent role class managing step-scoped MCP submissions, turn lifecycles, and peer mail."""

import asyncio
import inspect
import sqlite3
import time
from collections.abc import AsyncGenerator, Callable, Generator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager, suppress
from enum import StrEnum
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, overload

from loguru import logger
from pydantic import BaseModel

from forersi.agent_runtimes import AgentTool, create_agent_runtime
from forersi.agent_runtimes.account_profiles import (
    ISOLATED_PROFILE_HARNESSES,
    SIGNED_OUT_PROFILE_ID,
    activate_account_profile,
    active_account_profile_id,
    list_account_profiles,
    models_match_quota_key,
    record_profile_quota_exhausted,
    select_healthy_backup_profile,
)
from forersi.agent_runtimes.base_runtime import MessageDeliveryMode, PromptStartTimeout
from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.agent_runtimes.turn_attribution import (
    init_turn_senders_ledger,
    record_dispatched_turn_sender,
)
from forersi.config import AgentConfig
from forersi.workflow_runtimes.ephemeral_subagent import delegate_subagent
from forersi.workflow_runtimes.step_tools import (
    ExpectedToolCalls,
    InboxMessage,
    StepModelT,
    StepModelValidator,
    StepToolCalls,
    ToolSubmissionStatus,
    build_step_retry_prompt,
    build_step_submission_tool,
    coalesce_inbox_messages,
    format_bounded_inbox_notes,
    format_direct_speaker_note,
    list_team_members,
    send_team_message,
    step_model_tool_name,
)
from forersi.workflow_runtimes.task_state import normalize_budget_harness_key
from forersi.workflow_runtimes.turn1_briefing import (
    KickDirective,
    build_agent_compaction_note,
    clear_pending_turn1_briefing,
    consume_pending_turn1_briefing,
    has_pending_turn1_briefing,
    observe_agent_prompt_tokens,
    rotate_agent_conversation,
    should_rotate_conversation,
    write_pending_turn1_briefing,
)
from forersi.workflow_runtimes.turn_active_work import TurnActiveWorkTracker
from forersi.workflow_runtimes.turn_errors import (
    INVALID_API_KEY_RE,
    SESSION_AUTH_EXPIRED_RE,
    TRANSIENT_CONTINUATION_PROMPT,
    TURN_RUNTIME_EXCEPTIONS,
    AgentContextOverflowError,
    AgentKickedTurnError,
    AgentNonRetryableTurnError,
    AgentQuotaExhaustedError,
    archive_and_reset_git_workspace,
    classify_turn_error,
    snapshot_git_workspace_patch,
)
from forersi.workflow_runtimes.types import RoleActivityKind
from forersi.workflow_runtimes.working_register import (
    append_working_register_reminder,
    format_operator_intent_context_block,
    format_operator_intent_delta_block,
    read_active_operator_intent_lines,
    read_operator_intent_block_signatures,
    read_operator_intent_snapshot,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.knowledge import SnapshottedKnowledgeBase
    from forersi.workflow_runtimes.knowledge_base import KnowledgeBase
    from forersi.workflow_runtimes.skills import SnapshottedSkill
    from forersi.workflow_runtimes.workgroup import Workgroup

__all__ = [
    "AgentState",
    "BaseAgent",
    "ExpectedToolCalls",
    "InboxMessage",
    "RoleActivityKind",
    "StepToolCalls",
    "TurnActiveWorkTracker",
]


class AgentState(StrEnum):
    """Execution states published by workflow agents to `AgentScheduler` and terminal panes."""

    READY = "ready"
    QUEUED = "queued"
    RUNNING = "running"
    WAITING = "waiting"
    SLEEPING = "sleeping"
    PAUSING = "pausing"
    PAUSED = "paused"
    QUOTA_EXHAUSTED = "quota_exhausted"
    RETIRED = "retired"
    FAILED = "failed"

    @property
    def is_terminal(self) -> bool:
        """Return whether this member is closed (`RETIRED`) or permanently faulted (`FAILED`)."""
        return self in (AgentState.RETIRED, AgentState.FAILED)

    @property
    def is_paused_like(self) -> bool:
        """Return whether this member is suspended in place (`PAUSED` or `QUOTA_EXHAUSTED`)."""
        return self in (AgentState.PAUSED, AgentState.QUOTA_EXHAUSTED)

    @property
    def is_dispatchable_idle(self) -> bool:
        """Return whether this member is resting idle and ready to lease (`READY`/`WAITING`/`SLEEPING`)."""
        return self in (AgentState.READY, AgentState.WAITING, AgentState.SLEEPING)

    @property
    def can_start_queued_turn(self) -> bool:
        """Return whether a queued workflow dispatch transitions this member into `RUNNING`."""
        return self in (
            AgentState.READY,
            AgentState.QUEUED,
            AgentState.WAITING,
            AgentState.SLEEPING,
            AgentState.PAUSED,
            AgentState.QUOTA_EXHAUSTED,
        )


class _TurnWallClockTimeoutError(TimeoutError):
    """Internal marker raised when a turn attempt exceeds its wall-clock `turn_timeout_seconds`."""


class BaseAgent:
    """Base class for workflow agent roles backed by a native CLI runtime (`AgentRuntime`).

    Subclasses set `role_name`, declare typed step schemas in `step_models` (consumed via `ask()`)
    or bind multi-call MCP tools with `register_agent_tool`, assign `self.system_prompt` in
    `__init__`, and drive turns natively through `AgentRuntime`.
    """

    role_name: ClassVar[str]
    activity_kind: ClassVar[RoleActivityKind] = "working"
    operator_chat_owned: ClassVar[bool] = False
    mounts_session_skills: ClassVar[bool] = True
    mounts_session_knowledge_bases: ClassVar[bool] = True
    allows_team_messaging: ClassVar[bool] = True
    turn_timeout_seconds: ClassVar[float | None] = None
    turn_timeout_retry_limit: ClassVar[int] = 1
    step_models: ClassVar[tuple[type[BaseModel], ...]] = ()
    TURN_WAIT_LOG_INTERVAL_SECONDS: ClassVar[float] = 300.0
    INFLIGHT_USAGE_REFRESH_SECONDS: ClassVar[float] = 2.0
    TRANSIENT_TURN_RETRY_LIMIT: ClassVar[int] = 4
    CONTEXT_OVERFLOW_RECOVERY_LIMIT: ClassVar[int] = 2
    MAX_TRANSIENT_BACKOFF_SECONDS: ClassVar[float] = 45.0
    MAX_INBOX_MESSAGES: ClassVar[int] = 16
    MAX_DRAINED_INBOX_BYTES: ClassVar[int] = 8192
    MAX_REANCHOR_NOTE_BYTES: ClassVar[int] = 1024

    def __init__(
        self,
        agent_name: str,
        workgroup: "Workgroup",
        agent_config: AgentConfig,
        *,
        workflow: "BaseWorkflow",
        tools: Sequence[AgentTool] = (),
        step_models: Sequence[type[BaseModel]] = (),
    ) -> None:
        """Construct the agent and register its observed role MCP tools."""
        self.agent_name = agent_name
        self.workgroup = workgroup
        self.base_workflow = workflow
        self.agent_scheduler = workflow.agent_scheduler
        self.workflow_config = workflow.config
        self.specialty: str = agent_config.specialty.strip()
        self._allocated_skill_names: tuple[str, ...] = agent_config.skills
        self._allocated_knowledge_base_names: tuple[str, ...] = agent_config.knowledge_bases
        self.system_prompt: str | None = None
        self.model_verified = False
        self.state = AgentState.READY
        self.active_step_name: str | None = None
        self.last_observed_prompt_tokens: int = 0
        self.peak_prompt_tokens: int = 0
        self.observed_compaction_events: int = 0
        self.last_reanchored_compaction_events: int = 0
        self.observed_call_count: int = 0
        self.observed_conversation_key: str = ""
        self.compaction_detected_since_last_step: bool = False
        self.last_dispatched_compaction_reanchor: bool = False
        self.last_dispatched_handoff: bool = False
        self.delivered_operator_intent_digest: str = ""
        self.last_dispatched_operator_intent_digest: str = ""
        self.delivered_operator_intent_blocks: tuple[str, ...] = ()
        self.last_dispatched_operator_intent_blocks: tuple[str, ...] = ()
        self.last_unexpected_tool_error: str | None = None
        self.inbox: list[InboxMessage] = workgroup.pop_saved_inbox(
            agent_name,
            role_prefix=self.role_name.lower(),
            extra_reserved_names=workflow.saved_workgroup_member_names(workgroup.workgroup_name),
        )
        self.last_dispatched_inbox: list[InboxMessage] = []
        self.step_tool_calls: StepToolCalls | None = None
        self.foreground_turn_lock = asyncio.Lock()
        self.preempt_lock = asyncio.Lock()
        self.turn_attempt_generation: int = 0
        self.pending_kick: tuple[int, KickDirective] | None = None
        self._last_attempt_dispatched: bool = False
        self.post_submission_quota_error: AgentQuotaExhaustedError | None = None
        self.registered_step_models: dict[type[BaseModel], str] = {}
        self.active_step_validators: dict[type[BaseModel], StepModelValidator[Any]] = {}
        self.active_step_result: BaseModel | None = None
        self.active_turn_work: TurnActiveWorkTracker | None = None
        self.turn_recorded_intervention: bool = False
        self.temporary_bound_node_ids: tuple[str, ...] = ()
        self.accumulated_turn_seconds: float = 0.0
        self.subagent_condition = asyncio.Condition()
        self.active_ephemeral_subagents = 0
        bound_tools = list(tools)
        for model_cls in dict.fromkeys((*self.step_models, *step_models)):
            t_name = step_model_tool_name(model_cls)
            self.registered_step_models[model_cls] = t_name
            if not any(existing.__name__ == t_name for existing in bound_tools):
                bound_tools.append(build_step_submission_tool(self, model_cls))
        if self.allows_team_messaging:
            if not any(tool.__name__ == list_team_members.__name__ for tool in bound_tools):
                bound_tools.append(register_agent_tool(list_team_members, caller=self))
            if not any(tool.__name__ == send_team_message.__name__ for tool in bound_tools):
                bound_tools.append(register_agent_tool(send_team_message, caller=self))
        if not any(tool.__name__ == delegate_subagent.__name__ for tool in bound_tools):
            bound_tools.append(register_agent_tool(delegate_subagent, caller=self))
        self.core_tools: tuple[AgentTool, ...] = tuple(bound_tools)
        self.core_observed_tools: tuple[AgentTool, ...] = tuple(
            self.observe_tool_submission(tool) for tool in self.core_tools
        )
        self.extra_tool_names: frozenset[str] = frozenset()
        self.extra_tool_fingerprints: tuple[tuple[str, str, str], ...] = ()
        self.pending_tool_refresh = False
        self.agent_runtime = create_agent_runtime(
            agent_config,
            workflow_directory=workflow.session_directory,
            workgroup_name=workgroup.workgroup_name,
            agent_name=agent_name,
            tool_mcp_host=workflow.tool_mcp_host,
            tools=self.core_observed_tools,
            extra_directories=self.extra_accessible_directories(),
            agent_working_directory=workflow.agent_working_directory,
            context_scope_root=workflow.context_scope_root,
        )
        self.agent_runtime.operator_chat_owned = self.operator_chat_owned
        self.agent_runtime.skill_directories = self.mounted_skill_directories()
        self.agent_runtime.bind_terminal_scope(
            terminal_session_name=workflow.terminal_session_name,
            inner_session_name=workflow.subworkflow_pane_prefix,
        )
        self.sync_extra_role_tools(workflow.extra_role_tools(self), initial=True)
        self.agent_runtime.on_model_selection_changed = workflow.publish_agent_states
        self.agent_runtime.on_auth_required_changed = lambda required: (
            workflow.set_harness_auth_required(self.agent_runtime.harness_name, required)
        )
        self.on_entry_activated: Callable[[], None] | None = None
        self.agent_runtime.on_entry_pane_activated = self.promote_paused_entry_state
        self.agent_runtime.ephemeral_subagent_count = lambda: self.active_ephemeral_subagents
        if not workflow.storage_abandoned:
            init_turn_senders_ledger(
                workflow.session_directory,
                entry_member=(
                    (workgroup.workgroup_name, self.agent_name)
                    if self.agent_runtime.operator_chat_owned
                    else None
                ),
            )

    # ------------------------------------------------------------------
    # Read-only role queries, state properties, and inbox snapshots
    # ------------------------------------------------------------------

    def has_inflight_external_wait(self) -> bool:
        """Return whether this member is waiting at zero tokens on live external or downstream work."""
        return False

    @property
    def idle_state(self) -> AgentState:
        """Return post-turn resting state (`READY` for Coordinator/entry, `WAITING` on in-flight wait, else `SLEEPING`)."""
        if self.role_name == "Coordinator" or self.agent_runtime.is_entry_pane:
            return AgentState.READY
        if self.has_inflight_external_wait():
            return AgentState.WAITING
        return AgentState.SLEEPING

    @property
    def active_step_calls(self) -> StepToolCalls | None:
        """Return the unsettled `StepToolCalls` tracker for the current turn, or `None`."""
        calls = self.step_tool_calls
        return calls if calls is not None and calls.outcome is None else None

    def get_full_name(self) -> str:
        """Return the agent's workgroup-qualified address (`workgroup_name/agent_name`)."""
        return f"{self.workgroup.workgroup_name}/{self.agent_name}"

    @staticmethod
    def sender_label(sender: "BaseAgent | str | None") -> str:
        """Use the same address for immediately queued and deferred notices."""
        if isinstance(sender, BaseAgent):
            return sender.get_full_name()
        return sender if sender is not None else "workflow"

    def extra_accessible_directories(self) -> tuple[Path, ...]:
        """Return additional host directories this role may read/write outside `session_directory`."""
        return self.base_workflow.workflow_accessible_directories()

    def mounted_skills(self) -> tuple["SnapshottedSkill", ...]:
        """Return session skills mounted onto this member (empty when `mounts_session_skills` is `False`)."""
        if not self.mounts_session_skills:
            return ()
        all_skills = self.base_workflow.session_skills
        if not all_skills:
            return ()
        requested = (
            self.agent_runtime.agent_config.skills
            if hasattr(self, "agent_runtime")
            else self._allocated_skill_names
        )
        if not requested:
            return all_skills
        requested_set = set(requested)
        return tuple(
            skill
            for skill in all_skills
            if skill.slug in requested_set or skill.name in requested_set
        )

    def mounted_skill_directories(self) -> tuple[Path, ...]:
        """Return physical `<session>/runtime/skills/skills/<slug>` directories mounted onto this member."""
        return tuple(skill.directory for skill in self.mounted_skills())

    def mounted_knowledge_bases(self) -> tuple["SnapshottedKnowledgeBase", ...]:
        """Return session knowledge packages mounted onto this member (empty when `mounts_session_knowledge_bases` is `False`)."""
        if not self.mounts_session_knowledge_bases:
            return ()
        all_kbs = self.base_workflow.session_knowledge_bases
        if not all_kbs:
            return ()
        requested = (
            self.agent_runtime.agent_config.knowledge_bases
            if hasattr(self, "agent_runtime")
            else self._allocated_knowledge_base_names
        )
        if not requested:
            return all_kbs
        requested_exact = set(requested)
        requested_lower = {item.lower() for item in requested}
        return tuple(
            kb
            for kb in all_kbs
            if kb.slug in requested_exact
            or kb.name in requested_exact
            or kb.slug.lower() in requested_lower
            or kb.name.lower() in requested_lower
        )

    def mounted_knowledge_base_directories(self) -> tuple[Path, ...]:
        """Return physical `<session>/runtime/knowledge/<slug>` directories mounted onto this member."""
        return tuple(kb.directory for kb in self.mounted_knowledge_bases())

    def seat_knowledge_base(self, base_kb: "KnowledgeBase") -> "KnowledgeBase":
        """Return a `KnowledgeBase` view scoped to this member's allocated `knowledge_bases` plus `<session>/knowledge_base/`."""
        from forersi.workflow_runtimes.knowledge_base import KnowledgeBase

        if not self.mounts_session_knowledge_bases:
            return KnowledgeBase(base_kb.session_directory, builtin_roots=())
        requested = (
            self.agent_runtime.agent_config.knowledge_bases
            if hasattr(self, "agent_runtime")
            else self._allocated_knowledge_base_names
        )
        if not requested:
            return base_kb
        snap_root = self.base_workflow.session_knowledge_bases_root.resolve()
        overlay_roots = tuple(
            root for root in base_kb.builtin_roots if root.resolve().parent != snap_root
        )
        return KnowledgeBase(
            base_kb.session_directory,
            builtin_roots=(*overlay_roots, *self.mounted_knowledge_base_directories()),
        )

    def seat_prompt_knowledge_context(self, base_kb: "KnowledgeBase") -> dict[str, Any]:
        """Build per-seat `knowledge_base` and `mounted_knowledge_bases` prompt variables."""
        mounted_kbs = self.mounted_knowledge_bases()
        scoped_kb = self.seat_knowledge_base(base_kb)
        out: dict[str, Any] = {
            "knowledge_base": scoped_kb,
            "mounted_knowledge_bases": mounted_kbs,
        }
        requested = (
            self.agent_runtime.agent_config.knowledge_bases
            if hasattr(self, "agent_runtime")
            else self._allocated_knowledge_base_names
        )
        if not self.mounts_session_knowledge_bases or requested:
            inf_dir = next(
                (
                    kb.directory
                    for kb in mounted_kbs
                    if kb.slug == "task-inference" or kb.name == "task-inference"
                ),
                None,
            )
            out["inference_kb_dir"] = inf_dir
        return out

    def active_subagent_count(self) -> int:
        """Return total live ephemeral + native CLI subagents running under this member."""
        return self.active_ephemeral_subagents + self.agent_runtime.native_active_subagents()

    def effective_max_subagents(self) -> int:
        """Return this member's configured `max_subagents` ceiling (default `DEFAULT_MAX_SUBAGENTS`)."""
        limit = self.agent_runtime.agent_config.max_subagents
        return limit if limit is not None else AgentConfig.DEFAULT_MAX_SUBAGENTS

    def participates_in_node_active_work(self) -> bool:
        """Return whether turns on this role may bind or block exploration-node active work."""
        return True

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Return exploration ID(s) owning tokens consumed in the current turn, or `()` for session overhead."""
        return ()

    def active_work_node_ids(self) -> tuple[str, ...]:
        """Return exploration ID(s) actively worked on at this instant of the turn."""
        return self.active_usage_node_ids()

    def resolved_active_work_node_ids(self) -> Sequence[str]:
        """Return active work node IDs including any temporary companion-challenge binding."""
        return self.active_work_node_ids() or self.temporary_bound_node_ids

    @property
    def reanchor_due(self) -> bool:
        """Return `True` when a new compaction or pending `Turn1Briefing` requires full principle & `operator_intent.md` re-anchoring."""
        return (
            self.observed_compaction_events > self.last_reanchored_compaction_events
            or self.compaction_detected_since_last_step
            or has_pending_turn1_briefing(self)
        )

    def compaction_reanchor_paths(self) -> tuple[Path, ...]:
        """Return workflow reference files this role may re-read after compaction or rotation.

        Excludes `shared/operator_intent.md` because active task requirements are already
        inlined directly into the post-compaction or Turn-1 prompt. Blind `Checker` roles
        always return `()` so derived briefs or author state cards never leak into fresh
        zero-poisoning verification passes.
        """
        if self.role_name == "Checker":
            return ()
        inlined_intent = (
            self.resolve_operator_intent_session_dir() / "shared" / "operator_intent.md"
        ).resolve()
        return tuple(
            path
            for path in self.base_workflow.compaction_reanchor_paths(self)
            if path.is_file() and path.resolve() != inlined_intent
        )

    def handoff_state_lines(self) -> tuple[str, ...]:
        """Return optional live role state bullets included in this agent's rotation handoff card."""
        return ()

    def resolve_operator_intent_session_dir(self) -> Path:
        """Resolve the authoritative session directory owning `shared/operator_intent.md` for this role."""
        target_fn = getattr(self.base_workflow, "resolve_target_session_dir", None)
        if callable(target_fn):
            with suppress(OSError, ValueError, RuntimeError):
                candidate = target_fn()
                if isinstance(candidate, Path) and candidate.is_dir():
                    return candidate.resolve()
        return self.base_workflow.session_directory.expanduser().resolve()

    def compose_operator_intent_and_reanchor(
        self,
        message: str,
        *,
        pending_handoff: str | None,
        reanchor_triggered: bool,
        intent_context_block: str,
    ) -> str:
        """Assemble `message` with key-moment `operator_intent.md` and Turn-1/compaction framing."""
        composed = message
        if intent_context_block and intent_context_block not in composed:
            composed = f"{intent_context_block}\n\n{composed}"
        if pending_handoff:
            composed = f"{pending_handoff}\n\n{composed}"
        elif reanchor_triggered:
            reanchor_note = build_agent_compaction_note(
                self, max_bytes=self.MAX_REANCHOR_NOTE_BYTES
            ).strip()
            if reanchor_note:
                composed = f"{reanchor_note}\n\n{composed}"
            if not self.agent_runtime.operator_chat_owned and self.role_name not in (
                "Coordinator",
                "Checker",
                "Watchdog",
            ):
                composed = append_working_register_reminder(
                    composed,
                    self.base_workflow.session_directory,
                    active_step=self.active_step_name,
                    active_member=self.get_full_name(),
                    compaction_events=self.observed_compaction_events,
                    compaction_reanchor_due=True,
                )
        return composed

    def pending_inbox(self) -> list[InboxMessage]:
        """Snapshot unread messages without taking ownership from an active dispatch."""
        pending = [] if self.agent_runtime.last_prompt_accepted else self.last_dispatched_inbox
        steers: list[InboxMessage] = [
            {"sender": str(entry["sender"]), "message": str(entry["message"])}
            for entry in self.agent_runtime.steers
        ]
        return coalesce_inbox_messages(
            [*pending, *steers, *self.inbox],
            max_messages=self.MAX_INBOX_MESSAGES,
        )

    def require_tool_submission(self, tool_name: str, *, allow_multiple: bool = False) -> None:
        """Guard a role MCP tool so it succeeds only during the step that requested it."""
        from mcp.server.mcpserver.exceptions import ToolError

        calls = self.active_step_calls
        if calls is None or tool_name not in calls.expected.tools:
            raise ToolError(f"The current step is not requesting {tool_name}.")
        if not allow_multiple and (tool_name in calls.successful_tools or calls.is_step_complete()):
            raise ToolError("The submission for this step has already been accepted.")

    # ------------------------------------------------------------------
    # Core workflow turn execution and step-tool submission loop
    # ------------------------------------------------------------------

    @overload
    async def ask(
        self,
        prompt: str,
        response_model: type[StepModelT],
        *,
        step: str | None = None,
        validate: StepModelValidator[StepModelT] | None = None,
        max_attempts: int | None = None,
        retry_prompt: str | None = None,
        turn_timeout_seconds: float | None = None,
        allow_incomplete: Literal[False] = False,
    ) -> StepModelT:
        """Overload returning a non-optional `StepModelT` when `allow_incomplete` is `False`."""

    @overload
    async def ask(
        self,
        prompt: str,
        response_model: type[StepModelT],
        *,
        step: str | None = None,
        validate: StepModelValidator[StepModelT] | None = None,
        max_attempts: int | None = None,
        retry_prompt: str | None = None,
        turn_timeout_seconds: float | None = None,
        allow_incomplete: Literal[True],
    ) -> StepModelT | None:
        """Overload returning `StepModelT | None` when `allow_incomplete` is `True`."""

    async def ask(
        self,
        prompt: str,
        response_model: type[StepModelT],
        *,
        step: str | None = None,
        validate: StepModelValidator[StepModelT] | None = None,
        max_attempts: int | None = None,
        retry_prompt: str | None = None,
        turn_timeout_seconds: float | None = None,
        allow_incomplete: bool = False,
    ) -> StepModelT | None:
        """Request and return a validated `response_model` instance submitted through its MCP tool."""
        tool_name = self.registered_step_models.get(response_model)
        if tool_name is None:
            raise ValueError(
                f"Declare `{response_model.__name__}` in `{type(self).__name__}.step_models` before calling `ask()`."
            )
        expected = ExpectedToolCalls(
            step=step or tool_name,
            tools=frozenset({tool_name}),
        )
        self.active_step_result = None
        if validate is not None:
            self.active_step_validators[response_model] = validate
        try:
            submitted = await self.request_submission(
                prompt,
                expected,
                max_attempts=max_attempts,
                retry_prompt=retry_prompt,
                turn_timeout_seconds=turn_timeout_seconds,
            )
            result = self.active_step_result
            if submitted and isinstance(result, response_model):
                return result
            if allow_incomplete:
                return None
            raise RuntimeError(f"{self.agent_name} failed to complete `{tool_name}`.")
        finally:
            self.active_step_validators.pop(response_model, None)
            self.active_step_result = None

    async def request_submission(
        self,
        prompt: str,
        expected: ExpectedToolCalls,
        *,
        max_attempts: int | None = None,
        retry_prompt: str | None = None,
        is_step_complete: Callable[[], bool] | None = None,
        turn_timeout_seconds: float | None = None,
    ) -> bool:
        """Dispatch `prompt` and wait until `expected` MCP tool calls succeed or attempts run out.

        Called by role methods (`propose_direction`, `explore_item`, `run_experiments`, etc.).
        Pass `retry_prompt` when a missing report must be collected without repeating side effects.

        Step submission & fault-recovery loop:
            attempt = 1 .. min(workflow.max_attempts, max_attempts)
                --> send_message(prompt, expected_tool_calls=expected) --> wait_for_settle()
                    +-- quota / auth exhausted     --> mark `PAUSED`, raise `AgentQuotaExhaustedError`
                    +-- transient network / stream --> if tool already submitted, accept immediately;
                    |                                  else mark step `interrupted` (preserving `attempt_number`),
                    |                                  backoff + `reconnect()` up to `TRANSIENT_TURN_RETRY_LIMIT`
                    +-- settled normally           --> check `tool_submission_status()`
                        +-- "submitted"            --> return True
                        +-- "not_submitted"        --> switch to `retry_prompt` (if given) --> next attempt
                        +-- "exceed_limit_try"     --> return False
        """
        limit = self.workflow_config.max_attempts
        if max_attempts is not None:
            limit = min(limit, max_attempts)
        if limit <= 0:
            return False

        async with self.foreground_turn_lock:
            return await self.execute_locked_submission(
                prompt,
                expected,
                limit=limit,
                retry_prompt=retry_prompt,
                is_step_complete=is_step_complete,
                turn_timeout_seconds=turn_timeout_seconds,
            )

    async def execute_locked_submission(
        self,
        prompt: str,
        expected: ExpectedToolCalls,
        *,
        limit: int,
        retry_prompt: str | None = None,
        is_step_complete: Callable[[], bool] | None = None,
        turn_timeout_seconds: float | None = None,
    ) -> bool:
        """Run one serialized `request_submission` attempt loop while holding `foreground_turn_lock`."""
        if self.step_tool_calls is not None and self.step_tool_calls.outcome is not None:
            self.step_tool_calls = None

        started = time.monotonic()
        active_prompt = prompt
        settled_prompt_after_turn = prompt
        prompt_accepted = False
        transient_failures = 0
        sent_this_attempt = False
        overflow_recoveries = 0
        dispatched_inbox_for_overflow: list[InboxMessage] = []
        status: ToolSubmissionStatus = "not_submitted"
        self.active_step_name = expected.step
        self.turn_attempt_generation += 1
        active_generation = self.turn_attempt_generation
        self.base_workflow.publish_agent_states()
        try:
            with self.track_step_active_work():
                turn_started_epoch = time.time()
                turn_profile: str | None = None
                while status == "not_submitted":
                    attempt_started = time.monotonic()
                    try:
                        (
                            sent_this_attempt,
                            turn_started_epoch,
                            turn_profile,
                        ) = await self.run_single_turn_attempt(
                            active_prompt,
                            active_generation=active_generation,
                            sent_this_attempt=sent_this_attempt,
                            turn_started_epoch=turn_started_epoch,
                            turn_profile=turn_profile,
                            dispatched_inbox_for_overflow=dispatched_inbox_for_overflow,
                            expected_tool_calls=expected,
                            completion_check=is_step_complete,
                            turn_timeout_seconds=turn_timeout_seconds,
                        )
                        prompt_accepted = True
                    except AgentKickedTurnError:
                        if self.state == AgentState.RUNNING:
                            await self.set_state(self.idle_state)
                        raise
                    except TURN_RUNTIME_EXCEPTIONS as error:
                        sent_this_attempt = sent_this_attempt or self._last_attempt_dispatched
                        await self.raise_if_turn_kicked(active_generation, cause=error)
                        (
                            already_completed,
                            transient_failures,
                            overflow_recoveries,
                            sent_this_attempt,
                            prompt_accepted,
                            active_prompt,
                            settled_prompt_after_turn,
                        ) = await self.handle_submission_turn_error(
                            error,
                            initial_prompt=prompt,
                            active_prompt=active_prompt,
                            settled_prompt_after_turn=settled_prompt_after_turn,
                            expected=expected,
                            is_step_complete=is_step_complete,
                            sent_this_attempt=sent_this_attempt,
                            prompt_accepted=prompt_accepted,
                            transient_failures=transient_failures,
                            overflow_recoveries=overflow_recoveries,
                            dispatched_inbox_for_overflow=dispatched_inbox_for_overflow,
                        )
                        if already_completed:
                            return True
                        continue

                    transient_failures = 0
                    sent_this_attempt = False
                    status = self.tool_submission_status(max_attempts=limit)
                    self.log_step_attempt(
                        expected,
                        status=status,
                        limit=limit,
                        attempt_elapsed=time.monotonic() - attempt_started,
                        total_elapsed=time.monotonic() - started,
                    )
                    if status == "not_submitted":
                        # Never re-send the full initial `prompt` into a conversation that already settled it.
                        next_prompt = (
                            retry_prompt
                            if retry_prompt is not None
                            else build_step_retry_prompt(expected, self.step_tool_calls)
                        )
                        settled_prompt_after_turn = next_prompt
                        prompt_accepted = False
                        active_prompt = next_prompt
                return status == "submitted"
        finally:
            self.finalize_foreground_turn(expected.step, active_generation, expected=expected)

    async def handle_submission_turn_error(
        self,
        error: BaseException,
        *,
        initial_prompt: str,
        active_prompt: str,
        settled_prompt_after_turn: str,
        expected: ExpectedToolCalls,
        is_step_complete: Callable[[], bool] | None,
        sent_this_attempt: bool,
        prompt_accepted: bool,
        transient_failures: int,
        overflow_recoveries: int,
        dispatched_inbox_for_overflow: list[InboxMessage],
    ) -> tuple[bool, int, int, bool, bool, str, str]:
        """Recover from a runtime error during `execute_locked_submission` and return next loop state."""
        calls = self.step_tool_calls
        if (
            sent_this_attempt
            and calls is not None
            and calls.outcome is None
            and calls.expected is expected
            and (calls.is_step_complete() or (is_step_complete is not None and is_step_complete()))
        ):
            calls.outcome = "submitted"
            self.model_verified = True
            if self.last_dispatched_operator_intent_digest:
                self.delivered_operator_intent_digest = self.last_dispatched_operator_intent_digest
                self.last_dispatched_operator_intent_digest = ""
            if self.last_dispatched_operator_intent_blocks:
                self.delivered_operator_intent_blocks = self.last_dispatched_operator_intent_blocks
                self.last_dispatched_operator_intent_blocks = ()
            if self.last_dispatched_handoff:
                clear_pending_turn1_briefing(
                    self.base_workflow.workflow_runtime_directory,
                    self.get_full_name(),
                )
                self.last_dispatched_handoff = False
            detail = str(error).strip() or type(error).__name__
            label = (
                f"{self.get_full_name()} ({self.agent_runtime.agent_config.model})"
                if self.agent_runtime.agent_config.model
                else self.get_full_name()
            )
            rotated_expired_auth = False
            if SESSION_AUTH_EXPIRED_RE.search(detail):
                rotated_expired_auth = await self.try_rotate_expired_auth_profile(detail)
                if not rotated_expired_auth:
                    self.base_workflow.set_harness_auth_required(
                        self.agent_runtime.harness_name, True
                    )
            elif INVALID_API_KEY_RE.search(detail):
                self.base_workflow.set_harness_auth_required(self.agent_runtime.harness_name, True)
            post_submit_quota_error: AgentQuotaExhaustedError | None = None
            if not rotated_expired_auth:
                typed_error, _ = classify_turn_error(
                    label,
                    error,
                    model_verified=self.ensure_model_verified_from_history(),
                    configured_model=self.agent_runtime.agent_config.model,
                    harness=self.agent_runtime.harness_name,
                )
                if isinstance(typed_error, AgentQuotaExhaustedError):
                    if await self.agent_runtime.try_reload_mid_turn_credentials():
                        self.base_workflow.set_harness_auth_required(
                            self.agent_runtime.harness_name, False
                        )
                    else:
                        typed_error.agent = self
                        post_submit_quota_error = typed_error
                        self.post_submission_quota_error = typed_error
                        await self.agent_scheduler.report_quota_exhausted(
                            self, reason=str(typed_error)
                        )
            target_idle = self.idle_state
            if (
                post_submit_quota_error is None
                and not self.base_workflow.shutting_down
                and (
                    self.agent_runtime.has_pending_prompt
                    or not await self.agent_runtime.is_healthy()
                )
            ):
                with suppress(*TURN_RUNTIME_EXCEPTIONS):
                    if await self.agent_runtime.reconnect(initial_state=target_idle.value):
                        self.state = target_idle
            self.collect_undelivered_messages()
            if self.state == AgentState.RUNNING:
                await self.set_state(target_idle)
            return (
                True,
                transient_failures,
                overflow_recoveries,
                False,
                prompt_accepted,
                active_prompt,
                settled_prompt_after_turn,
            )
        is_wall_clock_timeout = isinstance(error, _TurnWallClockTimeoutError)
        if is_wall_clock_timeout:
            self.restore_overflow_inbox(dispatched_inbox_for_overflow)
        retry_limit = (
            self.turn_timeout_retry_limit
            if is_wall_clock_timeout
            else self.TRANSIENT_TURN_RETRY_LIMIT
        )
        try:
            transient_failures, resume = await self.recover_after_turn_error(
                error,
                attempt=transient_failures + 1,
                limit=retry_limit,
                step=expected.step,
            )
        except AgentContextOverflowError as overflow_error:
            if (
                sent_this_attempt
                and calls is not None
                and calls.expected is expected
                and calls.outcome is None
            ):
                calls.outcome = "interrupted"
            self.restore_overflow_inbox(dispatched_inbox_for_overflow)
            if await self.try_recover_context_overflow(
                overflow_error,
                recoveries=overflow_recoveries,
                step=expected.step,
            ):
                return (
                    False,
                    0,
                    overflow_recoveries + 1,
                    False,
                    False,
                    initial_prompt,
                    initial_prompt,
                )
            raise
        if sent_this_attempt and resume:
            return (
                False,
                transient_failures,
                overflow_recoveries,
                True,
                prompt_accepted,
                active_prompt,
                settled_prompt_after_turn,
            )
        if (
            sent_this_attempt
            and calls is not None
            and calls.expected is expected
            and calls.outcome is None
        ):
            calls.outcome = "interrupted"
        if sent_this_attempt and self.agent_runtime.last_prompt_accepted:
            prompt_accepted = True
        dispatched_inbox_for_overflow.clear()
        if not self.agent_runtime.has_saved_conversation():
            prompt_accepted = False
            active_prompt = initial_prompt
            settled_prompt_after_turn = initial_prompt
        elif prompt_accepted and active_prompt == settled_prompt_after_turn:
            active_prompt = TRANSIENT_CONTINUATION_PROMPT
        return (
            False,
            transient_failures,
            overflow_recoveries,
            False,
            prompt_accepted,
            active_prompt,
            settled_prompt_after_turn,
        )

    async def run_unstructured_turn(
        self,
        prompt: str,
        *,
        step: str = "study",
        turn_timeout_seconds: float | None = None,
    ) -> None:
        """Execute an unstructured turn without required tool submissions."""
        async with self.foreground_turn_lock:
            await self.execute_locked_unstructured_turn(
                prompt,
                step=step,
                turn_timeout_seconds=turn_timeout_seconds,
            )

    async def execute_locked_unstructured_turn(
        self,
        prompt: str,
        *,
        step: str = "study",
        turn_timeout_seconds: float | None = None,
    ) -> None:
        """Run one serialized unstructured turn while holding `foreground_turn_lock`."""
        active_prompt = prompt
        prompt_accepted = False
        transient_failures = 0
        sent_this_attempt = False
        overflow_recoveries = 0
        dispatched_inbox_for_overflow: list[InboxMessage] = []
        self.active_step_name = step
        self.turn_attempt_generation += 1
        active_generation = self.turn_attempt_generation
        self.base_workflow.publish_agent_states()
        try:
            with self.track_step_active_work():
                turn_started_epoch = time.time()
                turn_profile: str | None = None
                while True:
                    try:
                        (
                            sent_this_attempt,
                            turn_started_epoch,
                            turn_profile,
                        ) = await self.run_single_turn_attempt(
                            active_prompt,
                            active_generation=active_generation,
                            sent_this_attempt=sent_this_attempt,
                            turn_started_epoch=turn_started_epoch,
                            turn_profile=turn_profile,
                            dispatched_inbox_for_overflow=dispatched_inbox_for_overflow,
                            turn_timeout_seconds=turn_timeout_seconds,
                        )
                        return
                    except AgentKickedTurnError:
                        if self.state == AgentState.RUNNING:
                            await self.set_state(self.idle_state)
                        raise
                    except TURN_RUNTIME_EXCEPTIONS as error:
                        sent_this_attempt = sent_this_attempt or self._last_attempt_dispatched
                        await self.raise_if_turn_kicked(active_generation, cause=error)
                        is_wall_clock_timeout = isinstance(error, _TurnWallClockTimeoutError)
                        if is_wall_clock_timeout:
                            self.restore_overflow_inbox(dispatched_inbox_for_overflow)
                        retry_limit = (
                            self.turn_timeout_retry_limit
                            if is_wall_clock_timeout
                            else self.TRANSIENT_TURN_RETRY_LIMIT
                        )
                        try:
                            transient_failures, resume = await self.recover_after_turn_error(
                                error,
                                attempt=transient_failures + 1,
                                limit=retry_limit,
                                step=step,
                            )
                        except AgentContextOverflowError as overflow_error:
                            sent_this_attempt = False
                            self.restore_overflow_inbox(dispatched_inbox_for_overflow)
                            if await self.try_recover_context_overflow(
                                overflow_error,
                                recoveries=overflow_recoveries,
                                step=step,
                            ):
                                overflow_recoveries += 1
                                transient_failures = 0
                                prompt_accepted = False
                                active_prompt = prompt
                                continue
                            raise
                        if sent_this_attempt and resume:
                            continue
                        if sent_this_attempt and self.agent_runtime.last_prompt_accepted:
                            prompt_accepted = True
                        dispatched_inbox_for_overflow.clear()
                        sent_this_attempt = False
                        if not self.agent_runtime.has_saved_conversation():
                            prompt_accepted = False
                            active_prompt = prompt
                        elif prompt_accepted:
                            active_prompt = (
                                "Your previous turn was interrupted by a transient API or connection error. "
                                "Inspect any processes or files already modified so nothing is duplicated, "
                                "then continue from your existing context and finish the current step."
                            )
        finally:
            self.finalize_foreground_turn(step, active_generation)

    async def run_single_turn_attempt(
        self,
        active_prompt: str,
        *,
        active_generation: int,
        sent_this_attempt: bool,
        turn_started_epoch: float,
        turn_profile: str | None,
        dispatched_inbox_for_overflow: list[InboxMessage],
        expected_tool_calls: ExpectedToolCalls | None = None,
        completion_check: Callable[[], bool] | None = None,
        turn_timeout_seconds: float | None = None,
    ) -> tuple[bool, float, str | None]:
        """Dispatch `active_prompt` (unless resuming a late start), await settle, and mark quota healthy."""
        self._last_attempt_dispatched = sent_this_attempt
        with self.track_turn_active_work():
            if not sent_this_attempt:
                turn_started_epoch = time.time()
                prior_stamp = self.agent_runtime.launched_profile_stamp
                await self.send_message(
                    active_prompt,
                    expected_tool_calls=expected_tool_calls,
                    completion_check=completion_check,
                )
                dispatched_inbox_for_overflow[:] = self.last_dispatched_inbox
                sent_this_attempt = True
                self._last_attempt_dispatched = True
                stamp = self.agent_runtime.launched_profile_stamp
                turn_profile = stamp[0] if stamp is not None else None
                if stamp != prior_stamp:
                    turn_started_epoch = time.time()
            await self.wait_for_settle(timeout_seconds=turn_timeout_seconds)
        await self.raise_if_turn_kicked(active_generation)
        dispatched_inbox_for_overflow.clear()
        self.model_verified = True
        self.agent_scheduler.record_turn_quota_healthy(
            self,
            turn_started_at=turn_started_epoch,
            profile_id=turn_profile,
        )
        self.base_workflow.set_harness_auth_required(self.agent_runtime.harness_name, False)
        return sent_this_attempt, turn_started_epoch, turn_profile

    async def send_message(
        self,
        message: str,
        mode: MessageDeliveryMode = "queue",
        *,
        sender: "BaseAgent | str | None" = None,
        expected_tool_calls: ExpectedToolCalls | None = None,
        completion_check: Callable[[], bool] | None = None,
    ) -> bool:
        """Prepend unread inbox messages, arm `expected_tool_calls`, and dispatch `message`.

        Delivery flow:
            steer --> completed step? return False so the caller can queue the original notice
            queue --> wait_for_operator_turn() --> arm StepToolCalls tracker --> drain inbox
                                     --> agent_runtime.send_message(mode="queue" | "steer")
                                         +-- send error --> restore drained inbox messages --> raise
                                         +-- queued     --> set_state(RUNNING)
        """
        if mode == "queue":
            if self.post_submission_quota_error is not None:
                pending_quota_error = self.post_submission_quota_error
                self.post_submission_quota_error = None
                if not await self.agent_runtime.try_reload_mid_turn_credentials():
                    await self.set_state(AgentState.QUOTA_EXHAUSTED)
                    raise pending_quota_error
                self.base_workflow.set_harness_auth_required(self.agent_runtime.harness_name, False)
            self.sync_accessible_directories()
            await self.refresh_tools_if_needed()
            await self.agent_runtime.wait_for_operator_turn()
            # The previous dispatch owns its notices until its delivery is resolved.
            if self.agent_runtime.has_pending_prompt:
                await self.agent_runtime.wait_for_settle()
        if self.state.is_terminal:
            raise RuntimeError(
                f"{self.agent_name} is {self.state.value} and cannot receive workflow prompts."
            )
        if mode == "steer" and self.agent_runtime.step_completed:
            return False
        if mode == "steer" and self.state != AgentState.RUNNING:
            raise RuntimeError(
                f"{self.agent_name} is not running a workflow turn (`{self.state.value}`)."
            )

        previous_step_tool_calls = self.step_tool_calls
        if mode == "queue":
            self.collect_undelivered_messages()
            self.agent_runtime.reset_step_completion()
        if expected_tool_calls is not None:
            attempt_number = 1
            preserved_tools: set[str] = set()
            if (
                previous_step_tool_calls is not None
                and previous_step_tool_calls.expected == expected_tool_calls
            ):
                if previous_step_tool_calls.outcome == "not_submitted":
                    attempt_number = previous_step_tool_calls.attempt_number + 1
                    preserved_tools = set(previous_step_tool_calls.successful_tools)
                elif previous_step_tool_calls.outcome == "interrupted":
                    attempt_number = previous_step_tool_calls.attempt_number
                    preserved_tools = set(previous_step_tool_calls.successful_tools)
            self.step_tool_calls = StepToolCalls(
                expected_tool_calls,
                attempt_number,
                completion_check=completion_check,
                successful_tools=preserved_tools,
            )
        elif (
            mode == "queue"
            and previous_step_tool_calls is not None
            and previous_step_tool_calls.outcome is not None
        ):
            self.step_tool_calls = None

        pending = self.take_inbox() if mode == "queue" else []
        previous_prompt_accepted = self.agent_runtime.last_prompt_accepted
        previous_dispatched_handoff = self.last_dispatched_handoff
        previous_dispatched_intent_digest = self.last_dispatched_operator_intent_digest
        previous_dispatched_intent_blocks = self.last_dispatched_operator_intent_blocks
        previous_reanchored_events = self.last_reanchored_compaction_events
        reanchor_triggered = False
        pending_handoff: str | None = None
        intent_context_block = ""
        if mode == "queue":
            self.last_dispatched_inbox = pending
            self.agent_runtime.last_prompt_accepted = False
            has_saved_conversation = self.agent_runtime.has_saved_conversation()
            if (
                not self.agent_runtime.operator_chat_owned
                and not self.delivered_operator_intent_digest
                and not self.model_verified
                and self.last_observed_prompt_tokens == 0
                and self.observed_compaction_events == 0
                and self.observed_call_count == 0
                and has_saved_conversation
                and not has_pending_turn1_briefing(self)
            ):
                self.base_workflow.hydrate_member_prompt_trace(self)
                if (
                    self.last_observed_prompt_tokens > 0
                    or self.observed_compaction_events > 0
                    or self.observed_call_count > 0
                ):
                    _, seeded_digest, _, seeded_text = read_operator_intent_snapshot(
                        self.resolve_operator_intent_session_dir()
                    )
                    if seeded_digest:
                        self.delivered_operator_intent_digest = seeded_digest
                        self.delivered_operator_intent_blocks = (
                            read_operator_intent_block_signatures(seeded_text)
                        )
            handoff_already_in_transcript = (
                previous_prompt_accepted and previous_dispatched_handoff and has_saved_conversation
            )
            if not handoff_already_in_transcript:
                pending_handoff = consume_pending_turn1_briefing(
                    self,
                    include_core_principles=False,
                )
            if not self.agent_runtime.operator_chat_owned:
                reanchor_triggered = self.consume_compaction_notice()
                self.last_reanchored_compaction_events = self.observed_compaction_events
                intent_session_dir = self.resolve_operator_intent_session_dir()
                intent_path, current_digest, _, full_intent_text = read_operator_intent_snapshot(
                    intent_session_dir
                )
                active_intent_lines = (
                    read_active_operator_intent_lines(intent_path.parent) if current_digest else []
                )
                expected_intent_body = (
                    "\n".join(active_intent_lines).strip()
                    if active_intent_lines
                    else full_intent_text
                )
                is_fresh_turn1 = (
                    not self.delivered_operator_intent_digest
                    and not self.model_verified
                    and self.observed_call_count == 0
                    and not has_saved_conversation
                )
                revision_changed = bool(
                    current_digest and current_digest != self.delivered_operator_intent_digest
                )
                intent_already_in_transcript = (
                    previous_prompt_accepted
                    and bool(current_digest)
                    and previous_dispatched_intent_digest == current_digest
                    and has_saved_conversation
                )
                payload_carries_full_intent = bool(expected_intent_body) and (
                    expected_intent_body in message
                    or (pending_handoff is not None and expected_intent_body in pending_handoff)
                )
                current_intent_blocks = (
                    read_operator_intent_block_signatures(full_intent_text)
                    if current_digest
                    else ()
                )
                needs_full_intent = (
                    is_fresh_turn1 or pending_handoff is not None or reanchor_triggered
                )
                if (
                    current_digest
                    and not intent_already_in_transcript
                    and not payload_carries_full_intent
                    and (needs_full_intent or revision_changed)
                ):
                    if not needs_full_intent and self.delivered_operator_intent_digest:
                        (
                            intent_context_block,
                            _,
                            current_intent_blocks,
                        ) = format_operator_intent_delta_block(
                            intent_session_dir,
                            delivered_blocks=self.delivered_operator_intent_blocks,
                        )
                    else:
                        intent_context_block, _ = format_operator_intent_context_block(
                            intent_session_dir
                        )
                    self.last_dispatched_operator_intent_digest = current_digest
                    self.last_dispatched_operator_intent_blocks = current_intent_blocks
                elif current_digest and (
                    intent_already_in_transcript or payload_carries_full_intent
                ):
                    self.last_dispatched_operator_intent_digest = current_digest
                    self.last_dispatched_operator_intent_blocks = current_intent_blocks
                else:
                    self.last_dispatched_operator_intent_digest = ""
                    self.last_dispatched_operator_intent_blocks = ()
            else:
                self.last_dispatched_operator_intent_digest = ""
                self.last_dispatched_operator_intent_blocks = ()
            self.last_dispatched_compaction_reanchor = (
                reanchor_triggered and pending_handoff is None
            )
            self.last_dispatched_handoff = (
                handoff_already_in_transcript or pending_handoff is not None
            )
        try:
            composed = self.compose_operator_intent_and_reanchor(
                message,
                pending_handoff=pending_handoff,
                reanchor_triggered=reanchor_triggered,
                intent_context_block=intent_context_block,
            )
            resolved_sender = self.sender_label(sender)
            attribution_sender = resolved_sender
            if pending:
                inbox_notes = format_bounded_inbox_notes(
                    pending,
                    max_bytes=self.MAX_DRAINED_INBOX_BYTES,
                )
                if inbox_notes:
                    composed = f"{inbox_notes}\n\n{composed}"
                    first_inbox_sender = str(pending[0].get("sender") or "").strip()
                    if first_inbox_sender and attribution_sender == "workflow":
                        attribution_sender = first_inbox_sender
            if not self.base_workflow.storage_abandoned:
                record_dispatched_turn_sender(
                    self.base_workflow.session_directory,
                    self.workgroup.workgroup_name,
                    self.agent_name,
                    composed,
                    attribution_sender,
                    step_text=message,
                )
            await self.agent_runtime.send_message(composed, mode=mode, sender=resolved_sender)
        except BaseException:
            # Restore step tracking, compaction re-anchor flag, and unsent inbox items ahead of newer arrivals.
            self.step_tool_calls = previous_step_tool_calls
            if mode == "queue":
                self.last_dispatched_inbox = []
                self.agent_runtime.last_prompt_accepted = previous_prompt_accepted
                self.last_reanchored_compaction_events = previous_reanchored_events
                self.last_dispatched_compaction_reanchor = False
                self.last_dispatched_handoff = previous_dispatched_handoff
                self.last_dispatched_operator_intent_digest = previous_dispatched_intent_digest
                self.last_dispatched_operator_intent_blocks = previous_dispatched_intent_blocks
                if reanchor_triggered and pending_handoff is None:
                    self.compaction_detected_since_last_step = True
            self.inbox = coalesce_inbox_messages(
                [*pending, *self.inbox],
                max_messages=self.MAX_INBOX_MESSAGES,
            )
            raise

        if mode == "queue" and self.state.can_start_queued_turn:
            await self.set_state(AgentState.RUNNING)
        return True

    async def wait_for_settle(self, *, timeout_seconds: float | None = None) -> None:
        """Wait for the active native turn to complete, enforcing any unattended wall-clock timeout."""
        started = time.monotonic()
        effective_timeout = (
            self.turn_timeout_seconds if timeout_seconds is None else timeout_seconds
        )

        async def log_pending_turn() -> None:
            while True:
                await asyncio.sleep(self.TURN_WAIT_LOG_INTERVAL_SECONDS)
                calls = self.active_step_calls
                submitted = (
                    ", ".join(sorted(calls.successful_tools))
                    if calls and calls.successful_tools
                    else "none"
                )
                logger.warning(
                    "{agent} turn still pending (step={step}, attempt={attempt}, elapsed={elapsed:.1f}s, "
                    "submitted_tools={submitted})",
                    agent=self.get_full_name(),
                    step=calls.expected.step if calls else (self.active_step_name or "unscoped"),
                    attempt=calls.attempt_number if calls else "-",
                    elapsed=time.monotonic() - started,
                    submitted=submitted,
                )

        watcher = asyncio.create_task(log_pending_turn())
        linger_settler = asyncio.create_task(self.agent_runtime.settle_lingering_completed_turn())
        usage_refresher = asyncio.create_task(self.stream_inflight_turn_usage())
        settled_cleanly = False
        timed_out = False
        try:
            if effective_timeout is not None and effective_timeout > 0:
                try:
                    async with asyncio.timeout(effective_timeout) as turn_deadline:
                        await self.agent_runtime.wait_for_settle()
                except TimeoutError as exc:
                    if turn_deadline.expired():
                        timed_out = True
                        calls = self.active_step_calls
                        step_label = (
                            calls.expected.step
                            if calls is not None
                            else (self.active_step_name or "unscoped")
                        )
                        raise _TurnWallClockTimeoutError(
                            f"{self.get_full_name()} exceeded unattended turn wall-clock timeout "
                            f"({effective_timeout:.0f}s) during `{step_label}`; terminated hung "
                            "runtime process tree."
                        ) from exc
                    raise
            else:
                await self.agent_runtime.wait_for_settle()
            settled_cleanly = self.pending_kick is None
        finally:
            for helper in (watcher, linger_settler, usage_refresher):
                helper.cancel()
                with suppress(asyncio.CancelledError):
                    await helper
            if timed_out:
                await self._abort_timed_out_turn(timeout_seconds=effective_timeout or 0.0)
            self.collect_undelivered_messages(turn_settled=settled_cleanly)
        if self.state == AgentState.RUNNING:
            await self.set_state(self.idle_state)

    async def _abort_timed_out_turn(self, *, timeout_seconds: float) -> None:
        """Terminate a hung runtime process tree out-of-band, archive usage, and restore idle state."""
        logger.warning(
            "{} exceeded unattended turn timeout ({:.0f}s); killing runtime process tree and archiving transcript",
            self.get_full_name(),
            timeout_seconds,
        )
        if not self.agent_runtime.closed:
            async with self.preempt_lock:
                try:
                    with suppress(*TURN_RUNTIME_EXCEPTIONS):
                        await self.agent_runtime.kick_and_archive_conversation()
                finally:
                    with suppress(OSError, ValueError, sqlite3.Error):
                        self.base_workflow.record_member_turn_usage(
                            self,
                            node_ids=self.active_usage_node_ids() or self.temporary_bound_node_ids,
                        )
                self.agent_runtime.failure = None
                self.clear_prompt_observation_state()
        if self.state == AgentState.RUNNING:
            with suppress(*TURN_RUNTIME_EXCEPTIONS):
                await self.set_state(self.idle_state)

    async def stream_inflight_turn_usage(self) -> None:
        """Refresh incremental token/USD billing mid-turn whenever live transcript bytes advance."""
        last_activity = 0.0
        last_mtime = 0.0
        emergency_compaction_steered = False
        while not self.base_workflow.shutting_down:
            await asyncio.sleep(self.INFLIGHT_USAGE_REFRESH_SECONDS)
            current_activity = self.agent_runtime.last_stream_activity_at
            current_mtime = 0.0
            with suppress(OSError):
                for path in self.agent_runtime.conversation_files():
                    current_mtime = max(current_mtime, path.stat().st_mtime)
            if current_activity <= last_activity and current_mtime <= last_mtime:
                continue
            last_activity = current_activity
            last_mtime = current_mtime
            with suppress(OSError, ValueError, sqlite3.Error):
                self.base_workflow.record_member_turn_usage(
                    self,
                    node_ids=self.active_usage_node_ids() or self.temporary_bound_node_ids,
                )
            if (
                not emergency_compaction_steered
                and not self.agent_runtime.operator_chat_owned
                and self.observed_compaction_events >= 3
                and not self.agent_runtime.step_completed
            ):
                emergency_compaction_steered = True
                with suppress(*TURN_RUNTIME_EXCEPTIONS):
                    await self.agent_runtime.send_message(
                        "This turn has gone through 3+ context compactions. Wrap up your current "
                        "edit, run its fast probe, and submit the active step tool so we can "
                        "continue in a fresh conversation window.",
                        mode="steer",
                        sender="workflow",
                    )

    # ------------------------------------------------------------------
    # Out-of-band preemption, kick-and-respawn, and error recovery
    # ------------------------------------------------------------------

    async def preempt_and_steer(
        self,
        message: str,
        *,
        sender: "BaseAgent | str | None" = None,
    ) -> bool:
        """Interrupt an active healthy turn out-of-band to inject an urgent factual update.

        Never acquires `self.foreground_turn_lock`. Preserves the active session/thread ID so the
        suspended `wait_for_settle()` continues seamlessly until the steered turn completes. If the
        agent is currently idle, already finished its step, or settles its turn in a race with
        preemption, buffers `message` in `self.inbox` and returns `False`.
        """
        cleaned = message.strip()
        if not cleaned:
            raise ValueError("preempt_and_steer requires a non-empty factual message.")
        async with self.preempt_lock:
            is_retired = (
                self.state == AgentState.RETIRED and self not in self.agent_scheduler.dormant_agents
            )
            if (
                self.base_workflow.shutting_down
                or self.agent_runtime.closed
                or self.state == AgentState.FAILED
                or is_retired
            ):
                return False
            sender_label = self.sender_label(sender)
            if (
                self.state != AgentState.RUNNING
                or self.agent_runtime.step_completed
                or not self.agent_runtime.turn_active
            ):
                self.add_to_inbox(cleaned, sender=sender_label)
                return False
            notice = format_direct_speaker_note(sender_label, cleaned, multi_speaker=False)
            if not self.agent_runtime.operator_chat_owned and self.role_name not in (
                "Coordinator",
                "Checker",
                "Watchdog",
            ):
                notice = append_working_register_reminder(
                    notice,
                    self.base_workflow.session_directory,
                    active_step=self.active_step_name,
                    active_member=self.get_full_name(),
                    compaction_events=self.observed_compaction_events,
                    latest_steers=(cleaned,),
                )
            if not self.base_workflow.storage_abandoned:
                record_dispatched_turn_sender(
                    self.base_workflow.session_directory,
                    self.workgroup.workgroup_name,
                    self.agent_name,
                    notice,
                    sender_label,
                    step_text=cleaned,
                )
            steered = False
            steer_error: BaseException | None = None
            try:
                steered = await self.agent_runtime.preempt_and_steer(notice, sender=sender_label)
            except (TimeoutError, *TURN_RUNTIME_EXCEPTIONS) as error:
                steer_error = error
            with suppress(OSError, ValueError, sqlite3.Error):
                self.base_workflow.record_member_turn_usage(
                    self,
                    node_ids=self.active_usage_node_ids() or self.temporary_bound_node_ids,
                )
            if steered:
                return True
            if steer_error is not None:
                logger.warning(
                    "Could not preempt and steer {} immediately; queued notice for next turn: {}",
                    self.get_full_name(),
                    steer_error,
                )
            else:
                logger.warning(
                    "Could not preempt and steer {} immediately; queued notice for next turn.",
                    self.get_full_name(),
                )
            can_queue = (
                not self.base_workflow.shutting_down
                and self.state != AgentState.FAILED
                and not self.agent_runtime.closed
                and (
                    self.state != AgentState.RETIRED or self in self.agent_scheduler.dormant_agents
                )
            )
            if can_queue:
                self.add_to_inbox(cleaned, sender=sender_label)
            return False

    async def kick_and_respawn(self, directive: KickDirective) -> bool:
        """Kill a poisoned turn out-of-band, archive its transcript, reset dirty files, and arm Turn 1.

        Never waits on `self.foreground_turn_lock`. Flushes monotonic token/USD billing immediately
        after archiving the killed conversation, exports any uncommitted workspace diff to
        `directive.archive_patch_path` before hard-resetting `directive.reset_workspace_path`,
        clears poisoned inbox notices, persists the four-section `Turn1Briefing`, and unblocks any
        suspended `request_submission` / `run_unstructured_turn` with `AgentKickedTurnError`.
        """
        async with self.preempt_lock:
            if (
                self.base_workflow.shutting_down
                or self.agent_runtime.operator_chat_owned
                or self.agent_runtime.closed
                or self.state in (AgentState.RETIRED, AgentState.FAILED)
            ):
                return False
            self.pending_tool_refresh = False
            if self.foreground_turn_lock.locked() or self.agent_runtime.turn_active:
                self.pending_kick = (self.turn_attempt_generation, directive)
            try:
                await self.agent_runtime.kick_and_archive_conversation()
            finally:
                self.base_workflow.record_member_turn_usage(
                    self,
                    node_ids=self.active_usage_node_ids() or self.temporary_bound_node_ids,
                )

            base_checkout = (
                Path(directive.base_workspace_path) if directive.base_workspace_path else None
            )
            if directive.reset_workspace_path:
                archive_target = (
                    Path(directive.archive_patch_path) if directive.archive_patch_path else None
                )
                await asyncio.to_thread(
                    archive_and_reset_git_workspace,
                    Path(directive.reset_workspace_path),
                    archive_target,
                    base_checkout=base_checkout,
                    base_git_commit=directive.base_git_commit,
                )
            elif directive.snapshot_workspace_path and directive.archive_patch_path:
                await asyncio.to_thread(
                    snapshot_git_workspace_patch,
                    Path(directive.snapshot_workspace_path),
                    Path(directive.archive_patch_path),
                    base_checkout=base_checkout,
                    base_git_commit=directive.base_git_commit,
                )

            self.clear_pending_inbox()
            self.clear_prompt_observation_state()
            write_pending_turn1_briefing(
                self.base_workflow.workflow_runtime_directory,
                self.get_full_name(),
                kind="kick",
                reason=directive.reason,
                role=self.role_name,
                planned=True,
                briefing=directive.briefing,
            )
            if not self.foreground_turn_lock.locked() and self.state == AgentState.RUNNING:
                await self.set_state(self.idle_state)
            self.base_workflow.publish_agent_states()
            return True

    def consume_pending_kick(self, generation: int) -> KickDirective | None:
        """Pop and return the `KickDirective` targeting `generation`, or `None`."""
        if self.pending_kick is not None and self.pending_kick[0] == generation:
            directive = self.pending_kick[1]
            self.pending_kick = None
            return directive
        return None

    async def raise_if_turn_kicked(
        self,
        active_generation: int,
        *,
        cause: BaseException | None = None,
    ) -> None:
        """Raise `AgentKickedTurnError` if a mid-turn `kick_and_respawn` targeted `active_generation`."""
        if (kicked := self.consume_pending_kick(active_generation)) is not None:
            if self.state == AgentState.RUNNING:
                await self.set_state(self.idle_state)
            if cause is not None:
                raise AgentKickedTurnError(kicked, agent=self) from cause
            raise AgentKickedTurnError(kicked, agent=self)

    async def recover_after_turn_error(
        self,
        error: BaseException,
        *,
        attempt: int,
        limit: int,
        step: str,
    ) -> tuple[int, bool]:
        """Return the retry count and whether to resume waiting for the original dispatch.

        Called by `request_submission` and `run_unstructured_turn` using `TRANSIENT_TURN_RETRY_LIMIT`
        so network recovery stays independent of `--max-attempts`. Fails fast on quota/auth
        exhaustion, shutdown, closed runtimes, or when `reconnect()` cannot restore the member.
        """
        label = (
            f"{self.get_full_name()} ({self.agent_runtime.agent_config.model})"
            if self.agent_runtime.agent_config.model
            else self.get_full_name()
        )
        while True:
            if self.base_workflow.shutting_down or self.state in (
                AgentState.RETIRED,
                AgentState.FAILED,
            ):
                raise error
            detail = str(error).strip() or type(error).__name__
            if SESSION_AUTH_EXPIRED_RE.search(detail) or INVALID_API_KEY_RE.search(detail):
                if await self.try_rotate_expired_auth_profile(detail):
                    return max(0, attempt - 1), False
                self.base_workflow.set_harness_auth_required(self.agent_runtime.harness_name, True)
            typed_error, base_delay = classify_turn_error(
                label,
                error,
                model_verified=self.ensure_model_verified_from_history(),
                configured_model=self.agent_runtime.agent_config.model,
                harness=self.agent_runtime.harness_name,
            )
            if isinstance(typed_error, AgentContextOverflowError):
                raise typed_error from error
            if isinstance(typed_error, AgentQuotaExhaustedError):
                if await self.agent_runtime.try_reload_mid_turn_credentials():
                    self.base_workflow.set_harness_auth_required(
                        self.agent_runtime.harness_name, False
                    )
                    if not self.agent_runtime.has_saved_conversation():
                        self.clear_prompt_observation_state()
                    if self.state != AgentState.RUNNING:
                        self.state = AgentState.READY
                    logger.info(
                        "Detected mid-turn credential update on {}; retrying {} in place without pausing.",
                        self.agent_runtime.harness_name,
                        self.get_full_name(),
                    )
                    return max(0, attempt - 1), False
                typed_error.agent = self
                await self.set_state(AgentState.QUOTA_EXHAUSTED)
                raise typed_error from error
            if isinstance(typed_error, AgentNonRetryableTurnError):
                await self.set_state(AgentState.FAILED)
                raise typed_error from error
            if attempt > limit:
                if self.state not in (AgentState.RETIRED, AgentState.FAILED):
                    await self.set_state(AgentState.READY)
                raise typed_error from error

            delay = max(
                base_delay,
                min(self.MAX_TRANSIENT_BACKOFF_SECONDS, base_delay * (2 ** (attempt - 1))),
            )
            logger.warning(
                "{agent} transient error during {step} (retry {attempt}/{limit}), retrying in {delay:.0f}s: {error}",
                agent=self.get_full_name(),
                step=step,
                attempt=attempt,
                limit=limit,
                delay=delay,
                error=error,
            )
            await asyncio.sleep(delay)
            if self.base_workflow.shutting_down:
                raise typed_error from error
            if await self.agent_runtime.is_healthy():
                # A late start may have already completed during backoff. Read its result once.
                return attempt, isinstance(error, PromptStartTimeout) and (
                    self.agent_runtime.last_prompt_accepted
                    or self.agent_runtime.failure is not None
                )
            logger.info(
                "{} control channel disconnected; restarting member runtime",
                self.get_full_name(),
            )
            try:
                reconnected = await self.agent_runtime.reconnect(
                    initial_state=AgentState.READY.value
                )
            except TURN_RUNTIME_EXCEPTIONS as reconnect_error:
                if (
                    self.base_workflow.shutting_down
                    or self.state in (AgentState.RETIRED, AgentState.FAILED)
                    or self.agent_runtime.closed
                ):
                    raise reconnect_error from error
                logger.warning(
                    "{} reconnect attempt failed: {}", self.get_full_name(), reconnect_error
                )
                error = reconnect_error
                attempt += 1
                continue
            if not reconnected:
                await self.set_state(AgentState.FAILED)
                raise typed_error from error
            if not self.agent_runtime.has_saved_conversation():
                self.clear_prompt_observation_state()
            self.state = AgentState.READY
            return attempt, False

    async def try_rotate_expired_auth_profile(self, detail: str) -> bool:
        """Fail over onto a healthy saved account profile when an isolated profile's login expires.

        Handles 7-day OAuth grant expirations (such as Pi `google-ai-ultra` reporting
        `Your Google AI Ultra plan sign-in is no longer valid. Run /login to sign in again.`)
        without wasting 75 seconds retrying the expired directory when healthy backup profiles
        exist in the pool. Only records the expired profile in `quota_state.json` when a backup
        profile takes over; re-authenticating the expired profile clears that marker automatically.
        """
        normalized = normalize_budget_harness_key(self.agent_runtime.harness_name)
        if normalized not in ISOLATED_PROFILE_HARNESSES:
            return False
        launched = self.agent_runtime.launched_profile_stamp
        current_id = (
            launched[0]
            if launched is not None and launched[0] and launched[0] != SIGNED_OUT_PROFILE_ID
            else active_account_profile_id(normalized)
        )
        if current_id == SIGNED_OUT_PROFILE_ID:
            return False
        runtime_model = self.agent_runtime.model_selection()[0]
        target_model = runtime_model or self.agent_runtime.agent_config.model
        now = time.time()
        live_active = active_account_profile_id(normalized)
        already_switched = (
            live_active != current_id
            and live_active != SIGNED_OUT_PROFILE_ID
            and any(
                profile.profile_id == live_active
                and not any(
                    models_match_quota_key(target_model, key) for key, _ in profile.exhausted_models
                )
                for profile in list_account_profiles(normalized, now=now)
            )
        )
        target_profile_id: str | None = live_active if already_switched else None
        if target_profile_id is None:
            backup = select_healthy_backup_profile(
                normalized,
                current_profile_id=current_id,
                model=target_model,
                now=now,
            )
            if backup is None or not activate_account_profile(normalized, backup.profile_id):
                return False
            target_profile_id = backup.profile_id
        record_profile_quota_exhausted(
            normalized,
            current_id,
            model=None,
            runtime_model=runtime_model,
            reason=detail,
            resets_at=None,
            now=now,
        )
        self.agent_runtime.sync_profile_reload_if_needed()
        try:
            reconnected = await self.agent_runtime.reconnect(initial_state=AgentState.READY.value)
        except TURN_RUNTIME_EXCEPTIONS:
            return False
        if not reconnected:
            return False
        self.base_workflow.set_harness_auth_required(self.agent_runtime.harness_name, False)
        if not self.agent_runtime.has_saved_conversation():
            self.clear_prompt_observation_state()
        self.state = AgentState.READY
        logger.info(
            "Rotated {} account from {} to {} after session sign-in expired on {}",
            normalized,
            current_id,
            target_profile_id,
            self.get_full_name(),
        )
        return True

    async def try_recover_context_overflow(
        self,
        overflow_error: AgentContextOverflowError,
        *,
        recoveries: int,
        step: str,
    ) -> bool:
        """Rotate to a fresh conversation on context overflow up to `CONTEXT_OVERFLOW_RECOVERY_LIMIT`."""
        can_rotate = (
            recoveries < self.CONTEXT_OVERFLOW_RECOVERY_LIMIT
            and not self.base_workflow.shutting_down
            and (not self.agent_runtime.operator_chat_owned or self.active_step_name is not None)
            and self.state not in (AgentState.RETIRED, AgentState.FAILED)
        )
        if can_rotate:
            reset_ok = False
            with suppress(*TURN_RUNTIME_EXCEPTIONS):
                reset_ok = await self.reset_conversation(allow_operator_chat_reset=True)
            if reset_ok:
                write_pending_turn1_briefing(
                    self.base_workflow.workflow_runtime_directory,
                    self.get_full_name(),
                    kind="overflow",
                    reason="context_overflow",
                    role=self.role_name,
                    planned=False,
                )
                if self.state == AgentState.RUNNING:
                    await self.set_state(AgentState.READY)
                logger.warning(
                    "{agent} hit context window overflow during {step} (rotation {attempt}/{limit}); "
                    "reset conversation and retrying with on-disk handoff: {error}",
                    agent=self.get_full_name(),
                    step=step,
                    attempt=recoveries + 1,
                    limit=self.CONTEXT_OVERFLOW_RECOVERY_LIMIT,
                    error=overflow_error,
                )
                return True
        await self.set_state(AgentState.FAILED)
        return False

    def restore_overflow_inbox(self, dispatched_inbox_for_overflow: list[InboxMessage]) -> None:
        """Re-queue inbox notices consumed by an overflowed turn before rotating the conversation."""
        if dispatched_inbox_for_overflow or self.last_dispatched_inbox:
            self.inbox = coalesce_inbox_messages(
                [*dispatched_inbox_for_overflow, *self.last_dispatched_inbox, *self.inbox],
                max_messages=self.MAX_INBOX_MESSAGES,
            )
            dispatched_inbox_for_overflow.clear()
            self.last_dispatched_inbox.clear()
        self.last_dispatched_compaction_reanchor = False

    def finalize_foreground_turn(
        self,
        step: str,
        active_generation: int,
        *,
        expected: ExpectedToolCalls | None = None,
    ) -> None:
        """Disarm active step tools, flush member turn usage, and clear `active_step_name`."""
        self.consume_pending_kick(active_generation)
        if (
            expected is not None
            and (calls := self.active_step_calls) is not None
            and calls.expected is expected
        ):
            self.step_tool_calls = None
        self.base_workflow.record_member_turn_usage(
            self, node_ids=self.active_usage_node_ids() or self.temporary_bound_node_ids
        )
        if self.active_step_name == step:
            self.active_step_name = None
            self.base_workflow.publish_agent_states()

    # ------------------------------------------------------------------
    # Active-work spans, subagent slots, runtime tool sync, and lifecycle
    # ------------------------------------------------------------------

    def sync_extra_role_tools(
        self,
        extra_tools: Sequence[AgentTool],
        *,
        initial: bool = False,
    ) -> bool:
        """Install or hot-replace workflow `extra_role_tools` on this member's `MCPServer`."""
        core_names = {tool.__name__ for tool in self.core_tools}
        selected: dict[str, AgentTool] = {}
        for tool in extra_tools:
            if not callable(tool):
                continue
            name = getattr(tool, "__name__", "")
            if not name or name in core_names:
                logger.warning(
                    "Skipping extra role tool {!r} on {} (empty or shadows core role tool).",
                    name,
                    self.get_full_name(),
                )
                continue
            selected[name] = tool

        fingerprints = tuple(
            (
                name,
                str(inspect.signature(tool)),
                inspect.getdoc(tool) or "",
            )
            for name, tool in selected.items()
        )
        from mcp.server.mcpserver.exceptions import ToolError

        server = self.agent_runtime.tool_mcp
        for prior_name in self.extra_tool_names:
            with suppress(ToolError, KeyError, ValueError):
                server.remove_tool(prior_name)
        extra_observed: list[AgentTool] = []
        for tool in selected.values():
            observed = self.observe_tool_submission(tool)
            server.add_tool(observed, structured_output=True)
            extra_observed.append(observed)

        self.extra_tool_names = frozenset(selected)
        self.agent_runtime.tools = (*self.core_observed_tools, *extra_observed)
        changed = fingerprints != self.extra_tool_fingerprints
        self.extra_tool_fingerprints = fingerprints
        if not initial and changed:
            if not self.agent_runtime.dormant and not self.agent_runtime.is_entry_pane:
                self.pending_tool_refresh = True
            self.agent_runtime.refresh_agent_config()
            return True
        return False

    def sync_accessible_directories(self) -> None:
        """Refresh `self.agent_runtime` accessible directory roots when target workspaces change."""
        self.agent_runtime.set_extra_directories(self.extra_accessible_directories())

    def update_system_prompt(self, system_prompt: str) -> None:
        """Update `self.system_prompt` and refresh on-disk/runtime instructions for future turns."""
        self.system_prompt = system_prompt
        self.agent_runtime.system_prompt_text = system_prompt
        self.agent_runtime.refresh_agent_config()

    @asynccontextmanager
    async def acquire_subagent_slot(self) -> AsyncGenerator[None]:
        """Enforce `max_subagents` dynamically across concurrent `delegate_subagent` calls."""
        async with self.subagent_condition:
            while True:
                limit = self.agent_runtime.agent_config.max_subagents
                if limit is not None and limit <= 0:
                    from mcp.server.mcpserver.exceptions import ToolError

                    raise ToolError(
                        f"Subagents are disabled for {self.get_full_name()} (max_subagents=0)."
                    )
                effective_limit = self.effective_max_subagents()
                if (
                    self.active_ephemeral_subagents + self.agent_runtime.native_active_subagents()
                ) < effective_limit:
                    self.active_ephemeral_subagents += 1
                    break
                with suppress(TimeoutError):
                    await asyncio.wait_for(self.subagent_condition.wait(), timeout=0.5)
        self.base_workflow.publish_agent_states()
        try:
            yield
        finally:
            async with self.subagent_condition:
                self.active_ephemeral_subagents = max(0, self.active_ephemeral_subagents - 1)
                self.subagent_condition.notify_all()
            self.base_workflow.publish_agent_states()

    @contextmanager
    def track_cycle_active_work(self) -> Generator[None]:
        """Preserve unbound investigation and companion challenge segments across a multi-step cycle."""
        with self.track_step_active_work():
            yield

    @contextmanager
    def track_step_active_work(self) -> Generator[None]:
        """Open or reuse the active-work scope across validation retries or an enclosing cycle."""
        owns_scope = self.active_turn_work is None
        if owns_scope:
            self.active_turn_work = TurnActiveWorkTracker()
        tracker = self.active_turn_work
        assert tracker is not None
        try:
            yield
        finally:
            if owns_scope:
                unsynced = tracker.drain_unsynced_credits()
                self.active_turn_work = None
                if self.participates_in_node_active_work():
                    self.base_workflow.on_member_step_active_work_finished(
                        self,
                        unsynced_credited_by_node=unsynced,
                    )

    @contextmanager
    def track_turn_active_work(self) -> Generator[None]:
        """Bracket one active native turn attempt (excluding transient backoff sleeps)."""
        created_local = self.active_turn_work is None
        if created_local:
            self.active_turn_work = TurnActiveWorkTracker()
        local_tracker = self.active_turn_work
        assert local_tracker is not None
        self.begin_turn_active_work_attempt()
        try:
            yield
        finally:
            try:
                self.end_turn_active_work_attempt()
            finally:
                if created_local:
                    unsynced = local_tracker.drain_unsynced_credits()
                    self.active_turn_work = None
                    if self.participates_in_node_active_work():
                        self.base_workflow.on_member_step_active_work_finished(
                            self,
                            unsynced_credited_by_node=unsynced,
                        )

    def begin_turn_active_work_attempt(self) -> None:
        """Open live active-work tracking for the start of an active LLM turn attempt."""
        tracker = self.active_turn_work
        if tracker is None:
            return
        self.turn_recorded_intervention = False
        track_nodes = self.participates_in_node_active_work()
        if track_nodes:
            self.base_workflow.on_member_turn_attempt_started(self)
        tracker.begin_attempt(
            self.base_workflow,
            self.resolved_active_work_node_ids(),
            track_node_work=track_nodes,
        )
        self.base_workflow.publish_agent_states()

    def sync_turn_active_work_bindings(self) -> None:
        """Transition 1D pool active-work spans immediately when a tool changes node bindings mid-turn."""
        if self.active_turn_work is not None:
            track_nodes = self.participates_in_node_active_work()
            self.active_turn_work.sync_bindings(
                self.base_workflow,
                self.resolved_active_work_node_ids(),
                track_node_work=track_nodes,
            )
            self.base_workflow.publish_agent_states()

    def attribute_unbound_turn_work(self, exploration_id: str) -> None:
        """Flush any currently unbound turn segment onto `exploration_id` (one-shot triage/return/#0)."""
        if self.active_turn_work is not None and self.participates_in_node_active_work():
            self.active_turn_work.attribute_unbound(self.base_workflow, exploration_id)

    def end_turn_active_work_attempt(self) -> None:
        """Close the active turn segment at attempt exit and notify workflow accounting hooks."""
        tracker = self.active_turn_work
        if tracker is None or not tracker.attempt_active:
            return
        track_nodes = self.participates_in_node_active_work()
        reported, started_clock, ended_clock = tracker.end_attempt(
            self.base_workflow,
            self.resolved_active_work_node_ids(),
            track_node_work=track_nodes,
        )
        self.accumulated_turn_seconds += max(0.0, float(ended_clock) - float(started_clock))
        step_name = self.active_step_name or ""
        was_intervention = self.turn_recorded_intervention
        for slice_node_ids, slice_start, slice_end in tracker.drain_activity_slices():
            self.base_workflow.record_member_activity_span(
                self,
                step=step_name,
                node_ids=slice_node_ids,
                started_clock=slice_start,
                ended_clock=slice_end,
                is_intervention=was_intervention,
            )
        if track_nodes:
            self.base_workflow.on_member_turn_attempt_finished(
                self,
                credited_by_node=reported,
                started_clock=started_clock,
                ended_clock=ended_clock,
            )

    def observe_turn_prompt_tokens(
        self,
        current_prompt_tokens: int,
        *,
        compaction_events: int | None = None,
        call_count: int | None = None,
        conversation_key: str | None = None,
    ) -> bool:
        """Detect harness-agnostic context compaction across single calls and multi-tool steps."""
        return observe_agent_prompt_tokens(
            self,
            current_prompt_tokens,
            compaction_events=compaction_events,
            call_count=call_count,
            conversation_key=conversation_key,
        )

    def ensure_model_verified_from_history(self) -> bool:
        """Return `self.model_verified`, hydrating from saved on-disk member usage across resumes first."""
        if self.model_verified:
            return True
        if self.agent_runtime.has_saved_member(
            self.base_workflow.session_directory,
            self.workgroup.workgroup_name,
            self.agent_name,
        ):
            self.base_workflow.hydrate_member_prompt_trace(self)
        return self.model_verified

    def seed_active_prompt_trace(
        self,
        *,
        latest_prompt_tokens: int,
        peak_prompt_tokens: int,
        compaction_events: int,
        call_count: int = 0,
        conversation_key: str,
    ) -> None:
        """Hydrate active-conversation prompt metrics from disk after `forersi resume`."""
        if (
            self.last_observed_prompt_tokens > 0
            or self.observed_compaction_events > 0
            or self.observed_call_count > 0
        ):
            return
        self.observed_conversation_key = conversation_key
        self.last_observed_prompt_tokens = max(0, latest_prompt_tokens)
        self.peak_prompt_tokens = max(self.last_observed_prompt_tokens, peak_prompt_tokens)
        self.observed_compaction_events = max(0, compaction_events)
        self.last_reanchored_compaction_events = self.observed_compaction_events
        self.observed_call_count = max(0, call_count)

    def consume_compaction_notice(self) -> bool:
        """Return whether context compaction occurred since the previous step and clear the flag."""
        was_compacted = self.compaction_detected_since_last_step
        self.compaction_detected_since_last_step = False
        return was_compacted

    async def rotate_conversation_if_needed(self) -> bool:
        """Rotate to a fresh conversation with an on-disk handoff card when thresholds are met."""
        return await rotate_agent_conversation(self)

    async def retire_if_over_quota(self) -> bool:
        """Retire and discard this agent at an idle turn boundary when its scheduler slot is over quota.

        Never interrupts an active foreground turn (`foreground_turn_lock` or `turn_active`) and
        never retires the user-facing entry `Coordinator`. Returns `True` when this member was
        retired and removed from its `Workgroup` so the caller can spawn a replacement on the
        updated backend or model.
        """
        if (
            self.base_workflow.shutting_down
            or self.agent_runtime.operator_chat_owned
            or self.agent_runtime.is_entry_pane
            or self.foreground_turn_lock.locked()
            or self.agent_runtime.turn_active
            or self.state == AgentState.RUNNING
            or self.state.is_paused_like
            or self.state.is_terminal
        ):
            return False
        if not self.agent_scheduler.is_agent_over_quota(self):
            return False
        logger.info(
            "Retiring idle over-quota agent {} ({}/{}) after live role allocation update.",
            self.get_full_name(),
            self.agent_runtime.harness_name,
            self.agent_runtime.agent_config.model or "default",
        )
        await self.workgroup.discard_member(self, forget_saved_name=True)
        return True

    async def set_state(self, state: AgentState) -> None:
        """Transition `self.state` and update the agent's status badge in the terminal sidebar."""
        if self.state != state:
            self.state = state
            self.base_workflow.publish_agent_states()
            await self.agent_runtime.publish_agent_state_to_pane(
                self.base_workflow.effective_sidebar_state(self)
            )

    def promote_paused_entry_state(self) -> None:
        """Promote a standby `PAUSED` or `QUOTA_EXHAUSTED` entry agent to `READY` when woken."""
        if self.state.is_paused_like:
            self.state = AgentState.READY
            self.base_workflow.publish_agent_states()
            if self.on_entry_activated is not None:
                self.on_entry_activated()

    async def reset_conversation(self, *, allow_operator_chat_reset: bool = False) -> bool:
        """Archive and reset this member's native conversation at a clean unit-of-work boundary."""
        self.pending_tool_refresh = False
        if (
            self.state in (AgentState.RETIRED, AgentState.FAILED)
            or (self.agent_runtime.operator_chat_owned and not allow_operator_chat_reset)
            or self.agent_runtime.closed
        ):
            return False
        reset = await self.agent_runtime.reset_conversation()
        self.collect_undelivered_messages()
        if reset:
            clear_pending_turn1_briefing(
                self.base_workflow.workflow_runtime_directory,
                self.get_full_name(),
            )
            self.clear_prompt_observation_state()
            self.agent_runtime.live_model_selection = None
            self.base_workflow.publish_agent_states()
        return reset

    def clear_prompt_observation_state(self) -> None:
        """Reset per-conversation prompt token, compaction, shared-index, and handoff watermarks."""
        self.last_observed_prompt_tokens = 0
        self.peak_prompt_tokens = 0
        self.observed_compaction_events = 0
        self.last_reanchored_compaction_events = 0
        self.observed_call_count = 0
        self.observed_conversation_key = ""
        self.compaction_detected_since_last_step = False
        self.last_dispatched_compaction_reanchor = False
        self.last_dispatched_handoff = False
        self.delivered_operator_intent_digest = ""
        self.last_dispatched_operator_intent_digest = ""
        self.delivered_operator_intent_blocks = ()
        self.last_dispatched_operator_intent_blocks = ()
        member_key = self.get_full_name()
        self.base_workflow.shared_docs.reset_viewer(member_key)
        target_docs_fn = getattr(self.base_workflow, "target_shared_docs", None)
        if callable(target_docs_fn):
            with suppress(Exception):
                target_docs = target_docs_fn()
                reset_fn = getattr(target_docs, "reset_viewer", None)
                if callable(reset_fn):
                    reset_fn(member_key)

    async def refresh_tools_if_needed(self) -> bool:
        """Reconnect the live CLI in place when MCP tools, runtime config, or account profile changed."""
        self.agent_runtime.sync_profile_reload_if_needed()
        profile_reload_pending = self.agent_runtime.profile_reload_pending
        config_restart_pending = self.agent_runtime.config_restart_pending
        if (
            not self.pending_tool_refresh
            and not config_restart_pending
            and not profile_reload_pending
        ):
            return False
        if (
            self.state in (AgentState.RETIRED, AgentState.FAILED)
            or self.agent_runtime.closed
            or self.agent_runtime.dormant
        ):
            self.pending_tool_refresh = False
            if self.agent_runtime.dormant or self.agent_runtime.closed:
                self.agent_runtime.acknowledge_profile_reload()
            return False
        if self.agent_runtime.is_entry_pane:
            if not profile_reload_pending:
                self.pending_tool_refresh = False
                self.agent_runtime.config_restart_pending = False
                return False
            if self.agent_runtime.turn_active:
                return False
        if (
            config_restart_pending
            and not self.pending_tool_refresh
            and await self.agent_runtime.is_healthy()
        ):
            # Respect each runtime's own idle-boundary guard (`is_healthy()` checks no in-flight turn).
            return False
        self.pending_tool_refresh = False
        allow_fresh_idle = profile_reload_pending and not self.agent_runtime.turn_active
        if (
            not allow_fresh_idle
            and not self.agent_runtime.has_saved_conversation()
            and self.agent_runtime.last_prompt_accepted
        ):
            if profile_reload_pending:
                self.agent_runtime.acknowledge_profile_reload()
            return False
        with suppress(*TURN_RUNTIME_EXCEPTIONS):
            reconnected = await self.agent_runtime.reconnect(initial_state=self.state.value)
            if reconnected:
                self.agent_runtime.acknowledge_profile_reload()
                logger.info(
                    "{} reconnected in place to apply updated tools or runtime config while preserving conversation",
                    self.get_full_name(),
                )
            return reconnected
        return False

    async def close(self) -> None:
        """Retire or pause the agent, close its native runtime, and release its scheduler slot."""
        self.step_tool_calls = None
        fast = self.base_workflow.shutting_down
        pausing = fast and bool(self.base_workflow.stop_reason)
        preserve_retired_pane = (
            not fast
            and not pausing
            and not self.agent_runtime.is_entry_pane
            and bool(self.agent_runtime.workspace_id)
            and bool(self.agent_runtime.conversation_files())
        )
        async with AsyncExitStack() as cleanup:
            cleanup.push_async_callback(self.agent_scheduler.release, self)
            cleanup.callback(self.collect_undelivered_messages)
            cleanup.push_async_callback(
                self.agent_runtime.close,
                fast=fast,
                preserve_retired_pane=preserve_retired_pane,
            )
            if pausing:
                if self.state != AgentState.QUOTA_EXHAUSTED:
                    await self.set_state(AgentState.PAUSED)
            else:
                self.state = AgentState.RETIRED
                self.base_workflow.publish_agent_states()

    # ------------------------------------------------------------------
    # Inbox mutations and step tool-call observation
    # ------------------------------------------------------------------

    def add_to_inbox(
        self,
        message: str,
        *,
        sender: "BaseAgent | str | None" = None,
        coalesce_key: str | None = None,
        recipient: str | None = None,
    ) -> None:
        """Append or coalesce a workflow/teammate notice without interrupting an active turn."""
        sender_label = self.sender_label(sender)
        clean_key = (
            coalesce_key.strip() if isinstance(coalesce_key, str) and coalesce_key.strip() else None
        )
        clean_recipient = (
            recipient.strip() if isinstance(recipient, str) and recipient.strip() else None
        )
        entry: InboxMessage
        if clean_key is not None:
            self.inbox = [
                existing for existing in self.inbox if existing.get("coalesce_key") != clean_key
            ]
            entry = {
                "sender": sender_label,
                "message": message,
                "coalesce_key": clean_key,
            }
        else:
            self.inbox = [
                existing
                for existing in self.inbox
                if not (
                    existing.get("sender") == sender_label
                    and existing.get("message") == message
                    and not existing.get("coalesce_key")
                )
            ]
            entry = {
                "sender": sender_label,
                "message": message,
            }
        if clean_recipient is not None:
            entry["recipient"] = clean_recipient
        self.inbox.append(entry)
        if len(self.inbox) > self.MAX_INBOX_MESSAGES:
            del self.inbox[: -self.MAX_INBOX_MESSAGES]
        self.on_inbox_message(sender=sender if isinstance(sender, BaseAgent) else None)

    def on_inbox_message(self, *, sender: "BaseAgent | None") -> None:
        """Hook invoked whenever a workflow or escalation notice is queued in `self.inbox`."""

    def clear_pending_inbox(self) -> None:
        """Discard the same unread notices that a checkpoint would save."""
        self.last_dispatched_inbox.clear()
        self.agent_runtime.clear_steers()
        self.inbox.clear()

    def collect_undelivered_messages(self, *, turn_settled: bool = False) -> None:
        """Move unresolved notices back to the inbox and clear pending handoff on clean settlement."""
        if self.agent_runtime.has_pending_prompt:
            return
        accepted = self.agent_runtime.last_prompt_accepted
        if not accepted and self.last_dispatched_compaction_reanchor:
            self.compaction_detected_since_last_step = True
        if turn_settled:
            if accepted and self.last_dispatched_operator_intent_digest:
                self.delivered_operator_intent_digest = self.last_dispatched_operator_intent_digest
            if accepted and self.last_dispatched_operator_intent_blocks:
                self.delivered_operator_intent_blocks = self.last_dispatched_operator_intent_blocks
            self.last_dispatched_operator_intent_digest = ""
            self.last_dispatched_operator_intent_blocks = ()
            if accepted and self.last_dispatched_handoff:
                clear_pending_turn1_briefing(
                    self.base_workflow.workflow_runtime_directory,
                    self.get_full_name(),
                )
            self.last_dispatched_handoff = False
        elif not accepted:
            self.last_dispatched_operator_intent_digest = ""
            self.last_dispatched_operator_intent_blocks = ()
        self.last_dispatched_compaction_reanchor = False
        pending = self.pending_inbox()
        self.clear_pending_inbox()
        self.inbox = pending

    def take_inbox(self) -> list[InboxMessage]:
        """Atomically drain and return all currently queued inbox notices."""
        pending, self.inbox = self.inbox, []
        return pending

    def tool_submission_status(self, *, max_attempts: int) -> ToolSubmissionStatus:
        """Evaluate and latch the tool-submission outcome after a native turn settles."""
        calls = self.step_tool_calls
        if calls is None:
            raise RuntimeError("The settled step did not declare its expected tool calls.")
        if calls.outcome is None or calls.outcome == "interrupted":
            if calls.has_expected_tool_calls() or (
                calls.completion_check is not None and calls.completion_check()
            ):
                calls.outcome = "submitted"
            elif calls.attempt_number >= max_attempts:
                calls.outcome = "exceed_limit_try"
            else:
                calls.outcome = "not_submitted"
        return calls.outcome

    def observe_tool_submission(self, tool: AgentTool) -> AgentTool:
        """Wrap `tool` to record accepted submissions and `ToolError` rejections per step attempt."""
        from mcp.server.mcpserver.exceptions import ToolError

        @wraps(tool)
        async def observed(*args: object, **kwargs: object) -> dict[str, object]:
            # Bind to the step active when the call began so late completions never leak across steps.
            step_tool_calls = self.active_step_calls
            self.base_workflow.set_harness_auth_required(self.agent_runtime.harness_name, False)
            try:
                result = await tool(*args, **kwargs)
            except ToolError as error:
                logger.warning(
                    "{agent} tool {tool} rejected (step={step}, attempt={attempt}): {error}",
                    agent=self.get_full_name(),
                    tool=tool.__name__,
                    step=step_tool_calls.expected.step if step_tool_calls else "unscoped",
                    attempt=step_tool_calls.attempt_number if step_tool_calls else "-",
                    error=error,
                )
                if step_tool_calls is not None and step_tool_calls.outcome is None:
                    step_tool_calls.tool_errors.append((tool.__name__, str(error)))
                raise
            except Exception as error:
                detail = f"{tool.__name__}: {type(error).__name__}: {error}"
                self.last_unexpected_tool_error = detail
                if step_tool_calls is not None and step_tool_calls.outcome is None:
                    step_tool_calls.tool_errors.append((tool.__name__, detail))
                raise
            finally:
                self.sync_turn_active_work_bindings()
            if (
                step_tool_calls is not None
                and step_tool_calls.outcome is None
                and tool.__name__ in step_tool_calls.expected.tools
            ):
                step_tool_calls.successful_tools.add(tool.__name__)
                if step_tool_calls.is_step_complete():
                    self.agent_runtime.notify_step_completed()
                logger.info(
                    "{agent} submitted tool {tool} (step={step}, attempt={attempt})",
                    agent=self.get_full_name(),
                    tool=tool.__name__,
                    step=step_tool_calls.expected.step,
                    attempt=step_tool_calls.attempt_number,
                )
            if (
                self.agent_runtime.operator_chat_owned
                and isinstance(result, dict)
                and tool.__name__ != "rotate_coordinator_session"
            ):
                with suppress(OSError, ValueError, sqlite3.Error):
                    self.base_workflow.record_member_turn_usage(self)
                rotation_reason = should_rotate_conversation(
                    compaction_events=self.observed_compaction_events,
                    latest_prompt_tokens=self.last_observed_prompt_tokens,
                    auto_compact_tokens=self.agent_runtime.effective_auto_compact_tokens(),
                    call_count=self.observed_call_count,
                )
                if rotation_reason is not None and not getattr(
                    self, "operator_rotation_requested", False
                ):
                    result = {
                        **result,
                        "context_rotation_notice": (
                            f"Heads-up ({rotation_reason}): your Coordinator conversation has "
                            "gone through multiple context compactions. After answering the "
                            "user's current request, ask naturally in one plain sentence whether "
                            "they would like to refresh the Coordinator conversation now "
                            "(preserving all verbatim user prompts, recent visible dialogue, and "
                            "live ledgers), and call `rotate_coordinator_session` once they agree."
                        ),
                    }
                elif self.consume_compaction_notice():
                    result = {
                        **result,
                        "context_reanchor_notice": (
                            "Your earlier context just compacted, so please re-read "
                            "`shared/operator_intent.md` and `shared/decision_ledger.md` before "
                            "updating task requirements or steering teammates."
                        ),
                    }
            return result

        return observed

    def log_step_attempt(
        self,
        expected: ExpectedToolCalls,
        *,
        status: ToolSubmissionStatus,
        limit: int,
        attempt_elapsed: float,
        total_elapsed: float,
    ) -> None:
        """Emit structured completion or retry diagnostics after a step turn settles."""
        calls = self.step_tool_calls
        assert calls is not None
        if status == "submitted":
            logger.info(
                "{agent} completed step {step} in {attempts}/{limit} attempt(s) ({elapsed:.1f}s)",
                agent=self.get_full_name(),
                step=expected.step,
                attempts=calls.attempt_number,
                limit=limit,
                elapsed=total_elapsed,
            )
            return
        submitted = ", ".join(sorted(calls.successful_tools)) or "none"
        errors = "; ".join(f"{name}: {msg}" for name, msg in calls.tool_errors) or "none"
        logger.warning(
            "{agent} step {step} {status} (attempt {attempt}/{limit}, expected={expected}, "
            "submitted={submitted}, attempt_elapsed={attempt_elapsed:.1f}s, total_elapsed={total_elapsed:.1f}s, "
            "tool_errors={errors})",
            agent=self.get_full_name(),
            step=expected.step,
            status=status,
            attempt=calls.attempt_number,
            limit=limit,
            expected=", ".join(sorted(expected.tools)),
            submitted=submitted,
            attempt_elapsed=attempt_elapsed,
            total_elapsed=total_elapsed,
            errors=errors,
        )

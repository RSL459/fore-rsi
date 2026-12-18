# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared 3-role (`Coordinator` + `Lead` + blind `Checker`) workflow runtime and checkpointing.

Workflows built around one continuous warm lead role paired with an independent blind `Checker`
(such as `RsiDefaultWorkflow` with `Supervisor` + `Checker` and `SidecarKnowledgeWorkflow` with `Curator`
+ `Checker`) share the same standby/resume lifecycle, cross-vendor model diversification, quota
failover, steering inbox buffering, and crash-safe `checkpoint.json` persistence on top of
`TaskPoolWorkflow`. `LeadCheckerPoolWorkflow` owns those mechanics in one workflow-neutral base
class so concrete workflows only implement their domain tools, prompts, and subflow decisions.
"""

from __future__ import annotations

import asyncio
import json
from abc import abstractmethod
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, ClassVar, Literal, cast

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.agent_runtimes import canonical_harness_name
from forersi.config import WorkflowConfig
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.agent_scheduler import (
    AgentAllocation,
    infer_model_family,
)
from forersi.workflow_runtimes.base_agent import (
    AgentQuotaExhaustedError,
    AgentState,
    AgentTransientTurnError,
    AgentTurnError,
    BaseAgent,
    first_recoverable_fault,
)
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationPool,
)
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.session_location import rebase_session_internal_path
from forersi.workflow_runtimes.task import Task, TaskRevision, TaskSubmission
from forersi.workflow_runtimes.task_pool_workflow import (
    BaseCoordinatorAgent,
    TaskPoolWorkflow,
    commit_coordinator_task_submission,
    record_operator_intent,
)
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workgroup import InboxNoticeCheckpoint
from forersi.workflow_runtimes.workspace_patches import reclaim_retired_workspaces

CHECKERS_WORKGROUP_NAME = "checkers"
CHECKPOINT_FILENAME = "checkpoint.json"

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "LeadCheckerCheckpoint",
    "LeadCheckerPoolWorkflow",
    "ResumableCycleSession",
    "load_pool_checkpoint",
    "pool_checkpoint_path",
    "save_pool_checkpoint",
    "steer_lead_member_tool",
    "submit_lead_checker_task",
]


class LeadCheckerCheckpoint(BaseModel):
    """Base durable runtime checkpoint persisted at `<session>/runtime/workflow/checkpoint.json`."""

    model_config = ConfigDict(extra="forbid")

    agent_name_counters: dict[str, int] = Field(default_factory=dict)
    coordinator_name: str | None = None
    checker_name: str | None = None
    pending_feedback: str | None = None
    pending_wake_reasons: list[str] = Field(default_factory=list)
    pending_agent_inboxes: dict[str, list[InboxNoticeCheckpoint]] = Field(default_factory=dict)
    retired_records: dict[str, list[str]] = Field(default_factory=dict)
    steering_revision: int = 0
    pending_cycle_state: dict[str, object] = Field(default_factory=dict)


class LeadCheckerPoolWorkflow[CheckpointT: LeadCheckerCheckpoint](TaskPoolWorkflow):
    """Shared lifecycle for 3-role `Coordinator` + continuous `Lead` + blind `Checker` workflows.

    Execution lifecycle:
        `run` --> `run_workflow`:
            restore `checkpoint.json` (recovering interrupted `pending_confirmation` items)
                --> `start_coordinator_or_standby` + spawn stop/resume/report watchers
                --> `wait_until_active` & `TaskRevision` intake
                --> race `run_lead_subflow(workspace_id)` against `wait_for_terminal_stop()`
                --> `after_lead_subflow()` cleanup hook
                --> settle `STOPPED` (budget/operator pause) or `COMPLETED` (`retire_active_candidates`)
        [recoverable `AgentTurnError`] --> pause resumably (`WorkflowState.STOPPED`) & flush `report.md`
    """

    checkpoint_cls: ClassVar[type[LeadCheckerCheckpoint]]
    coordinator_role_cls: ClassVar[type[BaseCoordinatorAgent]]
    lead_role_cls: ClassVar[type[BaseAgent]]
    checker_role_cls: ClassVar[type[BaseAgent]]
    lead_workgroup_name: ClassVar[str]
    checker_workgroup_name: ClassVar[str] = CHECKERS_WORKGROUP_NAME
    lead_checkpoint_field: ClassVar[str]
    session_concluded_reason: ClassVar[str] = "Workflow session concluded."

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        """Initialize `TaskPoolWorkflow` stores, typed `checkpoint`, and `operator_interrupt`."""
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.checkpoint: CheckpointT = cast("CheckpointT", self.checkpoint_cls())
        self.operator_interrupt = asyncio.Event()

    @abstractmethod
    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Drive the continuous lead-role + blind `Checker` domain loop while the session is active."""

    async def after_lead_subflow(self) -> None:
        """Run optional cleanup (such as stopping managed inner sessions) when `run_lead_subflow` exits."""

    @classmethod
    def extra_paused_checkpoint_reset(cls) -> dict[str, object]:
        """Return workflow-specific `checkpoint` field resets applied on offline terminal stop."""
        return {}

    def recover_interrupted_confirmation_status(self, item: ExplorationItem) -> str:
        """Choose the status restored when `item` was left in `'pending_confirmation'` at crash/pause."""
        _ = item
        return "exploring"

    def after_checkpoint_restored(self) -> None:
        """Run optional workflow-specific state sync after `restore_saved_checkpoint` completes."""

    def extra_retire_cleanup(self) -> None:
        """Run optional workflow-specific state resets during `retire_active_candidates`."""

    # ------------------------------------------------------------------
    # Top-level session validation, offline stop, and active execution
    # ------------------------------------------------------------------

    @classmethod
    def validate_saved_session(cls, session_directory: Path) -> None:
        """Verify base session stores and `checkpoint.json` schema compatibility."""
        super().validate_saved_session(session_directory)
        try:
            load_pool_checkpoint(session_directory, cls.checkpoint_cls)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError(
                f"Session {session_directory.name!r} uses an incompatible or corrupted saved format "
                f"and cannot be opened ({error}); delete it with "
                f"'forersi delete --session {session_directory.name}' or choose a new session name."
            ) from error

    @classmethod
    def finalize_paused_session_stop(cls, session_directory: Path, reason: str) -> None:
        """Finalize an already-paused session offline when terminated from `forersi stop` or the UI."""
        task = Task(session_directory, auto_start_clock=False)
        if task.current_task is None:
            return
        stop = task.record_operator_stop(reason.strip())
        pool = ExplorationPool(session_directory)
        for item in pool.list():
            if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                pool.update(
                    item.exploration_id,
                    status="retired",
                    branch_stop_reason=stop.reason,
                )
        with suppress(OSError):
            reclaim_retired_workspaces(pool, session_directory / "workspaces")
        saved_checkpoint = load_pool_checkpoint(session_directory, cls.checkpoint_cls)
        save_pool_checkpoint(
            session_directory,
            saved_checkpoint.model_copy(
                update={
                    **cls.extra_paused_checkpoint_reset(),
                    "pending_feedback": None,
                    "pending_wake_reasons": [],
                    "pending_agent_inboxes": {},
                    "pending_cycle_state": {},
                }
            ),
        )
        cls.finalize_stopped_pool_artifacts(
            session_directory,
            pool,
            task.current_task.task_submission.goal,
            stop.reason,
        )

    def effective_team_roles(
        self,
        roles: Mapping[str, list[AgentAllocation]],
    ) -> dict[str, list[AgentAllocation]]:
        """Normalize allocations so both `lead_role_cls` and `checker_role_cls` hold active quota."""
        lead_role = self.lead_role_cls.role_name
        checker_role = self.checker_role_cls.role_name
        coordinator_role = self.coordinator_role_cls.role_name
        normalized = {
            name: list(allocations)
            for name, allocations in roles.items()
            if name != coordinator_role and name in self.agent_roles
        }
        lead_allocations = [
            allocation for allocation in normalized.get(lead_role, ()) if allocation.quota != 0
        ]
        checker_allocations = [
            allocation for allocation in normalized.get(checker_role, ()) if allocation.quota != 0
        ]
        if not checker_allocations and lead_allocations:
            normalized[checker_role] = [lead_allocations[0].model_copy(update={"quota": 1})]
        elif not lead_allocations and checker_allocations:
            normalized[lead_role] = [checker_allocations[0].model_copy(update={"quota": 1})]
        elif not lead_allocations and not checker_allocations:
            allocation_kwargs: dict[str, object] = {"quota": 1}
            if self.config.harness in ("pi", "codex", "claude", "agy", "antigravity"):
                allocation_kwargs["harness"] = self.config.harness
            if self.config.entry_model:
                allocation_kwargs["model"] = self.config.entry_model
            if self.config.entry_effort is not None:
                allocation_kwargs["effort"] = self.config.entry_effort
            fallback = AgentAllocation.model_validate(allocation_kwargs)
            normalized[lead_role] = [fallback]
            normalized[checker_role] = [fallback]
        return normalized

    def team_graph_metadata(self) -> dict[str, object]:
        """Expose `pool_queues` and `active_links` for `Work progress -> Agent team`."""
        pending_ids = [
            f"#{item.exploration_id}"
            for item in self.exploration_pool.list()
            if item.exploration_id is not None and item.status == "pending_confirmation"
        ]
        checker_group = self.workgroups.workgroups_by_name.get(self.checker_workgroup_name)
        checker_running = bool(
            checker_group is not None
            and any(member.state == AgentState.RUNNING for member in checker_group.agents.values())
        )
        meta: dict[str, object] = {}
        if pending_ids:
            meta["pool_queues"] = {self.checker_workgroup_name: pending_ids}
        if (pending_ids or checker_running) and self.lead_workgroup_name != self.checker_workgroup_name:
            meta["active_links"] = [
                {
                    "from_workgroup": self.lead_workgroup_name,
                    "to_workgroup": self.checker_workgroup_name,
                }
            ]
        return meta

    async def run(self, workspace_id: str) -> WorkflowState:
        """Run `BaseWorkflow.run`, pausing resumably on recoverable turn faults, and write `report.md`."""
        paused_by_fault = False
        outcome = WorkflowState.STOPPED
        try:
            try:
                outcome = await super().run(workspace_id)
            except* AgentTurnError as faults:
                recoverable = first_recoverable_fault(faults)
                if recoverable is None:
                    raise
                paused_by_fault = True
                if not self.stop_reason:
                    self.stop_reason = str(recoverable)
                self.report_outcome = self.stop_reason
                self.save_checkpoint()
                outcome = WorkflowState.STOPPED
            return outcome
        finally:
            if paused_by_fault:
                self.publish_agent_states(paused_all=True)
            if not self.standby and not self.storage_abandoned:
                if self.task.current_task is not None:
                    outcome_text = (
                        self.report_outcome
                        or (self.task.recorded_stop.reason if self.task.recorded_stop else None)
                        or self.stop_reason
                    )
                    await self.publish_task_report(outcome=outcome_text)
                else:
                    self.flush_usage(
                        active_seconds=self.task.elapsed_seconds,
                        items=self.exploration_pool.list(),
                    )

    async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
        """Coordinate startup intake, standby/resume recovery, and `run_lead_subflow`."""
        if self.resume or self.standby:
            self.restore_saved_checkpoint()
            if self.task.current_task is not None:
                await self.apply_saved_task_quotas(self.task.current_task)

        needs_operator_update = (
            self.resume
            and not self.standby
            and (
                self.task.recorded_stop is not None
                or self.prior_state == WorkflowState.COMPLETED
                or (self.task.current_task is None and self.config.task is None)
            )
        )
        self.can_clear_task_stop = bool(self.resume or self.standby)

        skip_headless_coordinator = (
            not workspace_id
            and not self.standby
            and not needs_operator_update
            and self.task.current_task is not None
        )
        coordinator = (
            None
            if skip_headless_coordinator
            else await self.start_coordinator_or_standby(
                self.coordinator_role_cls,
                workspace_id,
                saved_coordinator_name=self.checkpoint.coordinator_name,
            )
        )

        if not self.standby and not needs_operator_update:
            if self.task.current_task is not None:
                await self.apply_saved_task_quotas(self.task.current_task)
                self.was_activated = True
                self.active_event.set()
            elif self.config.task is not None:
                self.was_activated = True
                self.active_event.set()

        self.subflow_tasks.create_task(self.watch_stop_requests())
        self.subflow_tasks.create_task(self.watch_resume_requests())
        self.subflow_tasks.create_task(self.publish_task_reports())
        if coordinator is not None:
            self.subflow_tasks.create_task(coordinator.receive_task())
        if not self.standby and needs_operator_update:
            self.subflow_tasks.create_task(self.prompt_coordinator_for_resume_decision())

        await self.wait_until_active()
        if self.shutting_down or self.stop_requested.is_set():
            if not self.was_activated and self.prior_state is not None:
                return cast("Literal[WorkflowState.STOPPED] | None", self.prior_state)
            return WorkflowState.STOPPED

        revision = self.task.current_task
        if revision is None:
            revision = await self.task.wait_for_revision()
        if revision is None or self.shutting_down or self.stop_requested.is_set():
            if not self.was_activated and self.prior_state is not None:
                return cast("Literal[WorkflowState.STOPPED] | None", self.prior_state)
            return WorkflowState.STOPPED

        self.was_activated = True
        self.can_clear_task_stop = False
        self.task.start_clock()
        self.save_checkpoint()
        self.request_report_refresh()

        lead_task = asyncio.create_task(self.run_lead_subflow(workspace_id))
        stop_task = asyncio.create_task(self.wait_for_terminal_stop())
        try:
            done, _ = await asyncio.wait(
                {lead_task, stop_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if lead_task in done and not lead_task.cancelled():
                lead_error = lead_task.exception()
                if lead_error is not None:
                    raise lead_error
        finally:
            for background_task in (lead_task, stop_task):
                if not background_task.done():
                    background_task.cancel()
            await asyncio.gather(lead_task, stop_task, return_exceptions=True)
            await self.after_lead_subflow()

        if self.task.recorded_stop is not None or self.operator_pause_reason is not None:
            self.report_outcome = (
                self.task.recorded_stop.reason
                if self.task.recorded_stop is not None
                else self.operator_pause_reason
            )
            if self.task.recorded_stop is not None and not self.task.recorded_stop.is_budget_limit:
                self.retire_active_candidates(self.task.recorded_stop.reason)
            self.save_checkpoint()
            return WorkflowState.STOPPED

        self.retire_active_candidates(self.session_concluded_reason)
        self.workgroups.clear_pending_inboxes()
        self.save_checkpoint()
        return None

    async def close_workflow(self) -> None:
        """Persist checkpoint, freeze the active task clock, and wake waiting monitors on shutdown."""
        if self.was_activated and not self.standby and not self.storage_abandoned:
            self.save_checkpoint()
        self.task.close_submissions()
        self.stop_requested.set()
        self.active_event.set()
        self.operator_interrupt.set()
        self.report_requested.set()

    # ------------------------------------------------------------------
    # Team member provisioning (cross-vendor family preference) & failover
    # ------------------------------------------------------------------

    @property
    def saved_lead_agent_name(self) -> str | None:
        """Read the saved lead agent name (`supervisor_name` / `curator_name`) from `checkpoint`."""
        saved_name = getattr(self.checkpoint, self.lead_checkpoint_field, None)
        return str(saved_name) if isinstance(saved_name, str) and saved_name else None

    def set_saved_lead_agent_name(self, agent_name: str) -> None:
        """Record `agent_name` onto `checkpoint.<lead_checkpoint_field>`."""
        setattr(self.checkpoint, self.lead_checkpoint_field, agent_name)

    def preferred_peer_family(self, peer_group_name: str, peer_cls: type[BaseAgent]) -> str | None:
        """Return the model family of `peer_cls` so `Lead` and `Checker` diversify across vendors."""
        peer_group = self.workgroups.workgroups_by_name.get(peer_group_name)
        if peer_group is not None:
            members = peer_group.members_of_role(peer_cls)
            if members:
                runtime_config = members[0].agent_runtime.agent_config
                return infer_model_family(
                    canonical_harness_name(runtime_config.harness),
                    runtime_config.model,
                )
        revision = self.task.current_task
        if revision is not None:
            effective = self.effective_team_roles(revision.task_submission.agent_team.roles)
            active_allocations = [
                allocation
                for allocation in effective.get(peer_cls.role_name, ())
                if allocation.quota != 0
            ]
            if active_allocations:
                peer_harness = active_allocations[0].harness or self.config.harness_or_default
                return infer_model_family(
                    canonical_harness_name(peer_harness),
                    active_allocations[0].model,
                )
        return None

    async def ensure_role_member[RoleMemberT: BaseAgent](
        self,
        workspace_id: str,
        *,
        workgroup_name: str,
        role_cls: type[RoleMemberT],
        peer_workgroup_name: str,
        peer_cls: type[BaseAgent],
        saved_name: str | None,
    ) -> RoleMemberT:
        """Ensure one live quota-eligible `role_cls` member in `workgroup_name` (preferring cross-family)."""
        group = self.workgroups.ensure(workgroup_name)
        await group.reactivate_members(self)
        if group.agents and not self.agent_scheduler.can_reuse_workgroup(group):
            await group.close_members()
        existing = group.members_of_role(role_cls)
        if existing:
            return existing[0]
        peer_family = (
            None
            if role_cls is peer_cls and workgroup_name == peer_workgroup_name
            else self.preferred_peer_family(peer_workgroup_name, peer_cls)
        )
        return await self.agent_scheduler.create_agent(
            agent_class=role_cls,
            workgroup=group,
            workflow=self,
            workspace_id=workspace_id,
            is_entry_agent=False,
            saved_agent_name=saved_name,
            preferred_exclude_family=peer_family,
        )

    async def ensure_lead_member(self, workspace_id: str) -> BaseAgent:
        """Ensure one live quota-eligible `lead_role_cls` member in `lead_workgroup_name`."""
        lead = await self.ensure_role_member(
            workspace_id,
            workgroup_name=self.lead_workgroup_name,
            role_cls=self.lead_role_cls,
            peer_workgroup_name=self.checker_workgroup_name,
            peer_cls=self.checker_role_cls,
            saved_name=self.saved_lead_agent_name,
        )
        self.set_saved_lead_agent_name(lead.agent_name)
        return lead

    async def ensure_checker_member(self, workspace_id: str) -> BaseAgent:
        """Ensure one live quota-eligible `checker_role_cls` member in `checker_workgroup_name`."""
        checker = await self.ensure_role_member(
            workspace_id,
            workgroup_name=self.checker_workgroup_name,
            role_cls=self.checker_role_cls,
            peer_workgroup_name=self.lead_workgroup_name,
            peer_cls=self.lead_role_cls,
            saved_name=self.checkpoint.checker_name,
        )
        self.checkpoint.checker_name = checker.agent_name
        return checker

    async def failover_exhausted_agent(
        self,
        error: AgentQuotaExhaustedError,
        *,
        required_roles: tuple[type[BaseAgent], ...],
    ) -> bool:
        """Mark the exhausted agent's model depleted and return `True` when a healthy fallback exists."""
        exhausted_agent = error.agent
        if exhausted_agent is not None:
            await self.agent_scheduler.report_quota_exhausted(exhausted_agent, reason=str(error))
            await exhausted_agent.workgroup.discard_member(exhausted_agent)
        if self.agent_scheduler.has_healthy_quota(required_roles):
            logger.warning("Failing over after model quota exhaustion: {}", error)
            return True
        return False

    async def run_resilient_checker_turn[VerdictT](
        self,
        workspace_id: str,
        invoke: Callable[[Any], Awaitable[VerdictT]],
        *,
        explicit_checker: BaseAgent | None = None,
        retry_delay_seconds: float = 30.0,
    ) -> tuple[Any, VerdictT]:
        """Execute `invoke(checker)` with in-place transient backoff and quota failover."""
        transient_failures = 0
        lead_label = self.lead_role_cls.role_name
        while True:
            active_checker = explicit_checker or await self.ensure_checker_member(workspace_id)
            try:
                verdict = await invoke(active_checker)
                return active_checker, verdict
            except AgentTransientTurnError as transient_error:
                transient_failures += 1
                self.save_checkpoint()
                if transient_failures >= self.config.max_attempts:
                    raise
                logger.warning(
                    "Checker audit interrupted by transient error (recovery {}/{}); retrying in {:.0f}s without rerunning {}: {}",
                    transient_failures,
                    self.config.max_attempts,
                    retry_delay_seconds,
                    lead_label,
                    transient_error,
                )
                await asyncio.sleep(retry_delay_seconds)
            except AgentQuotaExhaustedError as quota_error:
                if explicit_checker is not None or not await self.failover_exhausted_agent(
                    quota_error,
                    required_roles=(self.checker_role_cls,),
                ):
                    raise

    # ------------------------------------------------------------------
    # Standby, operator steering, stop handling, and checkpoint helpers
    # ------------------------------------------------------------------

    def paused_checkpoint_members(self) -> set[tuple[str, str]]:
        """Return `(workgroup_name, agent_name)` pairs active at pause when not `COMPLETED`."""
        if self.prior_state == WorkflowState.COMPLETED:
            return set()
        paused: set[tuple[str, str]] = set()
        if self.checkpoint.coordinator_name:
            paused.add((self.config.GLOBAL_WORKGROUP_NAME, self.checkpoint.coordinator_name))
        if lead_name := self.saved_lead_agent_name:
            paused.add((self.lead_workgroup_name, lead_name))
        if self.checkpoint.checker_name:
            paused.add((self.checker_workgroup_name, self.checkpoint.checker_name))
        return paused

    async def activate_from_coordinator(self) -> None:
        """Transition out of `standby` (when needed), restore quotas, and wake `wait_until_active`."""
        if self.task.current_task is not None:
            await self.apply_saved_task_quotas(self.task.current_task)
        await super().activate_from_coordinator()

    async def wait_for_terminal_stop(self) -> None:
        """Block until either `Task.wait_for_stop()` latches or an operator stop is requested."""
        await self.wait_for_first_signal(
            self.task.wait_for_stop(),
            self.stop_requested.wait(),
        )

    def after_operator_stop(self, *, finish_task: bool) -> None:
        """Signal `operator_interrupt` immediately after an operator pause or stop request."""
        _ = finish_task
        self.operator_interrupt.set()

    def notify_operator_interrupt(self) -> None:
        """Wake the lead loop immediately after operator steering or task revision updates."""
        self.operator_interrupt.set()

    async def wake_lead_member(
        self,
        wake_reason: str,
        message: str | None = None,
        *,
        steer: bool = False,
    ) -> None:
        """Deliver or buffer `message` for `lead_role_cls` and signal `operator_interrupt`."""
        lead_group = self.workgroups.workgroups_by_name.get(self.lead_workgroup_name)
        leads = lead_group.members_of_role(self.lead_role_cls) if lead_group is not None else []
        if message:
            delivered = False
            if leads:
                lead = leads[0]
                was_running = lead.state == AgentState.RUNNING
                inbox_before = len(lead.inbox)
                delivered = await self.deliver_agent_notice(
                    lead,
                    message,
                    sender=self.coordinator,
                    steer=steer,
                )
                if delivered and steer and was_running and len(lead.inbox) == inbox_before:
                    return
            if not delivered:
                previous_feedback = self.checkpoint.pending_feedback
                self.checkpoint.pending_feedback = (
                    f"{previous_feedback}\n\n{message}" if previous_feedback else message
                )
        if wake_reason not in self.checkpoint.pending_wake_reasons:
            self.checkpoint.pending_wake_reasons.append(wake_reason)
        self.save_checkpoint()
        self.notify_operator_interrupt()

    def persist_cycle_step(
        self,
        saved_cycle: Mapping[str, object],
        *,
        expected_steering_revision: int,
    ) -> None:
        """Persist `saved_cycle` into `pending_cycle_state` unless live mid-turn steering invalidated it."""
        if self.checkpoint.steering_revision == expected_steering_revision:
            self.checkpoint.pending_cycle_state = dict(saved_cycle)
        self.save_checkpoint()

    def start_resumable_cycle(
        self,
        agent: BaseAgent,
        *,
        revision_number: int,
        cycle_signature: list[object],
        next_review_number: int,
        path_key: str = "review_path",
    ) -> ResumableCycleSession:
        """Hydrate or initialize `pending_cycle_state` and `WatchdogReports` draft for one lead cycle."""
        started_steering_revision = int(self.checkpoint.steering_revision)
        saved_cycle: dict[str, object] = dict(self.checkpoint.pending_cycle_state)
        if saved_cycle.get("context_signature") != cycle_signature:
            saved_cycle = {
                "revision_number": int(revision_number),
                "context_signature": cycle_signature,
            }
            self.checkpoint.pending_cycle_state = dict(saved_cycle)

        saved_path = saved_cycle.get(path_key)
        saved_number = saved_cycle.get("review_number")
        if (
            isinstance(saved_path, str)
            and saved_path
            and isinstance(saved_number, int)
            and saved_number > 0
        ):
            review_number = saved_number
            reports_store = WatchdogReports(self.session_directory)
            rebased_candidate = Path(
                rebase_session_internal_path(
                    saved_path,
                    self.session_directory,
                    include_watchdog_reports=True,
                )
            )
            try:
                is_local_report = rebased_candidate.resolve().is_relative_to(
                    reports_store.directory.resolve()
                )
            except OSError:
                is_local_report = False
            if is_local_report:
                rebased_candidate.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                review_path = rebased_candidate
            else:
                review_path = reports_store.start_review(agent.agent_name, review_number)
            if str(review_path) != saved_path:
                saved_cycle[path_key] = str(review_path)
                self.persist_cycle_step(
                    saved_cycle,
                    expected_steering_revision=started_steering_revision,
                )
        else:
            review_number = next_review_number
            review_path = WatchdogReports(self.session_directory).start_review(
                agent.agent_name,
                review_number,
            )
            saved_cycle["review_number"] = review_number
            saved_cycle[path_key] = str(review_path)
            self.persist_cycle_step(
                saved_cycle,
                expected_steering_revision=started_steering_revision,
            )
        return ResumableCycleSession(
            self,
            agent,
            saved_cycle=saved_cycle,
            started_steering_revision=started_steering_revision,
            review_number=review_number,
            review_path=review_path,
        )

    async def deliver_lead_steering(
        self,
        note: str,
        *,
        interpreted_intent: str | None = None,
        expanded_checks: list[str] | None = None,
    ) -> None:
        """Persist verbatim + interpreted/expanded intent to `shared/operator_intent.md` and wake lead."""
        cleaned = note.strip()
        self.checkpoint.steering_revision += 1
        self.checkpoint.pending_cycle_state.clear()
        record_operator_intent(
            self.session_directory,
            source="Operator steering (`Coordinator`)",
            note=cleaned,
            interpreted_intent=interpreted_intent,
            expanded_checks=expanded_checks,
        )
        self.save_checkpoint()
        message_parts = [f"[Operator steering] {cleaned}"]
        if interpreted_intent and interpreted_intent.strip():
            message_parts.append(f"Interpreted intent: {interpreted_intent.strip()}")
        if expanded_checks:
            clean_checks = [check.strip() for check in expanded_checks if check and check.strip()]
            if clean_checks:
                message_parts.append("Expanded checks: " + "; ".join(clean_checks))
        await self.wake_lead_member(
            "operator_steering",
            "\n".join(message_parts),
            steer=True,
        )

    async def notify_task_revision_updated(self, revision: TaskRevision) -> None:
        """Apply updated role quotas and queue a `task_revision_updated` wakeup for `lead_role_cls`."""
        await self.apply_saved_task_quotas(revision)
        message = (
            f"[Task revision {revision.revision_number} updated] "
            f"Read `{revision.revision_file_path.resolve()}` for the updated requirements and budgets."
        )
        await self.wake_lead_member("task_revision_updated", message, steer=False)

    async def on_external_task_revision(self, revision: TaskRevision) -> None:
        """Apply externally persisted `TaskRevision` updates (such as live UI budget/model edits)."""
        await self.notify_task_revision_updated(revision)
        self.request_report_refresh()

    def retire_active_candidates(self, reason: str) -> None:
        """Archive, retire, and reclaim unfinished candidate checkouts when the session concludes."""
        for item in self.exploration_pool.list():
            if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                self.exploration_pool.update(
                    item.exploration_id,
                    status="retired",
                    branch_stop_reason=reason,
                )
        self.extra_retire_cleanup()
        reclaim_retired_workspaces(
            self.exploration_pool,
            self.workspaces_directory,
            shared_cache=self.shared_cache,
        )

    def restore_saved_checkpoint(self) -> None:
        """Restore saved member names, counters, interrupted confirmations, transcripts, and inboxes."""
        self.checkpoint = cast(
            "CheckpointT", load_pool_checkpoint(self.session_directory, self.checkpoint_cls)
        )
        for item in self.exploration_pool.list():
            if item.exploration_id and item.status == "pending_confirmation":
                self.exploration_pool.update(
                    item.exploration_id,
                    status=self.recover_interrupted_confirmation_status(item),
                )
        self.agent_scheduler.agent_name_counters.update(self.checkpoint.agent_name_counters)
        if self.checkpoint.coordinator_name:
            self.workgroups.global_workgroup.saved_agent_names[
                self.coordinator_role_cls.role_name
            ] = self.checkpoint.coordinator_name
        if lead_name := self.saved_lead_agent_name:
            self.workgroups.ensure(self.lead_workgroup_name).saved_agent_names[
                self.lead_role_cls.role_name
            ] = lead_name
        if self.checkpoint.checker_name:
            self.workgroups.ensure(self.checker_workgroup_name).saved_agent_names[
                self.checker_role_cls.role_name
            ] = self.checkpoint.checker_name
        for member_name, paths in self.checkpoint.retired_records.items():
            workgroup_name, separator, _ = member_name.partition("/")
            group = (
                self.workgroups.global_workgroup
                if not separator or workgroup_name == self.config.GLOBAL_WORKGROUP_NAME
                else self.workgroups.ensure(workgroup_name)
            )
            group.retired_records[member_name] = tuple(
                Path(rebase_session_internal_path(record_path, self.session_directory))
                for record_path in paths
            )
        self.workgroups.restore_pending_inboxes(self.checkpoint.pending_agent_inboxes)
        self.after_checkpoint_restored()

    def save_checkpoint(self) -> None:
        """Persist `self.checkpoint` and active elapsed runtime atomically to `checkpoint.json`."""
        if self.standby or self.storage_abandoned:
            return
        self.task.flush_elapsed()
        retired_records: dict[str, list[str]] = {
            name: list(paths) for name, paths in self.checkpoint.retired_records.items()
        }
        for group in self.workgroups.values():
            for name, paths in group.retired_records.items():
                if paths:
                    existing_paths = retired_records.get(name, [])
                    retired_records[name] = list(
                        dict.fromkeys(
                            (*existing_paths, *(str(record_path) for record_path in paths))
                        )
                    )
        coordinator_role = self.coordinator_role_cls.role_name
        self.checkpoint = self.checkpoint.model_copy(
            update={
                "agent_name_counters": dict(self.agent_scheduler.agent_name_counters),
                "coordinator_name": self.workgroups.global_workgroup.saved_agent_names.get(
                    coordinator_role,
                    self.checkpoint.coordinator_name,
                ),
                "pending_agent_inboxes": self.workgroups.snapshot_pending_inboxes(),
                "retired_records": retired_records,
            }
        )
        save_pool_checkpoint(self.session_directory, self.checkpoint)


class ResumableCycleSession:
    """Crash-safe, steering-invalidated multi-step prompt runner for `LeadCheckerPoolWorkflow` roles.

    Flow:
        `workflow.start_resumable_cycle(...)`
          --> match or reset `checkpoint.pending_cycle_state` against `cycle_signature`
          --> restore or allocate `WatchdogReports.start_review(agent_name, review_number)`
          --> `run_step(...)`:
                +-- cached dict in `saved_cycle` --> `model_cls.model_validate` (zero LLM spend)
                +-- otherwise --> prepend `common/user.j2` once -> `agent.ask(...)` -> `persist_cycle_step`
    """

    def __init__(
        self,
        workflow: LeadCheckerPoolWorkflow[Any],
        agent: BaseAgent,
        *,
        saved_cycle: dict[str, object],
        started_steering_revision: int,
        review_number: int,
        review_path: Path,
    ) -> None:
        """Bind active `workflow`, lead `agent`, hydrated `saved_cycle`, and `review_path`."""
        self.workflow = workflow
        self.agent = agent
        self.saved_cycle = saved_cycle
        self.started_steering_revision = started_steering_revision
        self.review_number = review_number
        self.review_path = review_path
        self.state_card_path = (
            workflow.session_directory
            / workflow.config.RUNTIME_DIR_NAME
            / workflow.config.WORKFLOW_RUNTIME_DIR_NAME
            / "cycle_state_card.md"
        ).resolve()
        self.user_header = workflow.render_role_prompt(
            "common/user.j2",
            {
                "viewer_workgroup": agent.workgroup.workgroup_name,
                "viewer_member": agent.get_full_name(),
            },
        )
        self.header_emitted = False

    def write_state_card(self, lines: Sequence[str], *, max_bytes: int = 1500) -> Path:
        """Persist a compact <=1.5 KB `cycle_state_card.md` for incremental steps and compaction recovery."""
        raw_text = "\n".join(line.rstrip() for line in lines if line is not None).strip() + "\n"
        encoded = raw_text.encode("utf-8")
        if len(encoded) > max_bytes:
            trimmed = encoded[: max_bytes - 24].decode("utf-8", errors="ignore").rstrip()
            raw_text = f"{trimmed}\n...(truncated)\n"
        self.state_card_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(self.state_card_path, raw_text)
        return self.state_card_path

    async def run_step[ModelT: BaseModel](
        self,
        cache_key: str | None,
        model_cls: type[ModelT],
        *,
        template: str,
        context: Mapping[str, object],
        step: str,
        retry_prompt: str,
        validate: Callable[[ModelT], ModelT] | None = None,
        on_restored: Callable[[ModelT], ModelT | None] | None = None,
    ) -> ModelT:
        """Restore `cache_key` from `saved_cycle` if valid, or execute `agent.ask` and checkpoint it."""
        if cache_key is not None:
            raw_cached = self.saved_cycle.get(cache_key)
            if isinstance(raw_cached, dict):
                try:
                    restored = model_cls.model_validate(raw_cached)
                    if on_restored is not None:
                        replaced = on_restored(restored)
                        if replaced is not None:
                            restored = replaced
                    return restored
                except (ValidationError, ToolError) as error:
                    logger.warning(
                        "Evicting stale cached cycle step {} on {}: {}",
                        cache_key,
                        self.agent.get_full_name(),
                        error,
                    )
                    self.saved_cycle.pop(cache_key, None)
                    self.workflow.persist_cycle_step(
                        self.saved_cycle,
                        expected_steering_revision=self.started_steering_revision,
                    )
        rendered_step = self.workflow.render_role_prompt(template, dict(context))
        if self.agent.consume_compaction_notice() and self.state_card_path.is_file():
            with suppress(OSError):
                card_text = self.state_card_path.read_text(encoding="utf-8").strip()
                if card_text:
                    rendered_step = merge_prompts(
                        [
                            f"[Context compacted or reconnected — active cycle state card (`{self.state_card_path}`)]\n{card_text}",
                            rendered_step,
                        ]
                    )
        prompt = self.prefix_user_header_once(rendered_step)
        result = await self.agent.ask(
            prompt,
            model_cls,
            step=step,
            validate=validate,
            retry_prompt=retry_prompt,
        )
        if cache_key is not None:
            self.saved_cycle[cache_key] = result.model_dump(mode="json")
            self.workflow.persist_cycle_step(
                self.saved_cycle,
                expected_steering_revision=self.started_steering_revision,
            )
        return result

    def prefix_user_header_once(self, rendered_step: str) -> str:
        """Prepend `common/user.j2` to the first uncached LLM step executed during this wakeup."""
        if self.header_emitted:
            return rendered_step
        self.header_emitted = True
        return merge_prompts([self.user_header, rendered_step])


def pool_checkpoint_path(session_directory: Path) -> Path:
    """Return `<session>/runtime/workflow/checkpoint.json`."""
    return (
        session_directory.resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / CHECKPOINT_FILENAME
    )


def load_pool_checkpoint[CheckpointT: LeadCheckerCheckpoint](
    session_directory: Path,
    checkpoint_cls: type[CheckpointT],
) -> CheckpointT:
    """Read `checkpoint_cls` from `<session>/runtime/workflow/checkpoint.json` (or default if absent)."""
    path = pool_checkpoint_path(session_directory)
    if not path.is_file():
        return checkpoint_cls()
    raw = json.loads(path.read_text(encoding="utf-8"))
    return checkpoint_cls.model_validate(raw)


def save_pool_checkpoint(session_directory: Path, checkpoint: BaseModel) -> None:
    """Atomically write `checkpoint` to `<session>/runtime/workflow/checkpoint.json`."""
    path = pool_checkpoint_path(session_directory)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(
        path,
        json.dumps(checkpoint.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
    )


async def submit_lead_checker_task(
    task_submission: TaskSubmission,
    *,
    workflow: LeadCheckerPoolWorkflow[Any],
    role_guidance: str,
) -> dict[str, int]:
    """Validate 3-role `Coordinator` + `Lead` + `Checker` allocations and publish `task_submission`."""
    roles = task_submission.agent_team.roles
    coordinator_role = workflow.coordinator_role_cls.role_name
    lead_role = workflow.lead_role_cls.role_name
    checker_role = workflow.checker_role_cls.role_name
    if coordinator_role in roles:
        raise ToolError(
            f"Task declaration was not accepted: omit {coordinator_role} from agent_team.roles "
            f"({coordinator_role} uses the session's entry --harness / --model / --effort)."
        )
    for role_name in roles:
        if role_name not in workflow.agent_scheduler.role_classes:
            available = ", ".join(sorted(workflow.agent_scheduler.role_classes))
            raise ToolError(
                f"Task declaration was not accepted: Unknown agent role {role_name!r}. "
                f"Available roles in `{workflow.workflow_name}`: {available} {role_guidance}"
            )

    has_any_lead = any(
        any(item.quota != 0 for item in roles.get(role_name, ()))
        for role_name in (lead_role, checker_role)
    )
    if not has_any_lead:
        role_label = (
            f"`{checker_role}`" if lead_role == checker_role else f"`{lead_role}` and `{checker_role}`"
        )
        raise ToolError(
            "Task declaration was not accepted: allocate at least one non-zero quota for "
            f"{role_label} in `agent_team.roles`."
        )

    effective_roles = workflow.effective_team_roles(roles)
    for required_role in (lead_role, checker_role):
        if not any(item.quota != 0 for item in effective_roles.get(required_role, ())):
            raise ToolError(
                f"Task declaration was not accepted: agent_team.roles.{required_role} "
                "must contain at least one non-zero allocation."
            )

    had_prior_task = workflow.task.current_task is not None
    _, revision = await commit_coordinator_task_submission(
        workflow,
        task_submission,
        effective_roles,
    )
    await workflow.activate_from_coordinator()
    if had_prior_task:
        await workflow.notify_task_revision_updated(revision)
    else:
        workflow.notify_operator_interrupt()
    return {"revision_number": revision.revision_number}


async def steer_lead_member_tool(
    note: str,
    *,
    interpreted_intent: str | None = None,
    expanded_checks: list[str] | None = None,
    workflow: LeadCheckerPoolWorkflow[Any],
) -> dict[str, str]:
    """Validate active task state and deliver an operator steering note to `workflow.lead_role_cls`."""
    lead_role = workflow.lead_role_cls.role_name
    if (stop_reason := workflow.task.stop_reason) is not None:
        raise ToolError(stop_reason)
    if workflow.task.current_task is None or workflow.task.submissions_closed:
        raise ToolError(f"Submit a task with `submit_task` before steering {lead_role}.")
    await workflow.activate_from_coordinator()
    await workflow.deliver_lead_steering(
        note,
        interpreted_intent=interpreted_intent,
        expanded_checks=expanded_checks,
    )
    return {"steered": note}

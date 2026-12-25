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
import inspect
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
    AllocationProfileTuple,
    ModelSettings,
    infer_model_family,
)
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.coordinator_loop import run_resident_coordinator_loop
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
)
from forersi.workflow_runtimes.member_state_snapshot import build_saved_member_state_entry
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.session_location import rebase_session_internal_path
from forersi.workflow_runtimes.step_tools import StepModelValidator
from forersi.workflow_runtimes.task import Task, TaskRevision, TaskStop, TaskSubmission
from forersi.workflow_runtimes.task_pool_workflow import (
    BaseCoordinatorAgent,
    TaskPoolWorkflow,
    append_decision_ledger_entry,
    commit_coordinator_task_submission,
    record_operator_intent,
    resolve_coordinator_task_submission,
)
from forersi.workflow_runtimes.telemetry_header import write_workflow_telemetry_summary
from forersi.workflow_runtimes.turn1_briefing import (
    HandoffSection,
    Turn1Briefing,
    check_boundary_rotation_due,
    retire_agent_onto_successor_seat,
)
from forersi.workflow_runtimes.turn_errors import (
    AgentQuotaExhaustedError,
    AgentTransientTurnError,
    AgentTurnError,
    first_recoverable_fault,
    is_closed_runtime_turn_race,
)
from forersi.workflow_runtimes.types import BASELINE_ID
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workgroup import InboxNoticeCheckpoint
from forersi.workflow_runtimes.workspace_reclamation import reclaim_retired_workspaces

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
    pending_closeout_candidate_id: str | None = None
    pending_closeout_stop_condition: str | None = None
    pending_closeout_evidence: str | None = None
    pending_closeout_due: bool = False
    coordinator_decision_log: list[str] = Field(default_factory=list)
    coordinator_open_watchpoints: list[str] = Field(default_factory=list)


class LeadCheckerPoolWorkflow[
    CheckpointT: LeadCheckerCheckpoint,
    LeadT: BaseAgent = Any,
    CheckerT: BaseAgent = Any,
](TaskPoolWorkflow):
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
    supports_progress_charts: ClassVar[bool] = False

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
        self.closeout_verdict_event = asyncio.Event()
        self._last_closeout_verdict: tuple[bool, str] | None = None
        self._preferred_role_settings: dict[str, tuple[ModelSettings, AllocationProfileTuple]] = {}

    def has_owned_exploration_pool(self) -> bool:
        """Return `True` when this workflow owns its local session `ExplorationPool` and reports."""
        return self.owns_exploration_pool and getattr(self, "attached_parent", None) is None

    def release_unowned_empty_exploration_pool(self) -> None:
        """Avoid leaving an empty local `lineage.sqlite3` inside sidecars that do not own a pool."""
        local_dir = (self.session_directory / EXPLORATIONS_DIR_NAME).resolve()
        local_db = local_dir / EXPLORATION_DB_FILENAME
        is_local_pool = self.exploration_pool.database_path.resolve() == local_db
        if is_local_pool and not self.exploration_pool.read_only and local_db.is_file():
            is_empty = False
            with suppress(OSError, ValueError):
                is_empty = self.exploration_pool.is_empty()
            if is_empty:
                for suffix in ("", "-wal", "-shm"):
                    with suppress(OSError):
                        Path(f"{local_db}{suffix}").unlink(missing_ok=True)
                with suppress(OSError):
                    if local_dir.is_dir() and not any(local_dir.iterdir()):
                        local_dir.rmdir()
        if is_local_pool and not local_db.is_file() and not self.exploration_pool.read_only:
            self.exploration_pool = ExplorationPool(
                self.session_directory,
                read_only=True,
                elapsed_clock=lambda: self.task.elapsed_seconds,
            )
            self.exploration_pool.on_update = self.request_report_refresh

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
        self.coordinator_decision_log = list(self.checkpoint.coordinator_decision_log)
        self.coordinator_open_watchpoints = list(self.checkpoint.coordinator_open_watchpoints)

    def has_pending_closeout_request(self) -> bool:
        """Return `True` when a Lead/Checker closeout is persisted and awaiting `VERIFY_CLOSEOUT`."""
        return bool(self.checkpoint.pending_closeout_due and self.task.recorded_stop is None)

    def pending_closeout_candidate_id(self) -> str | None:
        """Return the exploration item ID currently awaiting `VERIFY_CLOSEOUT`, if any."""
        return self.checkpoint.pending_closeout_candidate_id

    def describe_pending_closeout_request(self) -> str:
        """Return the persisted closeout evidence summary for `VERIFY_CLOSEOUT` after resume."""
        ev = (self.checkpoint.pending_closeout_evidence or "").strip()
        cond = (self.checkpoint.pending_closeout_stop_condition or "").strip()
        prefix = f"Stop condition `{cond}`: " if cond else "Open-ended closeout confirmation: "
        return prefix + (ev or "Verify deliverables on disk against `shared/operator_intent.md`.")

    def enqueue_coordinator_followup_directions(
        self,
        directions: Sequence[str],
        *,
        source_summary: str = "",
    ) -> None:
        """Feed resident `Coordinator` follow-up directions into `checkpoint.pending_feedback`."""
        cleaned = [d.strip() for d in directions if d and d.strip()]
        if not cleaned:
            return
        bullet_block = cleaned[0] if len(cleaned) == 1 else "\n".join(f"- {d}" for d in cleaned)
        lead_in = f"{source_summary.strip().rstrip('.')}:" if source_summary.strip() else ""
        combined = f"{lead_in}\n{bullet_block}" if lead_in else bullet_block
        existing = (self.checkpoint.pending_feedback or "").strip()
        self.checkpoint.pending_feedback = (
            f"{existing}\n\n{combined}".strip() if existing else combined
        )
        self.checkpoint.pending_wake_reasons.append("coordinator_followup_direction")
        self.operator_interrupt.set()

    async def apply_coordinator_closeout_verdict(
        self,
        *,
        approved: bool,
        summary: str,
        followup_directions: Sequence[str] = (),
    ) -> dict[str, object]:
        """Settle `VERIFY_CLOSEOUT` and wake the in-loop `await_coordinator_closeout_verdict` caller."""
        cid = self.checkpoint.pending_closeout_candidate_id or "closeout"
        stop_cond = self.checkpoint.pending_closeout_stop_condition
        prior_evidence = (self.checkpoint.pending_closeout_evidence or "").strip()
        self.checkpoint.pending_closeout_due = False
        self.checkpoint.pending_closeout_candidate_id = None
        self.checkpoint.pending_closeout_stop_condition = None
        self.checkpoint.pending_closeout_evidence = None
        self.checkpoint.coordinator_decision_log = list(self.coordinator_decision_log)
        self.checkpoint.coordinator_open_watchpoints = list(self.coordinator_open_watchpoints)

        if approved:
            append_decision_ledger_entry(
                self.session_directory,
                candidate_id=cid,
                title="Coordinator closeout verification",
                outcome="approved_closeout",
                rationale=summary,
            )
            if self.task.recorded_stop is None:
                rev = self.task.current_task
                merged_evidence = (
                    f"{prior_evidence}\nCoordinator closeout verification: {summary}".strip()
                    if prior_evidence
                    else summary
                )
                self.task.record_stop(
                    TaskStop(
                        cause="condition",
                        reason=stop_cond if stop_cond else "Coordinator verified final closeout",
                        revision_number=rev.revision_number if rev is not None else 1,
                        evidence=merged_evidence,
                    )
                )
            feedback_text = summary
        else:
            cleaned_dirs = [d.strip() for d in followup_directions if d and d.strip()]
            dir_text = "\n".join(f"- {d}" for d in cleaned_dirs) if cleaned_dirs else f"- {summary}"
            feedback_text = (
                f"Hold off on closing out the session yet — {summary}\n"
                f"Please finish these items before closing out:\n{dir_text}"
            )
            append_decision_ledger_entry(
                self.session_directory,
                candidate_id=cid,
                title="Coordinator closeout verification",
                outcome="rejected_closeout",
                rationale=summary,
                invariant_note="; ".join(cleaned_dirs),
            )
            existing = (self.checkpoint.pending_feedback or "").strip()
            self.checkpoint.pending_feedback = (
                f"{existing}\n\n{feedback_text}".strip() if existing else feedback_text
            )
            self.checkpoint.pending_wake_reasons.append("coordinator_closeout_rejected")

        self._last_closeout_verdict = (approved, feedback_text)
        self.save_checkpoint()
        self.closeout_verdict_event.set()
        return {"approved": approved, "summary": summary}

    async def await_coordinator_closeout_verdict(
        self,
        *,
        candidate_id: str | None,
        stop_condition: str | None,
        evidence: str,
        summary: str,
    ) -> tuple[bool, str]:
        """Request `VERIFY_CLOSEOUT` in-place inside `run_lead_subflow` without killing managed inner sessions."""
        if not self.is_resident_coordinator_enabled() or self.coordinator is None:
            if self.task.recorded_stop is None:
                rev = self.task.current_task
                self.task.record_stop(
                    TaskStop(
                        cause="condition",
                        reason=stop_condition
                        if stop_condition
                        else "Workflow deliverable verified",
                        revision_number=rev.revision_number if rev is not None else 1,
                        evidence=evidence,
                    )
                )
            return True, evidence

        self.closeout_verdict_event.clear()
        self._last_closeout_verdict = None
        if not self.checkpoint.pending_closeout_due:
            self.checkpoint.pending_closeout_candidate_id = candidate_id
            self.checkpoint.pending_closeout_stop_condition = stop_condition
            self.checkpoint.pending_closeout_evidence = evidence
            self.checkpoint.pending_closeout_due = True
            self.save_checkpoint()
        self.emit_coordinator_event(
            kind="closeout_request",
            source=self.workflow_name,
            candidate_id=self.checkpoint.pending_closeout_candidate_id,
            coalesce_key="active_closeout",
            summary=summary,
        )

        verdict_wait = asyncio.create_task(self.closeout_verdict_event.wait())
        stop_req_wait = asyncio.create_task(self.stop_requested.wait())
        task_stop_wait = asyncio.create_task(self.task.wait_for_stop())
        try:
            await asyncio.wait(
                {verdict_wait, stop_req_wait, task_stop_wait},
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for waiter in (verdict_wait, stop_req_wait, task_stop_wait):
                if not waiter.done():
                    waiter.cancel()
            await asyncio.gather(
                verdict_wait, stop_req_wait, task_stop_wait, return_exceptions=True
            )

        if self._last_closeout_verdict is not None:
            return self._last_closeout_verdict
        if self.task.recorded_stop is not None:
            return True, self.task.recorded_stop.reason
        return False, "Closeout verification interrupted before verdict."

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
    async def finalize_paused_session_stop(cls, session_directory: Path, reason: str) -> None:
        """Finalize an already-paused session offline when terminated from `forersi stop` or the UI."""
        task = Task(session_directory, auto_start_clock=False)
        if task.current_task is None:
            return
        stop = task.record_operator_stop(reason.strip())
        db_path = session_directory / "explorations" / "lineage.sqlite3"
        has_owned_pool = cls.owns_exploration_pool or db_path.is_file()
        pool = ExplorationPool(
            session_directory,
            read_only=not has_owned_pool,
            elapsed_clock=lambda: task.elapsed_seconds,
        )
        if has_owned_pool:
            pool.clear_open_active_work_spans()
            for item in pool.list():
                if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                    pool.update(
                        item.exploration_id,
                        status="retired",
                        branch_stop_reason=stop.reason,
                    )
        await cls.cleanup_stopped_session_resources(
            session_directory,
            reason=f"Workflow finalized (operator): {stop.reason}",
            retire=True,
        )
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
        await asyncio.to_thread(
            cls.finalize_stopped_pool_artifacts,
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
            if name != coordinator_role
            and (name in self.agent_roles or name in self.companion_role_names)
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
            donor = next(
                (alloc for allocs in normalized.values() for alloc in allocs if alloc.quota != 0),
                None,
            )
            if donor is not None:
                fallback = donor.model_copy(
                    update={"quota": 1, "specialty": "", "skills": (), "knowledge_bases": ()}
                )
            else:
                allocation_kwargs: dict[str, object] = {
                    "model": self.config.entry_model or "gpt-5.4",
                    "effort": self.config.entry_effort or "medium",
                    "quota": 1,
                }
                if self.config.harness in ("pi", "codex", "claude", "agy", "antigravity"):
                    allocation_kwargs["harness"] = self.config.harness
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
            and any(
                member.state == AgentState.RUNNING
                for member in tuple(checker_group.agents.values())
            )
        )
        meta: dict[str, object] = {}
        if pending_ids:
            meta["pool_queues"] = {self.checker_workgroup_name: pending_ids}
        if (
            pending_ids or checker_running
        ) and self.lead_workgroup_name != self.checker_workgroup_name:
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
                if self.task.current_task is not None and self.has_owned_exploration_pool():
                    outcome_text = (
                        self.report_outcome
                        or (self.task.recorded_stop.reason if self.task.recorded_stop else None)
                        or self.stop_reason
                    )
                    await self.publish_task_report(outcome=outcome_text)
                else:
                    self.flush_usage(
                        active_seconds=self.task.elapsed_seconds,
                        items=(
                            self.exploration_pool.list()
                            if self.has_owned_exploration_pool()
                            else ()
                        ),
                    )

    async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
        """Coordinate startup intake, standby/resume recovery, and `run_lead_subflow`."""
        if not self.has_owned_exploration_pool():
            self.release_unowned_empty_exploration_pool()
        if self.resume or self.standby:
            self.restore_saved_checkpoint()
            if self.task.current_task is not None and not self.subworkflow_reparse_task:
                await self.apply_saved_task_quotas(self.task.current_task)

        needs_operator_update = (
            bool(workspace_id)
            and self.subworkflow_pane_prefix is None
            and self.resume
            and not self.standby
            and (
                self.task.recorded_stop is not None
                or self.prior_state == WorkflowState.COMPLETED
                or (self.task.current_task is None and self.config.task is None)
            )
        )
        self.can_clear_task_stop = bool(self.resume or self.standby)

        has_interactive_subworkflow_coordinator = bool(
            workspace_id and self.checkpoint.coordinator_name
        )
        skip_subworkflow_coordinator = (
            not self.is_resident_coordinator_enabled()
            and (not workspace_id or self.subworkflow_pane_prefix is not None)
            and not has_interactive_subworkflow_coordinator
            and not self.standby
            and not needs_operator_update
            and self.task.current_task is not None
            and not self.subworkflow_reparse_task
        )
        coordinator = (
            None
            if skip_subworkflow_coordinator
            else await self.start_coordinator_or_standby(
                self.coordinator_role_cls,
                workspace_id,
                saved_coordinator_name=self.checkpoint.coordinator_name,
            )
        )

        if not self.standby and not needs_operator_update:
            if self.task.current_task is not None and not self.subworkflow_reparse_task:
                await self.apply_saved_task_quotas(self.task.current_task)
                self.was_activated = True
                self.active_event.set()
                self.request_workspace_reclamation()
            elif self.config.task is not None:
                self.was_activated = True
                self.active_event.set()
                self.request_workspace_reclamation()

        self.subflow_tasks.create_task(self.watch_stop_requests())
        self.subflow_tasks.create_task(self.watch_resume_requests())
        if self.has_owned_exploration_pool():
            self.subflow_tasks.create_task(self.publish_task_reports())
        if coordinator is not None and self.is_resident_coordinator_enabled():
            receive_task_worker = (
                self.subflow_tasks.create_task(coordinator.receive_task())
                if self.subworkflow_reparse_task
                else None
            )
            if not self.subworkflow_reparse_task:
                self.subflow_tasks.create_task(run_resident_coordinator_loop(self, coordinator))
        else:
            receive_task_worker = (
                self.subflow_tasks.create_task(coordinator.receive_task())
                if coordinator is not None
                else None
            )
        if not self.standby and needs_operator_update:
            self.subflow_tasks.create_task(self.prompt_coordinator_for_resume_decision())

        await self.wait_until_active()
        if self.shutting_down or self.stop_requested.is_set():
            if not self.was_activated and self.prior_state is not None:
                return cast("Literal[WorkflowState.STOPPED] | None", self.prior_state)
            return WorkflowState.STOPPED

        if self.subworkflow_reparse_task and receive_task_worker is not None:
            stop_waiter = asyncio.create_task(self.wait_for_terminal_stop())
            try:
                done, _ = await asyncio.wait(
                    {receive_task_worker, stop_waiter},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if receive_task_worker in done and not receive_task_worker.cancelled():
                    receive_error = receive_task_worker.exception()
                    if receive_error is not None:
                        raise receive_error
                    if not self.shutting_down and not self.stop_requested.is_set():
                        self.subworkflow_reparse_task = False
                        if coordinator is not None and self.is_resident_coordinator_enabled():
                            self.subflow_tasks.create_task(
                                run_resident_coordinator_loop(self, coordinator)
                            )
            finally:
                stop_waiter.cancel()
                with suppress(asyncio.CancelledError):
                    await stop_waiter
        if self.subworkflow_reparse_task:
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
        if self.has_owned_exploration_pool():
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
            self.exploration_pool.clear_open_active_work_spans()
            self.save_checkpoint()
        await super().close_workflow()
        self.closeout_verdict_event.set()
        self.operator_interrupt.set()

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
        prior_names = [m.agent_name for m in group.members_of_role(role_cls)]
        await group.reactivate_members(self)
        for existing_member in list(group.members_of_role(role_cls)):
            if existing_member.agent_runtime.closed or existing_member.state.is_terminal:
                await group.discard_member(existing_member)
                continue
            await existing_member.retire_if_over_quota()
        if (
            group.agents
            and not self.agent_scheduler.can_reuse_workgroup(group)
            and self.agent_scheduler.has_healthy_role_quota(role_cls)
        ):
            await group.close_members()
        existing = [
            m
            for m in group.members_of_role(role_cls)
            if not m.agent_runtime.closed and not m.state.is_terminal
        ]
        if existing:
            return existing[0]
        retired_short = {
            full_key.partition("/")[2] or full_key for full_key in group.retired_records
        }
        group_saved = group.saved_agent_names.get(role_cls.role_name)
        effective_saved_name = saved_name
        if (
            group_saved
            and group_saved not in group.agents
            and group_saved not in retired_short
            and (
                effective_saved_name is None
                or effective_saved_name in prior_names
                or effective_saved_name in retired_short
            )
        ):
            effective_saved_name = group_saved
        elif (prior_names or (effective_saved_name and effective_saved_name in retired_short)) and (
            effective_saved_name is None
            or effective_saved_name in prior_names
            or effective_saved_name in retired_short
        ):
            seed_name = effective_saved_name or prior_names[-1]
            effective_saved_name = group.allocate_successor_member_name(seed_name)
            group.saved_agent_names[role_cls.role_name] = effective_saved_name
        peer_family = (
            None
            if role_cls is peer_cls and workgroup_name == peer_workgroup_name
            else self.preferred_peer_family(peer_workgroup_name, peer_cls)
        )
        pref_entry = self._preferred_role_settings.get(role_cls.role_name)
        pref_settings: ModelSettings | None = pref_entry[0] if pref_entry is not None else None
        pref_profile: AllocationProfileTuple | None = (
            pref_entry[1] if pref_entry is not None else None
        )
        if (pref_settings is None or pref_profile is None) and effective_saved_name:
            saved_cfg = self.resolve_saved_member_agent_config(
                role_cls.role_name,
                effective_saved_name,
            )
            if saved_cfg is not None:
                if pref_settings is None:
                    pref_settings = (
                        canonical_harness_name(saved_cfg.harness),
                        saved_cfg.model,
                        saved_cfg.effort,
                    )
                if pref_profile is None and (
                    saved_cfg.specialty or saved_cfg.skills or saved_cfg.knowledge_bases
                ):
                    pref_profile = (
                        saved_cfg.specialty,
                        saved_cfg.skills,
                        saved_cfg.knowledge_bases,
                    )
        while True:
            try:
                return await self.agent_scheduler.create_agent(
                    agent_class=role_cls,
                    workgroup=group,
                    workflow=self,
                    workspace_id=workspace_id,
                    is_entry_agent=False,
                    saved_agent_name=effective_saved_name,
                    preferred_settings=pref_settings,
                    preferred_profile=pref_profile,
                    preferred_exclude_family=peer_family,
                )
            except AgentQuotaExhaustedError as quota_error:
                if await self.failover_exhausted_agent(
                    quota_error,
                    required_roles=(role_cls,),
                ):
                    effective_saved_name = group.saved_agent_names.get(
                        role_cls.role_name,
                        effective_saved_name,
                    )
                    continue
                raise

    async def ensure_lead_member(self, workspace_id: str) -> LeadT:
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
        return cast("LeadT", lead)

    async def ensure_checker_member(self, workspace_id: str) -> CheckerT:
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
        return cast("CheckerT", checker)

    async def failover_exhausted_agent(
        self,
        error: AgentQuotaExhaustedError,
        *,
        required_roles: tuple[type[BaseAgent], ...],
    ) -> bool:
        """Mark the exhausted agent's model depleted; replace only when healthy backup quota exists."""
        exhausted_agent = error.agent

        def assign_successor_role_name() -> None:
            if exhausted_agent is None:
                return
            prior_name = exhausted_agent.agent_name
            successor_name = exhausted_agent.workgroup.allocate_successor_member_name(prior_name)
            if self.saved_lead_agent_name == prior_name:
                setattr(self.checkpoint, self.lead_checkpoint_field, successor_name)
                exhausted_agent.workgroup.saved_agent_names[exhausted_agent.role_name] = (
                    successor_name
                )
            if self.checkpoint.checker_name == prior_name:
                self.checkpoint.checker_name = successor_name
                exhausted_agent.workgroup.saved_agent_names[exhausted_agent.role_name] = (
                    successor_name
                )

        replaced = await self.resolve_quota_exhaustion(
            exhausted_agent,
            error,
            required_roles=required_roles,
            before_replace=assign_successor_role_name,
        )
        if replaced:
            logger.warning("Failing over after model quota exhaustion: {}", error)
        return replaced

    async def run_resilient_checker_turn[VerdictT](
        self,
        workspace_id: str,
        invoke: Callable[[CheckerT], Awaitable[VerdictT]],
        *,
        explicit_checker: CheckerT | None = None,
        retry_delay_seconds: float = 30.0,
    ) -> tuple[CheckerT, VerdictT]:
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
            except RuntimeError as rt_err:
                if explicit_checker is None and is_closed_runtime_turn_race(
                    rt_err,
                    active_checker,
                    workflow_stopping=(
                        self.shutting_down or self.stop_requested.is_set() or self.task.should_stop
                    ),
                ):
                    if active_checker.agent_name in active_checker.workgroup.agents:
                        await active_checker.workgroup.discard_member(active_checker)
                    continue
                raise

    # ------------------------------------------------------------------
    # Standby, operator steering, stop handling, and checkpoint helpers
    # ------------------------------------------------------------------

    def lead_saved_idle_state(self) -> str:
        """Return the running idle state (`'waiting'` or `'sleeping'`) for an uninstantiated lead member."""
        return "sleeping"

    def saved_live_member_states(self) -> dict[tuple[str, str], str]:
        """Return `(workgroup_name, agent_name) -> state` for active checkpointed members on resume."""
        if self.prior_state == WorkflowState.COMPLETED and not self.active_event.is_set():
            return {}
        states: dict[tuple[str, str], str] = {}
        if self.checkpoint.coordinator_name:
            states[self.config.GLOBAL_WORKGROUP_NAME, self.checkpoint.coordinator_name] = "ready"
        if lead_name := self.saved_lead_agent_name:
            states[self.lead_workgroup_name, lead_name] = self.lead_saved_idle_state()
        if self.checkpoint.checker_name:
            states[self.checker_workgroup_name, self.checkpoint.checker_name] = "sleeping"
        return states

    def _default_unspawned_lead_name(self) -> str | None:
        """Return the reserved lead member name before Turn-1 instantiation when lead quota is active."""
        if self.saved_lead_agent_name:
            return self.saved_lead_agent_name
        lead_group = self.workgroups.workgroups_by_name.get(self.lead_workgroup_name)
        if lead_group is not None and lead_group.agents:
            return None
        if self.task.current_task is None:
            return None
        effective = self.effective_team_roles(
            self.task.current_task.task_submission.agent_team.roles
        )
        if not any(alloc.quota != 0 for alloc in effective.get(self.lead_role_cls.role_name, ())):
            return None
        return f"{self.lead_role_cls.role_name.lower()}-1"

    def saved_workgroup_member_names(self, workgroup_name: str) -> tuple[str, ...]:
        """Return saved or reserved lead/checker member names awaiting lazy instantiation."""
        names = list(super().saved_workgroup_member_names(workgroup_name))
        if workgroup_name == self.lead_workgroup_name:
            if lead_name := self._default_unspawned_lead_name():
                names.append(lead_name)
        elif workgroup_name == self.checker_workgroup_name and self.checkpoint.checker_name:
            names.append(self.checkpoint.checker_name)
        return tuple(dict.fromkeys(name for name in names if name))

    def uninstantiated_member_state_entries(
        self,
        *,
        paused_all: bool = False,
    ) -> Sequence[dict[str, object]]:
        """Return `agent_states.json` member entries for saved lead/checker members not yet spawned."""
        if self.prior_state == WorkflowState.COMPLETED and not self.active_event.is_set():
            return ()
        entries: list[dict[str, object]] = []
        lead_name = self.saved_lead_agent_name or (
            self._default_unspawned_lead_name()
            if self.enclosing_parent_workflow is not None
            else None
        )
        if lead_name:
            lead_group = self.workgroups.workgroups_by_name.get(self.lead_workgroup_name)
            if lead_group is None or lead_name not in lead_group.agents:
                obs_cid = getattr(self.checkpoint, "observing_candidate_id", None)
                item_ids = (str(obs_cid),) if isinstance(obs_cid, str) and obs_cid else ()
                entries.append(
                    build_saved_member_state_entry(
                        self,
                        workgroup=self.lead_workgroup_name,
                        agent_name=lead_name,
                        role_name=self.lead_role_cls.role_name,
                        state=self.lead_saved_idle_state(),
                        item_ids=item_ids,
                        paused_all=paused_all,
                    )
                )
        if checker_name := self.checkpoint.checker_name:
            checker_group = self.workgroups.workgroups_by_name.get(self.checker_workgroup_name)
            if checker_group is None or checker_name not in checker_group.agents:
                entries.append(
                    build_saved_member_state_entry(
                        self,
                        workgroup=self.checker_workgroup_name,
                        agent_name=checker_name,
                        role_name=self.checker_role_cls.role_name,
                        state="sleeping",
                        paused_all=paused_all,
                    )
                )
        return entries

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

    def compaction_reanchor_paths(self, agent: BaseAgent) -> tuple[Path, ...]:
        """Prioritize `runtime/workflow/cycle_state_card.md` ahead of generic session files."""
        if agent.role_name == "Checker":
            return ()
        state_card = self.workflow_runtime_directory / "cycle_state_card.md"
        priority = [state_card] if state_card.is_file() else []
        for extra in super().compaction_reanchor_paths(agent):
            if extra not in priority:
                priority.append(extra)
        return tuple(priority)

    def handoff_sections(self, agent: BaseAgent) -> tuple[HandoffSection, ...]:
        """Include `cycle_state_card.md` active state and carryover open items for lead handoffs."""
        if agent.role_name == "Checker":
            return ()
        sections = list(super().handoff_sections(agent))
        state_card = self.workflow_runtime_directory / "cycle_state_card.md"
        if state_card.is_file():
            with suppress(OSError):
                card_lines = [
                    line.rstrip()
                    for line in state_card.read_text(encoding="utf-8").splitlines()
                    if line.strip() and line.strip() != "# Active Cycle State Card"
                ]
                if card_lines:
                    sections.append(
                        ("Previous Cycle State & Carryover Open Items", tuple(card_lines))
                    )
        return tuple(sections)

    async def rotate_lead_if_needed(
        self,
        agent: BaseAgent | None,
        *,
        next_reasons: Sequence[str] = (),
        allow_active_worktree_relay: bool = False,
        force_relay: bool = False,
        relay_reason: str = "",
        relay_briefing: Turn1Briefing | None = None,
    ) -> bool:
        """Rotate `agent` at a settled cycle boundary or clean active-worktree slice relay."""
        if (
            agent is None
            or self.shutting_down
            or bool(self.checkpoint.pending_feedback)
            or any(reason.startswith("checker_") for reason in next_reasons)
        ):
            return False
        if not allow_active_worktree_relay:
            if (
                self.checkpoint.pending_cycle_state
                or any(reason.startswith("continue_") for reason in next_reasons)
                or any(nid != BASELINE_ID for nid in agent.active_usage_node_ids() if nid)
            ):
                return False
            if self.has_owned_exploration_pool():
                with suppress(OSError, ValueError):
                    if any(
                        item.exploration_id
                        and item.exploration_id != BASELINE_ID
                        and item.status in ACTIVE_EXPLORATION_STATUSES
                        for item in self.exploration_pool.list()
                    ):
                        return False
        effective_reason = relay_reason
        if not force_relay:
            detected_reason = check_boundary_rotation_due(agent)
            if detected_reason is None:
                return False
            effective_reason = effective_reason or detected_reason

        prior_name = agent.agent_name
        role_name = agent.role_name
        cfg = agent.agent_runtime.agent_config
        prior_slot = self.agent_scheduler.active_agents.get(agent)
        prior_settings: ModelSettings = (
            prior_slot[1]
            if prior_slot is not None
            else (canonical_harness_name(cfg.harness), cfg.model, cfg.effort)
        )
        self._preferred_role_settings[role_name] = (
            prior_settings,
            (agent.specialty, cfg.skills),
        )
        workgroup = agent.workgroup
        successor_name = await retire_agent_onto_successor_seat(
            agent,
            reason=effective_reason or f"compactions={agent.observed_compaction_events}",
            briefing=relay_briefing,
        )
        if role_name == self.lead_role_cls.role_name and self.saved_lead_agent_name in (
            None,
            prior_name,
        ):
            self.set_saved_lead_agent_name(successor_name)
        workgroup.saved_agent_names[role_name] = successor_name
        self.save_checkpoint()
        self.publish_agent_states()
        return True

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
            if is_local_report and rebased_candidate.name not in set(
                reports_store.published_names()
            ):
                rebased_candidate.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                review_path = rebased_candidate
            else:
                review_number = reports_store.next_available_review_number(
                    agent.agent_name,
                    review_number,
                )
                saved_cycle["review_number"] = review_number
                review_path = reports_store.start_review(agent.agent_name, review_number)
            if str(review_path) != saved_path or saved_cycle.get("review_number") != saved_number:
                saved_cycle[path_key] = str(review_path)
                self.persist_cycle_step(
                    saved_cycle,
                    expected_steering_revision=started_steering_revision,
                )
        else:
            reports_store = WatchdogReports(self.session_directory)
            review_number = reports_store.next_available_review_number(
                agent.agent_name,
                next_review_number,
            )
            review_path = reports_store.start_review(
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

    async def relay_operator_intent_update(
        self,
        notice: str,
        *,
        sender: str = "coordinator",
    ) -> list[str]:
        """Wake an idle lead loop after an `operator_intent.md` update without preempting active turns."""
        _ = sender
        if not notice.strip() or self.shutting_down:
            return []
        if "operator_intent_updated" not in self.checkpoint.pending_wake_reasons:
            self.checkpoint.pending_wake_reasons.append("operator_intent_updated")
        self.save_checkpoint()
        self.notify_operator_interrupt()
        return []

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
            source="User note (`Coordinator`)",
            note=cleaned,
            interpreted_intent=interpreted_intent,
            expanded_checks=expanded_checks,
        )
        self.save_checkpoint()
        message_parts = [cleaned]
        if interpreted_intent and interpreted_intent.strip():
            message_parts.append(interpreted_intent.strip())
        if expanded_checks:
            clean_checks = [check.strip() for check in expanded_checks if check and check.strip()]
            if clean_checks:
                message_parts.append("Make sure we cover: " + "; ".join(clean_checks))
        await self.wake_lead_member(
            "operator_steering",
            "\n".join(message_parts),
            steer=True,
        )

    def live_protected_workspace_ids(self) -> set[str]:
        """Protect active or observed candidate checkouts during background workspace reclamation."""
        protected = super().live_protected_workspace_ids()
        for attr_name in ("active_candidate_id", "observing_candidate_id"):
            raw_val = getattr(self.checkpoint, attr_name, None)
            if isinstance(raw_val, str) and raw_val.strip():
                protected.add(raw_val.strip())
        return protected

    async def notify_task_revision_updated(
        self,
        revision: TaskRevision,
        *,
        previous: TaskRevision | None = None,
    ) -> None:
        """Apply updated role quotas, retire idle over-quota members, and wake idle lead only on requirement deltas."""
        await self.apply_saved_task_quotas(revision)
        for wg_name in dict.fromkeys((self.lead_workgroup_name, self.checker_workgroup_name)):
            if (group := self.workgroups.workgroups_by_name.get(wg_name)) is not None:
                for member in tuple(group.agents.values()):
                    await member.retire_if_over_quota()
        if previous is not None and self.same_task_requirements(previous, revision):
            self.save_checkpoint()
            return
        if "task_revision_updated" not in self.checkpoint.pending_wake_reasons:
            self.checkpoint.pending_wake_reasons.append("task_revision_updated")
        self.save_checkpoint()
        self.notify_operator_interrupt()

    async def on_external_task_revision(self, revision: TaskRevision) -> None:
        """Apply externally persisted `TaskRevision` updates (such as live UI budget/model edits)."""
        prior_revision = (
            self.task.task_revisions[-2] if len(self.task.task_revisions) >= 2 else None
        )
        await self.notify_task_revision_updated(revision, previous=prior_revision)
        self.request_report_refresh()

    def retire_active_candidates(self, reason: str) -> None:
        """Archive, retire, and reclaim unfinished candidate checkouts when the session concludes."""
        if not self.exploration_pool.read_only:
            for item in self.exploration_pool.list():
                if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                    self.exploration_pool.update(
                        item.exploration_id,
                        status="retired",
                        branch_stop_reason=reason,
                    )
        self.extra_retire_cleanup()
        if not self.exploration_pool.read_only:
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
        if not self.exploration_pool.read_only:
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

    def telemetry_progress_lines(self) -> tuple[str, ...]:
        """Return optional workflow-owned progress bullets projected into `telemetry_summary.json`."""
        return ()

    def snapshot_checkpoint_for_save(self) -> CheckpointT | None:
        """Refresh `self.checkpoint` in memory from live workgroup and coordinator state on the event loop."""
        if self.standby or self.storage_abandoned:
            return None
        retired_records: dict[str, list[str]] = {
            name: list(paths) for name, paths in self.checkpoint.retired_records.items()
        }
        for group in tuple(self.workgroups.values()):
            for name, paths in tuple(group.retired_records.items()):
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
                "coordinator_decision_log": list(self.coordinator_decision_log),
                "coordinator_open_watchpoints": list(self.coordinator_open_watchpoints),
            }
        )
        return self.checkpoint

    def flush_checkpoint_snapshot(self, snapshot: CheckpointT) -> None:
        """Write an immutable `snapshot` of `self.checkpoint` and active elapsed time atomically to disk."""
        if self.standby or self.storage_abandoned:
            return
        self.task.flush_elapsed()
        save_pool_checkpoint(self.session_directory, snapshot)
        if self.has_owned_exploration_pool():
            write_workflow_telemetry_summary(
                self.session_directory,
                self.telemetry_progress_lines(),
                uses_experimenter="Experimenter" in self.agent_roles,
            )

    def save_checkpoint(self) -> None:
        """Persist `self.checkpoint` and active elapsed runtime atomically to `checkpoint.json`."""
        snapshot = self.snapshot_checkpoint_for_save()
        if snapshot is not None:
            self.flush_checkpoint_snapshot(snapshot)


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
        self.header_emitted = False

    def read_carryover_items(self) -> list[str]:
        """Parse persisted `## Carryover Open Items` bullets from `self.state_card_path` if present."""
        if not self.state_card_path.is_file():
            return []
        try:
            text = self.state_card_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return []
        items: list[str] = []
        in_carryover = False
        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if stripped.startswith("## "):
                in_carryover = stripped == "## Carryover Open Items"
                continue
            if in_carryover and stripped.startswith("- "):
                cleaned = stripped[2:].strip()
                if cleaned and cleaned not in items:
                    items.append(cleaned)
        return items

    def write_state_card(
        self,
        lines: Sequence[str],
        *,
        carryover_items: Sequence[str] | None = None,
        max_bytes: int = 2500,
    ) -> Path:
        """Persist `<=2.5 KB` `cycle_state_card.md` keeping `## Active Cycle` and `## Carryover Open Items`."""
        resolved_carryover = (
            self.read_carryover_items()
            if carryover_items is None
            else list(
                dict.fromkeys(
                    " ".join(str(entry).split())[:180]
                    for entry in carryover_items
                    if str(entry).strip()
                )
            )
        )
        active_lines = [line.rstrip() for line in lines if line is not None and line.strip()]
        if not active_lines:
            active_lines = ["- (no active cycle details)"]
        rendered = format_bounded_state_card(
            active_lines=active_lines,
            carryover_items=resolved_carryover,
            max_bytes=max(256, max_bytes),
        )
        self.state_card_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(self.state_card_path, rendered)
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
        validate: StepModelValidator[ModelT] | None = None,
        on_restored: Callable[[ModelT], ModelT | None] | None = None,
        prompt_tail_builder: Callable[[str], str | Awaitable[str]] | None = None,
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
        prompt = self.prefix_user_header_once(rendered_step)
        if prompt_tail_builder is not None:
            tail_result = prompt_tail_builder(prompt)
            prompt = await tail_result if inspect.isawaitable(tail_result) else tail_result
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
        user_header = self.workflow.render_role_prompt(
            "common/user.j2",
            {
                "viewer_workgroup": self.agent.workgroup.workgroup_name,
                "viewer_member": self.agent.get_full_name(),
            },
        )
        return merge_prompts([user_header, rendered_step])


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
    task_submission: TaskSubmission | None,
    submission_file: str | None = None,
    *,
    workflow: LeadCheckerPoolWorkflow[Any],
    role_guidance: str,
) -> dict[str, int]:
    """Validate 3-role `Coordinator` + `Lead` + `Checker` allocations and publish `task_submission`."""
    resolved_submission = resolve_coordinator_task_submission(
        task_submission,
        submission_file,
        session_directory=workflow.session_directory,
    )
    roles = resolved_submission.agent_team.roles
    coordinator_role = workflow.coordinator_role_cls.role_name
    lead_role = workflow.lead_role_cls.role_name
    checker_role = workflow.checker_role_cls.role_name
    if coordinator_role in roles:
        raise ToolError(
            f"Task declaration was not accepted: omit {coordinator_role} from agent_team.roles "
            f"({coordinator_role} uses the session's entry --harness / --model / --effort)."
        )
    allowed_roles = {
        *workflow.agent_scheduler.role_classes,
        *workflow.agent_scheduler.companion_role_names,
    }
    for role_name in roles:
        if role_name not in allowed_roles:
            available = ", ".join(sorted(allowed_roles))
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
            f"`{checker_role}`"
            if lead_role == checker_role
            else f"`{lead_role}` and `{checker_role}`"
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
    previous, revision = await commit_coordinator_task_submission(
        workflow,
        resolved_submission,
        effective_roles,
    )
    await workflow.activate_from_coordinator()
    if had_prior_task:
        await workflow.notify_task_revision_updated(revision, previous=previous)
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


def truncate_utf8_text(text: str, max_bytes: int) -> str:
    """Truncate `text` safely on a UTF-8 boundary within `max_bytes`."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    if max_bytes <= 4:
        return encoded[:max_bytes].decode("utf-8", errors="ignore")
    return encoded[: max_bytes - 3].decode("utf-8", errors="ignore").rstrip() + "..."


def format_bounded_state_card(
    *,
    active_lines: Sequence[str],
    carryover_items: Sequence[str],
    max_bytes: int,
) -> str:
    """Format `## Active Cycle` and `## Carryover Open Items` within `max_bytes` without losing tail fields."""

    def render_sections(active_section_lines: Sequence[str], carry_lines: Sequence[str]) -> str:
        blocks = ["## Active Cycle", *active_section_lines]
        if carry_lines:
            blocks.extend(["", "## Carryover Open Items", *(f"- {item}" for item in carry_lines)])
        return "\n".join(blocks).rstrip() + "\n"

    active_list = list(active_lines)
    carry_list = list(carryover_items[:12])
    full_text = render_sections(active_list, carry_list)
    if len(full_text.encode("utf-8")) <= max_bytes:
        return full_text

    # Reserve up to 45% of the budget for carryover items when present so unresolved cross-cycle
    # defects never vanish when the active cycle section grows long.
    carry_budget = int(max_bytes * 0.45) if carry_list else 0
    kept_carry: list[str] = []
    if carry_list:
        carry_header_bytes = len(b"\n\n## Carryover Open Items\n")
        used_carry = carry_header_bytes
        for item in carry_list:
            clipped = truncate_utf8_text(item, 140)
            line_bytes = len(f"- {clipped}\n".encode())
            if used_carry + line_bytes > carry_budget and kept_carry:
                break
            kept_carry.append(clipped)
            used_carry += line_bytes

    carry_block_bytes = (
        len(
            ("\n\n## Carryover Open Items\n" + "\n".join(f"- {c}" for c in kept_carry)).encode(
                "utf-8"
            )
        )
        if kept_carry
        else 0
    )
    active_budget = max(128, max_bytes - carry_block_bytes - len(b"## Active Cycle\n\n"))
    # Preserve the first and last lines of `active_list` while trimming middle lines if needed.
    kept_active: list[str] = []
    if len(active_list) <= 2:
        per_line = max(48, active_budget // max(1, len(active_list)))
        kept_active = [truncate_utf8_text(line, per_line) for line in active_list]
    else:
        head_line = truncate_utf8_text(active_list[0], min(220, active_budget // 3))
        tail_line = truncate_utf8_text(active_list[-1], min(220, active_budget // 3))
        middle_budget = active_budget - len(f"{head_line}\n{tail_line}\n".encode())
        kept_middle: list[str] = []
        used_middle = 0
        omitted_middle = False
        for mid_line in active_list[1:-1]:
            clipped = truncate_utf8_text(mid_line, 200)
            line_bytes = len(f"{clipped}\n".encode())
            if used_middle + line_bytes + 24 > middle_budget:
                omitted_middle = True
                break
            kept_middle.append(clipped)
            used_middle += line_bytes
        kept_active = [head_line, *kept_middle]
        if omitted_middle:
            kept_active.append("- ...(middle lines omitted)")
        kept_active.append(tail_line)

    result = render_sections(kept_active, kept_carry)
    while len(result.encode("utf-8")) > max_bytes and len(kept_carry) > 1:
        kept_carry.pop()
        result = render_sections(kept_active, kept_carry)
    while len(result.encode("utf-8")) > max_bytes and len(kept_active) > 1:
        kept_active.pop(max(0, len(kept_active) - 2))
        result = render_sections(kept_active, kept_carry)
    if len(result.encode("utf-8")) > max_bytes:
        result = truncate_utf8_text(result.rstrip(), max_bytes - 1) + "\n"
    return result

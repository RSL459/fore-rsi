# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared `Task` + `ExplorationPool` workflow base class and `Coordinator` lifecycle primitives.

Both Layer-1 task workflows (`TaskDefaultWorkflow`, `TaskInferenceWorkflow`) and Layer-2 RSI workflows
(`RsiDefaultWorkflow`) operate over the same session stores (`Task`, `ExplorationPool`,
`SharedDocs`, `KnowledgeBase`), standby/resume/stop control files, singleflight `report.md` /
`frontier_brief.md` publishing, and entry `Coordinator` task intake. `TaskPoolWorkflow` and
`BaseCoordinatorAgent` own that shared session lifecycle in one place so concrete workflows only
implement their role orchestration and domain validation rules.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar, Literal, TypeVar

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError

from forersi.agent_runtimes import canonical_harness_name, get_agent_runtime_class
from forersi.agent_runtimes.authentication import (
    STANDBY_HARNESS_MODELS,
    has_fast_local_harness_credentials,
)
from forersi.agent_runtimes.base_runtime import member_pane_key
from forersi.agent_runtimes.pricing import resolve_model_pricing
from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.agent_runtimes.usage import (
    MemberUsage,
    SessionUsageSummary,
    TokenUsage,
    build_session_usage_summary,
    collect_session_usage,
    format_token_count,
    format_usd,
    save_session_usage,
)
from forersi.config import (
    AgentConfig,
    CanonicalHarness,
    Config,
    WorkflowConfig,
    user_pricing_path,
)
from forersi.reporting.frontier_brief import FRONTIER_BRIEF_FILENAME
from forersi.reporting.task_report import write_task_report
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import merge_prompts, render_prompt_from_dirs
from forersi.utils.terminal import call_terminal_rpc, run_terminal, terminal_session_snapshot
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.base_agent import (
    TURN_RUNTIME_EXCEPTIONS,
    AgentState,
    BaseAgent,
    ExpectedToolCalls,
    first_recoverable_fault,
)
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.exploration_pool import ExplorationPool
from forersi.workflow_runtimes.knowledge_base import KnowledgeBase
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.session_snapshots import (
    snapshot_external_baseline_workspace,
    snapshot_portable_harness_storage,
)
from forersi.workflow_runtimes.task import (
    Task,
    TaskConstraints,
    TaskRevision,
    TaskSubmission,
    check_team_backends_ready,
    find_unpriced_budget_models,
)
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspace_patches import reclaim_retired_workspaces

CoordinatorT = TypeVar("CoordinatorT", bound="BaseAgent")

OPERATOR_INTENT_FILENAME = "operator_intent.md"
DECISION_LEDGER_FILENAME = "decision_ledger.md"
OPERATOR_INTENT_STATE_FILENAME = ".operator-intent-revision.json"
COORDINATOR_PROMPTS_FILENAME = ".coordinator-prompts.jsonl"
LEAD_STANDBY_ROLE_NAMES: frozenset[str] = frozenset(
    {"Supervisor", "Maintainer", "Checker", "Watchdog", "Auditor", "Curator"}
)

__all__ = [
    "COORDINATOR_PROMPTS_FILENAME",
    "DECISION_LEDGER_FILENAME",
    "BaseCoordinatorAgent",
    "TaskPoolWorkflow",
    "append_decision_ledger_entry",
    "commit_coordinator_task_submission",
    "coordinator_transcript_paths",
    "decision_ledger_file_path",
    "enqueue_coordinator_prompt",
    "operator_intent_digest",
    "operator_intent_file_path",
    "read_operator_intent_revision",
    "record_operator_intent",
    "resume_pool_workflow",
    "stop_pool_workflow",
]


class TaskPoolWorkflow(BaseWorkflow):
    """Shared `Task` + `ExplorationPool` workflow lifecycle, standby/resume control, and reporting.

    Lifecycle owned by `TaskPoolWorkflow`:
        `__init__` --> bind `Task`, `ExplorationPool`, `SharedDocs`, `KnowledgeBase`, & report dirty triggers
        `start_coordinator_or_standby`
            +-- `self.standby` --> dormant `Coordinator` + `mount_saved_member_panes`
            +-- active launch  --> focused entry `Coordinator`
        background watchers:
            `watch_stop_requests`   --> `.stop-request` (`pause` | `finish`) -> `request_operator_stop`
            `watch_resume_requests` --> `.resume-request` -> auto-activate or wake `Coordinator`
            `publish_task_reports`  --> singleflight shielded `write_task_report` + `flush_usage`
    """

    supports_standby = True
    WORKSPACES_DIR_NAME: ClassVar[str] = "workspaces"

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        """Initialize shared session stores, standby/stop events, and coalesced report triggers."""
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.workspaces_directory = (self.session_directory / self.WORKSPACES_DIR_NAME).resolve()
        self.overview_report_path = (self.session_directory / "report.md").resolve()
        self.task = Task(self.session_directory, auto_start_clock=False)
        self.exploration_pool = ExplorationPool(
            self.session_directory,
            elapsed_clock=lambda: self.task.elapsed_seconds,
        )
        self.frontier_brief_path = (
            self.exploration_pool.directory / FRONTIER_BRIEF_FILENAME
        ).resolve()
        self.knowledge_base = KnowledgeBase(
            self.session_directory,
            builtin_roots=self.knowledge_base_dirs,
        )
        self.coordinator: Any = None
        self.active_event = asyncio.Event()
        self.was_activated = False
        self.stop_requested = asyncio.Event()
        self.operator_pause_reason: str | None = None
        self.can_clear_task_stop = False
        self.resume_guidance_sent = False
        self.report_requested = asyncio.Event()
        self.report_lock = asyncio.Lock()
        self.report_dirty_seq = 0
        self.report_flushed_seq = 0
        self.last_published_kb_sig: tuple[tuple[str, int, int], ...] = ()
        self.report_outcome: str | None = None
        self.cached_standby_targets: tuple[tuple[CanonicalHarness, str, str], ...] | None = None
        self.external_coordinator_queue: asyncio.Queue[str] = asyncio.Queue()
        self.external_coordinator_worker: asyncio.Task[None] | None = None
        self.exploration_pool.on_update = self.request_report_refresh
        self.knowledge_base.on_update = self.request_report_refresh

    async def start_coordinator_or_standby(
        self,
        coordinator_class: type[CoordinatorT],
        workspace_id: str,
        *,
        saved_coordinator_name: str | None = None,
    ) -> CoordinatorT:
        """Start `coordinator_class` live, or mount dormant standby panes when `self.standby` is set."""
        from forersi.agent_runtimes.saved_transcript import mount_saved_member_panes

        if self.standby:
            expected_coord = saved_coordinator_name or coordinator_class.role_name.lower()
            coord_key = member_pane_key(
                self.workgroups.global_workgroup.workgroup_name, expected_coord
            )
            await self.focus_work_progress_if_viewing_key(coord_key)
            coordinator, _ = await asyncio.gather(
                self.start_entry_agent(
                    coordinator_class,
                    workspace_id,
                    focus_pane=False,
                    dormant=True,
                    initial_state=AgentState.PAUSED,
                ),
                mount_saved_member_panes(
                    self.session_directory.name,
                    self.session_directory,
                    workspace_id,
                    paused_members=self.paused_checkpoint_members(),
                    role_configs=self.saved_standby_role_configs(),
                    skip_members=(
                        (self.workgroups.global_workgroup.workgroup_name, expected_coord),
                    ),
                ),
            )
            coordinator.on_entry_activated = self.on_standby_coordinator_activated
        else:
            coordinator = await self.start_entry_agent(
                coordinator_class,
                workspace_id,
                focus_pane=True,
                initial_state=None,
            )
            if self.resume:
                await mount_saved_member_panes(
                    self.session_directory.name,
                    self.session_directory,
                    workspace_id,
                    default_state="sleeping",
                    role_configs=self.saved_standby_role_configs(),
                    skip_members=(
                        (
                            self.workgroups.global_workgroup.workgroup_name,
                            coordinator.agent_name,
                        ),
                    ),
                )
        self.coordinator = coordinator
        self.workgroups.global_workgroup.saved_agent_names[coordinator_class.role_name] = (
            coordinator.agent_name
        )
        if not self.standby:
            self.save_checkpoint()
        return coordinator

    async def focus_work_progress_if_viewing_key(self, managed_key: str) -> None:
        """Move attached viewport focus back to `Work progress` before mounting `managed_key` in standby `PAUSED`.

        Ensures a session transitioning directly from active execution into `standby` presents
        `Work progress` while `coordinator` rests dormant in `PAUSED`, so clicking `coordinator`
        in the sidebar reliably emits `pane.focused` and wakes its interactive CLI into `READY`.
        """
        session_name = self.session_directory.name
        with suppress(Exception):
            snapshot = await terminal_session_snapshot(session_name)
            if snapshot is None:
                return
            raw_viewed = snapshot.get("viewed_pane_ids")
            raw_panes = snapshot.get("panes")
            if not isinstance(raw_viewed, list) or not isinstance(raw_panes, list):
                return
            viewed_ids = {str(v) for v in raw_viewed}
            coord_pane_id = next(
                (
                    str(entry["pane_id"])
                    for entry in raw_panes
                    if isinstance(entry, dict)
                    and entry.get("managed_key") == managed_key
                    and entry.get("pane_id")
                ),
                None,
            )
            if coord_pane_id is None or coord_pane_id not in viewed_ids:
                return
            progress_pane_id = next(
                (
                    str(entry["pane_id"])
                    for entry in raw_panes
                    if isinstance(entry, dict)
                    and entry.get("managed_key") == Config.WORK_PROGRESS_PANE_KEY
                    and entry.get("pane_id")
                ),
                None,
            )
            if (
                progress_pane_id
                and progress_pane_id != coord_pane_id
                and await call_terminal_rpc(
                    session_name, "pane.focus", {"pane_id": progress_pane_id}
                )
                is None
            ):
                await run_terminal(
                    ["pane", "focus", progress_pane_id], session_name, capture_output=True
                )

    def on_standby_coordinator_activated(self) -> None:
        """Greet and orient the user when clicking the dormant `PAUSED` Coordinator wakes it to `READY`."""
        if (
            self.shutting_down
            or self.active_event.is_set()
            or self.resume_guidance_sent
            or (
                self.task.current_task is None
                and self.task.recorded_stop is None
                and not self.stop_reason
            )
        ):
            return
        self.subflow_tasks.create_task(self.prompt_coordinator_for_resume_decision())

    def paused_checkpoint_members(self) -> set[tuple[str, str]]:
        """Return `(workgroup_name, agent_name)` pairs active at pause when not `COMPLETED`."""
        return set()

    def effective_team_roles(
        self,
        roles: Mapping[str, list[AgentAllocation]],
    ) -> dict[str, list[AgentAllocation]]:
        """Normalize declared role allocations into effective `AgentScheduler` role tables."""
        return {name: list(allocs) for name, allocs in roles.items()}

    async def resolve_standby_harness_targets(
        self,
    ) -> tuple[tuple[CanonicalHarness, str, str], ...]:
        """Discover locally installed and authenticated standby `(harness, lead_model, pool_model)` targets.

        Cached per workflow process so multi-hour runs automatically fail over across other
        locally signed-in backends (`codex`, `claude`, `antigravity`, `pi`) without pausing or
        dropping warm compute reservations when one harness hits a rolling quota window.
        """
        if self.cached_standby_targets is not None:
            return self.cached_standby_targets
        if os.environ.get("FORERSI_ENABLE_STANDBY_FAILOVER") != "1":
            self.cached_standby_targets = ()
            return ()

        fast_candidates: list[tuple[CanonicalHarness, str, str]] = []
        for hk, lead_m, pool_m in STANDBY_HARNESS_MODELS:
            installed, has_creds = has_fast_local_harness_credentials(hk)
            if installed and has_creds:
                fast_candidates.append((hk, lead_m, pool_m))

        async def verify_candidate(
            candidate: tuple[CanonicalHarness, str, str],
        ) -> tuple[CanonicalHarness, str, str] | None:
            hk, lead_m, pool_m = candidate
            rt_cls = get_agent_runtime_class(hk)
            try:
                async with asyncio.timeout(5.0):
                    lead_ok = await rt_cls.can_open_standby(model=lead_m)
                    pool_ok = (
                        lead_ok if pool_m == lead_m else await rt_cls.can_open_standby(model=pool_m)
                    )
                if lead_ok and pool_ok:
                    return candidate
            except Exception:
                return None
            return None

        verified = (
            await asyncio.gather(*(verify_candidate(cand) for cand in fast_candidates))
            if fast_candidates
            else ()
        )
        self.cached_standby_targets = tuple(item for item in verified if item is not None)
        return self.cached_standby_targets

    async def with_standby_harness_allocations(
        self,
        effective_roles: Mapping[str, Sequence[AgentAllocation]],
        *,
        constraints: TaskConstraints | None = None,
    ) -> dict[str, list[AgentAllocation]]:
        """Append `quota=0` standby allocations for verified signed-in fallback harnesses onto active roles."""
        normalized: dict[str, list[AgentAllocation]] = {
            role_name: list(allocs) for role_name, allocs in effective_roles.items()
        }
        targets = await self.resolve_standby_harness_targets()
        if not targets:
            return normalized

        require_priced = constraints is not None and constraints.cost_budget is not None
        blocked_harnesses: set[str] = set(self.agent_scheduler.exhausted_harnesses)
        blocked_harnesses.update(self.task.exhausted_harness_budgets())
        if constraints is not None:
            for raw_harness_key, harness_budget in constraints.harness_budgets.items():
                normalized_harness_key = canonical_harness_name(raw_harness_key)
                if harness_budget.token_budget == 0 or (
                    harness_budget.cost_budget is not None and harness_budget.cost_budget <= 0.0
                ):
                    blocked_harnesses.add(normalized_harness_key)

        default_harness = canonical_harness_name(self.default_agent_config.harness)
        for role_name, allocs in normalized.items():
            if role_name == "Coordinator" or not any(item.quota != 0 for item in allocs):
                continue
            present = {
                canonical_harness_name(item.harness)
                if item.harness is not None
                else default_harness
                for item in allocs
            }
            is_lead_role = role_name in LEAD_STANDBY_ROLE_NAMES
            for hk, lead_m, pool_m in targets:
                if hk in present or hk in blocked_harnesses:
                    continue
                chosen_model = lead_m if is_lead_role else pool_m
                if require_priced and resolve_model_pricing(chosen_model) is None:
                    continue
                allocs.append(
                    AgentAllocation(
                        harness=hk,
                        model=chosen_model,
                        effort="high",
                        quota=0,
                    )
                )
                present.add(hk)
        return normalized

    async def apply_saved_task_quotas(self, revision: TaskRevision) -> None:
        """Restore `AgentScheduler` role quotas and context thresholds from `revision`."""
        sub = revision.task_submission
        team = sub.agent_team
        if sub.constraints.auto_resume_on_quota_reset is not None:
            self.config.auto_resume_on_quota_reset = bool(
                sub.constraints.auto_resume_on_quota_reset
            )
        if team.elastic_slots is not None:
            self.config.elastic_slots = bool(team.elastic_slots)
        effective = await self.with_standby_harness_allocations(
            self.effective_team_roles(team.roles),
            constraints=sub.constraints,
        )
        async with self.agent_scheduler.role_quota_update(
            effective,
            context_window_tokens=team.effective_context_window_tokens,
            auto_compact_percent=team.effective_auto_compact_percent,
            elastic_slots=team.elastic_slots,
        ):
            pass

    async def on_external_task_revision(self, revision: TaskRevision) -> None:
        """Apply externally persisted `TaskRevision` updates (such as live UI budget/model edits)."""
        await self.apply_saved_task_quotas(revision)
        sync_live_session_record_flags(self)
        self.request_report_refresh()

    def extra_prompt_context(self) -> dict[str, Any]:
        """Return extra template variables exposed to every `render_role_prompt` call."""
        return {}

    def render_role_prompt(
        self,
        template: str,
        context: Mapping[str, Any] | None = None,
        *,
        exploration_id: str | None = None,
    ) -> str:
        """Render `template` from `prompts_dirs` with shared session paths and stores."""
        _ = exploration_id
        merged: dict[str, Any] = {
            "session_directory": self.session_directory,
            "workspaces_directory": self.workspaces_directory,
            "shared_directory": self.shared_directory,
            "shared_docs": self.shared_docs,
            "shared_cache": self.shared_cache,
            "knowledge_base": self.knowledge_base,
            "overview_report_path": self.overview_report_path,
            "frontier_brief_path": self.frontier_brief_path,
            "reference_sessions": self.reference_sessions,
            **self.extra_prompt_context(),
        }
        if context:
            merged.update(context)
        return render_prompt_from_dirs(template, self.prompts_dirs, merged)

    async def activate_from_coordinator(self) -> None:
        """Promote a standby or awaiting-update workflow into live `RUNNING` execution."""
        self.operator_pause_reason = None
        self.stop_reason = None
        self.can_clear_task_stop = False
        if self.standby:
            self.standby = False
            self.resume = True
        if self.on_resumed is not None:
            self.on_resumed()
        if self.coordinator is not None and self.coordinator.state == AgentState.PAUSED:
            await self.coordinator.set_state(AgentState.READY)
        self.was_activated = True
        self.active_event.set()
        self.save_checkpoint()

    async def wait_until_active(self) -> None:
        """Block until `active_event` or `stop_requested` fires."""
        if self.active_event.is_set() or self.stop_requested.is_set():
            return
        await self.wait_for_first_signal(
            self.active_event.wait(),
            self.stop_requested.wait(),
        )

    @staticmethod
    async def wait_for_first_signal(*signals: Coroutine[Any, Any, object]) -> None:
        """Wait for the first coroutine in `signals` to finish and cancel/drain all siblings."""
        waiters = tuple(asyncio.create_task(sig) for sig in signals)
        try:
            await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for waiter in waiters:
                if not waiter.done():
                    waiter.cancel()
            await asyncio.gather(*waiters, return_exceptions=True)

    def before_finish_operator_stop(self) -> None:
        """Run subclass preparation before recording a terminal operator `TaskStop`."""

    def after_operator_stop(self, *, finish_task: bool) -> None:
        """Wake subclass monitors after `request_operator_stop` latches shutdown."""
        _ = finish_task

    def request_operator_stop(
        self,
        reason: str,
        *,
        finish_task: bool = False,
    ) -> Literal["paused", "finished"]:
        """Record a resumable operator pause (`finish_task=False`) or task stop (`finish_task=True`)."""
        cleaned = reason.strip() or ("Stopped by operator" if finish_task else "Paused by operator")
        if finish_task and self.task.current_task is not None:
            self.before_finish_operator_stop()
            self.standby = False
            self.was_activated = True
            stop = self.task.record_operator_stop(cleaned)
            self.stop_reason = stop.reason
            self.report_outcome = stop.reason
            mode: Literal["paused", "finished"] = "finished"
        else:
            if self.was_activated or self.prior_state != WorkflowState.COMPLETED:
                self.operator_pause_reason = f"Paused by user request: {cleaned}"
                self.stop_reason = self.operator_pause_reason
            mode = "paused"
        self.shutting_down = True
        self.task.close_submissions()
        self.stop_requested.set()
        self.active_event.set()
        self.report_requested.set()
        self.after_operator_stop(finish_task=finish_task)
        return mode

    async def watch_stop_requests(self) -> None:
        """Watch `<session>/runtime/.stop-request`, external task revisions, and Coordinator steering."""
        request_file = WorkflowRunner.stop_request_path(self.session_directory)
        while not self.shutting_down:
            ext_rev = self.task.reload_external_revisions()
            if ext_rev is not None and self.active_event.is_set() and not self.shutting_down:
                await self.on_external_task_revision(ext_rev)
            self.collect_external_coordinator_prompts()
            if request_file.is_file():
                try:
                    raw = request_file.read_text(encoding="utf-8", errors="replace").strip().lower()
                except OSError:
                    raw = "pause"
                finally:
                    request_file.unlink(missing_ok=True)
                finish_task = raw == "finish"
                reason = "Stopped from UI" if finish_task else "Paused from UI"
                self.request_operator_stop(reason, finish_task=finish_task)
                return
            await asyncio.sleep(WorkflowConfig.STOP_POLL_INTERVAL_SECONDS)

    def collect_external_coordinator_prompts(self) -> None:
        """Drain `<session>/runtime/.coordinator-prompts.jsonl` into `self.coordinator` turns."""
        queue_file = coordinator_prompts_path(self.session_directory)
        if (
            self.shutting_down
            or self.standby
            or self.coordinator is None
            or not queue_file.is_file()
        ):
            return
        drain_path = queue_file.with_name(f"{COORDINATOR_PROMPTS_FILENAME}.draining")
        try:
            queue_file.replace(drain_path)
            raw_lines = drain_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return
        finally:
            with suppress(OSError):
                drain_path.unlink(missing_ok=True)

        queued_any = False
        for line in raw_lines:
            stripped = line.strip()
            if not stripped:
                continue
            prompt_text = ""
            try:
                payload = json.loads(stripped)
                if isinstance(payload, dict):
                    prompt_text = str(payload.get("prompt") or "").strip()
            except json.JSONDecodeError:
                prompt_text = stripped
            if not prompt_text:
                continue
            record_operator_intent(
                self.session_directory,
                source="coordinator_console",
                note=prompt_text,
            )
            self.external_coordinator_queue.put_nowait(prompt_text)
            queued_any = True

        if queued_any and (
            self.external_coordinator_worker is None or self.external_coordinator_worker.done()
        ):
            self.external_coordinator_worker = self.subflow_tasks.create_task(
                self.run_external_coordinator_turns()
            )

    async def run_external_coordinator_turns(self) -> None:
        """Execute externally submitted operator prompts sequentially on `self.coordinator`."""
        while not self.shutting_down and not self.external_coordinator_queue.empty():
            prompt_text = await self.external_coordinator_queue.get()
            coordinator = self.coordinator
            if coordinator is None or self.shutting_down:
                return
            try:
                await coordinator.run_unstructured_turn(prompt_text, step="operator_message")
            except TURN_RUNTIME_EXCEPTIONS as error:
                logger.warning("External Coordinator prompt turn failed: {}", error)
                if not self.shutting_down and coordinator.state == AgentState.FAILED:
                    await coordinator.set_state(coordinator.idle_state)

    async def watch_resume_requests(self) -> None:
        """Watch `<session>/runtime/.resume-request` and client presence while in standby."""
        request_file = WorkflowRunner.resume_request_path(self.session_directory)
        while not self.active_event.is_set() and not self.shutting_down:
            self.task.reload_external_revisions()
            if request_file.is_file():
                try:
                    try:
                        req_mode = (
                            request_file.read_text(encoding="utf-8", errors="replace")
                            .strip()
                            .lower()
                        )
                    except OSError:
                        req_mode = "resume"
                    can_auto_run = (
                        req_mode != "coordinator"
                        and (self.task.current_task is not None or self.config.task is not None)
                        and self.task.recorded_stop is None
                        and self.prior_state != WorkflowState.COMPLETED
                    )
                    if can_auto_run:
                        problem = await check_team_backends_ready(self)
                        if problem is None:
                            await self.activate_from_coordinator()
                            return
                        if self.coordinator is not None:
                            self.coordinator.add_to_inbox(
                                f"Cannot auto-resume session: {problem} Run `forersi resume` in a "
                                "terminal to authenticate interactively, or update `agent_team.roles` "
                                "with `submit_task`."
                            )
                    if self.coordinator is not None:
                        if self.coordinator.state == AgentState.PAUSED:
                            await self.coordinator.set_state(AgentState.READY)
                        await self.coordinator.agent_runtime.activate_for_viewer()
                        terminal_id = self.coordinator.agent_runtime.terminal_id
                        if terminal_id is not None:
                            await run_terminal(
                                ["agent", "focus", terminal_id],
                                self.coordinator.agent_runtime.terminal_session_name,
                                capture_output=True,
                            )
                        self.subflow_tasks.create_task(
                            self.prompt_coordinator_for_resume_decision()
                        )
                finally:
                    request_file.unlink(missing_ok=True)
            if await self.should_exit_unattached_standby(is_active=self.active_event.is_set()):
                self.stop_requested.set()
                return
            await asyncio.sleep(WorkflowConfig.STOP_POLL_INTERVAL_SECONDS)

    def build_resume_notice(
        self,
        needs_operator_update: bool,
        *,
        default_completion_reason: str = "Prior workflow run finished.",
        idle_resume_actions: str = "call `resume_workflow` or `submit_task` to continue.",
    ) -> str:
        """Build a concise `[Session recovery]` summary orienting the resumed `Coordinator`."""
        items = self.exploration_pool.list()
        counts: dict[str, int] = {}
        for item in items:
            counts[item.status] = counts.get(item.status, 0) + 1
        summary = (
            ", ".join(f"{status}={count}" for status, count in sorted(counts.items())) or "empty"
        )
        revision = self.task.current_task
        rev_text = (
            f"task revision {revision.revision_number} ({revision.revision_file_path.resolve()})"
            if revision is not None
            else "no accepted task yet"
        )
        elapsed = f"{self.task.elapsed_seconds:.1f}s"
        usage_note = ""
        if self.task.used_tokens > 0:
            cost_suffix = (
                f" ({format_usd(self.task.used_cost_usd)})" if self.task.used_cost_usd > 0 else ""
            )
            usage_note = (
                f"; accumulated usage: {format_token_count(self.task.used_tokens)} tokens"
                f"{cost_suffix}"
            )
        recorded_stop = self.task.recorded_stop
        reason = (
            recorded_stop.reason
            if recorded_stop is not None
            else (self.stop_reason or default_completion_reason)
        )
        if recorded_stop is None:
            next_action = idle_resume_actions
        elif recorded_stop.cause == "operator":
            next_action = (
                "call `resume_workflow` to continue under the current task, or `submit_task` "
                "to revise requirements."
            )
        elif recorded_stop.cause in ("deadline", "budget"):
            next_action = (
                "call `submit_task` with an updated `time_budget`, `token_budget`, "
                "or `cost_budget` to continue."
            )
        else:
            next_action = (
                "call `submit_task` with updated `stop_conditions` or budgets to continue."
            )
        if self.standby:
            mode = (
                f"Session is paused in standby ({reason}). Team execution remains paused until "
                f"the user confirms how to proceed; once confirmed, {next_action}"
            )
        elif needs_operator_update:
            mode = (
                f"Session resumed in interactive mode ({reason}). Wait for the user's "
                f"instructions, then {next_action}"
            )
        else:
            mode = "Session resumed; in-flight workgroups and tasks are continuing."
        return (
            f"[Session recovery] Prior state: {self.prior_state or 'unknown'}; {rev_text}; "
            f"accumulated active runtime: {elapsed}{usage_note}; pool items: {summary}. {mode}"
        )

    async def prompt_coordinator_for_resume_decision(self) -> None:
        """Greet the operator in the Coordinator pane when a stopped/completed task needs guidance."""
        coordinator = self.coordinator
        if (
            self.resume_guidance_sent
            or coordinator is None
            or self.shutting_down
            or self.active_event.is_set()
        ):
            return
        self.resume_guidance_sent = True
        coordinator.inbox = [
            entry
            for entry in coordinator.inbox
            if not str(entry.get("message", "")).startswith("[Session recovery]")
        ]
        notice = self.build_resume_notice(needs_operator_update=True)
        prompt = (
            f"{notice}\n\n"
            "Briefly summarize in 1-2 sentences why this session previously stopped and ask the "
            "user how they would like to proceed (do not call `resume_workflow` or `submit_task` "
            "until the user confirms their choice)."
        )
        try:
            await coordinator.run_unstructured_turn(prompt, step="resume_guidance")
        except TURN_RUNTIME_EXCEPTIONS as error:
            logger.warning("Coordinator resume greeting skipped after turn error: {}", error)

    def on_usage_updated(self, summary: SessionUsageSummary) -> None:
        """Enforce cumulative whole-task and per-harness `token_budget` / `cost_budget` caps."""
        if self.shutting_down:
            return
        self.task.record_usage(
            total_tokens=summary.total.total_tokens,
            cost_usd=summary.total.cost_usd,
            by_harness=summary.by_harness,
        )
        for hk, reason in self.task.exhausted_harness_budgets().items():
            if hk not in self.agent_scheduler.exhausted_harnesses:
                self.subflow_tasks.create_task(self.handle_harness_budget_exhausted(hk, reason))

    async def handle_harness_budget_exhausted(self, harness_key: str, reason: str) -> None:
        """Fail over active role quotas off `harness_key`, or pause if no healthy harness remains."""
        has_fallback = await self.agent_scheduler.report_harness_exhausted(harness_key, reason)
        if not has_fallback and not self.shutting_down:
            self.stop_reason = (
                f"Per-harness budget reached ({reason}) and no fallback harness is configured."
            )
            self.operator_pause_reason = self.stop_reason
            self.report_outcome = self.stop_reason
            self.shutting_down = True
            self.task.close_submissions()
            self.stop_requested.set()
            self.active_event.set()
            self.report_requested.set()
            self.after_operator_stop(finish_task=False)

    def request_report_refresh(self) -> None:
        """Mark `<session>/report.md` dirty and wake the background report publisher."""
        self.report_dirty_seq += 1
        self.report_requested.set()

    async def ensure_fresh_report(self) -> Path:
        """Flush `<session>/report.md` and `explorations/frontier_brief.md` when dirty or missing."""
        if self.task.current_task is not None and (
            self.report_requested.is_set()
            or self.report_flushed_seq < self.report_dirty_seq
            or self.knowledge_base.session_signature() != self.last_published_kb_sig
            or not self.overview_report_path.is_file()
            or not self.frontier_brief_path.is_file()
        ):
            needed_seq = max(1, self.report_dirty_seq + 1)
            self.report_dirty_seq = needed_seq
            self.report_requested.clear()
            await self.publish_task_report(min_seq=needed_seq)
        return self.overview_report_path

    def live_selecting_focuses(self) -> tuple[str, ...]:
        """Return live pre-registration focus announcements from active direction-selecting agents."""
        return ()

    async def refresh_frontier_brief(self) -> None:
        """Refresh `explorations/frontier_brief.md` serialized under `report_lock`."""
        from forersi.reporting.frontier_brief import write_frontier_brief

        if self.storage_abandoned:
            return
        revision = self.task.current_task
        if revision is None:
            return
        async with self.report_lock:
            focuses = self.live_selecting_focuses()
            with suppress(OSError, ValueError):
                await asyncio.to_thread(
                    write_frontier_brief,
                    self.exploration_pool,
                    revision.task_submission.goal,
                    outcome=self.report_outcome,
                    usage=self.cached_usage_summary,
                    knowledge_base=self.knowledge_base,
                    selecting_focuses=focuses,
                )

    async def publish_task_reports(self) -> None:
        """Coalesce `ExplorationPool` update signals and refresh `report.md` in the background."""
        while not self.shutting_down:
            self.report_requested.clear()
            ok = await self.publish_task_report(min_seq=max(1, self.report_dirty_seq))
            if self.shutting_down:
                return
            if (not ok and not self.report_requested.is_set()) or (
                self.report_flushed_seq >= self.report_dirty_seq
            ):
                await self.report_requested.wait()

    async def publish_task_report(
        self,
        *,
        outcome: str | None = None,
        min_seq: int | None = None,
    ) -> bool:
        """Render `<session>/report.md`, `explorations/frontier_brief.md`, `runtime/usage.json`, and charts."""
        if self.storage_abandoned:
            return True
        revision = self.task.current_task
        if revision is None:
            return True
        effective_outcome = outcome if outcome is not None else self.report_outcome

        async with self.report_lock:
            if (
                outcome is None
                and min_seq is not None
                and self.report_flushed_seq >= min_seq
                and self.overview_report_path.is_file()
                and self.frontier_brief_path.is_file()
            ):
                return True
            if self.pending_usage_handle is not None:
                self.pending_usage_handle.cancel()
                self.pending_usage_handle = None
            self.pending_usage_summary = None
            self.ensure_node_usage_loaded()

            active_secs = self.task.elapsed_seconds
            focuses = self.live_selecting_focuses()
            snap_by_node = dict(self.by_node_usage)
            snap_watermarks = dict(self.member_usage_watermarks)
            snap_ephemeral = tuple(
                m for key, m in self.cached_member_usages.items() if key[2].startswith("ephemeral:")
            )
            role_names = tuple(self.agent_roles.keys())

            def render_snapshot() -> SessionUsageSummary:
                items = self.exploration_pool.list()
                usage = collect_session_usage(
                    self.session_directory,
                    role_names=role_names,
                    active_seconds=active_secs,
                    items=items,
                    by_node=snap_by_node,
                    member_watermarks=snap_watermarks,
                )
                if snap_ephemeral:
                    usage = build_session_usage_summary(
                        (*usage.members, *snap_ephemeral),
                        by_node=usage.by_node,
                        member_watermarks=usage.member_watermarks,
                        active_seconds=usage.active_seconds,
                        experiment_seconds=usage.experiment_seconds,
                        experiment_unit_seconds=usage.experiment_unit_seconds,
                    )
                write_task_report(
                    self.exploration_pool,
                    revision.task_submission.goal,
                    outcome=effective_outcome,
                    usage=usage,
                    knowledge_base=self.knowledge_base,
                    selecting_focuses=focuses,
                )
                snapshot_external_baseline_workspace(self.session_directory)
                snapshot_portable_harness_storage(self.session_directory)
                return usage

            captured_seq = max(1, self.report_dirty_seq)
            publication = asyncio.create_task(asyncio.to_thread(render_snapshot))
            # Invariant: Wait for any in-flight staged file replacement to finish before propagating cancellation.
            try:
                usage_snapshot = await asyncio.shield(publication)
            except asyncio.CancelledError:
                await asyncio.gather(publication, return_exceptions=True)
                raise
            except (OSError, sqlite3.Error, RuntimeError, ValueError, ArithmeticError):
                logger.exception("Could not refresh {}", self.overview_report_path)
                return False
            else:
                merged_members: dict[tuple[str, str, str], MemberUsage] = dict(
                    self.cached_member_usages
                )
                for member in usage_snapshot.members:
                    mkey = (member.workgroup, member.agent, member.harness)
                    existing_m = merged_members.get(mkey)
                    if existing_m is None or (
                        member.usage.total_tokens,
                        member.usage.turns,
                        member.usage.cost_usd,
                    ) >= (
                        existing_m.usage.total_tokens,
                        existing_m.usage.turns,
                        existing_m.usage.cost_usd,
                    ):
                        merged_members[mkey] = member
                self.cached_member_usages = merged_members

                def monotonic_max_usage(left: TokenUsage, right: TokenUsage) -> TokenUsage:
                    return TokenUsage(
                        turns=max(left.turns, right.turns),
                        input_tokens=max(left.input_tokens, right.input_tokens),
                        cache_read_tokens=max(left.cache_read_tokens, right.cache_read_tokens),
                        cache_write_tokens=max(left.cache_write_tokens, right.cache_write_tokens),
                        output_tokens=max(left.output_tokens, right.output_tokens),
                        cost_usd=round(max(left.cost_usd, right.cost_usd), 6),
                        priced_tokens=max(left.priced_tokens, right.priced_tokens),
                        unpriced_tokens=max(left.unpriced_tokens, right.unpriced_tokens),
                    )

                for nid, nusage in usage_snapshot.by_node.items():
                    prev_n = self.by_node_usage.get(nid)
                    self.by_node_usage[nid] = (
                        nusage if prev_n is None else monotonic_max_usage(prev_n, nusage)
                    )
                for wkey, wusage in usage_snapshot.member_watermarks.items():
                    prev_w = self.member_usage_watermarks.get(wkey)
                    self.member_usage_watermarks[wkey] = (
                        wusage if prev_w is None else monotonic_max_usage(prev_w, wusage)
                    )
                merged_summary = build_session_usage_summary(
                    tuple(self.cached_member_usages.values()),
                    by_node=self.by_node_usage,
                    member_watermarks=self.member_usage_watermarks,
                    active_seconds=max(
                        int(self.task.elapsed_seconds),
                        usage_snapshot.active_seconds or 0,
                    )
                    or usage_snapshot.active_seconds,
                    experiment_seconds=usage_snapshot.experiment_seconds,
                    experiment_unit_seconds=usage_snapshot.experiment_unit_seconds,
                )
                self.cached_usage_summary = merged_summary
                if not self.storage_abandoned and not merged_summary.is_empty:
                    with suppress(OSError):
                        save_session_usage(self.session_directory, merged_summary)
                self.report_flushed_seq = max(self.report_flushed_seq, captured_seq)
                self.last_published_kb_sig = self.knowledge_base.session_signature()
                self.notify_usage_listeners(merged_summary)
                return True

    @classmethod
    def finalize_stopped_pool_artifacts(
        cls,
        session_directory: Path,
        pool: ExplorationPool,
        goal: str,
        stop_reason: str,
    ) -> None:
        """Update `runtime/workflow.json`, reclaim retired checkouts, and render final `report.md`."""
        record_path = (
            WorkflowRunner.runtime_directory(session_directory) / WorkflowConfig.SESSION_RECORD_NAME
        )
        if record_path.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                record = json.loads(record_path.read_text(encoding="utf-8"))
                record["state"] = WorkflowState.STOPPED.value
                record["stop_reason"] = stop_reason
                write_private_text(record_path, json.dumps(record, indent=2) + "\n")
        reclaim_retired_workspaces(
            pool,
            (session_directory / cls.WORKSPACES_DIR_NAME).resolve(),
        )
        write_task_report(
            pool,
            goal,
            outcome=stop_reason,
            knowledge_base=KnowledgeBase(session_directory, builtin_roots=cls.knowledge_base_dirs),
        )


class BaseCoordinatorAgent(BaseAgent):
    """Shared user-facing `Coordinator` entry agent for `TaskPoolWorkflow` subclasses."""

    role_name = "Coordinator"
    parse_task_tools = ExpectedToolCalls(step="parse_task", tools=frozenset({"submit_task"}))

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: TaskPoolWorkflow,
        coordinator_tools: Sequence[Callable[..., Awaitable[Any]]],
    ) -> None:
        """Bind `coordinator_tools` onto `workflow` and render `common/system.j2` + `coordinator/system.j2`."""
        self.workflow: Any = workflow
        self.task = workflow.task
        tools = [register_agent_tool(tool, workflow=workflow) for tool in coordinator_tools]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2"),
                workflow.render_role_prompt(
                    "coordinator/system.j2",
                    {"role_name": self.role_name},
                ),
            ]
        )

    async def receive_task(self) -> None:
        """Parse `--task` once when configured; subsequent Coordinator turns are operator-driven."""
        task_file = self.workflow_config.task
        if task_file is None or self.task.current_task is not None:
            return
        if self.workflow.standby:
            await self.workflow.wait_until_active()
        if self.workflow.shutting_down or self.task.current_task is not None:
            return
        prompt = merge_prompts(
            [
                self.workflow.render_role_prompt(
                    "common/user.j2",
                    {
                        "viewer_workgroup": self.workgroup.workgroup_name,
                        "viewer_member": self.get_full_name(),
                        "include_shared_messages": False,
                    },
                ),
                self.workflow.render_role_prompt(
                    "coordinator/parse_task.j2",
                    {"startup_task_file": str(task_file)},
                ),
            ]
        )
        try:
            submitted = await self.request_submission(
                prompt,
                self.parse_task_tools,
                max_attempts=2,
                retry_prompt=(
                    f"Using the task declaration you already read at `{task_file}`, call "
                    "`submit_task` now without repeating prior reads."
                ),
            )
        except BaseException as error:
            if first_recoverable_fault(error) is not None:
                self.workflow.shutting_down = True
            raise
        if not submitted:
            attempts = min(self.workflow_config.max_attempts, 2)
            raise RuntimeError(
                f"{self.agent_name} did not submit {task_file} after {attempts} attempts."
            )


async def commit_coordinator_task_submission(
    workflow: TaskPoolWorkflow,
    task_submission: TaskSubmission,
    effective_roles: Mapping[str, list[AgentAllocation]],
    *,
    before_backend_check: Callable[[], None] | None = None,
) -> tuple[TaskRevision | None, TaskRevision]:
    """Validate pricing, custom pre-checks, and backend auth, then commit quotas and `TaskRevision`."""
    if (
        workflow.task.current_task is None
        and workflow.config.auto_resume_on_quota_reset
        and not task_submission.constraints.auto_resume_on_quota_reset
    ):
        task_submission = task_submission.model_copy(
            update={
                "constraints": task_submission.constraints.model_copy(
                    update={"auto_resume_on_quota_reset": True}
                )
            }
        )
    usage_summary = workflow.collect_usage()
    workflow.task.sync_usage(
        total_tokens=usage_summary.total.total_tokens,
        cost_usd=usage_summary.total.cost_usd,
        by_harness=usage_summary.by_harness,
    )
    if task_submission.constraints.cost_budget is not None and (
        unpriced := find_unpriced_budget_models(workflow, effective_roles, usage_summary)
    ):
        models_text = ", ".join(repr(name) for name in unpriced)
        raise ToolError(
            "Task declaration was not accepted: constraints.cost_budget requires USD pricing "
            f"for every active model, but no rate was found for {models_text}. Configure "
            f"per-1M-token USD rates in {user_pricing_path()} or use constraints.token_budget instead."
        )

    if before_backend_check is not None:
        before_backend_check()

    if problem := await check_team_backends_ready(workflow, effective_roles):
        raise ToolError(f"Task declaration was not accepted: {problem}")

    try:
        team = task_submission.agent_team
        scheduler_roles = await workflow.with_standby_harness_allocations(
            effective_roles,
            constraints=task_submission.constraints,
        )
        async with workflow.agent_scheduler.role_quota_update(
            scheduler_roles,
            context_window_tokens=team.effective_context_window_tokens,
            auto_compact_percent=team.effective_auto_compact_percent,
            elastic_slots=team.elastic_slots,
        ):
            previous = workflow.task.current_task
            revision = workflow.task.publish_task(
                task_submission,
                allow_clear_stop=workflow.can_clear_task_stop,
            )
            if task_submission.constraints.auto_resume_on_quota_reset is not None:
                workflow.config.auto_resume_on_quota_reset = bool(
                    task_submission.constraints.auto_resume_on_quota_reset
                )
            if team.elastic_slots is not None:
                workflow.config.elastic_slots = bool(team.elastic_slots)
            if (
                task_submission.constraints.auto_resume_on_quota_reset is not None
                or team.elastic_slots is not None
            ):
                sync_live_session_record_flags(workflow)
    except ValueError as error:
        raise ToolError(f"Task declaration was not accepted: {error}") from error
    record_task_submission_intent(workflow.session_directory, previous, revision)
    return previous, revision


def enqueue_coordinator_prompt(session_directory: Path, prompt: str) -> bool:
    """Append `prompt` to `<session>/runtime/.coordinator-prompts.jsonl` for live Coordinator execution."""
    cleaned = prompt.strip()
    if not cleaned:
        return False
    target = coordinator_prompts_path(session_directory)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    record = json.dumps({"prompt": cleaned}, ensure_ascii=False) + "\n"
    with target.open("a", encoding="utf-8") as handle:
        handle.write(record)
    return True


def operator_intent_file_path(session_directory: Path) -> Path:
    """Return `<session>/shared/operator_intent.md` holding durable user-to-Coordinator directives."""
    return (session_directory / "shared" / OPERATOR_INTENT_FILENAME).resolve()


def decision_ledger_file_path(session_directory: Path) -> Path:
    """Return `<session>/shared/decision_ledger.md` recording WHY candidates were promoted or retired."""
    return (session_directory / "shared" / DECISION_LEDGER_FILENAME).resolve()


def append_decision_ledger_entry(
    session_directory: Path,
    *,
    candidate_id: str,
    title: str,
    outcome: str,
    rationale: str,
    invariant_note: str | None = None,
) -> Path:
    """Append a concise WHY-focused decision entry to `<session>/shared/decision_ledger.md`."""
    target = decision_ledger_file_path(session_directory)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    header = (
        "# Decision and Historical Rationale Ledger\n\n"
        "Concise record of WHY prior candidates or changes were promoted or retired so future "
        "iterations preserve real invariants and never repeat solved mistakes.\n"
    )
    existing = ""
    if target.is_file():
        with suppress(OSError):
            existing = target.read_text(encoding="utf-8")
    body = existing.rstrip() if existing.strip() else header.rstrip()
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%SZ")
    clean_title = " ".join(title.split())[:120]
    clean_rationale = " ".join(rationale.split())[:400]
    lines = [
        f"\n\n## #{candidate_id} {clean_title} ({outcome}, {stamp})",
        f"- Why: {clean_rationale}",
    ]
    if invariant_note and invariant_note.strip():
        lines.append(f"- Preserve / do-not-repeat: {' '.join(invariant_note.split())[:300]}")
    write_private_text(target, body + "\n".join(lines) + "\n")
    return target


def read_operator_intent_revision(session_directory: Path) -> int:
    """Return the persisted monotonic write counter for runtime `record_operator_intent` updates."""
    state_path = (
        WorkflowRunner.runtime_directory(session_directory) / OPERATOR_INTENT_STATE_FILENAME
    )
    if not state_path.is_file():
        return 0
    with suppress(OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError):
        payload = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            raw_revision = payload.get("revision")
            if isinstance(raw_revision, int) and not isinstance(raw_revision, bool):
                return max(0, raw_revision)
    return 0


def operator_intent_digest(*intent_paths: Path) -> str:
    """Return a content-addressed SHA-256 digest across `intent_paths` (immune to `cp -r` `mtime` shifts)."""
    hasher = hashlib.sha256()
    matched = False
    for index, candidate in enumerate(intent_paths):
        if candidate.is_file():
            with suppress(OSError):
                hasher.update(f"{index}:".encode())
                hasher.update(candidate.read_bytes())
                hasher.update(b"\0")
                matched = True
    return hasher.hexdigest()[:16] if matched else ""


def coordinator_transcript_paths(session_directory: Path) -> list[str]:
    """Return saved `global/coordinator*` transcript paths on disk for verbatim operator context."""
    from forersi.agent_runtimes.saved_transcript import (
        discover_saved_members,
        list_saved_member_transcript_files,
    )

    paths: list[str] = []
    with suppress(Exception):
        for workgroup_name, agent_name in sorted(discover_saved_members(session_directory)):
            if workgroup_name == WorkflowConfig.GLOBAL_WORKGROUP_NAME and agent_name.startswith(
                "coordinator"
            ):
                paths.extend(
                    str(path_entry.resolve())
                    for path_entry in list_saved_member_transcript_files(
                        session_directory, workgroup_name, agent_name
                    )
                )
    return paths


def record_operator_intent(
    session_directory: Path,
    *,
    source: str,
    note: str,
    interpreted_intent: str | None = None,
    expanded_checks: Sequence[str] | None = None,
) -> Path | None:
    """Append verbatim user words, interpreted motivation, and expanded checks to `shared/operator_intent.md`."""
    cleaned = note.strip()
    if not cleaned:
        return None
    target = operator_intent_file_path(session_directory)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%SZ")
    header = (
        "# Operator Intent & Extrapolated Verification Ledger\n\n"
        "Durable log of operator-to-Coordinator remarks, interpreted underlying motivations, and "
        "expanded symmetric/sibling acceptance checks. Users often speak concisely by pointing at "
        "one visible symptom; `Coordinator`, `Supervisor`, `Watchdog`, and blind `Checker` expand "
        "and re-verify every entry across all subsequent turns and milestone promotions.\n"
    )
    existing = ""
    if target.is_file():
        with suppress(OSError):
            existing = target.read_text(encoding="utf-8")
    body = existing.rstrip() if existing.strip() else header.rstrip()

    clean_intent = (interpreted_intent or "").strip()
    clean_checks = [
        item.strip() for item in (expanded_checks or ()) if isinstance(item, str) and item.strip()
    ]
    sections: list[str] = [f"### Verbatim operator input\n\n{cleaned}"]
    if clean_intent:
        sections.append(f"### Interpreted underlying intent\n\n{clean_intent}")
    if clean_checks:
        bullets = "\n".join(f"- {chk}" for chk in clean_checks)
        sections.append(f"### Expanded symmetric & sibling checks\n\n{bullets}")
    if not clean_intent or not clean_checks:
        sections.append(
            "### Required downstream expansion\n\n"
            "- Infer the deeper quality bar and root tension behind this concise operator remark, "
            "expand it in place across all sibling surfaces and symmetric lifecycle states, and "
            "re-verify every item against primary evidence on subsequent turns."
        )
    joined_sections = "\n\n".join(sections)
    entry = f"\n\n## [{stamp}] {source}\n\n{joined_sections}\n"
    with suppress(OSError):
        write_private_text(target, body + entry)
        next_revision = read_operator_intent_revision(session_directory) + 1
        state_path = (
            WorkflowRunner.runtime_directory(session_directory) / OPERATOR_INTENT_STATE_FILENAME
        )
        write_private_text(state_path, json.dumps({"revision": next_revision}) + "\n")
        return target
    return None


async def resume_pool_workflow(workflow: TaskPoolWorkflow) -> TaskRevision:
    """Validate and clear an operator stop on `workflow` before resuming team execution."""
    revision = workflow.task.current_task
    if revision is None:
        raise ToolError("No accepted task exists yet; call submit_task to start the session.")
    if workflow.task.submissions_closed:
        raise ToolError("This workflow is shutting down and cannot be resumed.")
    if problem := await check_team_backends_ready(workflow):
        raise ToolError(f"Cannot resume workflow: {problem}")
    recorded_stop = workflow.task.recorded_stop
    if recorded_stop is not None:
        if recorded_stop.cause == "operator":
            workflow.task.clear_stop()
        else:
            raise ToolError(
                f"{recorded_stop.reason} Update constraints.time_budget, constraints.token_budget, "
                "constraints.cost_budget, or constraints.stop_conditions with submit_task to continue."
            )
    return revision


def stop_pool_workflow(
    workflow: TaskPoolWorkflow,
    reason: str,
    *,
    finish_task: bool = False,
) -> dict[str, object]:
    """Pause (`finish_task=False`) or conclude (`finish_task=True`) `workflow` from Coordinator."""
    if workflow.shutting_down:
        return {"stopping": True, "mode": "finished" if finish_task else "paused"}
    mode = workflow.request_operator_stop(reason, finish_task=finish_task)
    return {"stopping": True, "mode": mode, "reason": reason}


def coordinator_prompts_path(session_directory: Path) -> Path:
    """Return `<session>/runtime/.coordinator-prompts.jsonl` for cross-pane operator steering."""
    return WorkflowRunner.runtime_directory(session_directory) / COORDINATOR_PROMPTS_FILENAME


def sync_live_session_record_flags(workflow: TaskPoolWorkflow) -> None:
    """Persist `auto_resume_on_quota_reset` and `elastic_slots` into `runtime/workflow.json` and sync helpers."""
    # Break import cycle with quota_recovery -> workflow_runtimes.
    from forersi.workflow_runtimes.quota_recovery import (
        spawn_detached_host_guardian,
        stop_detached_recovery_helpers,
    )

    record_path = (
        WorkflowRunner.runtime_directory(workflow.session_directory)
        / WorkflowConfig.SESSION_RECORD_NAME
    )
    if record_path.is_file():
        with suppress(OSError, ValueError):
            original_stat = record_path.stat()
            payload = json.loads(record_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                changed = False
                if (
                    payload.get("auto_resume_on_quota_reset")
                    != workflow.config.auto_resume_on_quota_reset
                ):
                    payload["auto_resume_on_quota_reset"] = (
                        workflow.config.auto_resume_on_quota_reset
                    )
                    changed = True
                if payload.get("elastic_slots") != workflow.config.elastic_slots:
                    payload["elastic_slots"] = workflow.config.elastic_slots
                    changed = True
                if changed:
                    preserve_mtime = str(payload.get("state") or "") != WorkflowState.RUNNING.value
                    write_private_text(
                        record_path,
                        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    )
                    if preserve_mtime:
                        os.utime(
                            record_path,
                            ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
                        )
    if workflow.config.auto_resume_on_quota_reset and not workflow.standby:
        spawn_detached_host_guardian(workflow.session_directory.name, workflow.session_directory)
    elif not workflow.config.auto_resume_on_quota_reset:
        stop_detached_recovery_helpers(workflow.session_directory)


def format_task_comments(raw_comments: Sequence[str] | str | None) -> str:
    """Normalize `TaskSubmission.task_comments` (`list[str]`) into clean Markdown bullet lines."""
    if isinstance(raw_comments, str):
        return raw_comments.strip()
    if not raw_comments:
        return ""
    lines = [
        comment.strip() for comment in raw_comments if isinstance(comment, str) and comment.strip()
    ]
    return "\n".join(f"- {line}" for line in lines)


def record_task_submission_intent(
    session_directory: Path,
    previous: TaskRevision | None,
    current: TaskRevision,
) -> None:
    """Persist operator comments and mid-run task revision deltas into `shared/operator_intent.md`."""
    submission = current.task_submission
    comments = format_task_comments(submission.task_comments)
    if previous is None:
        if comments:
            record_operator_intent(
                session_directory,
                source=f"Task revision #{current.revision_number} (`task_comments`)",
                note=comments,
            )
        return
    previous_submission = previous.task_submission
    previous_comments = format_task_comments(previous_submission.task_comments)
    deltas: list[str] = []
    if submission.goal.strip() != previous_submission.goal.strip():
        deltas.append(f"- Updated `goal`: {submission.goal.strip()}")
    if comments and comments != previous_comments:
        deltas.append(f"Operator `task_comments`:\n{comments}")
    if submission.constraints.stop_conditions != previous_submission.constraints.stop_conditions:
        deltas.append(
            f"- Updated `stop_conditions`: {list(submission.constraints.stop_conditions)}"
        )
    if deltas:
        record_operator_intent(
            session_directory,
            source=f"Task revision #{current.revision_number} update",
            note="\n".join(deltas),
        )

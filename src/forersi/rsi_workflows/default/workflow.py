# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in Layer-2 `rsi-default` RSI workflow for creating, supervising, and evolving workflows.

`DefaultRsiWorkflow` (`--workflow rsi-default`) runs on the shared Layer-3 runtime (`BaseWorkflow`,
`Task`, `ExplorationPool`, `WatchdogReports`, `KnowledgeBase`, `SharedDocs`) with a cohesive 3-role
flagship team (`Coordinator`, `Supervisor`, `Checker`):
- `Supervisor` maintains one persistent warm architect conversation to diagnose primary inner
  `transcript.jsonl` trajectories and raw artifacts, author and refactor candidate workflow
  directories (`workspaces/<id>-<name>/`) with automatic `<3s` preflight and prior-code archival
  (`explorations/<id>-<name>/archive/rev-<k>/` + unified `workspace.patch`), and operate detached
  inner sessions directly via Bash (`forersi` CLI and `runtime/.workflow-switch`) while sleeping at
  zero LLM cost on `InnerSessionMonitor`.
- `Checker` (preferentially a distinct flagship model family, waking lazily in a fresh reset
  conversation) independently audits complete candidate files, untouched callers/consumers,
  symmetric paths, and raw inner `ExplorationPool` + `artifacts/` evidence before any `mature`
  promotion (`promote_candidate`) or session completion (`finish`) lands.
"""

from __future__ import annotations

import asyncio
import json
import traceback
from collections.abc import Coroutine, Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any, ClassVar, Literal, cast

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.usage import (
    SessionUsageSummary,
    format_token_count,
    format_usd,
)
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.reporting.frontier_brief import FRONTIER_BRIEF_FILENAME
from forersi.reporting.task_report import write_task_report
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import merge_prompts, render_prompt_from_dirs
from forersi.utils.terminal import run_terminal
from forersi.workflow_runtimes.agent_scheduler import (
    AgentAllocation,
    infer_model_family,
)
from forersi.workflow_runtimes.base_agent import (
    TURN_RUNTIME_EXCEPTIONS,
    AgentQuotaExhaustedError,
    AgentState,
    AgentTurnError,
    BaseAgent,
    first_recoverable_fault,
)
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationPool,
)
from forersi.workflow_runtimes.knowledge_base import KnowledgeBase
from forersi.workflow_runtimes.loader import (
    archive_prior_session_workflow,
    load_workflow_class_from_directory,
)
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.shared_docs import SharedDocs
from forersi.workflow_runtimes.task import Task, TaskRevision, check_team_backends_ready
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner
from forersi.workflow_runtimes.workspace_provisioning import reclaim_retired_workspaces

from . import KNOWLEDGE_BASE_DIR, PROMPTS_DIR
from .agents import CheckerAgent, CoordinatorAgent, SupervisorAgent
from .archival import archive_candidate_snapshot, archive_workflow_revision
from .checkpoint import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    SUPERVISORS_WORKGROUP_NAME,
    WORKFLOW_PROFILE_FILENAME,
    RsiCheckpoint,
    RsiSwitchMode,
    load_rsi_checkpoint,
    rsi_checkpoint_path,
    save_rsi_checkpoint,
)
from .inner_session import InnerSessionMonitor, resolve_inner_session_target
from .subflows import run_supervision_subflow

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "SUPERVISORS_WORKGROUP_NAME",
    "WORKFLOW_PROFILE_FILENAME",
    "DefaultRsiWorkflow",
    "RsiCheckpoint",
    "RsiSwitchMode",
    "load_rsi_checkpoint",
    "rsi_checkpoint_path",
    "save_rsi_checkpoint",
]


class DefaultRsiWorkflow(BaseWorkflow):
    """Orchestrate unified Layer-2 workflow authoring/supervision (`Supervisor`) and independent verification (`Checker`).

    End-to-end 3-role RSI workflow flow:
        Coordinator (`global`)     --> `submit_task` (`Supervisor` + `Checker`)
            --> [Unified Supervision & Workflow Authoring Loop (`Supervisor`)]
                  turn 1 (bootstrap):
                    - existing workflow: `register_baseline_workflow` (`#0` + `shared/workflow_profile.md`)
                      + attach/start inner session via Bash (`forersi run --detach ...`)
                    - no initial workflow (cold start): author `workspaces/staged/` +
                      `save_workflow_candidate(parent_exploration_ids=[])` (`#0` + `shared/workflow_profile.md`)
                  reactive loop (0 idle tokens via `InnerSessionMonitor`):
                    - inspect primary inner `transcript.jsonl`, full modules/callers, & raw `artifacts/`
                    - author/refactor `workspaces/<id>-<name>/` + `save_workflow_candidate`
                      (`<3s` preflight + `archive/rev-<k>/` + `workspace.patch`)
                    - operate inner session via Bash (`forersi`, `runtime/.workflow-switch`, clean `--reference` relaunch)
                    - `retire_candidate` (archives & reclaims falsified drafts directly)
                    - `promote_candidate` / `finish` ----------------------------------+
                                                                                       v
            <-- [Lazy Independent Audit (`Checker`, fresh context, cross-family)] <----+
                  - audit full candidate files, callers, symmetric paths, & inner `ExplorationPool` / `artifacts/`
                  - `submit_workflow_check`:
                      +-- `approved=True`  --> settle `mature` / confirm stop (`COMPLETED`)
                      +-- `approved=False` --> wake `Supervisor` immediately (`0s`) with rework findings
    """

    workflow_name = "rsi-default"
    supports_standby = True
    WORKSPACES_DIR_NAME: ClassVar[str] = "workspaces"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR,)
    knowledge_base_dirs: ClassVar[tuple[Path, ...]] = (KNOWLEDGE_BASE_DIR,)
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        CoordinatorAgent.role_name: CoordinatorAgent,
        SupervisorAgent.role_name: SupervisorAgent,
        CheckerAgent.role_name: CheckerAgent,
    }

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        """Initialize shared session stores, workflow profile path, and reactive inner monitor."""
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.workspaces_directory = (self.session_directory / self.WORKSPACES_DIR_NAME).resolve()
        self.overview_report_path = (self.session_directory / "report.md").resolve()
        self.shared_docs = SharedDocs(self.session_directory)
        self.shared_directory = self.shared_docs.directory.resolve()
        self.profile_path = (self.shared_directory / WORKFLOW_PROFILE_FILENAME).resolve()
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
        self.inner_monitor = InnerSessionMonitor(self.session_directory.parent.resolve())
        self.checkpoint = RsiCheckpoint()
        self.coordinator: CoordinatorAgent | None = None
        self.active_event = asyncio.Event()
        self.was_activated = False
        self.stop_requested = asyncio.Event()
        self.operator_interrupt = asyncio.Event()
        self.operator_pause_reason: str | None = None
        self.can_clear_task_stop = False
        self.resume_guidance_sent = False
        self.report_requested = asyncio.Event()
        self.report_lock = asyncio.Lock()
        self.report_dirty_seq = 0
        self.report_flushed_seq = 0
        self.report_outcome: str | None = None
        self.exploration_pool.on_update = self.request_report_refresh
        self.knowledge_base.on_update = self.request_report_refresh
        self.active_overlay_dir: Path | None = None
        self.active_prompts_dirs: tuple[Path, ...] = tuple(self.prompts_dirs)

    @classmethod
    def validate_saved_session(cls, session_directory: Path) -> None:
        """Verify base session stores and `RsiCheckpoint` compatibility."""
        super().validate_saved_session(session_directory)
        try:
            load_rsi_checkpoint(session_directory)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError(
                f"Session {session_directory.name!r} uses an incompatible or corrupted saved format "
                f"and cannot be opened ({error}); delete it with "
                f"'forersi delete --session {session_directory.name}' or choose a new session name."
            ) from error

    @classmethod
    def finalize_paused_session_stop(cls, session_directory: Path, reason: str) -> None:
        """Finalize an already-paused `rsi-default` session offline when terminated from the UI."""
        task = Task(session_directory)
        if task.current_task is None:
            return
        stop = task.record_operator_stop(reason.strip())
        pool = ExplorationPool(session_directory)
        base_item = None
        with suppress(FileNotFoundError):
            base_item = pool.get(BASELINE_ID)
        base_dir = (
            Path(base_item.code_workspace_path).resolve()
            if base_item is not None
            and base_item.code_workspace_path
            and Path(base_item.code_workspace_path).is_dir()
            else None
        )
        for item in pool.list():
            if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
                    item_dir = pool.item_directory(item.exploration_id, item.name)
                    parent_dir = base_dir if item.exploration_id != BASELINE_ID else None
                    with suppress(OSError):
                        archive_workflow_revision(
                            item_dir,
                            Path(item.code_workspace_path),
                            parent_dir=parent_dir,
                            reason="session_stopped",
                        )
                status = "mature" if item.exploration_id == BASELINE_ID else "retired"
                pool.update(
                    item.exploration_id,
                    status=status,
                    branch_stop_reason=stop.reason,
                )
        ckpt = load_rsi_checkpoint(session_directory)
        save_rsi_checkpoint(
            session_directory,
            ckpt.model_copy(
                update={
                    "observing_candidate_id": None,
                    "pending_feedback": None,
                    "pending_wake_reasons": [],
                    "pending_agent_inboxes": {},
                }
            ),
        )
        reclaim_retired_workspaces(
            pool,
            (session_directory / cls.WORKSPACES_DIR_NAME).resolve(),
        )
        record_path = (
            WorkflowRunner.runtime_directory(session_directory) / WorkflowConfig.SESSION_RECORD_NAME
        )
        if record_path.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                record = json.loads(record_path.read_text(encoding="utf-8"))
                record["state"] = WorkflowState.STOPPED.value
                record["stop_reason"] = stop.reason
                write_private_text(record_path, json.dumps(record, indent=2) + "\n")
        write_task_report(
            pool,
            task.current_task.task_submission.goal,
            outcome=stop.reason,
            knowledge_base=KnowledgeBase(session_directory, builtin_roots=cls.knowledge_base_dirs),
        )

    def allowed_inspection_roots(self) -> tuple[Path, ...]:
        """Authorize read-only trajectory inspection across sibling and attached output roots."""
        roots: list[Path] = [self.session_directory.parent.resolve()]
        for session_dir in self.inspected_session_directories():
            parent = session_dir.parent.resolve()
            if parent not in roots:
                roots.append(parent)
        return tuple(roots)

    def inspected_session_directories(self) -> tuple[Path, ...]:
        """Return currently bound/managed inner session directories when present on disk."""
        out_root = self.session_directory.parent.resolve()
        refs: list[str] = []
        if self.checkpoint.active_inner_session:
            refs.append(self.checkpoint.active_inner_session)
        for item in self.checkpoint.managed_inner_sessions:
            if item not in refs:
                refs.append(item)
        dirs: list[Path] = []
        for ref in refs:
            with suppress(ValueError):
                _, _, resolved = resolve_inner_session_target(out_root, ref)
                if resolved.is_dir() and resolved not in dirs:
                    dirs.append(resolved)
        return tuple(dirs)

    def active_workflow_source(self) -> str:
        """Return the canonical workflow spec or mounted overlay directory governing new nodes."""
        if self.active_overlay_dir is not None:
            return str(self.active_overlay_dir)
        return str(self.config.workflow_name)

    def effective_team_roles(
        self,
        roles: Mapping[str, list[AgentAllocation]],
    ) -> dict[str, list[AgentAllocation]]:
        """Normalize Layer-2 allocations so both `Supervisor` and `Checker` have active quota."""
        normalized = {
            name: list(allocs)
            for name, allocs in roles.items()
            if name != CoordinatorAgent.role_name
        }
        sup_allocs = [
            item for item in normalized.get(SupervisorAgent.role_name, ()) if item.quota != 0
        ]
        chk_allocs = [
            item for item in normalized.get(CheckerAgent.role_name, ()) if item.quota != 0
        ]
        if not chk_allocs and sup_allocs:
            normalized[CheckerAgent.role_name] = [sup_allocs[0].model_copy(update={"quota": 1})]
        elif not sup_allocs and chk_allocs:
            normalized[SupervisorAgent.role_name] = [chk_allocs[0].model_copy(update={"quota": 1})]
        return normalized

    def extra_prompt_context(self) -> dict[str, Any]:
        """Return extra template variables exposed to every rendered `rsi-default` prompt."""
        return {"profile_path": self.profile_path}

    def role_conversation_reset_tokens(
        self,
        role_name: str,
        *,
        continuous: bool = False,
    ) -> int | None:
        """Scale continuous `Supervisor` rotation thresholds to `context_window_tokens`."""
        base = super().role_conversation_reset_tokens(role_name, continuous=continuous)
        if base is not None or not continuous:
            return base
        revision = self.task.current_task
        if revision is None:
            return None
        team = revision.task_submission.agent_team
        return max(
            64_000,
            team.effective_context_window_tokens * team.effective_auto_compact_percent // 100,
        )

    def team_graph_metadata(self) -> dict[str, object]:
        """Expose generic `pool_queues` and `active_links` for `Work progress -> Agent team`."""
        pending_ids = [
            f"#{item.exploration_id}"
            for item in self.exploration_pool.list()
            if item.exploration_id is not None and item.status == "pending_confirmation"
        ]
        chk_group = self.workgroups.workgroups_by_name.get(CHECKERS_WORKGROUP_NAME)
        checker_running = bool(
            chk_group is not None
            and any(m.state == AgentState.RUNNING for m in chk_group.agents.values())
        )
        meta: dict[str, object] = {}
        if pending_ids:
            meta["pool_queues"] = {CHECKERS_WORKGROUP_NAME: pending_ids}
        if pending_ids or checker_running:
            meta["active_links"] = [
                {
                    "from_workgroup": SUPERVISORS_WORKGROUP_NAME,
                    "to_workgroup": CHECKERS_WORKGROUP_NAME,
                }
            ]
        return meta

    def render_role_prompt(
        self,
        template_name: str,
        context: Mapping[str, Any] | None = None,
    ) -> str:
        """Render `template_name` from `active_prompts_dirs` with shared Layer-2 session context."""
        merged: dict[str, Any] = {
            "session_directory": self.session_directory,
            "workspaces_directory": self.workspaces_directory,
            "shared_directory": self.shared_directory,
            "shared_docs": self.shared_docs,
            "profile_path": self.profile_path,
            "shared_cache": self.shared_cache,
            "knowledge_base": self.knowledge_base,
            "overview_report_path": self.overview_report_path,
            "frontier_brief_path": self.frontier_brief_path,
            "reference_sessions": self.reference_sessions,
            **self.extra_prompt_context(),
        }
        if context:
            merged.update(context)
        return render_prompt_from_dirs(template_name, self.active_prompts_dirs, merged)

    def baseline_workspace_path(self) -> Path | None:
        """Return `#0`'s resolved workflow snapshot directory when registered, else `None`."""
        try:
            base = self.exploration_pool.get(BASELINE_ID)
        except FileNotFoundError:
            return None
        if base.code_workspace_path and Path(base.code_workspace_path).is_dir():
            return Path(base.code_workspace_path).resolve()
        return None

    def bind_active_inner_session(self, session_ref: str) -> None:
        """Set `active_inner_session` in memory so `InnerSessionMonitor` tracks it."""
        cleaned = session_ref.strip()
        if not cleaned:
            return
        with suppress(ValueError):
            _, _, target_dir = resolve_inner_session_target(
                self.session_directory.parent.resolve(), cleaned
            )
            if target_dir == self.session_directory.resolve():
                return
        self.checkpoint.active_inner_session = cleaned

    def register_managed_inner_session(self, session_ref: str, *, make_active: bool = True) -> None:
        """Record a detached inner session started or switched by this outer evolution session."""
        cleaned = session_ref.strip()
        if not cleaned:
            return
        with suppress(ValueError):
            _, _, target_dir = resolve_inner_session_target(
                self.session_directory.parent.resolve(), cleaned
            )
            if target_dir == self.session_directory.resolve():
                return
        if cleaned not in self.checkpoint.managed_inner_sessions:
            self.checkpoint.managed_inner_sessions.append(cleaned)
        if make_active:
            self.checkpoint.active_inner_session = cleaned

    def record_candidate_inner_session(
        self,
        candidate_id: str | None,
        session_ref: str | None,
        *,
        register_managed: bool = False,
    ) -> None:
        """Associate `session_ref` with workflow node `candidate_id` in `checkpoint.candidate_inner_sessions`."""
        cid = (candidate_id or "").strip()
        cleaned = (session_ref or "").strip()
        if not cid or not cleaned:
            return
        session_name = cleaned
        with suppress(ValueError):
            resolved_name, _, target_dir = resolve_inner_session_target(
                self.session_directory.parent.resolve(), cleaned
            )
            if target_dir == self.session_directory.resolve():
                return
            session_name = resolved_name
        if register_managed:
            self.register_managed_inner_session(cleaned, make_active=False)
        existing = self.checkpoint.candidate_inner_sessions.setdefault(cid, [])
        if session_name not in existing:
            existing.append(session_name)

    def match_candidate_id_for_workflow_path(self, raw_path: str | None) -> str | None:
        """Return the exploration `#ID` whose `workspaces/<id>-<name>` contains `raw_path`, or `None`."""
        if not raw_path or not raw_path.strip():
            return None
        candidate_path = Path(raw_path.strip()).expanduser()
        if candidate_path.name == "workflow.py":
            candidate_path = candidate_path.parent
        with suppress(OSError):
            resolved = candidate_path.resolve()
            ws_root = self.workspaces_directory
            if resolved.parent == ws_root:
                prefix, sep, _ = resolved.name.partition("-")
                if sep and prefix.isdigit():
                    return prefix
            for item in self.exploration_pool.list():
                if (
                    item.exploration_id
                    and item.code_workspace_path
                    and Path(item.code_workspace_path).resolve() == resolved
                ):
                    return item.exploration_id
        return None

    def sync_inner_session_candidate_bindings(self) -> None:
        """Bind any active or managed inner sessions running `<session>/workspaces/<id>-*` to `#ID`."""
        refs: list[str] = []
        if self.checkpoint.active_inner_session:
            refs.append(self.checkpoint.active_inner_session)
        for item in self.checkpoint.managed_inner_sessions:
            if item not in refs:
                refs.append(item)
        for ref in refs:
            snap = self.inner_monitor.snapshot(ref)
            if snap is None or not snap.exists:
                continue
            for wf_path in (snap.active_workflow_dir, snap.workflow_spec):
                if (cid := self.match_candidate_id_for_workflow_path(wf_path)) is not None:
                    self.record_candidate_inner_session(cid, snap.session_name)

    # ------------------------------------------------------------------
    # Top-level lifecycle, standby/resume activation, and report publishing
    # ------------------------------------------------------------------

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
                items = self.exploration_pool.list()
                usage = self.flush_usage(
                    active_seconds=self.task.elapsed_seconds,
                    items=items,
                )
                revision = self.task.current_task
                if revision is not None:
                    outcome_text = (
                        self.report_outcome
                        or (self.task.recorded_stop.reason if self.task.recorded_stop else None)
                        or self.stop_reason
                    )
                    with suppress(Exception):
                        await asyncio.to_thread(
                            write_task_report,
                            self.exploration_pool,
                            revision.task_submission.goal,
                            outcome=outcome_text,
                            usage=usage,
                            knowledge_base=self.knowledge_base,
                        )

    async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
        """Coordinate startup intake, standby/resume recovery, and the unified Supervisor + Checker loop."""
        if self.resume or self.standby:
            self.restore_saved_checkpoint()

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

        if self.standby:
            from forersi.agent_runtimes.saved_transcript import (
                mount_standby_member_runtimes,
            )

            expected_coord = (
                self.checkpoint.coordinator_name or CoordinatorAgent.role_name.lower()
            )
            coordinator, standby_runtimes = await asyncio.gather(
                self.start_entry_agent(
                    CoordinatorAgent,
                    workspace_id,
                    focus_pane=False,
                    dormant=True,
                    initial_state=AgentState.PAUSED,
                ),
                mount_standby_member_runtimes(
                    self.session_directory,
                    workspace_id,
                    tool_mcp_host=self.tool_mcp_host,
                    default_harness=self.config.harness_or_default,
                    role_configs=self.saved_standby_role_configs(),
                    paused_members=self.paused_checkpoint_members(),
                    skip_members=(
                        (self.workgroups.global_workgroup.workgroup_name, expected_coord),
                    ),
                ),
            )
            self.coordinator = coordinator
            self.standby_viewer_runtimes = list(standby_runtimes)
        else:
            self.coordinator = await self.start_entry_agent(
                CoordinatorAgent,
                workspace_id,
                initial_state=None,
            )
        self.workgroups.global_workgroup.saved_agent_names[CoordinatorAgent.role_name] = (
            self.coordinator.agent_name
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
        self.subflow_tasks.create_task(self.watch_workflow_switches())
        self.subflow_tasks.create_task(self.run_report_publisher())
        self.subflow_tasks.create_task(self.coordinator.receive_task())
        if self.standby:
            self.subflow_tasks.create_task(self.watch_resume_requests())
        elif needs_operator_update:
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

        sup_task = asyncio.create_task(run_supervision_subflow(self, workspace_id))
        stop_task = asyncio.create_task(self.wait_for_terminal_stop())
        done, pending = await asyncio.wait(
            {sup_task, stop_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

        if sup_task in done and not sup_task.cancelled():
            exc = sup_task.exception()
            if exc is not None:
                raise exc

        if self.task.recorded_stop is not None or self.operator_pause_reason is not None:
            self.report_outcome = (
                self.task.recorded_stop.reason
                if self.task.recorded_stop is not None
                else self.operator_pause_reason
            )
            if self.task.recorded_stop is not None:
                self.retire_active_candidates(self.task.recorded_stop.reason)
            self.save_checkpoint()
            return WorkflowState.STOPPED

        self.retire_active_candidates("RSI workflow session concluded.")
        self.workgroups.clear_pending_inboxes()
        self.save_checkpoint()
        return None

    async def close_workflow(self) -> None:
        """Freeze the active task clock and wake any waiting monitors on shutdown."""
        self.task.close_submissions()
        self.stop_requested.set()
        self.active_event.set()
        self.operator_interrupt.set()
        self.report_requested.set()

    def on_usage_updated(self, summary: SessionUsageSummary) -> None:
        """Enforce cumulative `token_budget` and `cost_budget` caps in real time."""
        if not self.shutting_down:
            self.task.record_usage(
                total_tokens=summary.total.total_tokens,
                cost_usd=summary.total.cost_usd,
            )

    # ------------------------------------------------------------------
    # Team member provisioning (cross-vendor family preference) and quota failover
    # ------------------------------------------------------------------

    def preferred_peer_family(self, peer_group_name: str, peer_cls: type[BaseAgent]) -> str | None:
        """Return the model family of an active peer role so `Supervisor` and `Checker` diversify."""
        peer_group = self.workgroups.workgroups_by_name.get(peer_group_name)
        if peer_group is not None:
            members = peer_group.members_of_role(peer_cls)
            if members:
                cfg = members[0].agent_runtime.agent_config
                return infer_model_family(canonical_harness_name(cfg.harness), cfg.model)
        revision = self.task.current_task
        if revision is not None:
            effective = self.effective_team_roles(revision.task_submission.agent_team.roles)
            allocs = [a for a in effective.get(peer_cls.role_name, ()) if a.quota != 0]
            if allocs:
                peer_harness = allocs[0].harness or self.config.harness_or_default
                return infer_model_family(
                    canonical_harness_name(peer_harness), allocs[0].model
                )
        return None

    async def ensure_supervisor_member(self, workspace_id: str) -> SupervisorAgent:
        """Ensure one live quota-eligible `SupervisorAgent` in `supervisors` (preferring cross-family)."""
        sup_group = self.workgroups.ensure(SUPERVISORS_WORKGROUP_NAME)
        await sup_group.reactivate_members(self)
        if sup_group.agents and not self.agent_scheduler.can_reuse_workgroup(sup_group):
            await sup_group.close_members()
        supervisors = sup_group.members_of_role(SupervisorAgent)
        if supervisors:
            return supervisors[0]
        checker_family = self.preferred_peer_family(CHECKERS_WORKGROUP_NAME, CheckerAgent)
        supervisor = await self.agent_scheduler.create_agent(
            agent_class=SupervisorAgent,
            workgroup=sup_group,
            workflow=self,
            workspace_id=workspace_id,
            is_entry_agent=False,
            saved_agent_name=self.checkpoint.supervisor_name,
            preferred_exclude_family=checker_family,
        )
        self.checkpoint.supervisor_name = supervisor.agent_name
        return supervisor

    async def ensure_checker_member(self, workspace_id: str) -> CheckerAgent:
        """Ensure one live quota-eligible `CheckerAgent` in `checkers` (preferring cross-family)."""
        chk_group = self.workgroups.ensure(CHECKERS_WORKGROUP_NAME)
        await chk_group.reactivate_members(self)
        if chk_group.agents and not self.agent_scheduler.can_reuse_workgroup(chk_group):
            await chk_group.close_members()
        checkers = chk_group.members_of_role(CheckerAgent)
        if checkers:
            return checkers[0]
        supervisor_family = self.preferred_peer_family(SUPERVISORS_WORKGROUP_NAME, SupervisorAgent)
        checker = await self.agent_scheduler.create_agent(
            agent_class=CheckerAgent,
            workgroup=chk_group,
            workflow=self,
            workspace_id=workspace_id,
            is_entry_agent=False,
            saved_agent_name=self.checkpoint.checker_name,
            preferred_exclude_family=supervisor_family,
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
            await self.agent_scheduler.report_quota_exhausted(exhausted_agent)
            await exhausted_agent.workgroup.discard_member(exhausted_agent)
        if self.agent_scheduler.has_healthy_quota(required_roles):
            logger.warning("Failing over after model quota exhaustion: {}", error)
            return True
        return False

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
        if self.checkpoint.supervisor_name:
            paused.add((SUPERVISORS_WORKGROUP_NAME, self.checkpoint.supervisor_name))
        if self.checkpoint.checker_name:
            paused.add((CHECKERS_WORKGROUP_NAME, self.checkpoint.checker_name))
        return paused

    async def activate_from_coordinator(self) -> None:
        """Transition out of `standby` (when needed) and wake `wait_until_active`."""
        await self.release_standby_viewer_runtimes(preserve_panes=True)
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
        if self.task.current_task is not None:
            await self.apply_saved_task_quotas(self.task.current_task)
        self.was_activated = True
        self.active_event.set()
        self.save_checkpoint()

    async def apply_saved_task_quotas(self, revision: TaskRevision) -> None:
        """Restore `AgentScheduler` role quotas from `revision` on resume or standby activation."""
        team = revision.task_submission.agent_team
        effective = self.effective_team_roles(team.roles)
        async with self.agent_scheduler.role_quota_update(
            effective,
            context_window_tokens=team.effective_context_window_tokens,
            auto_compact_percent=team.effective_auto_compact_percent,
        ):
            pass

    async def wait_until_active(self) -> None:
        """Block until `active_event` or `stop_requested` fires."""
        if self.active_event.is_set() or self.stop_requested.is_set():
            return
        await self.wait_for_first_signal(
            self.active_event.wait(),
            self.stop_requested.wait(),
        )

    async def wait_for_supervisor_interrupt(self) -> None:
        """Wait at zero LLM cost until `operator_interrupt` or `stop_requested` fires."""
        if self.operator_interrupt.is_set() or self.stop_requested.is_set():
            return
        await self.wait_for_first_signal(
            self.operator_interrupt.wait(),
            self.stop_requested.wait(),
        )

    async def wait_for_terminal_stop(self) -> None:
        """Block until either `Task.wait_for_stop()` latches or an operator stop is requested."""
        await self.wait_for_first_signal(
            self.task.wait_for_stop(),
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

    def notify_operator_interrupt(self) -> None:
        """Wake `Supervisor` immediately after operator steering or task revision updates."""
        self.operator_interrupt.set()

    async def deliver_supervisor_steering(self, note: str) -> None:
        """Deliver an operator steering note to `Supervisor` immediately or buffer it for the next turn."""
        message = f"[Operator steering] {note.strip()}"
        sup_group = self.workgroups.workgroups_by_name.get(SUPERVISORS_WORKGROUP_NAME)
        supervisors = sup_group.members_of_role(SupervisorAgent) if sup_group is not None else []
        if supervisors:
            sup = supervisors[0]
            if sup.state == AgentState.RUNNING:
                try:
                    async with asyncio.timeout(5.0):
                        await sup.send_message(message, mode="steer")
                    return
                except (TimeoutError, *TURN_RUNTIME_EXCEPTIONS) as error:
                    logger.warning("Could not steer Supervisor live; queuing inbox notice: {}", error)
            sup.add_to_inbox(message, sender=self.coordinator)
        else:
            prev = self.checkpoint.pending_feedback
            self.checkpoint.pending_feedback = f"{prev}\n\n{message}" if prev else message
        if "operator_steering" not in self.checkpoint.pending_wake_reasons:
            self.checkpoint.pending_wake_reasons.append("operator_steering")
        self.save_checkpoint()
        self.notify_operator_interrupt()

    def request_operator_stop(self, reason: str, *, finish_task: bool = False) -> str:
        """Record an operator pause (`finish_task=False`) or task termination (`finish_task=True`)."""
        cleaned = reason.strip() or ("Stopped by operator" if finish_task else "Paused by operator")
        if finish_task:
            stop = self.task.record_operator_stop(cleaned)
            self.stop_reason = stop.reason
            self.report_outcome = stop.reason
            mode = "finished"
        else:
            self.operator_pause_reason = f"Paused by user request: {cleaned}"
            if not self.stop_reason:
                self.stop_reason = self.operator_pause_reason
            mode = "paused"
        self.shutting_down = True
        self.task.close_submissions()
        self.stop_requested.set()
        self.active_event.set()
        self.operator_interrupt.set()
        self.report_requested.set()
        return mode

    async def watch_workflow_switches(self) -> None:
        """Watch `<session>/runtime/.workflow-switch` for live self-evolution prompt/KB overlays."""
        runtime_dir = WorkflowRunner.runtime_directory(self.session_directory)
        request_file = runtime_dir / ".workflow-switch"
        state_file = runtime_dir / "active_workflow.json"
        while not self.shutting_down:
            if request_file.is_file():
                raw_target = ""
                try:
                    raw_target = request_file.read_text(encoding="utf-8", errors="replace").strip()
                except OSError:
                    raw_target = ""
                finally:
                    request_file.unlink(missing_ok=True)
                if raw_target:
                    target_dir = Path(raw_target).expanduser().resolve()
                    try:
                        self.activate_workflow_directory(target_dir)
                        write_private_text(
                            state_file,
                            json.dumps(
                                {
                                    "status": "active",
                                    "workflow_dir": str(target_dir),
                                    "host_workflow_spec": str(self.config.workflow_name),
                                },
                                indent=2,
                            )
                            + "\n",
                        )
                    except Exception:  # noqa: BLE001 -- record candidate overlay fault without crashing host.
                        write_private_text(
                            state_file,
                            json.dumps(
                                {
                                    "status": "rejected",
                                    "workflow_dir": str(target_dir),
                                    "error": traceback.format_exc(),
                                },
                                indent=2,
                            )
                            + "\n",
                        )
            await asyncio.sleep(WorkflowConfig.STOP_POLL_INTERVAL_SECONDS)

    def activate_workflow_directory(self, candidate_dir: Path) -> None:
        """Mount a compatible `DefaultRsiWorkflow` prompt/KB overlay directory live."""
        loaded_cls = load_workflow_class_from_directory(candidate_dir)
        if not issubclass(loaded_cls, DefaultRsiWorkflow):
            raise TypeError(
                f"Candidate {candidate_dir} ({loaded_cls.__name__}) must subclass DefaultRsiWorkflow."
            )
        extra_prompts = tuple(Path(p).resolve() for p in getattr(loaded_cls, "prompts_dirs", ()))
        merged_prompts = tuple(
            dict.fromkeys((*extra_prompts, *(Path(p).resolve() for p in type(self).prompts_dirs)))
        )
        for tpl, role_label in (
            ("common/system.j2", "Supervisor"),
            ("coordinator/system.j2", "Coordinator"),
            ("supervisor/system.j2", "Supervisor"),
            ("checker/system.j2", "Checker"),
        ):
            render_prompt_from_dirs(
                tpl,
                merged_prompts,
                {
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
                    "role_name": role_label,
                },
            )
        extra_kb = tuple(Path(p).resolve() for p in getattr(loaded_cls, "knowledge_base_dirs", ()))
        resolved_candidate = candidate_dir.resolve()
        with suppress(OSError):
            archive_prior_session_workflow(
                self.session_directory,
                resolved_candidate,
                action="hot_switch",
            )
        self.active_overlay_dir = resolved_candidate
        self.active_prompts_dirs = merged_prompts
        self.knowledge_base.builtin_roots = tuple(
            dict.fromkeys((*extra_kb, *(Path(p).resolve() for p in type(self).knowledge_base_dirs)))
        )
        common_sys = self.render_role_prompt("common/system.j2")
        for member in (*self.agent_scheduler.active_agents, *self.agent_scheduler.dormant_agents):
            if isinstance(member, CoordinatorAgent):
                role_sys = self.render_role_prompt(
                    "coordinator/system.j2", {"role_name": member.role_name}
                )
                member.update_system_prompt(merge_prompts([common_sys, role_sys]))
            elif isinstance(member, SupervisorAgent):
                role_sys = self.render_role_prompt(
                    "supervisor/system.j2", {"role_name": member.role_name}
                )
                member.update_system_prompt(merge_prompts([common_sys, role_sys]))
            elif isinstance(member, CheckerAgent):
                role_sys = self.render_role_prompt(
                    "checker/system.j2", {"role_name": member.role_name}
                )
                member.update_system_prompt(merge_prompts([common_sys, role_sys]))

    async def watch_stop_requests(self) -> None:
        """Watch `<session>/runtime/.stop-request` (`pause` or `finish`) from UI controls."""
        request_file = WorkflowRunner.stop_request_path(self.session_directory)
        while not self.shutting_down:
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

    async def watch_resume_requests(self) -> None:
        """Watch `<session>/runtime/.resume-request` while opened in standby mode."""
        request_file = WorkflowRunner.resume_request_path(self.session_directory)
        while not self.active_event.is_set() and not self.shutting_down:
            if request_file.is_file():
                try:
                    can_auto_run = (
                        (self.task.current_task is not None or self.config.task is not None)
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
                                f"Cannot auto-resume session: {problem} Authenticate the backend "
                                "or update `agent_team.roles` with `submit_task`."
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

    async def prompt_coordinator_for_resume_decision(self) -> None:
        """Prompt the resumed Coordinator to greet the user and ask how to continue."""
        coordinator = self.coordinator
        if (
            self.resume_guidance_sent
            or coordinator is None
            or self.shutting_down
            or self.active_event.is_set()
        ):
            return
        self.resume_guidance_sent = True
        items = self.exploration_pool.list()
        counts: dict[str, int] = {}
        for it in items:
            counts[it.status] = counts.get(it.status, 0) + 1
        summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "empty"
        elapsed = f"{self.task.elapsed_seconds:.1f}s"
        usage_note = ""
        if self.task.used_tokens > 0:
            cost_txt = (
                f" ({format_usd(self.task.used_cost_usd)})" if self.task.used_cost_usd > 0 else ""
            )
            usage_note = f"; usage: {format_token_count(self.task.used_tokens)} tokens{cost_txt}"
        stop_txt = (
            self.task.recorded_stop.reason
            if self.task.recorded_stop is not None
            else "Prior RSI workflow run finished."
        )
        prompt = (
            f"[Session recovery] Prior state: {self.prior_state or 'unknown'}; active runtime: "
            f"{elapsed}{usage_note}; workflow revisions: {summary}; stop reason: {stop_txt}.\n\n"
            "Briefly summarize in 1-2 sentences why this evolution session stopped and ask the user "
            "how they would like to proceed (wait for confirmation before calling `resume_workflow` "
            "or `submit_task`)."
        )
        try:
            await coordinator.run_unstructured_turn(prompt, step="resume_guidance")
        except TURN_RUNTIME_EXCEPTIONS as error:
            logger.warning("Coordinator resume greeting skipped after turn error: {}", error)

    def request_report_refresh(self) -> None:
        """Mark `report.md` dirty and wake the background report publisher."""
        self.report_dirty_seq += 1
        self.report_requested.set()

    async def ensure_fresh_report(self) -> None:
        """Flush `report.md` and `explorations/frontier_brief.md` synchronously when dirty."""
        if self.report_flushed_seq >= self.report_dirty_seq or self.storage_abandoned:
            return
        async with self.report_lock:
            target_seq = self.report_dirty_seq
            if self.report_flushed_seq >= target_seq:
                return
            revision = self.task.current_task
            if revision is None:
                self.report_flushed_seq = target_seq
                return
            items = self.exploration_pool.list()
            usage = self.flush_usage(active_seconds=self.task.elapsed_seconds, items=items)
            publication = asyncio.create_task(
                asyncio.to_thread(
                    write_task_report,
                    self.exploration_pool,
                    revision.task_submission.goal,
                    outcome=self.report_outcome,
                    usage=usage,
                    knowledge_base=self.knowledge_base,
                )
            )
            # Invariant: Wait for any in-flight staged file replacement to finish before propagating cancellation.
            try:
                await asyncio.shield(publication)
            except asyncio.CancelledError:
                await asyncio.gather(publication, return_exceptions=True)
                raise
            self.report_flushed_seq = target_seq

    async def run_report_publisher(self) -> None:
        """Coalesce and publish live `report.md` snapshots in the background."""
        while not self.shutting_down:
            await self.report_requested.wait()
            self.report_requested.clear()
            if self.shutting_down:
                return
            with suppress(Exception):
                await self.ensure_fresh_report()

    def retire_active_candidates(self, reason: str) -> None:
        """Archive and retire unfinished workflow candidates cleanly when the session concludes."""
        for item in self.exploration_pool.list():
            if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                with suppress(OSError):
                    archive_candidate_snapshot(self, item, reason="session_concluded")
                status = "mature" if item.exploration_id == BASELINE_ID else "retired"
                self.exploration_pool.update(
                    item.exploration_id,
                    status=status,
                    branch_stop_reason=reason,
                )
        self.checkpoint.observing_candidate_id = None
        reclaim_retired_workspaces(
            self.exploration_pool,
            self.workspaces_directory,
            shared_cache=self.shared_cache,
        )

    def restore_saved_checkpoint(self) -> None:
        """Restore saved member names, sequence counters, overlay state, transcripts, and inboxes."""
        self.checkpoint = load_rsi_checkpoint(self.session_directory)
        for item in self.exploration_pool.list():
            if item.exploration_id and item.status == "pending_confirmation":
                restored = (
                    "experimenting"
                    if self.checkpoint.observing_candidate_id == item.exploration_id
                    else "exploring"
                )
                self.exploration_pool.update(item.exploration_id, status=restored)
        active_wf_file = (
            WorkflowRunner.runtime_directory(self.session_directory) / "active_workflow.json"
        )
        if active_wf_file.is_file():
            with suppress(Exception):
                saved_wf = json.loads(active_wf_file.read_text(encoding="utf-8"))
                host_spec = saved_wf.get("host_workflow_spec")
                if (
                    isinstance(saved_wf, dict)
                    and saved_wf.get("status") == "active"
                    and (host_spec is None or host_spec == str(self.config.workflow_name))
                ):
                    raw_dir = saved_wf.get("workflow_dir")
                    if isinstance(raw_dir, str) and Path(raw_dir).is_dir():
                        self.activate_workflow_directory(Path(raw_dir))
        self.agent_scheduler.agent_name_counters.update(self.checkpoint.agent_name_counters)
        if self.checkpoint.coordinator_name:
            self.workgroups.global_workgroup.saved_agent_names[CoordinatorAgent.role_name] = (
                self.checkpoint.coordinator_name
            )
        if self.checkpoint.supervisor_name:
            self.workgroups.ensure(SUPERVISORS_WORKGROUP_NAME).saved_agent_names[
                SupervisorAgent.role_name
            ] = self.checkpoint.supervisor_name
        if self.checkpoint.checker_name:
            self.workgroups.ensure(CHECKERS_WORKGROUP_NAME).saved_agent_names[
                CheckerAgent.role_name
            ] = self.checkpoint.checker_name
        for member_name, paths in self.checkpoint.retired_records.items():
            wg_name, sep, _ = member_name.partition("/")
            group = (
                self.workgroups.global_workgroup
                if not sep or wg_name == self.config.GLOBAL_WORKGROUP_NAME
                else self.workgroups.ensure(wg_name)
            )
            group.retired_records[member_name] = tuple(Path(p) for p in paths)
        self.workgroups.restore_pending_inboxes(self.checkpoint.pending_agent_inboxes)

    def save_checkpoint(self) -> None:
        """Persist `RsiCheckpoint` and active task runtime to disk."""
        if self.storage_abandoned:
            return
        self.task.flush_elapsed()
        retired_records: dict[str, list[str]] = {
            name: list(paths) for name, paths in self.checkpoint.retired_records.items()
        }
        for group in self.workgroups.values():
            for name, paths in group.retired_records.items():
                if paths:
                    prev = retired_records.get(name, [])
                    retired_records[name] = list(
                        dict.fromkeys((*prev, *(str(p) for p in paths)))
                    )
        self.checkpoint = self.checkpoint.model_copy(
            update={
                "agent_name_counters": dict(self.agent_scheduler.agent_name_counters),
                "coordinator_name": self.workgroups.global_workgroup.saved_agent_names.get(
                    CoordinatorAgent.role_name, self.checkpoint.coordinator_name
                ),
                "pending_agent_inboxes": self.workgroups.snapshot_pending_inboxes(),
                "retired_records": retired_records,
            }
        )
        save_rsi_checkpoint(self.session_directory, self.checkpoint)

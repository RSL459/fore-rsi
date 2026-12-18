# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `sidecar-watchdog` workflow for continuous session oversight and staged repairs.

`SidecarWatchdogWorkflow` (`--workflow sidecar-watchdog`) runs on `LeadCheckerPoolWorkflow` with a
3-role oversight team (`Coordinator`, `Auditor`, `Checker`) and serves as both:
1. Companion oversight sidecar attached to `TaskDefaultWorkflow` / `TaskInferenceWorkflow` under
   `<session>/subworkflows/sidecar-watchdog/` (`run_attached_watchdog_sidecar`):
   - Sleeps at zero idle tokens between scheduled or event-driven wakeups.
   - Observational pulses (`action='observe'`) publish `<session>/watchdog/<agent>-review-<n>.md`
     and deliver peer `nudges` and `requested_directions` directly without waking `Checker`.
   - High-impact interventions (`action='intervene'`: staged repairs under `shared/` or
     `knowledge_base/`, measurement invalidations, tainted `mature`-node demotions, queued
     experiment cancellations, or role/resource rebalancing) pass blind cross-family `Checker`
     verification before atomic commit onto `<target_session>`.
2. Standalone oversight session (`forersi --workflow sidecar-watchdog --reference <session>`):
   monitors a detached session via `SessionMonitor(..., wake_on_watchdog_reports=False)` and
   applies blind-checked staged `shared/`/`knowledge_base/` edits, `invalidate_measurements`, and
   `demote_mature_nodes` while refreshing `<session>/report.md` and `explorations/frontier_brief.md`.

Watchdog never writes `runtime/.workflow-switch` (owned exclusively by Layer-2 `rsi-default`) and
never directly mutates candidate `workspaces/` (owned by Explorers).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, cast

from forersi.config import WorkflowConfig
from forersi.utils.paths import prune_covered_directories
from forersi.utils.prompt_renderer import render_prompt_from_dirs
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.knowledge_base import KnowledgeBase
from forersi.workflow_runtimes.lead_checker_workflow import LeadCheckerPoolWorkflow
from forersi.workflow_runtimes.session_monitor import (
    SessionMonitor,
    collect_target_accessible_directories,
    resolve_monitored_session_target,
)
from forersi.workflow_runtimes.shared_docs import SharedDocs
from forersi.workflow_runtimes.task import Task, TaskRevision

from . import PROMPTS_DIR
from .agents import AuditorAgent, CheckerAgent, CoordinatorAgent
from .checkpoint import (
    AUDITORS_WORKGROUP_NAME,
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    SidecarWatchdogCheckpoint,
    load_watchdog_checkpoint,
    save_watchdog_checkpoint,
    watchdog_checkpoint_path,
)
from .subflows import run_watchdog_sidecar_subflow

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "AUDITORS_WORKGROUP_NAME",
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "SidecarWatchdogCheckpoint",
    "SidecarWatchdogWorkflow",
    "load_watchdog_checkpoint",
    "save_watchdog_checkpoint",
    "watchdog_checkpoint_path",
]


class SidecarWatchdogWorkflow(LeadCheckerPoolWorkflow[SidecarWatchdogCheckpoint]):
    """Orchestrate zero-idle-token `Auditor` oversight and blind `Checker` staged commits.

    End-to-end `sidecar-watchdog` flow:
        Coordinator (`global`) / attached parent session
            --> zero-idle-token wait (`wait_for_next_watchdog_trigger` / `SessionMonitor`)
            --> [2–3 Step Oversight State Machine (`Auditor`)]
                  Step 1: `WatchdogInspectionAudit` (primary transcripts, contracts, parity, role health, portfolio, on-demand SOTA)
                  +-- any defect/anomaly AND not urgent incident --> Step 2 `WatchdogDeepIssueExcavation`
                  Step 3: `WatchdogAuditDecision` (isolated staging for `shared/` & `knowledge_base/`):
                    +-- `action='observe'`   --> publish review + deliver `requested_directions` & `nudges`
                    +-- `action='intervene'` --> blind `Checker.review_intervention` --> conflict-safe commit / rework
    """

    workflow_name = "sidecar-watchdog"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR,)
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        CoordinatorAgent.role_name: CoordinatorAgent,
        AuditorAgent.role_name: AuditorAgent,
        CheckerAgent.role_name: CheckerAgent,
    }
    checkpoint_cls = SidecarWatchdogCheckpoint
    coordinator_role_cls = CoordinatorAgent
    lead_role_cls = AuditorAgent
    checker_role_cls = CheckerAgent
    lead_workgroup_name = AUDITORS_WORKGROUP_NAME
    checker_workgroup_name = CHECKERS_WORKGROUP_NAME
    lead_checkpoint_field = "auditor_name"
    session_concluded_reason = "Watchdog sidecar session concluded."

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        """Initialize `LeadCheckerPoolWorkflow` state and zero-feedback-loop `SessionMonitor`."""
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.attached_parent: TaskPoolWorkflow | None = None
        self.parent_prompts_dirs: tuple[Path, ...] = ()
        self.synced_parent_revision: int = -1
        self.synced_parent_prompts: tuple[Path, ...] = ()
        self.target_monitor = SessionMonitor(self.session_directory.parent)

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Drive the reactive zero-idle-token `Auditor` + blind `Checker` oversight loop."""
        await run_watchdog_sidecar_subflow(self, workspace_id)

    def resolve_target_session_dir(self) -> Path | None:
        """Return the attached parent session directory or resolved standalone `--reference` target."""
        if self.attached_parent is not None:
            return self.attached_parent.session_directory.resolve()
        raw = (self.checkpoint.target_session or "").strip()
        resolved: Path | None = None
        if raw:
            _, _, candidate = resolve_monitored_session_target(self.session_directory.parent, raw)
            if candidate.is_dir() or not self.reference_sessions:
                resolved = candidate
        if resolved is None and self.reference_sessions:
            _, _, resolved = resolve_monitored_session_target(
                self.session_directory.parent,
                str(self.reference_sessions[0].directory),
            )
        if resolved is None:
            return None
        self.checkpoint.target_session = str(resolved)
        return resolved

    def resolve_target_task_file(
        self,
        target_session_dir: Path,
        fallback_revision: TaskRevision,
    ) -> Path:
        """Resolve the monitored target session's real `task_file` across companion and standalone modes."""
        if self.attached_parent is not None and self.attached_parent.task.current_task is not None:
            return self.attached_parent.task.current_task.revision_file_path.resolve()
        resolved_target = target_session_dir.expanduser().resolve()
        if (
            resolved_target != self.session_directory.resolve()
            and (resolved_target / WorkflowConfig.RUNTIME_DIR_NAME / "task").is_dir()
        ):
            target_task = Task(resolved_target, auto_start_clock=False)
            if target_task.current_task is not None:
                return target_task.current_task.revision_file_path.resolve()
        return fallback_revision.revision_file_path.resolve()

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        """Return `<session>`, `<target_session>`, `--reference` sessions, and external workspaces."""
        target_dirs = collect_target_accessible_directories(
            self.resolve_target_session_dir(),
            pool=self.attached_parent.exploration_pool
            if self.attached_parent is not None
            else None,
        )
        return prune_covered_directories((*super().workflow_accessible_directories(), *target_dirs))

    def target_shared_docs(self) -> SharedDocs:
        """Return `SharedDocs` bound to the monitored target session."""
        if self.attached_parent is not None:
            return self.attached_parent.shared_docs
        target_dir = self.resolve_target_session_dir()
        if target_dir is not None and target_dir != self.session_directory.resolve():
            return SharedDocs(target_dir)
        return self.shared_docs

    def target_knowledge_base(self) -> KnowledgeBase:
        """Return `KnowledgeBase` bound to the monitored target session."""
        if self.attached_parent is not None:
            return self.attached_parent.knowledge_base
        target_dir = self.resolve_target_session_dir()
        if target_dir is not None and target_dir != self.session_directory.resolve():
            return KnowledgeBase(target_dir)
        return self.knowledge_base

    def extra_prompt_context(self) -> dict[str, Any]:
        """Expose monitored target-session paths, `SharedDocs`, `KnowledgeBase`, and overlay variables."""
        parent = self.attached_parent
        inherited: dict[str, Any] = {}
        if parent is not None:
            active_context_hook = getattr(parent, "active_prompt_context", None)
            if callable(active_context_hook):
                raw_context = active_context_hook()
                if isinstance(raw_context, Mapping):
                    inherited.update(raw_context)
            else:
                inherited.update(parent.extra_prompt_context())
        target_root = (self.resolve_target_session_dir() or self.session_directory).resolve()
        return {
            **inherited,
            "session_directory": self.session_directory,
            "workspaces_directory": self.workspaces_directory,
            "target_session_directory": target_root,
            "shared_directory": (target_root / "shared").resolve(),
            "shared_docs": self.target_shared_docs(),
            "knowledge_base": self.target_knowledge_base(),
            "target_profile_path": (target_root / "shared" / "target_profile.md").resolve(),
            "runbook_path": (target_root / "shared" / "experiment_runbook.md").resolve(),
            "frontier_brief_path": (target_root / "explorations" / "frontier_brief.md").resolve(),
        }

    def render_role_prompt(
        self,
        template: str,
        context: Mapping[str, Any] | None = None,
        *,
        exploration_id: str | None = None,
    ) -> str:
        """Render `template`, propagating parent/overlay `auditor/` prompts without overriding Watchdog `common/`/`checker/`."""
        if (self.attached_parent is not None or self.parent_prompts_dirs) and template.startswith(
            "auditor/"
        ):
            _ = exploration_id
            merged: dict[str, Any] = {
                "session_directory": self.session_directory,
                "workspaces_directory": self.workspaces_directory,
                "shared_directory": self.shared_directory,
                "shared_docs": self.target_shared_docs(),
                "shared_cache": self.shared_cache,
                "knowledge_base": self.target_knowledge_base(),
                "overview_report_path": self.overview_report_path,
                "frontier_brief_path": self.frontier_brief_path,
                "reference_sessions": self.reference_sessions,
                **self.extra_prompt_context(),
            }
            if context:
                merged.update(context)
            search_dirs = tuple(dict.fromkeys((*self.parent_prompts_dirs, *self.prompts_dirs)))
            return render_prompt_from_dirs(template, search_dirs, merged)
        return super().render_role_prompt(template, context, exploration_id=exploration_id)

    async def sync_from_attached_parent(self) -> None:
        """Synchronize `TaskRevision`, `Auditor`/`Checker` allocations, and overlay prompts from `attached_parent`."""
        # Break import cycle with `.attach`.
        from .attach import build_watchdog_sidecar_submission

        parent = self.attached_parent
        if parent is None or parent.shutting_down or self.shutting_down:
            return
        parent_revision = parent.task.current_task
        if parent_revision is None:
            return
        active_prompts_hook = getattr(parent, "active_prompts_dirs", None)
        prompts_dirs = (
            tuple(Path(prompt_dir).resolve() for prompt_dir in active_prompts_hook())
            if callable(active_prompts_hook)
            else tuple(Path(prompt_dir).resolve() for prompt_dir in parent.prompts_dirs)
        )
        if prompts_dirs != self.synced_parent_prompts:
            self.parent_prompts_dirs = prompts_dirs
            self.synced_parent_prompts = prompts_dirs
            for member in (
                *self.agent_scheduler.active_agents,
                *self.agent_scheduler.dormant_agents,
            ):
                if isinstance(member, AuditorAgent) and member.state != AgentState.RUNNING:
                    member.refresh_system_prompt()

        if parent_revision.revision_number != self.synced_parent_revision:
            new_submission = build_watchdog_sidecar_submission(parent, parent_revision)
            if new_submission is None:
                self.request_operator_stop("Watchdog disabled on parent session")
                return
            self.cached_standby_targets = parent.cached_standby_targets
            effective_roles = await self.with_standby_harness_allocations(
                self.effective_team_roles(new_submission.agent_team.roles),
                constraints=parent_revision.task_submission.constraints,
            )
            async with self.agent_scheduler.role_quota_update(
                effective_roles,
                context_window_tokens=new_submission.agent_team.effective_context_window_tokens,
                auto_compact_percent=new_submission.agent_team.effective_auto_compact_percent,
                elastic_slots=new_submission.agent_team.elastic_slots,
            ):
                self.task.publish_task(new_submission)
            self.synced_parent_revision = parent_revision.revision_number

    async def ensure_auditor_member(self, workspace_id: str) -> AuditorAgent:
        """Ensure one live quota-eligible `AuditorAgent` in `auditors`."""
        return cast("AuditorAgent", await self.ensure_lead_member(workspace_id))

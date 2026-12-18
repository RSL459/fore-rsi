# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `sidecar-checker` workflow for isolated blind candidate verification and audit sign-off.

`SidecarCheckerWorkflow` (`--workflow sidecar-checker`) runs on `LeadCheckerPoolWorkflow` with a
2-role verification team (`Coordinator`, `Checker`) and serves as both:
1. Companion verification sidecar attached to `TaskDefaultWorkflow` / `TaskInferenceWorkflow` under
   `<session>/subworkflows/sidecar-checker/` (`AttachedCheckerSidecar`):
   - `--reference` adoption, `#0` baseline, and pre-edit Socratic challenges run in 1 blind
     cross-family `Checker` turn.
   - Candidate `#1+` (`publish=True` or `is_finish=True`) runs in 1 dedicated independent
     cold-start cross-family blind `Checker` turn with an isolated
     `<sidecar>/workspaces/<n>-verify-node-<id>/` checkout provisioned directly for adversarial,
     holdout, and workload-parity probes (cleaned up on turn exit).
2. Standalone verification session (`forersi --workflow sidecar-checker --reference <session>`):
   independently re-verifies candidate checkouts and measurements of a saved or active session.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from forersi.config import WorkflowConfig
from forersi.utils.paths import prune_covered_directories
from forersi.utils.prompt_renderer import render_prompt_from_dirs
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.exploration_pool import ExplorationPool
from forersi.workflow_runtimes.lead_checker_workflow import LeadCheckerPoolWorkflow
from forersi.workflow_runtimes.session_monitor import (
    collect_target_accessible_directories,
    resolve_monitored_session_target,
)
from forersi.workflow_runtimes.shared_docs import SharedDocs

from . import PROMPTS_DIR
from .agents import CheckerAgent, CoordinatorAgent
from .checkpoint import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    SidecarCheckerCheckpoint,
    checker_checkpoint_path,
    load_checker_checkpoint,
    save_checker_checkpoint,
)
from .subflows import run_checker_subflow

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "SidecarCheckerCheckpoint",
    "SidecarCheckerWorkflow",
    "checker_checkpoint_path",
    "load_checker_checkpoint",
    "save_checker_checkpoint",
]


class SidecarCheckerWorkflow(LeadCheckerPoolWorkflow[SidecarCheckerCheckpoint]):
    """Orchestrate isolated blind cross-family `Checker` verification and audit sign-off."""

    workflow_name = "sidecar-checker"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR,)
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        CoordinatorAgent.role_name: CoordinatorAgent,
        CheckerAgent.role_name: CheckerAgent,
    }
    checkpoint_cls = SidecarCheckerCheckpoint
    coordinator_role_cls = CoordinatorAgent
    lead_role_cls = CheckerAgent
    checker_role_cls = CheckerAgent
    lead_workgroup_name = CHECKERS_WORKGROUP_NAME
    checker_workgroup_name = CHECKERS_WORKGROUP_NAME
    lead_checkpoint_field = "checker_name"
    session_concluded_reason = "Checker sidecar session concluded."

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        """Initialize `LeadCheckerPoolWorkflow` state and optional attached-parent bindings."""
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.attached_parent: TaskPoolWorkflow | None = None
        self.parent_prompts_dirs: tuple[Path, ...] = ()
        self.attached_ready = asyncio.Event()
        self.attached_close_event = asyncio.Event()

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Host resident companion reviews when attached, or run standalone `--reference` verification."""
        await run_checker_subflow(self, workspace_id)

    def effective_target_pool(self) -> ExplorationPool | None:
        """Return the attached parent's `ExplorationPool` when companion-mounted, or `None`."""
        if self.attached_parent is not None:
            return self.attached_parent.exploration_pool
        return None

    def resolve_target_session_dir(self) -> Path:
        """Return the attached parent session directory, persisted/referenced target session, or `session_directory`."""
        if self.attached_parent is not None:
            return self.attached_parent.session_directory.resolve()
        raw_target = (self.checkpoint.target_session or "").strip()
        if raw_target:
            _, _, candidate = resolve_monitored_session_target(
                self.session_directory.parent,
                raw_target,
            )
            if candidate.is_dir() or not self.reference_sessions:
                return candidate
        if self.reference_sessions:
            _, _, resolved = resolve_monitored_session_target(
                self.session_directory.parent,
                str(self.reference_sessions[0].directory),
            )
            return resolved
        return self.session_directory.resolve()

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        """Return `<session>`, `<target_session>`, `--reference` sessions, and external workspaces."""
        target_dirs = collect_target_accessible_directories(
            self.resolve_target_session_dir(),
            pool=self.effective_target_pool(),
        )
        return prune_covered_directories((*super().workflow_accessible_directories(), *target_dirs))

    def target_shared_docs(self) -> SharedDocs:
        """Return `SharedDocs` bound to the target session being verified."""
        if self.attached_parent is not None:
            return self.attached_parent.shared_docs
        target_root = self.resolve_target_session_dir()
        if target_root != self.session_directory.resolve():
            return SharedDocs(target_root)
        return self.shared_docs

    def extra_prompt_context(self) -> dict[str, Any]:
        """Expose target-session paths, `SharedDocs`, and any attached parent / overlay variables."""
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
        target_root = self.resolve_target_session_dir()
        return {
            **inherited,
            "session_directory": self.session_directory,
            "workspaces_directory": self.workspaces_directory,
            "target_session_directory": target_root,
            "shared_directory": (target_root / "shared").resolve(),
            "shared_docs": self.target_shared_docs(),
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
        """Render `template`, propagating parent/overlay prompt directories and context when attached."""
        if (self.attached_parent is not None or self.parent_prompts_dirs) and template.startswith(
            ("common/", "checker/")
        ):
            merged: dict[str, Any] = {
                "session_directory": self.session_directory,
                "workspaces_directory": self.workspaces_directory,
                "shared_directory": self.shared_directory,
                "shared_docs": self.target_shared_docs(),
                "shared_cache": self.shared_cache,
                "knowledge_base": self.knowledge_base,
                "overview_report_path": self.overview_report_path,
                "frontier_brief_path": self.frontier_brief_path,
                "reference_sessions": self.reference_sessions,
                **self.extra_prompt_context(),
            }
            parent = self.attached_parent
            if parent is not None and exploration_id is not None:
                active_context_hook = getattr(parent, "active_prompt_context", None)
                if callable(active_context_hook):
                    node_context = active_context_hook(exploration_id)
                    if isinstance(node_context, Mapping):
                        merged.update(node_context)
                        merged["session_directory"] = self.session_directory
                        merged["workspaces_directory"] = self.workspaces_directory
                        merged["shared_docs"] = self.target_shared_docs()
            if context:
                merged.update(context)
            search_dirs = tuple(dict.fromkeys((*self.parent_prompts_dirs, *self.prompts_dirs)))
            return render_prompt_from_dirs(template, search_dirs, merged)
        return super().render_role_prompt(template, context, exploration_id=exploration_id)

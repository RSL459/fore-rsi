# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `forersi-maintain` workflow for Layer-3 ForeRSI repository maintenance and blind PR review.

`ForersiMaintainWorkflow` (`--workflow forersi-maintain`, sharing `scripts/verify_local.py` and
standalone topic standards with `.agents/skills/forersi-maintain/SKILL.md`) consolidates
`--reference` discoveries or user requests inside isolated Git worktrees using an adaptive 3-stage
`Maintainer` flow, a brief fresh-context pre-edit Socratic `Checker` challenge on structural edits,
explicit authorization checks before any remote `git push` / GitHub PR action, and a 2-pass
zero-poisoning blind `Checker` review.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar, cast

from forersi.config import WorkflowConfig
from forersi.utils.paths import prune_covered_directories
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.lead_checker_workflow import LeadCheckerPoolWorkflow

from . import KNOWLEDGE_BASE_DIR, PROMPTS_DIR
from .agents import CheckerAgent, CoordinatorAgent, MaintainerAgent
from .checkpoint import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    MAINTAINERS_WORKGROUP_NAME,
    ForersiMaintainCheckpoint,
    forersi_maintain_checkpoint_path,
    load_forersi_maintain_checkpoint,
    save_forersi_maintain_checkpoint,
)
from .subflows import run_maintenance_subflow

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "MAINTAINERS_WORKGROUP_NAME",
    "ForersiMaintainCheckpoint",
    "ForersiMaintainWorkflow",
    "forersi_maintain_checkpoint_path",
    "load_forersi_maintain_checkpoint",
    "save_forersi_maintain_checkpoint",
]


class ForersiMaintainWorkflow(LeadCheckerPoolWorkflow[ForersiMaintainCheckpoint]):
    """Orchestrate adaptive 3-stage `Maintainer` work and 2-pass blind `Checker` verification.

    End-to-end Layer-3 `forersi-maintain` flow:
        Coordinator (`global`)     --> `submit_task` (`Maintainer` + `Checker`, `allow_remote_pr_actions=False`)
            --> [Adaptive 3-Stage Maintainer Loop (`Maintainer`)]
                  Stage 1 (`ScopeAndDesignPlan`): `git log -S/-L`, `--reference` evidence, 3-route comparison, & protected invariants
                  +-- `major_structural` edit --> pre-edit Socratic challenge (`Checker`, file paths only)
                  Stage 2 (`WorktreeExecutionAndAudit`): isolated worktree edit, full-module cleanup, & `scripts/verify_local.py`
                  Stage 3 (`MaintenanceTurnDecision`): `promote_candidate` / `retire_candidate` / `finish` -----+
                                                                                                                v
            <-- [Two-Pass Zero-Poisoning Blind Audit (`Checker`, fresh context)] <------------------------------+
                  Pass 1 (`BlindTechnicalReview`): blind reconstruction, git-history invariants, adversarial probe
                  Pass 2 (`MaintenanceCheckDecision`): hygiene, local verification, PR auth boundary & final verdict
    """

    workflow_name = "forersi-maintain"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR,)
    knowledge_base_dirs: ClassVar[tuple[Path, ...]] = (KNOWLEDGE_BASE_DIR,)
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        CoordinatorAgent.role_name: CoordinatorAgent,
        MaintainerAgent.role_name: MaintainerAgent,
        CheckerAgent.role_name: CheckerAgent,
    }
    checkpoint_cls = ForersiMaintainCheckpoint
    coordinator_role_cls = CoordinatorAgent
    lead_role_cls = MaintainerAgent
    checker_role_cls = CheckerAgent
    lead_workgroup_name = MAINTAINERS_WORKGROUP_NAME
    checker_workgroup_name = CHECKERS_WORKGROUP_NAME
    lead_checkpoint_field = "maintainer_name"
    session_concluded_reason = "ForeRSI repository maintenance and review session concluded."

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        """Initialize shared stores for `forersi-maintain`."""
        super().__init__(config, session_directory, cache_directory=cache_directory)

    @classmethod
    def extra_paused_checkpoint_reset(cls) -> dict[str, object]:
        """Clear `active_candidate_id` when a paused maintenance session is finalized offline."""
        return {"active_candidate_id": None}

    def extra_retire_cleanup(self) -> None:
        """Clear `active_candidate_id` when retiring unfinished maintenance worktree candidates."""
        self.checkpoint.active_candidate_id = None

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Drive the adaptive 3-stage `Maintainer` + 2-pass blind `Checker` loop."""
        await run_maintenance_subflow(self, workspace_id)

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        """Include `checkpoint.repository_root` when maintaining an external checkout."""
        base_dirs = list(super().workflow_accessible_directories())
        raw_repo = (self.checkpoint.repository_root or "").strip()
        if raw_repo:
            repo_path = Path(raw_repo).expanduser().resolve()
            if repo_path.is_dir() and repo_path not in base_dirs:
                base_dirs.append(repo_path)
        return prune_covered_directories(base_dirs)

    async def ensure_maintainer_member(self, workspace_id: str) -> MaintainerAgent:
        """Ensure one live quota-eligible `MaintainerAgent` in `maintainers`."""
        return cast("MaintainerAgent", await self.ensure_lead_member(workspace_id))

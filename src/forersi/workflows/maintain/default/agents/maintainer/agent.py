# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""`MaintainerAgent` executing the adaptive 3-stage ForeRSI maintenance and PR review flow."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.task_pool_workflow import (
    coordinator_transcript_paths,
    decision_ledger_file_path,
    operator_intent_digest,
    operator_intent_file_path,
)
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflows.principles import resolve_principle_paths

from .tools import (
    MaintenanceTurnDecision,
    ScopeAndDesignPlan,
    WorktreeExecutionAndAudit,
    commit_maintenance_turn,
    create_maintenance_candidate,
    resolve_active_maintainer_worktree,
    validate_scope_and_design_plan,
    validate_worktree_execution_and_audit,
)

if TYPE_CHECKING:
    from ...workflow import ForersiMaintainWorkflow

__all__ = ["MaintainerAgent"]

type PreEditChallengeRunner = Callable[
    [ScopeAndDesignPlan, Path],
    Awaitable[str | None],
]


class MaintainerAgent(BaseAgent):
    """Primary Layer-3 maintainer consolidating discoveries into blank-slate code or reviewing PRs.

    Adaptive 3-stage state machine per cycle:
        Stage 1 `maintainer/scope_and_design.j2`
            --> `ask(ScopeAndDesignPlan)` (archaeology, canary sweep, scope, 3-route design)
            +-- `major_structural` edit (non-`review_pr`):
                  --> brief fresh cross-family `Checker` Socratic challenge (file paths only)
        [when `requires_new_worktree_execution=True`]
            --> Stage 2 `maintainer/execute_and_audit.j2`
                --> `create_maintenance_candidate` + blank-slate edit/delete + full-module
                    subtraction + `scripts/verify_local.py`
                --> `ask(WorktreeExecutionAndAudit)`
        Stage 3 `maintainer/decide_turn.j2`
            --> `ask(MaintenanceTurnDecision)` (`continue_iteration` / `retire_candidate` /
                                                `promote_candidate` / `finish`)
    """

    role_name = "Maintainer"
    step_models = (
        ScopeAndDesignPlan,
        WorktreeExecutionAndAudit,
        MaintenanceTurnDecision,
    )

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: ForersiMaintainWorkflow,
    ) -> None:
        """Bind worktree candidate creation and 3-stage submission models."""
        self.workflow = workflow
        self.reports = WatchdogReports(workflow.session_directory)
        self.review_number = workflow.checkpoint.review_number
        self.review_path: Path | None = None
        self.active_candidate_id: str | None = workflow.checkpoint.active_candidate_id
        self.current_plan: ScopeAndDesignPlan | None = None
        self.current_execution: WorktreeExecutionAndAudit | None = None
        tools = [register_agent_tool(create_maintenance_candidate, maintainer=self)]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2"),
                workflow.render_role_prompt(
                    "maintainer/system.j2",
                    {"role_name": self.role_name},
                ),
            ]
        )

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute maintainer token spend to the active worktree candidate."""
        candidate_id = self.active_candidate_id or self.workflow.checkpoint.active_candidate_id
        return (candidate_id,) if candidate_id else ()

    async def run_maintenance_cycle(
        self,
        revision: TaskRevision,
        *,
        wake_reasons: tuple[str, ...],
        feedback: str | None = None,
        pre_edit_challenge: PreEditChallengeRunner | None = None,
    ) -> MaintenanceTurnDecision:
        """Execute Stage 1 (plan + optional Socratic challenge), Stage 2 (execute/verify), Stage 3 (settle)."""
        intent_path = operator_intent_file_path(self.workflow.session_directory)
        intent_digest = operator_intent_digest(intent_path)
        started_steering_revision = int(self.workflow.checkpoint.steering_revision)
        cycle_signature: list[object] = [
            int(revision.revision_number),
            feedback or "",
            intent_digest,
            started_steering_revision,
        ]
        cycle = self.workflow.start_resumable_cycle(
            self,
            revision_number=int(revision.revision_number),
            cycle_signature=cycle_signature,
            next_review_number=len(self.reports.published_names()) + 1,
        )
        self.review_number = cycle.review_number
        self.review_path = cycle.review_path
        self.current_plan = None
        self.current_execution = None

        await self.workflow.ensure_fresh_report()
        repository_root = Path(
            self.workflow.checkpoint.repository_root or str(Path.cwd())
        ).resolve()
        principle_paths = [
            str(path)
            for path in resolve_principle_paths(
                ("code_style", "code_review", "decisions", "ui_copy"),
                repository_root=repository_root,
            )
        ]
        decision_ledger_path = decision_ledger_file_path(self.workflow.session_directory)
        graduation_paths = [
            str(grad_path)
            for ref in self.workflow.reference_sessions
            for candidate_name in ("upstream_graduation.md", "decision_ledger.md")
            if (grad_path := (ref.directory / "shared" / candidate_name)).is_file()
        ]
        if decision_ledger_path.is_file():
            graduation_paths.append(str(decision_ledger_path))
        stage1_context: dict[str, object] = {
            "revision": revision.revision_number,
            "task_file": revision.revision_file_path.resolve(),
            "operator_intent_path": intent_path,
            "operator_intent_exists": intent_path.is_file(),
            "coordinator_transcript_paths": coordinator_transcript_paths(
                self.workflow.session_directory
            ),
            "wake_reasons": wake_reasons,
            "feedback": feedback,
            "repository_root": str(repository_root),
            "allow_remote_pr_actions": self.workflow.checkpoint.allow_remote_pr_actions,
            "pool_items": self.workflow.exploration_pool.list(),
            "workspaces_directory": self.workflow.workspaces_directory,
            "review_path": self.review_path,
            "reference_sessions": self.workflow.reference_sessions,
            "graduation_paths": graduation_paths,
            "principle_paths": principle_paths,
            "stop_conditions": tuple(revision.task_submission.constraints.stop_conditions),
            "create_tool": create_maintenance_candidate.__name__,
        }

        def sync_restored_candidate(item: WorktreeExecutionAndAudit) -> None:
            self.active_candidate_id = item.candidate_id

        try:
            self.workflow.checkpoint.current_stage = "scope_and_design"
            plan = await cycle.run_step(
                "plan",
                ScopeAndDesignPlan,
                template="maintainer/scope_and_design.j2",
                context={**stage1_context, "step_tool": ScopeAndDesignPlan.tool_name},
                step="scope_and_design_plan",
                validate=lambda item: validate_scope_and_design_plan(self, item),
                retry_prompt=(
                    "Complete primary archaeology, 3-route design, and verification plan via "
                    f"`{ScopeAndDesignPlan.tool_name}`."
                ),
            )
            self.current_plan = plan
            plan_artifact_path = (
                self.workflow.session_directory
                / self.workflow.config.RUNTIME_DIR_NAME
                / self.workflow.config.WORKFLOW_RUNTIME_DIR_NAME
                / f"plan_cycle_{self.review_number}.json"
            )
            plan_artifact_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            write_private_text(
                plan_artifact_path,
                json.dumps(plan.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
            )
            cycle.write_state_card(
                [
                    f"# Layer-3 Cycle #{self.review_number} State Card",
                    f"- Mode: `{plan.mode}` | Scope: `{plan.scope}` | Repo: `{plan.repository_root}`",
                    f"- Plan artifact: `{plan_artifact_path}`",
                    f"- Planned deletions: {plan.superseded_paths_to_delete[:6]}",
                ]
            )

            challenge_note: str | None = None
            if (
                pre_edit_challenge is not None
                and plan.requires_new_worktree_execution
                and plan.scope == "major_structural"
                and plan.mode != "review_pr"
            ):
                cached_note = cycle.saved_cycle.get("pre_edit_challenge")
                if isinstance(cached_note, str):
                    challenge_note = cached_note or None
                else:
                    challenge_note = await pre_edit_challenge(plan, plan_artifact_path)
                    cycle.saved_cycle["pre_edit_challenge"] = challenge_note or ""
                    self.workflow.persist_cycle_step(
                        cycle.saved_cycle,
                        expected_steering_revision=started_steering_revision,
                    )

            if plan.requires_new_worktree_execution:
                self.workflow.checkpoint.current_stage = "execute_and_audit"
                execution = await cycle.run_step(
                    "execution",
                    WorktreeExecutionAndAudit,
                    template="maintainer/execute_and_audit.j2",
                    context={
                        "mode": plan.mode,
                        "scope": plan.scope,
                        "repository_root": plan.repository_root,
                        "allow_remote_pr_actions": self.workflow.checkpoint.allow_remote_pr_actions,
                        "plan_artifact_path": str(plan_artifact_path),
                        "superseded_paths_to_delete": plan.superseded_paths_to_delete,
                        "verification_plan": plan.verification_plan,
                        "pre_edit_challenge": challenge_note,
                        "principle_paths": principle_paths,
                        "create_tool": create_maintenance_candidate.__name__,
                        "step_tool": WorktreeExecutionAndAudit.tool_name,
                    },
                    step="execute_and_audit_worktree",
                    validate=lambda item: validate_worktree_execution_and_audit(self, item),
                    on_restored=sync_restored_candidate,
                    retry_prompt=(
                        "Complete isolated worktree edits, dead-code subtraction, and local "
                        f"verification, then submit `{WorktreeExecutionAndAudit.tool_name}`."
                    ),
                )
                self.current_execution = execution
                cycle.write_state_card(
                    [
                        f"# Layer-3 Cycle #{self.review_number} State Card",
                        f"- Candidate: `#{execution.candidate_id}` | local_verified={execution.local_verification_passed} | unresolved={len(execution.unresolved_defects)}",
                        f"- Touched files: {execution.touched_or_reviewed_files[:6]}",
                    ]
                )

            self.workflow.checkpoint.current_stage = "settlement"
            decision = await cycle.run_step(
                None,
                MaintenanceTurnDecision,
                template="maintainer/decide_turn.j2",
                context={
                    "mode": plan.mode,
                    "scope": plan.scope,
                    "active_candidate_id": (
                        self.current_execution.candidate_id
                        if self.current_execution is not None
                        else self.active_candidate_id
                    ),
                    "active_worktree_path": str(resolve_active_maintainer_worktree(self)),
                    "local_verification_passed": (
                        self.current_execution.local_verification_passed
                        if self.current_execution is not None
                        else None
                    ),
                    "unresolved_defects": (
                        self.current_execution.unresolved_defects
                        if self.current_execution is not None
                        else []
                    ),
                    "review_path": self.review_path,
                    "pool_items": self.workflow.exploration_pool.list(),
                    "stop_conditions": tuple(revision.task_submission.constraints.stop_conditions),
                    "tool": MaintenanceTurnDecision.tool_name,
                },
                step="commit_maintenance_decision",
                validate=lambda item: commit_maintenance_turn(self, item),
                retry_prompt=f"Finalize this cycle via `{MaintenanceTurnDecision.tool_name}`.",
            )
            self.workflow.checkpoint.pending_cycle_state.clear()
            return decision
        finally:
            self.current_plan = None
            self.current_execution = None

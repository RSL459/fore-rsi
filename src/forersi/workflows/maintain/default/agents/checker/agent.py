# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Independent cross-family `CheckerAgent` executing pre-edit Socratic challenges and 2-pass blind reviews."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.checker_challenge import (
    SOCRATIC_CHALLENGE_TEMPLATE,
    SocraticChallengeDecision,
    build_challenge_prompt_context,
    validate_socratic_challenge,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.task_pool_workflow import (
    coordinator_transcript_paths,
    decision_ledger_file_path,
    operator_intent_file_path,
)
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflows.principles import resolve_principle_paths

from .tools import (
    BlindTechnicalReview,
    MaintenanceCheckDecision,
    validate_blind_technical_review,
    validate_maintenance_check,
)

if TYPE_CHECKING:
    from ...workflow import ForersiMaintainWorkflow
    from ..maintainer.tools import MaintenanceTurnDecision

__all__ = ["CheckerAgent"]


class CheckerAgent(BaseAgent):
    """Independent cross-family reviewer running pre-edit Socratic challenges and 2-pass blind reviews.

    Pre-edit challenge (`challenge_before_edit`, fresh context, file paths only):
        `reset_conversation` --> `principles/socratic_challenge.j2` --> `ask(SocraticChallengeDecision)`
                             --> `0..3` premise questions (`[]` = zero interruption)

    Final blind review (`review_maintenance_submission`, fresh context, zero author narrative in `evolve` mode):
        `reset_conversation`
            --> Pass 1 `checker/pass1_technical.j2`
                --> `ask(BlindTechnicalReview)` (Pass-0 premise, independent reconstruction,
                                                 adversarial probe, complete module reads, symmetry, subtraction)
            --> Pass 2 `checker/pass2_verdict.j2`
                --> `ask(MaintenanceCheckDecision)` (craft/docs/verification/PR auth + blocking vs followup split)
    """

    role_name = "Checker"
    step_models = (
        SocraticChallengeDecision,
        BlindTechnicalReview,
        MaintenanceCheckDecision,
    )

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: ForersiMaintainWorkflow,
    ) -> None:
        """Register pre-edit challenge and 2-pass blind review schemas."""
        self.workflow = workflow
        self.active_candidate_id: str | None = None
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2"),
                workflow.render_role_prompt(
                    "checker/system.j2",
                    {"role_name": self.role_name},
                ),
            ]
        )

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute audit token spend to the candidate worktree currently under review."""
        return (self.active_candidate_id,) if self.active_candidate_id else ()

    async def challenge_before_edit(
        self,
        revision: TaskRevision,
        *,
        target_member: str,
        trigger_reason: str,
        transcript_paths: Sequence[Path],
        artifact_paths: Sequence[Path],
    ) -> SocraticChallengeDecision:
        """Run a brief fresh-context pre-edit Socratic challenge passing strictly file paths."""
        await self.reset_conversation()
        repository_root = Path(
            self.workflow.checkpoint.repository_root or str(Path.cwd())
        ).resolve()
        intent_path = operator_intent_file_path(self.workflow.session_directory)
        principle_paths = resolve_principle_paths(
            ("code_style", "code_review", "decisions"),
            repository_root=repository_root,
        )
        context = build_challenge_prompt_context(
            target_member=target_member,
            trigger_reason=trigger_reason,
            task_file=revision.revision_file_path,
            operator_intent_path=intent_path,
            principle_paths=principle_paths,
            transcript_paths=transcript_paths,
            artifact_paths=artifact_paths,
        )
        prompt = self.workflow.render_role_prompt(SOCRATIC_CHALLENGE_TEMPLATE, context)
        return await self.ask(
            prompt,
            SocraticChallengeDecision,
            step="socratic_challenge",
            validate=lambda item: validate_socratic_challenge(
                item,
                base_directory=repository_root,
            ),
            retry_prompt=(
                f"Read the listed files and submit 0 to 3 concise questions via "
                f"`{SocraticChallengeDecision.tool_name}`."
            ),
        )

    async def review_maintenance_submission(
        self,
        revision: TaskRevision,
        *,
        decision: MaintenanceTurnDecision,
        candidate: ExplorationItem | None,
    ) -> MaintenanceCheckDecision:
        """Execute a fresh-context 2-pass zero-poisoning blind review on `candidate` or `finish`."""
        await self.reset_conversation()
        self.active_candidate_id = candidate.exploration_id if candidate is not None else None
        try:
            active_mode = self.workflow.checkpoint.active_mode
            is_readonly_report_mode = active_mode in ("audit", "review_pr")
            candidate_worktree: Path | None = None
            if (
                candidate is not None
                and candidate.code_workspace_path
                and Path(candidate.code_workspace_path).is_dir()
            ):
                candidate_worktree = Path(candidate.code_workspace_path).resolve()
            resolved_repository_root = Path(
                self.workflow.checkpoint.repository_root or str(Path.cwd())
            ).resolve()
            audit_base = candidate_worktree or resolved_repository_root
            intent_path = operator_intent_file_path(self.workflow.session_directory)
            decision_ledger = decision_ledger_file_path(self.workflow.session_directory)
            graduation_paths = [
                str(grad_path)
                for ref in self.workflow.reference_sessions
                for candidate_name in ("upstream_graduation.md", "decision_ledger.md")
                if (grad_path := (ref.directory / "shared" / candidate_name)).is_file()
            ]
            if decision_ledger.is_file():
                graduation_paths.append(str(decision_ledger))
            principle_paths = [
                str(path)
                for path in resolve_principle_paths(
                    ("code_style", "code_review", "decisions", "ui_copy"),
                    repository_root=audit_base,
                )
            ]
            # In `evolve` mode omit `Maintainer`'s narrative (`analysis_summary`, `record_path`,
            # `report_path`) so Pass 1 judges the raw diff strictly against raw user intent.
            base_context: dict[str, object] = {
                "revision": revision.revision_number,
                "task_file": revision.revision_file_path.resolve(),
                "operator_intent_path": intent_path if intent_path.is_file() else None,
                "graduation_paths": graduation_paths,
                "coordinator_transcript_paths": coordinator_transcript_paths(
                    self.workflow.session_directory
                ),
                "principle_paths": principle_paths,
                "maintenance_mode": active_mode,
                "is_finish": decision.action == "finish",
                "candidate": candidate,
                "report_path": decision.report_path if is_readonly_report_mode else None,
                "confirmed_stop_condition": decision.confirmed_stop_condition,
                "stop_conditions": tuple(revision.task_submission.constraints.stop_conditions),
                "repository_root": str(resolved_repository_root),
                "allow_remote_pr_actions": self.workflow.checkpoint.allow_remote_pr_actions,
            }
            user_header = self.workflow.render_role_prompt(
                "common/user.j2",
                {
                    "viewer_workgroup": self.workgroup.workgroup_name,
                    "viewer_member": self.get_full_name(),
                    "include_shared_messages": False,
                },
            )
            pass1_prompt = merge_prompts(
                [
                    user_header,
                    self.workflow.render_role_prompt(
                        "checker/pass1_technical.j2",
                        {**base_context, "step_tool": BlindTechnicalReview.tool_name},
                    ),
                ]
            )
            pass1 = await self.ask(
                pass1_prompt,
                BlindTechnicalReview,
                step="pass1_blind_technical_review",
                validate=lambda item: validate_blind_technical_review(
                    self.workflow,
                    item,
                    base_directory=audit_base,
                ),
                retry_prompt=(
                    "Read complete modified and caller modules, reconstruct the change and run an "
                    f"adversarial probe, then submit `{BlindTechnicalReview.tool_name}`."
                ),
            )

            pass2_prompt = self.workflow.render_role_prompt(
                "checker/pass2_verdict.j2",
                {
                    "maintenance_mode": active_mode,
                    "candidate": candidate,
                    "repository_root": str(resolved_repository_root),
                    "allow_remote_pr_actions": self.workflow.checkpoint.allow_remote_pr_actions,
                    "confirmed_stop_condition": decision.confirmed_stop_condition,
                    "stop_conditions": base_context["stop_conditions"],
                    "pass1_blocking_defects": pass1.blocking_defects,
                    "pass1_followup_notes": pass1.followup_notes,
                    "tool": MaintenanceCheckDecision.tool_name,
                },
            )
            return await self.ask(
                pass2_prompt,
                MaintenanceCheckDecision,
                step="pass2_craft_and_verdict",
                validate=lambda item: validate_maintenance_check(
                    self.workflow,
                    item,
                    pass1=pass1,
                    base_directory=audit_base,
                    inspected_paths=pass1.complete_modules_read,
                ),
                retry_prompt=(
                    "Verify code quality, bilingual docs, real local checks, and PR authorization, "
                    f"then submit your verdict via `{MaintenanceCheckDecision.tool_name}`."
                ),
            )
        finally:
            self.active_candidate_id = None

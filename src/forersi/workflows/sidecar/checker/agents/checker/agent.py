# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Independent blind `CheckerAgent` signing off `--reference` adoption, `mature` promotions, and finishes."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.base_workflow import ReferenceSession
from forersi.workflow_runtimes.checker_challenge import (
    SOCRATIC_CHALLENGE_TEMPLATE,
    SocraticChallengeDecision,
    build_challenge_prompt_context,
    validate_socratic_challenge,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspace_provisioning import (
    compute_workspace_fingerprint,
    is_populated_checkout_directory,
)
from forersi.workflows.principles import PrincipleTopic, resolve_principle_paths

from .tools import (
    ConclusionValidator,
    PublicationCandidateSpec,
    PublicationCheck,
    ReferenceCheckDecision,
    TaskStopConfirmation,
    commit_publication_check,
    normalize_item_id,
    validate_publication_check,
)

if TYPE_CHECKING:
    from ...workflow import SidecarCheckerWorkflow

__all__ = [
    "CheckerAgent",
    "describe_workspace_verification",
    "resolve_parent_workspaces",
]


class CheckerAgent(BaseAgent):
    """Independent blind auditor resetting context before every adoption, promotion, or finish review.

    `Checker` never participates in working-team message channels and resets its conversation before
    every audit so confirmation bias cannot leak across reviews:

        `reset_conversation` (fresh blind context, zero team chatter)
            +-- `--reference` adoption --> `checker/check_reference_adoption.j2` --> `ReferenceCheckDecision`
            +-- `#0` / `#1+` batch     --> `checker/check_publication.j2` (with isolated
                                           `verification_workspace`, all `parent_workspaces`,
                                           `record.md`, & raw `artifacts/`)
                                       --> `PublicationCheck`
    """

    role_name = "Checker"
    step_models = (PublicationCheck, ReferenceCheckDecision, SocraticChallengeDecision)

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: SidecarCheckerWorkflow,
    ) -> None:
        """Pre-declare `PublicationCheck` and `ReferenceCheckDecision` tools and render prompt."""
        self.workflow = workflow
        self.active_node_ids: tuple[str, ...] = ()
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow)
        self.refresh_system_prompt()

    def refresh_system_prompt(self) -> None:
        """Render or refresh `Checker` system instructions against active prompt directories."""
        target_pool = self.workflow.effective_target_pool()
        db_path = (
            target_pool.database_path.resolve()
            if target_pool is not None
            else self.workflow.exploration_pool.database_path.resolve()
        )
        self.update_system_prompt(
            merge_prompts(
                [
                    self.workflow.render_role_prompt("common/system.j2"),
                    self.workflow.render_role_prompt(
                        "checker/system.j2",
                        {
                            "role_name": self.role_name,
                            "workgroup_name": self.workgroup.workgroup_name,
                            "exploration_database": db_path,
                        },
                    ),
                ]
            )
        )

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute blind audit token spend across the candidate `#ID`(s) in the active batch."""
        return self.active_node_ids

    async def challenge_member(
        self,
        *,
        target_session_dir: Path,
        revision: TaskRevision,
        target_member: str,
        trigger_reason: str,
        transcript_paths: Sequence[Path | str] = (),
        artifact_paths: Sequence[Path | str] = (),
        topics: Sequence[PrincipleTopic] = ("eval", "oversight"),
    ) -> SocraticChallengeDecision:
        """Run a fresh-context Socratic challenge passing strictly on-disk file paths."""
        self.sync_accessible_directories()
        await self.reset_conversation()
        intent_candidates = (
            (target_session_dir / "shared" / "operator_intent.md").resolve(),
            (self.workflow.session_directory / "shared" / "operator_intent.md").resolve(),
        )
        operator_intent_paths = list(dict.fromkeys(p for p in intent_candidates if p.is_file()))
        principle_paths = resolve_principle_paths(topics)
        context = build_challenge_prompt_context(
            target_member=target_member,
            trigger_reason=trigger_reason,
            task_file=revision.revision_file_path,
            operator_intent_path=operator_intent_paths[0] if operator_intent_paths else None,
            operator_intent_paths=operator_intent_paths,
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
                base_directory=target_session_dir,
            ),
            retry_prompt=(
                f"Read the listed primary files and submit 0 to 3 sharp questions via "
                f"`{SocraticChallengeDecision.tool_name}`."
            ),
        )

    async def review_reference_adoption(
        self,
        *,
        target_session_dir: Path,
        revision: TaskRevision,
        plan_summary: str,
        reference_sessions: Sequence[ReferenceSession],
    ) -> tuple[bool, str]:
        """Run a fresh-context blind audit on a proposed `--reference` frontier adoption plan."""
        self.sync_accessible_directories()
        await self.reset_conversation()
        self.active_node_ids = ("0",)
        pending_feedback = self.workflow.checkpoint.pending_feedback
        if pending_feedback is not None:
            self.workflow.checkpoint.pending_feedback = None
            self.workflow.save_checkpoint()
        try:
            intent_candidates = (
                (target_session_dir / "shared" / "operator_intent.md").resolve(),
                (self.workflow.session_directory / "shared" / "operator_intent.md").resolve(),
            )
            operator_intent_paths = list(dict.fromkeys(p for p in intent_candidates if p.is_file()))
            context = {
                "revision": revision.revision_number,
                "task_file": revision.revision_file_path.resolve(),
                "target_session_dir": target_session_dir.resolve(),
                "operator_intent_path": operator_intent_paths[0] if operator_intent_paths else None,
                "operator_intent_paths": operator_intent_paths,
                "operator_feedback": (
                    pending_feedback.strip()
                    if pending_feedback and pending_feedback.strip()
                    else None
                ),
                "plan_summary": plan_summary,
                "reference_sessions": tuple(reference_sessions),
                "tool": ReferenceCheckDecision.tool_name,
            }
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
                        "checker/check_reference_adoption.j2",
                        context,
                    ),
                ]
            )
            verdict = await self.ask(
                prompt,
                ReferenceCheckDecision,
                step="check_reference_adoption",
                retry_prompt=(
                    f"Complete your reference adoption audit and submit via `{ReferenceCheckDecision.tool_name}`."
                ),
            )
            return verdict.approved, verdict.reason
        except BaseException:
            if pending_feedback:
                existing = self.workflow.checkpoint.pending_feedback
                self.workflow.checkpoint.pending_feedback = (
                    f"{pending_feedback}\n\n{existing}" if existing else pending_feedback
                )
                self.workflow.save_checkpoint()
            raise
        finally:
            self.active_node_ids = ()

    async def audit_publication_batch(
        self,
        *,
        target_session_dir: Path,
        target_pool: ExplorationPool,
        revision: TaskRevision,
        specs: Sequence[PublicationCandidateSpec],
        verification_workspaces: Mapping[str, Path | None] | None = None,
        conversation_records: Mapping[str, tuple[str, Sequence[Path]]] | None = None,
        validate_conclusion_fn: ConclusionValidator | None = None,
        enforce_workspace_fingerprint: bool = True,
        operator_feedback: str | None = None,
    ) -> PublicationCheck:
        """Run one fresh-context blind audit over `specs` and return the validated `PublicationCheck`."""
        self.sync_accessible_directories()
        await self.reset_conversation()
        self.active_node_ids = tuple(spec.item_id for spec in specs)
        try:
            candidates_ctx: list[dict[str, object]] = []
            for spec in specs:
                item = target_pool.get(spec.item_id)
                item_dir = target_pool.item_directory(spec.item_id, item.name)
                record_path = (item_dir / item.exploration_record_path).resolve()
                artifacts_dir = (item_dir / "artifacts").resolve()
                verify_ws = (
                    verification_workspaces.get(spec.item_id)
                    if verification_workspaces is not None
                    else None
                )
                candidates_ctx.append(
                    {
                        "spec": spec,
                        "item": item,
                        "record_path": record_path,
                        "artifacts_dir": artifacts_dir if artifacts_dir.is_dir() else None,
                        "verification_workspace": (
                            verify_ws.resolve() if verify_ws is not None else None
                        ),
                        "parent_workspaces": resolve_parent_workspaces(target_pool, item),
                        "workspace_verification": await asyncio.to_thread(
                            describe_workspace_verification, item
                        ),
                        "comparison_catalog": target_pool.comparison_catalog(),
                    }
                )
            target_shared = (target_session_dir / "shared").resolve()
            target_profile = target_shared / "target_profile.md"
            runbook_path = target_shared / "experiment_runbook.md"
            intent_candidates = (
                (target_shared / "operator_intent.md").resolve(),
                (self.workflow.session_directory / "shared" / "operator_intent.md").resolve(),
            )
            operator_intent_paths = list(dict.fromkeys(p for p in intent_candidates if p.is_file()))
            principle_paths = [
                str(path) for path in resolve_principle_paths(("eval", "ui_copy", "code_style"))
            ]
            context = {
                "revision": revision.revision_number,
                "task_file": revision.revision_file_path.resolve(),
                "target_session_dir": target_session_dir.resolve(),
                "exploration_database": target_pool.database_path.resolve(),
                "candidates": candidates_ctx,
                "stop_conditions": tuple(revision.task_submission.constraints.stop_conditions),
                "has_finish_claim": any(spec.is_finish for spec in specs),
                "target_profile_path": target_profile if target_profile.is_file() else None,
                "runbook_path": runbook_path if runbook_path.is_file() else None,
                "operator_intent_path": operator_intent_paths[0] if operator_intent_paths else None,
                "operator_intent_paths": operator_intent_paths,
                "operator_feedback": (
                    operator_feedback.strip()
                    if operator_feedback and operator_feedback.strip()
                    else None
                ),
                "principle_paths": principle_paths,
                "conversation_records": dict(conversation_records or {}),
                "pool_items": target_pool.list(),
                "tool": PublicationCheck.tool_name,
            }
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
                    self.workflow.render_role_prompt("checker/check_publication.j2", context),
                ]
            )
            spec_by_id = {spec.item_id: spec for spec in specs}

            async def validate_batch(submission: PublicationCheck) -> PublicationCheck:
                current_fingerprints: dict[str, str | None] = {}
                if enforce_workspace_fingerprint:
                    for verdict in submission.verdicts:
                        cid = normalize_item_id(verdict.exploration_item_id)
                        spec = spec_by_id.get(cid)
                        if (
                            spec is None
                            or not verdict.approved
                            or spec.is_baseline
                            or not (spec.publish or spec.is_finish)
                        ):
                            continue
                        item = target_pool.get(cid)
                        if (
                            item.code_workspace_path
                            and (
                                item.verified_workspace_fingerprint is not None
                                or item.submitted_workspace_fingerprint is not None
                            )
                            and Path(item.code_workspace_path).is_dir()
                        ):
                            current_fingerprints[cid] = await asyncio.to_thread(
                                compute_workspace_fingerprint,
                                Path(item.code_workspace_path),
                            )
                return validate_publication_check(
                    target_pool=target_pool,
                    target_revision=revision,
                    active_specs=specs,
                    submission=submission,
                    validate_conclusion_fn=validate_conclusion_fn,
                    enforce_workspace_fingerprint=enforce_workspace_fingerprint,
                    current_fingerprints=current_fingerprints,
                )

            return await self.ask(
                prompt,
                PublicationCheck,
                step="check_publication",
                validate=validate_batch,
                retry_prompt=(
                    f"Complete your independent audit and submit via `{PublicationCheck.tool_name}`."
                ),
            )
        finally:
            self.active_node_ids = ()

    async def review_publication_batch(
        self,
        *,
        target_session_dir: Path,
        target_pool: ExplorationPool,
        revision: TaskRevision,
        specs: Sequence[PublicationCandidateSpec],
        verification_workspaces: Mapping[str, Path | None] | None = None,
        conversation_records: Mapping[str, tuple[str, Sequence[Path]]] | None = None,
        validate_conclusion_fn: ConclusionValidator | None = None,
    ) -> tuple[dict[str, dict[str, Any]], TaskStopConfirmation | None]:
        """Run a fresh-context blind audit on `specs` (with isolated probe checkouts) and commit verdicts."""
        pending_feedback = self.workflow.checkpoint.pending_feedback
        if pending_feedback is not None:
            self.workflow.checkpoint.pending_feedback = None
            self.workflow.save_checkpoint()
        try:
            checked = await self.audit_publication_batch(
                target_session_dir=target_session_dir,
                target_pool=target_pool,
                revision=revision,
                specs=specs,
                verification_workspaces=verification_workspaces,
                conversation_records=conversation_records,
                validate_conclusion_fn=validate_conclusion_fn,
                enforce_workspace_fingerprint=True,
                operator_feedback=pending_feedback,
            )
        except BaseException:
            if pending_feedback:
                existing = self.workflow.checkpoint.pending_feedback
                self.workflow.checkpoint.pending_feedback = (
                    f"{pending_feedback}\n\n{existing}" if existing else pending_feedback
                )
                self.workflow.save_checkpoint()
            raise
        checker_model, _ = self.agent_runtime.model_selection()
        return commit_publication_check(
            target_pool=target_pool,
            active_specs=specs,
            checker_name=self.agent_name,
            checker_model=checker_model,
            submission=checked,
        )


def describe_workspace_verification(item: ExplorationItem) -> dict[str, object] | None:
    """Compare `item`'s live checkout fingerprint against its submitted and measured fingerprints."""
    submitted_fp = item.submitted_workspace_fingerprint
    verified_fp = item.verified_workspace_fingerprint
    if submitted_fp is None and verified_fp is None:
        return None
    current_fp = (
        compute_workspace_fingerprint(Path(item.code_workspace_path))
        if item.code_workspace_path
        else None
    )
    return {
        "submitted": submitted_fp,
        "verified": verified_fp,
        "current": current_fp,
        "matches_verified": (
            current_fp == verified_fp
            if current_fp is not None and verified_fp is not None
            else None
        ),
        "matches_submitted": (
            current_fp == submitted_fp
            if current_fp is not None and submitted_fp is not None
            else None
        ),
        "drift_during_measurement": item.drifted_during_measurement(),
    }


def resolve_parent_workspaces(
    pool: ExplorationPool,
    item: ExplorationItem,
) -> list[tuple[str, str]]:
    """Return `(parent_id, workspace_or_patch_path)` pairs for all declared parents and any provisioned fallback base."""
    parent_ids = list(
        dict.fromkeys(
            [
                *item.parent_exploration_ids,
                *([item.provisioned_from_parent_id] if item.provisioned_from_parent_id else []),
            ]
        )
    )
    resolved: list[tuple[str, str]] = []
    for parent_id in parent_ids:
        try:
            parent_item = pool.get(parent_id)
        except FileNotFoundError:
            continue
        if is_populated_checkout_directory(parent_item.code_workspace_path):
            assert parent_item.code_workspace_path is not None
            resolved.append((parent_id, str(Path(parent_item.code_workspace_path).resolve())))
        else:
            patch_path = pool.item_directory(parent_id, parent_item.name) / "workspace.patch"
            if patch_path.is_file():
                resolved.append((parent_id, str(patch_path.resolve())))
    return resolved

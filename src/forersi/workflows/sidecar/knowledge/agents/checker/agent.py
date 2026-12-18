# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Independent `CheckerAgent` auditing `Curator` batch promotions and formal write-back finishes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.knowledge_trees import KnowledgeTreeDiff
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.workgroup import Workgroup

from ..curator.tools import (
    CurationTurnDecision,
    effective_sync_target_dir,
    resolve_parent_knowledge_dir,
    resolve_parent_knowledge_dirs,
)
from .tools import KnowledgeCheckDecision, validate_knowledge_check

if TYPE_CHECKING:
    from ...workflow import SidecarKnowledgeWorkflow

__all__ = ["CheckerAgent"]


class CheckerAgent(BaseAgent):
    """Independent blind auditor verifying primary-source accuracy, signal-to-noise, and tree integrity.

    `Checker` resets its conversation before every audit (`promote_batch` and `finish`) so shallow
    encyclopedic summaries, unverified claims, single-incident magic numbers, duplicate bloat, or
    destructive pruning are caught without author confirmation bias:

        `reset_conversation` (fresh blind audit context)
            --> render `checker/check_batch.j2` (parent vs candidate diff, paths, & sync target)
            --> read added/updated/pruned `.md` entries, `index.md`, & primary source evidence
            --> `ask(KnowledgeCheckDecision)` (`approved=True` -> `mature` / mirror;
                                               `approved=False` -> immediate `Curator` rework)
    """

    role_name = "Checker"
    step_models = (KnowledgeCheckDecision,)

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: SidecarKnowledgeWorkflow,
    ) -> None:
        """Register `KnowledgeCheckDecision` MCP submission and render Checker instructions."""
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
        """Attribute audit token spend to the knowledge batch currently under review."""
        return (self.active_candidate_id,) if self.active_candidate_id else ()

    async def review_curation_submission(
        self,
        revision: TaskRevision,
        *,
        decision: CurationTurnDecision,
        candidate: ExplorationItem | None,
        tree_diff: KnowledgeTreeDiff | None,
    ) -> KnowledgeCheckDecision:
        """Run a fresh-context independent audit on `candidate` (`promote_batch`) or `finish`."""
        await self.reset_conversation()
        self.active_candidate_id = candidate.exploration_id if candidate is not None else None
        try:
            record_path = None
            candidate_kb_dir = None
            parent_kb_dir = None
            parent_kb_dirs: list[tuple[str, object]] = []
            if candidate is not None and candidate.exploration_id is not None:
                item_dir = self.workflow.exploration_pool.item_directory(
                    candidate.exploration_id,
                    candidate.name,
                )
                record_path = (item_dir / candidate.exploration_record_path).resolve()
                candidate_kb_dir = self.workflow.item_knowledge_dir(candidate)
                parent_kb_dir = resolve_parent_knowledge_dir(self.workflow, candidate)
                parent_kb_dirs = list(resolve_parent_knowledge_dirs(self.workflow, candidate))
            else:
                latest_mature = self.workflow.latest_mature_item()
                if latest_mature is not None:
                    candidate_kb_dir = self.workflow.item_knowledge_dir(latest_mature)

            baseline_item = self.workflow.baseline_item()
            baseline_kb_dir = (
                self.workflow.item_knowledge_dir(baseline_item)
                if baseline_item is not None
                else None
            )
            sync_target = effective_sync_target_dir(self.workflow, decision)
            stop_conditions = tuple(revision.task_submission.constraints.stop_conditions)
            is_finish = decision.action == "finish"
            context = {
                "revision": revision.revision_number,
                "task_file": revision.revision_file_path.resolve(),
                "is_finish": is_finish,
                "candidate": candidate,
                "candidate_kb_dir": candidate_kb_dir,
                "parent_kb_dir": parent_kb_dir,
                "parent_kb_dirs": parent_kb_dirs,
                "baseline_kb_dir": baseline_kb_dir,
                "tree_diff": tree_diff,
                "record_path": record_path,
                "sync_target_dir": sync_target,
                "stop_conditions": stop_conditions,
                "confirmed_stop_condition": decision.confirmed_stop_condition,
                "reference_sessions": self.workflow.reference_sessions,
                "pool_items": self.workflow.exploration_pool.list(),
                "tool": KnowledgeCheckDecision.tool_name,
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
                    self.workflow.render_role_prompt("checker/check_batch.j2", context),
                ]
            )
            return await self.ask(
                prompt,
                KnowledgeCheckDecision,
                step="check_knowledge_batch",
                validate=lambda item: validate_knowledge_check(
                    candidate_kb_dir=candidate_kb_dir,
                    allowed_stop_conditions=stop_conditions,
                    is_finish=is_finish,
                    decision=item,
                ),
                retry_prompt=(
                    f"Complete your independent audit and submit via `{KnowledgeCheckDecision.tool_name}`."
                ),
            )
        finally:
            self.active_candidate_id = None

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Independent `CheckerAgent` auditing `Supervisor` `mature` promotions and `finish` requests."""

from __future__ import annotations

from typing import TYPE_CHECKING

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspace_provisioning import read_bounded_markdown

from ...inner_session import InnerSessionSnapshot, build_compact_inner_forensics
from ...preflight import preflight_workflow_directory
from .tools import WorkflowCheckDecision, submit_workflow_check

if TYPE_CHECKING:
    from ...workflow import DefaultRsiWorkflow
    from ..supervisor.tools import SupervisionTurnDecision

__all__ = ["CheckerAgent"]


class CheckerAgent(BaseAgent):
    """Independent auditor verifying candidate workflow quality and inner empirical evidence.

    `Checker` wakes only on `promote_candidate` (`mature` settlement) and `finish`, resetting its
    conversation before every audit so architectural bloat, missed symmetric paths, prompt walls,
    or survivorship-biased inner metrics are reviewed without author confirmation bias:

        `reset_conversation` (fresh independent audit context)
            --> render `checker/check_workflow.j2` (diff, archive, profile, live inner forensics)
            --> inspect full candidate code, callers, & raw inner `ExplorationPool` / `artifacts/`
            --> `submit_workflow_check` (`approved=True` -> `mature` / `COMPLETED`;
                                         `approved=False` -> immediate `Supervisor` rework)
    """

    role_name = "Checker"
    check_tools = ExpectedToolCalls(
        step="check_workflow",
        tools=frozenset({submit_workflow_check.__name__}),
    )

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: DefaultRsiWorkflow,
    ) -> None:
        """Bind `submit_workflow_check` and deterministic `preflight_workflow_directory` tools."""
        self.workflow = workflow
        self.active_candidate_id: str | None = None
        self.last_decision: WorkflowCheckDecision | None = None
        tools = [
            register_agent_tool(submit_workflow_check, checker=self),
            register_agent_tool(preflight_workflow_directory, caller=self),
            *workflow.extra_role_tools(self),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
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
        """Attribute audit token spend to the candidate workflow currently under review."""
        return (self.active_candidate_id,) if self.active_candidate_id else ()

    async def review_workflow_submission(
        self,
        revision: TaskRevision,
        *,
        decision: SupervisionTurnDecision,
        candidate: ExplorationItem | None,
        inner_snapshot: InnerSessionSnapshot | None,
    ) -> WorkflowCheckDecision:
        """Run a fresh-context independent audit on `candidate` (`promote_candidate`) or `finish`."""
        await self.agent_runtime.reset_conversation()
        self.active_candidate_id = candidate.exploration_id if candidate is not None else None
        self.last_decision = None
        try:
            archive_dir = None
            patch_path = None
            patch_excerpt = ""
            record_path = None
            record_excerpt = ""
            if candidate is not None and candidate.exploration_id is not None:
                item_dir = self.workflow.exploration_pool.item_directory(
                    candidate.exploration_id,
                    candidate.name,
                )
                archive_dir = item_dir / "archive"
                patch_path = item_dir / "workspace.patch"
                patch_excerpt = read_bounded_markdown(patch_path, max_chars=8_000)
                record_path = item_dir / candidate.exploration_record_path
                record_excerpt = read_bounded_markdown(record_path, max_chars=6_000)

            inner_digest = build_compact_inner_forensics(
                self.workflow.session_directory.parent,
                self.workflow.checkpoint.active_inner_session,
            )
            context = {
                "revision": revision.revision_number,
                "task_file": revision.revision_file_path.resolve(),
                "is_finish": decision.action == "finish",
                "candidate": candidate,
                "archive_dir": archive_dir,
                "patch_path": patch_path,
                "patch_excerpt": patch_excerpt,
                "record_path": record_path,
                "record_excerpt": record_excerpt,
                "analysis_summary": decision.analysis_summary,
                "experiment_summary": decision.experiment_summary,
                "proposed_measurements": list(decision.measurements),
                "confirmed_stop_condition": decision.confirmed_stop_condition,
                "stop_conditions": tuple(revision.task_submission.constraints.stop_conditions),
                "active_inner_session": self.workflow.checkpoint.active_inner_session,
                "inner_snapshot": inner_snapshot.to_dict() if inner_snapshot is not None else None,
                "inner_digest": inner_digest,
                "baseline_path": self.workflow.baseline_workspace_path(),
                "profile_excerpt": read_bounded_markdown(
                    self.workflow.profile_path, max_chars=8_000
                ),
                "pool_items": self.workflow.exploration_pool.list(),
                "tool": submit_workflow_check.__name__,
            }
            prompt = merge_prompts(
                [
                    self.workflow.render_role_prompt("common/user.j2"),
                    self.workflow.render_role_prompt("checker/check_workflow.j2", context),
                ]
            )
            submitted = await self.request_submission(
                prompt,
                self.check_tools,
                retry_prompt=(
                    f"Complete your independent audit and submit your verdict via "
                    f"`{submit_workflow_check.__name__}`."
                ),
            )
            if not submitted or self.last_decision is None:
                raise RuntimeError(
                    f"{self.agent_name} failed to complete `{submit_workflow_check.__name__}`."
                )
            return self.last_decision
        finally:
            self.active_candidate_id = None

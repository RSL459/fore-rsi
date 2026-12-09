# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""`SupervisorAgent` driving unified workflow authoring, live Layer-1 oversight, and promotion."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.knowledge_base import (
    record_knowledge_entry,
    remove_knowledge_entry,
)
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspace_provisioning import read_bounded_markdown

from ...inner_session import InnerSessionSnapshot, build_compact_inner_forensics
from ...preflight import preflight_workflow_directory
from .tools import (
    SupervisionTurnDecision,
    register_baseline_workflow,
    save_workflow_candidate,
    submit_supervision_turn,
)

if TYPE_CHECKING:
    from ...workflow import DefaultRsiWorkflow

__all__ = ["SupervisorAgent"]


class SupervisorAgent(BaseAgent):
    """Unified workflow architect and live Layer-1 lead in `DefaultRsiWorkflow`.

    `Supervisor` maintains one persistent warm conversation across diagnosis, workflow authoring,
    inner-session lifecycle execution, and iterative refinement while relying on an independent
    `Checker` for `mature` promotion and `finish`:

        allocate `<session>/watchdog/<agent>-review-<N>.md`
            --> inject live inner metric-progress, anomaly, retired-win, cohort, & transcript digest
            --> render `supervisor/bootstrap.j2` (turn 1) or `supervisor/supervise.j2`
            --> inspect primary inner `transcript.jsonl`, full modules/callers, & raw `artifacts/`
            --> author/refactor `workspaces/<id>-<name>/` + `save_workflow_candidate` (`<3s` preflight + `archive/rev-<k>/`)
            --> start / hot-switch / reload / stop inner session directly via Bash
            --> write supervision report & commit `observe` / `retire_candidate` / `promote_candidate` / `finish`
    """

    role_name = "Supervisor"
    supervise_tools = ExpectedToolCalls(
        step="supervise_workflow",
        tools=frozenset({submit_supervision_turn.__name__}),
    )

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: DefaultRsiWorkflow,
    ) -> None:
        """Bind baseline registration, candidate save/preflight, turn submission, and KB MCP tools."""
        self.workflow = workflow
        self.reports = WatchdogReports(workflow.session_directory)
        self.review_number = workflow.checkpoint.supervisor_review_number
        self.review_path: Path | None = None
        self.active_candidate_id: str | None = None
        self.last_decision: SupervisionTurnDecision | None = None
        tools = [
            register_agent_tool(register_baseline_workflow, supervisor=self),
            register_agent_tool(save_workflow_candidate, supervisor=self),
            register_agent_tool(preflight_workflow_directory, caller=self),
            register_agent_tool(submit_supervision_turn, supervisor=self),
            register_agent_tool(record_knowledge_entry, knowledge_base=workflow.knowledge_base),
            register_agent_tool(remove_knowledge_entry, knowledge_base=workflow.knowledge_base),
            *workflow.extra_role_tools(self),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2"),
                workflow.render_role_prompt(
                    "supervisor/system.j2",
                    {"role_name": self.role_name},
                ),
            ]
        )

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute supervision and authoring token spend to the active or observed candidate."""
        cid = self.active_candidate_id or self.workflow.checkpoint.observing_candidate_id
        return (cid,) if cid else ()

    async def run_supervision_turn(
        self,
        revision: TaskRevision,
        *,
        wake_reasons: tuple[str, ...],
        inner_snapshot: InnerSessionSnapshot | None,
        feedback: str | None = None,
    ) -> SupervisionTurnDecision:
        """Execute one reactive supervision and workflow authoring turn."""
        reset_limit = (
            self.workflow.role_conversation_reset_tokens(self.role_name, continuous=True)
            or 180_000
        )
        await self.reset_conversation_if_bloated(max_prompt_tokens=reset_limit, continuous=True)
        published_count = len(self.reports.published_names())
        self.review_number = max(self.review_number, published_count) + 1
        review_path = self.reports.start_review(self.agent_name, self.review_number)
        self.review_path = review_path
        self.active_candidate_id = self.workflow.checkpoint.observing_candidate_id
        self.last_decision = None

        await self.workflow.ensure_fresh_report()
        pool_items: list[ExplorationItem] = self.workflow.exploration_pool.list()
        is_bootstrap = self.workflow.exploration_pool.is_empty()
        template_name = "supervisor/bootstrap.j2" if is_bootstrap else "supervisor/supervise.j2"
        inner_digest = build_compact_inner_forensics(
            self.workflow.session_directory.parent,
            self.workflow.checkpoint.active_inner_session,
        )
        context = {
            "revision": revision.revision_number,
            "task_file": revision.revision_file_path.resolve(),
            "wake_reasons": wake_reasons,
            "inner_snapshot": inner_snapshot.to_dict() if inner_snapshot is not None else None,
            "inner_digest": inner_digest,
            "active_inner_session": self.workflow.checkpoint.active_inner_session,
            "managed_inner_sessions": tuple(self.workflow.checkpoint.managed_inner_sessions),
            "observing_candidate_id": self.workflow.checkpoint.observing_candidate_id,
            "feedback": feedback,
            "baseline_path": self.workflow.baseline_workspace_path(),
            "profile_path": self.workflow.profile_path,
            "profile_excerpt": read_bounded_markdown(self.workflow.profile_path, max_chars=8_000),
            "pool_items": pool_items,
            "prior_reports": self.reports.list(),
            "review_path": review_path,
            "workspaces_directory": self.workflow.workspaces_directory,
            "output_directory": self.workflow.session_directory.parent.resolve(),
            "reference_sessions": self.workflow.reference_sessions,
            "stop_conditions": tuple(revision.task_submission.constraints.stop_conditions),
            "budget_status": self.workflow.task.budget_status(),
            "save_tool": save_workflow_candidate.__name__,
            "tool": submit_supervision_turn.__name__,
        }
        prompt = merge_prompts(
            [
                self.workflow.render_role_prompt("common/user.j2"),
                self.workflow.render_role_prompt(template_name, context),
            ]
        )
        submitted = await self.request_submission(
            prompt,
            self.supervise_tools,
            retry_prompt=(
                f"Save any modified workflow candidate (`{save_workflow_candidate.__name__}`), "
                f"write your supervision report to `{review_path}`, and submit its absolute path "
                f"via `{submit_supervision_turn.__name__}`."
            ),
        )
        if not submitted or self.last_decision is None:
            raise RuntimeError(
                f"{self.agent_name} failed to complete `{submit_supervision_turn.__name__}` "
                f"for review #{self.review_number}."
            )
        return self.last_decision

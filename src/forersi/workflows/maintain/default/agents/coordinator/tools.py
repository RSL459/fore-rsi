# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers exposed exclusively to `ForersiMaintainWorkflow`'s Coordinator."""

from __future__ import annotations

from typing import TYPE_CHECKING

from forersi.workflow_runtimes.lead_checker_workflow import (
    steer_lead_member_tool,
    submit_lead_checker_task,
)
from forersi.workflow_runtimes.task import TaskSubmission
from forersi.workflow_runtimes.task_pool_workflow import (
    resume_pool_workflow,
    stop_pool_workflow,
)
from forersi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from ...workflow import ForersiMaintainWorkflow

__all__ = [
    "authorize_remote_pr_actions",
    "resume_workflow",
    "steer_maintainer",
    "stop_workflow",
    "submit_task",
]


async def submit_task(
    task_submission: TaskSubmission,
    allow_remote_pr_actions: bool = False,
    *,
    workflow: ForersiMaintainWorkflow,
) -> dict[str, object]:
    """Publish a repository consolidation or PR review task declaration (`Maintainer` + `Checker`).

    Allocate `Maintainer` (`quota: 1`, `effort: 'high'` or `'xhigh'`) and `Checker` (`quota: 1`,
    `effort: 'high'` or `'xhigh'`, preferentially a distinct model family) in `agent_team.roles`,
    omitting `Coordinator`. Keep `allow_remote_pr_actions=False` by default so `Maintainer` develops
    and verifies inside an isolated local Git worktree without pushing or opening/commenting on
    GitHub PRs; set `allow_remote_pr_actions=True` only when the user explicitly instructed pushing,
    creating/updating a PR, or posting a GitHub PR review.
    """
    workflow.checkpoint.allow_remote_pr_actions = bool(allow_remote_pr_actions)
    workflow.save_checkpoint()
    result = await submit_lead_checker_task(
        task_submission,
        workflow=workflow,
        role_guidance=(
            "(allocate `Maintainer` and `Checker` only; `Maintainer` consolidates or reviews code "
            "inside isolated Git worktrees while `Checker` runs pre-edit challenges and two-pass blind reviews)."
        ),
    )
    return {
        **result,
        "allow_remote_pr_actions": workflow.checkpoint.allow_remote_pr_actions,
    }


async def authorize_remote_pr_actions(
    authorized: bool,
    note: RequiredText,
    *,
    workflow: ForersiMaintainWorkflow,
) -> dict[str, object]:
    """Enable or revoke permission for `Maintainer` to push branches or create/update/review GitHub PRs."""
    workflow.checkpoint.allow_remote_pr_actions = bool(authorized)
    workflow.save_checkpoint()
    await steer_lead_member_tool(
        note,
        interpreted_intent=(
            "User explicitly authorized remote Git push / GitHub PR actions."
            if authorized
            else "User revoked remote Git push / GitHub PR actions; keep all work strictly local."
        ),
        workflow=workflow,
    )
    return {
        "allow_remote_pr_actions": workflow.checkpoint.allow_remote_pr_actions,
        "status": "updated",
    }


async def steer_maintainer(
    note: RequiredText,
    interpreted_intent: str | None = None,
    expanded_checks: list[str] | None = None,
    *,
    workflow: ForersiMaintainWorkflow,
) -> dict[str, str]:
    """Deliver an immediate operator steering instruction and expanded verification checks to Maintainer."""
    return await steer_lead_member_tool(
        note,
        interpreted_intent=interpreted_intent,
        expanded_checks=expanded_checks,
        workflow=workflow,
    )


async def resume_workflow(*, workflow: ForersiMaintainWorkflow) -> dict[str, object]:
    """Resume execution of a paused, stopped, or standby `forersi-maintain` session."""
    revision = await resume_pool_workflow(workflow)
    await workflow.activate_from_coordinator()
    workflow.notify_operator_interrupt()
    return {"resumed": True, "revision_number": revision.revision_number}


async def stop_workflow(
    reason: RequiredText,
    finish_task: bool = False,
    *,
    workflow: ForersiMaintainWorkflow,
) -> dict[str, object]:
    """Pause (`finish_task=False`) or conclude (`finish_task=True`) the `forersi-maintain` session."""
    return stop_pool_workflow(workflow, reason, finish_task=finish_task)

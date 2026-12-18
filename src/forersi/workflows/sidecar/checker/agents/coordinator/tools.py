# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers exposed exclusively to `SidecarCheckerWorkflow`'s Coordinator."""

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
    from ...workflow import SidecarCheckerWorkflow

__all__ = [
    "resume_workflow",
    "steer_checker",
    "stop_workflow",
    "submit_task",
]


async def submit_task(
    task_submission: TaskSubmission,
    *,
    workflow: SidecarCheckerWorkflow,
) -> dict[str, int]:
    """Convert the user's verification goal, target session, and invariants into a task declaration.

    `sidecar-checker` uses a 2-role team (`Coordinator`, `Checker`). Allocate `Checker`
    (`quota: 1`, preferentially a distinct model family) for isolated blind verification and
    audit sign-off. Omit `Coordinator` from `agent_team.roles`.
    """
    return await submit_lead_checker_task(
        task_submission,
        workflow=workflow,
        role_guidance="(`Checker`).",
    )


async def steer_checker(
    note: RequiredText,
    *,
    workflow: SidecarCheckerWorkflow,
) -> dict[str, str]:
    """Deliver an immediate operator verification instruction to Checker."""
    return await steer_lead_member_tool(note, workflow=workflow)


async def resume_workflow(*, workflow: SidecarCheckerWorkflow) -> dict[str, object]:
    """Resume execution of a paused, stopped, or standby verification session."""
    revision = await resume_pool_workflow(workflow)
    await workflow.activate_from_coordinator()
    workflow.notify_operator_interrupt()
    return {"resumed": True, "revision_number": revision.revision_number}


async def stop_workflow(
    reason: RequiredText,
    finish_task: bool = False,
    *,
    workflow: SidecarCheckerWorkflow,
) -> dict[str, object]:
    """Pause resumably (`finish_task=false`) or terminate (`finish_task=true`) this session."""
    return stop_pool_workflow(workflow, reason, finish_task=finish_task)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers exposed exclusively to `DefaultRsiWorkflow`'s Coordinator."""

from typing import TYPE_CHECKING

from mcp.server.mcpserver.exceptions import ToolError

from forersi.config import user_pricing_path
from forersi.workflow_runtimes.task import (
    TaskSubmission,
    check_team_backends_ready,
    find_unpriced_budget_models,
)
from forersi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from ...workflow import DefaultRsiWorkflow

__all__ = [
    "resume_workflow",
    "steer_supervisor",
    "stop_workflow",
    "submit_task",
]


async def submit_task(
    task_submission: TaskSubmission,
    *,
    workflow: "DefaultRsiWorkflow",
) -> dict[str, int]:
    """Convert the user's RSI workflow requirements into a structured task declaration.

    Submit every field on initial intake and on updates. `rsi-default` uses a 3-role team
    (`Coordinator`, `Supervisor`, `Checker`) without Task-Layer `Explorer`, `Experimenter`, or
    `Watchdog` roles (`Supervisor` serves as unified workflow architect and inner-session lead, and
    `Checker` independently audits `mature` promotions and final `finish` claims). Allocate flagship
    reasoning models (`effort='high'` or `'xhigh'`) for `Supervisor` (quota 1) and `Checker`
    (quota 1, preferentially a distinct model family when available). Omit `Coordinator` from
    `agent_team.roles`. Set `watchdog_interval_seconds` to the supervision polling ceiling (for
    example `300` or `600`) or `null`.
    """
    roles = task_submission.agent_team.roles
    if "Coordinator" in roles:
        raise ToolError(
            "Task declaration was not accepted: omit Coordinator from agent_team.roles "
            "(Coordinator uses the session's entry --harness / --model / --effort)."
        )
    for role_name in roles:
        if role_name not in workflow.agent_scheduler.role_classes:
            available = ", ".join(sorted(workflow.agent_scheduler.role_classes))
            raise ToolError(
                f"Task declaration was not accepted: Unknown agent role {role_name!r}. "
                f"Available roles in `rsi-default`: {available} "
                "(do not allocate Task-Layer `Explorer`, `Experimenter`, or `Watchdog` roles; "
                "`Supervisor` authors workflow directories and leads inner sessions while "
                "`Checker` independently audits `mature` promotions and `finish` claims)."
            )

    has_any_lead = any(
        any(item.quota != 0 for item in roles.get(role_name, ()))
        for role_name in ("Supervisor", "Checker")
    )
    if not has_any_lead:
        raise ToolError(
            "Task declaration was not accepted: allocate at least one non-zero quota for "
            "`Supervisor` and `Checker` in `agent_team.roles`."
        )

    effective_roles = workflow.effective_team_roles(roles)
    for required_role in ("Supervisor", "Checker"):
        if not any(item.quota != 0 for item in effective_roles.get(required_role, ())):
            raise ToolError(
                f"Task declaration was not accepted: agent_team.roles.{required_role} "
                "must contain at least one non-zero allocation."
            )

    usage_summary = workflow.collect_usage()
    workflow.task.sync_usage(
        total_tokens=usage_summary.total.total_tokens,
        cost_usd=usage_summary.total.cost_usd,
    )
    if task_submission.constraints.cost_budget is not None and (
        unpriced := find_unpriced_budget_models(workflow, effective_roles, usage_summary)
    ):
        models_text = ", ".join(repr(name) for name in unpriced)
        raise ToolError(
            "Task declaration was not accepted: constraints.cost_budget requires USD pricing "
            f"for every active model, but no rate was found for {models_text}. Configure "
            f"per-1M-token USD rates in {user_pricing_path()} or use constraints.token_budget instead."
        )

    if problem := await check_team_backends_ready(workflow, effective_roles):
        raise ToolError(f"Task declaration was not accepted: {problem}")

    try:
        team = task_submission.agent_team
        async with workflow.agent_scheduler.role_quota_update(
            effective_roles,
            context_window_tokens=team.effective_context_window_tokens,
            auto_compact_percent=team.effective_auto_compact_percent,
        ):
            revision = workflow.task.publish_task(
                task_submission,
                allow_clear_stop=workflow.can_clear_task_stop,
            )
    except ValueError as error:
        raise ToolError(f"Task declaration was not accepted: {error}") from error

    await workflow.activate_from_coordinator()
    workflow.notify_operator_interrupt()
    return {"revision_number": revision.revision_number}


async def steer_supervisor(
    note: RequiredText,
    *,
    workflow: "DefaultRsiWorkflow",
) -> dict[str, str]:
    """Deliver an immediate operator steering instruction or inner-session focus update to Supervisor."""
    if (stop_reason := workflow.task.stop_reason) is not None:
        raise ToolError(stop_reason)
    if workflow.task.current_task is None or workflow.task.submissions_closed:
        raise ToolError("Submit a task with `submit_task` before steering Supervisor.")
    await workflow.activate_from_coordinator()
    await workflow.deliver_supervisor_steering(note)
    return {"steered": note}


async def resume_workflow(*, workflow: "DefaultRsiWorkflow") -> dict[str, object]:
    """Resume execution of a paused, stopped, or standby RSI workflow session."""
    revision = workflow.task.current_task
    if revision is None:
        raise ToolError("No accepted task exists yet; call submit_task to start the session.")
    if workflow.task.submissions_closed:
        raise ToolError("This workflow is shutting down and cannot be resumed.")
    if problem := await check_team_backends_ready(workflow):
        raise ToolError(f"Cannot resume workflow: {problem}")
    recorded_stop = workflow.task.recorded_stop
    if recorded_stop is not None:
        if recorded_stop.cause == "operator":
            workflow.task.clear_stop()
        else:
            raise ToolError(
                f"{recorded_stop.reason} Update constraints.time_budget, constraints.token_budget, "
                "constraints.cost_budget, or constraints.stop_conditions with submit_task to continue."
            )
    await workflow.activate_from_coordinator()
    workflow.notify_operator_interrupt()
    return {"resumed": True, "revision_number": revision.revision_number}


async def stop_workflow(
    reason: RequiredText,
    finish_task: bool = False,
    *,
    workflow: "DefaultRsiWorkflow",
) -> dict[str, object]:
    """Pause (`finish_task=False`) or conclude (`finish_task=True`) the RSI workflow session."""
    if workflow.shutting_down:
        return {"stopping": True, "mode": "finished" if finish_task else "paused"}
    mode = workflow.request_operator_stop(reason, finish_task=finish_task)
    return {"stopping": True, "mode": mode, "reason": reason}

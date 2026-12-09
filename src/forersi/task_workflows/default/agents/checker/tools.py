# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers and review verdict types for `CheckerAgent`.

MCP tool docstrings (`submit_publication_check` and `submit_reference_check`) are exposed directly
to the Checker LLM; staged task-stop invariants are enforced at the tool boundary.
"""

from typing import TYPE_CHECKING, NotRequired, TypedDict

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel

from forersi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from .agent import CheckerAgent


class PublicationCheck(TypedDict):
    """Structured publication or branch-finish verdict returned by `CheckerAgent.review_publications`."""

    approved: bool
    made_progress: bool
    invalidate_measurements: NotRequired[bool]
    reason: str


class TaskStopConfirmation(BaseModel):
    """Evidence-backed confirmation of a declared whole-task stop condition."""

    condition: RequiredText
    reason: RequiredText


async def submit_publication_check(
    approved: bool,
    reason: RequiredText,
    *,
    made_progress: bool = True,
    invalidate_measurements: bool = False,
    exploration_id: RequiredText | None = None,
    task_stop: TaskStopConfirmation | None = None,
    checker: "CheckerAgent",
) -> dict[str, object]:
    """Record approval or rejection on a candidate requesting `mature` publication or task finish.

    Pass `exploration_id` explicitly when reviewing a batch of candidates in the same turn (it may
    be omitted when reviewing a single candidate). Set `approved=False` (`made_progress=False`)
    when an evaluation leaked data, overfit, skipped invariants, misattributed a fixable bug as
    mechanism saturation, or closed baseline `#0` without a distortion-free evaluation ruler, naming
    the concrete fix in `reason`; add `invalidate_measurements=True` whenever the recorded metrics
    themselves are invalid (such as truncated requests/tokens, survivorship bias, or wrong binary
    loaded) so they are marked `failed` and purged from leaderboards immediately. When
    `approved=True`, set `made_progress=True` for verified `mature` gains, clean zero-delta
    structural foundations, or rigorously bounded findings, and include `task_stop` only when
    `valid` measurements satisfy an exact whole-task stop condition.
    """
    checker.require_tool_submission(submit_publication_check.__name__, allow_multiple=True)
    if (stop_reason := checker.workflow.task.stop_reason) is not None:
        raise ToolError(stop_reason)
    if not approved and task_stop is not None:
        raise ToolError("Cannot confirm task_stop while rejecting finalization (approved=False).")
    if approved and invalidate_measurements:
        raise ToolError("Set `invalidate_measurements=True` only when rejecting (`approved=False`).")
    target_id = checker.resolve_publication_review_id(exploration_id)
    if task_stop is not None:
        checker.stage_task_stop(target_id, task_stop)
    verdict = PublicationCheck(
        approved=approved,
        made_progress=(made_progress if approved else False),
        reason=reason,
    )
    if not approved and invalidate_measurements:
        verdict["invalidate_measurements"] = True
    checker.record_publication_decision(target_id, verdict)
    return {
        "submitted": True,
        "exploration_id": target_id,
        "remaining_ids": list(checker.unsettled_publication_ids()),
    }


async def submit_reference_check(
    approved: bool,
    reason: RequiredText,
    *,
    checker: "CheckerAgent",
) -> dict[str, bool]:
    """Approve or reject the Explorer's `--reference` node/knowledge adoption plan.

    Approve only when every proposed pool node (`#0` and selected `mature` frontier branches) was
    measured under task constraints, hardware limits, and evaluation protocols strictly compatible
    with the current task, and the selected nodes form a concise starting frontier. Reject with a
    concrete actionable reason if constraints changed or if the node selection needs adjustment.
    """
    checker.require_tool_submission(submit_reference_check.__name__)
    if (stop_reason := checker.workflow.task.stop_reason) is not None:
        raise ToolError(stop_reason)
    checker.reference_check = approved, reason
    return {"submitted": True}

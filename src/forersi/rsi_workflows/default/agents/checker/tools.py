# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Transactional MCP tool for `DefaultRsiWorkflow`'s independent `CheckerAgent`."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mcp.server.mcpserver.exceptions import ToolError

from forersi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from .agent import CheckerAgent

__all__ = [
    "WorkflowCheckDecision",
    "submit_workflow_check",
]


@dataclass(frozen=True, slots=True)
class WorkflowCheckDecision:
    """Validated audit verdict submitted by `Checker` via `submit_workflow_check`."""

    approved: bool
    reason: str
    confirmed_stop_condition: str | None = None


async def submit_workflow_check(
    approved: bool,
    reason: RequiredText,
    confirmed_stop_condition: str | None = None,
    *,
    checker: "CheckerAgent",
) -> dict[str, object]:
    """Commit `Checker`'s independent verdict on a `mature` workflow promotion or `finish` request.

    Inspect complete candidate workflow files, untouched upstream callers and downstream consumers,
    symmetric execution/resume paths, resident prompt deltas, `<3s` `preflight_workflow_directory`
    and historical replay, and raw inner-session `ExplorationPool` + `artifacts/` evidence before
    approving:
    - `approved=True`: promotes the verified candidate workflow directory to `mature` (or confirms
      session completion on `finish`), optionally confirming a declared `confirmed_stop_condition`.
    - `approved=False`: rejects promotion or premature completion and returns actionable rework or
      verification instructions to `Supervisor`.
    """
    checker.require_tool_submission(submit_workflow_check.__name__)
    clean_stop = (
        confirmed_stop_condition.strip()
        if confirmed_stop_condition and confirmed_stop_condition.strip()
        else None
    )
    if clean_stop is not None:
        if not approved:
            raise ToolError("`confirmed_stop_condition` may only be set when `approved=True`.")
        revision = checker.workflow.task.current_task
        declared = (
            revision.task_submission.constraints.stop_conditions if revision is not None else ()
        )
        if clean_stop not in declared:
            raise ToolError(
                f"`confirmed_stop_condition` {clean_stop!r} does not match any declared "
                f"`constraints.stop_conditions`: {list(declared)}."
            )

    decision = WorkflowCheckDecision(
        approved=approved,
        reason=reason.strip(),
        confirmed_stop_condition=clean_stop,
    )
    checker.last_decision = decision
    return {
        "approved": decision.approved,
        "confirmed_stop_condition": decision.confirmed_stop_condition,
    }

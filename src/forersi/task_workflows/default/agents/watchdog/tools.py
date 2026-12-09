# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handler publishing the Watchdog's completed Markdown review and live team controls."""

from pathlib import Path
from typing import TYPE_CHECKING, Literal

from mcp.server.mcpserver.exceptions import ToolError

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.types import RequiredText
from forersi.workflow_runtimes.workspace_provisioning import reclaim_retired_workspaces

if TYPE_CHECKING:
    from .agent import WatchdogAgent


async def submit_watchdog_report(
    report_path: RequiredText,
    nudges: dict[str, str] | None = None,
    requested_directions: list[RequiredText] | None = None,
    cancel_queued_experiments: dict[str, str] | None = None,
    invalidate_measurements: dict[str, str] | None = None,
    role_quotas: dict[str, int | Literal["unlimited"]] | None = None,
    role_allocations: dict[str, list[AgentAllocation]] | None = None,
    experiment_resource_units: dict[str, str] | None = None,
    next_review_after_seconds: int | None = None,
    wake_after_settled_nodes: int | None = None,
    *,
    watchdog: "WatchdogAgent",
) -> dict[str, object]:
    """Publish an existing Markdown review by absolute path and steer, heal metrics, or rebalance.

    Write the review at the path assigned to this audit before calling the tool. Pass optional
    `nudges` mapping active internal `"workgroup/member"` names (such as
    `"experimenters/experimenter-1"` or `"explorers/explorer-2"`) to concise, evidence-backed
    course corrections, optional `requested_directions` to queue concrete exploration or
    multi-parent synthesis directions, optional `cancel_queued_experiments`
    (`{"<exploration_id>": "<reason>"}`) to retire duplicate or already-falsified unstarted
    `queued_for_experiment` items, optional `invalidate_measurements`
    (`{"<exploration_id>": "<reason>"}`, non-`#0`) to mark truncated, survivorship-biased, or
    wrong-provenance measurements as `failed` so distorted numbers are purged from leaderboards
    immediately, optional `role_quotas` (`{"Experimenter": 7, "Explorer": 6}`) to scale a role's
    total concurrency across its current models or `role_allocations`
    (`{"Explorer": [{"harness": "codex", "model": "gpt-5.4", "effort": "high", "quota": 4}, ...]}`)
    to adjust exact per-model `(harness, model, effort, quota, max_subagents)` allocations across
    `Explorer`, `Checker`, or `Experimenter` (including setting an unproductive model's `quota` to
    `0`), optional `experiment_resource_units` (`{"slot-1": "...", ...}`) to align logical
    measurement units with verified physical capacity, and optional `next_review_after_seconds`
    (`>= 60`) / `wake_after_settled_nodes` (`>= 1`) to set your own next audit timer and
    settled-node wakeup condition matched to the live task pace.
    """
    watchdog.require_tool_submission(submit_watchdog_report.__name__)
    workflow = watchdog.workflow
    reviewed_revision = watchdog.review_revision
    cleaned_invalidations: list[tuple[str, str]] = []
    if invalidate_measurements:
        for raw_id, raw_reason in invalidate_measurements.items():
            item_id = raw_id.strip().lstrip("#")
            reason = raw_reason.strip()
            if not item_id or not reason:
                raise ToolError(
                    "`invalidate_measurements` requires non-empty exploration IDs and reasons."
                )
            if item_id == BASELINE_ID:
                raise ToolError(
                    "Do not invalidate baseline `#0` via `invalidate_measurements`; nudge "
                    "`Experimenter` to re-verify the baseline harness if `#0` is suspect."
                )
            try:
                workflow.exploration_pool.get(item_id)
            except FileNotFoundError as error:
                raise ToolError(f"Exploration #{item_id} does not exist in ExplorationPool.") from error
            cleaned_invalidations.append((item_id, reason))
    try:
        workflow.configure_watchdog_wakeup(
            next_review_after_seconds=next_review_after_seconds,
            wake_after_settled_nodes=wake_after_settled_nodes,
            validate_only=True,
        )
        await workflow.apply_watchdog_rebalance(
            reviewed_revision=reviewed_revision,
            role_quotas=role_quotas,
            role_allocations=role_allocations,
            experiment_resource_units=experiment_resource_units,
            validate_only=True,
        )
        path = watchdog.reports.publish(Path(report_path), watchdog.review_path)
    except (OSError, ValueError) as error:
        raise ToolError(str(error)) from error

    workflow.request_report_refresh()
    requirements_unchanged = workflow.same_task_requirements(
        reviewed_revision, workflow.task.current_task
    )
    invalidated: dict[str, list[str]] = {}
    if cleaned_invalidations and requirements_unchanged and not workflow.task.should_stop:
        for item_id, reason in cleaned_invalidations:
            affected = workflow.exploration_pool.invalidate_measurements(item_id, reason)
            if affected:
                invalidated[item_id] = affected
        if invalidated:
            reclaim_retired_workspaces(
                workflow.exploration_pool,
                workflow.workspaces_directory,
                shared_cache=workflow.shared_cache,
            )
    cancelled: list[str] = []
    skipped_cancellations: list[str] = []
    if (
        cancel_queued_experiments
        and requirements_unchanged
        and not workflow.task.should_stop
        and hasattr(workflow, "experiments")
    ):
        for raw_id, raw_reason in cancel_queued_experiments.items():
            item_id = raw_id.strip()
            reason = raw_reason.strip()
            if not item_id or not reason:
                continue
            if workflow.experiments.cancel_queued_experiment(item_id, reason):
                cancelled.append(item_id)
            else:
                skipped_cancellations.append(item_id)
    queued: list[str] = []
    if (
        requested_directions
        and requirements_unchanged
        and not workflow.task.should_stop
        and hasattr(workflow, "exploration")
    ):
        for raw_direction in dict.fromkeys(
            d.strip() for d in requested_directions if d.strip()
        ):
            workflow.exploration.request_direction(raw_direction)
            queued.append(raw_direction)
    await workflow.deliver_watchdog_nudges(watchdog, path, nudges)
    try:
        rebalance_result = await workflow.apply_watchdog_rebalance(
            reviewed_revision=reviewed_revision,
            role_quotas=role_quotas,
            role_allocations=role_allocations,
            experiment_resource_units=experiment_resource_units,
        )
    except ValueError as error:
        raise ToolError(str(error)) from error
    schedule_result = workflow.configure_watchdog_wakeup(
        next_review_after_seconds=next_review_after_seconds,
        wake_after_settled_nodes=wake_after_settled_nodes,
    )
    result: dict[str, object] = {"report_path": str(path)}
    if invalidated:
        result["invalidated_measurements"] = invalidated
    if cancelled:
        result["cancelled_queued_experiments"] = cancelled
    if skipped_cancellations:
        result["skipped_queued_cancellations"] = skipped_cancellations
    if queued:
        result["queued_directions"] = queued
    result.update(rebalance_result)
    result.update(schedule_result)
    return result

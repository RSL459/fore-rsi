# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Companion lifecycle mounting `SidecarWatchdogWorkflow` onto `TaskDefaultWorkflow`."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.config import WorkflowConfig
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.subworkflows import subworkflows_directory
from forersi.workflow_runtimes.task import TaskRevision, TaskSubmission

from .agents.auditor import AuditorAgent
from .agents.checker import CheckerAgent
from .workflow import SidecarWatchdogWorkflow

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "ATTACHED_WATCHDOG_SIDECAR_NAME",
    "build_watchdog_sidecar_submission",
    "run_attached_watchdog_sidecar",
]

ATTACHED_WATCHDOG_SIDECAR_NAME = "sidecar-watchdog"


async def run_attached_watchdog_sidecar(
    parent: TaskPoolWorkflow,
    workspace_id: str,
) -> None:
    """Supervise `<session>/subworkflows/sidecar-watchdog/` whenever `parent` allocates `Watchdog` quota.

    When `Watchdog` is omitted or has `quota == 0`, sleeps at zero cost on `quota_changed` without
    spawning a subworkflow directory. When enabled, mounts `SidecarWatchdogWorkflow` headless under
    `<session>/subworkflows/sidecar-watchdog/` and stops it cleanly when `parent` shuts down.
    """
    _ = workspace_id
    while (
        not parent.shutting_down
        and not parent.task.should_stop
        and not parent.stop_requested.is_set()
    ):
        revision = parent.task.current_task
        submission = (
            build_watchdog_sidecar_submission(parent, revision) if revision is not None else None
        )
        effective_interval_fn = getattr(parent, "effective_watchdog_interval_seconds", None)
        interval = (
            effective_interval_fn(
                revision.task_submission.agent_team.watchdog_interval_seconds,
                time_budget=revision.task_submission.constraints.time_budget,
            )
            if callable(effective_interval_fn) and revision is not None
            else 1800
        )
        if submission is None or interval <= 0:
            quota_event = parent.agent_scheduler.quota_changed
            await parent.wait_for_first_signal(
                quota_event.wait(),
                parent.stop_requested.wait(),
                parent.task.wait_for_stop(),
            )
            continue

        active_prompts_fn = getattr(parent, "active_prompts_dirs", None)
        prompts_dirs = (
            tuple(Path(p).resolve() for p in active_prompts_fn())
            if callable(active_prompts_fn)
            else tuple(Path(p).resolve() for p in parent.prompts_dirs)
        )
        mounted: list[SidecarWatchdogWorkflow] = []

        def configure(
            sub_base: BaseWorkflow,
            *,
            bound_prompts: tuple[Path, ...] = prompts_dirs,
            bound_rev: int = revision.revision_number if revision else -1,
            bound_mounted: list[SidecarWatchdogWorkflow] = mounted,
        ) -> None:
            assert isinstance(sub_base, SidecarWatchdogWorkflow)
            sub_base.attached_parent = parent
            sub_base.cached_standby_targets = parent.cached_standby_targets
            sub_base.parent_prompts_dirs = bound_prompts
            sub_base.synced_parent_revision = bound_rev
            sub_base.synced_parent_prompts = bound_prompts
            if sub_base.task.recorded_stop is not None:
                sub_base.task.clear_stop()
            if sub_base.prior_state == WorkflowState.COMPLETED:
                sub_base.prior_state = WorkflowState.STOPPED
            bound_mounted.append(sub_base)

        existing_record = (
            subworkflows_directory(parent.session_directory)
            / ATTACHED_WATCHDOG_SIDECAR_NAME
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.SESSION_RECORD_NAME
        )
        run_task = asyncio.create_task(
            parent.run_subworkflow(
                SidecarWatchdogWorkflow,
                task=submission,
                name=ATTACHED_WATCHDOG_SIDECAR_NAME,
                resume=True if existing_record.is_file() else None,
                configure_workflow=configure,
            )
        )
        stop_watcher = asyncio.create_task(
            parent.wait_for_first_signal(
                parent.stop_requested.wait(),
                parent.task.wait_for_stop(),
            )
        )
        try:
            done, _ = await asyncio.wait(
                {run_task, stop_watcher},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if stop_watcher in done and not run_task.done():
                if mounted:
                    mounted[0].request_operator_stop("Parent session stopping")
                await run_task
            elif run_task in done:
                await run_task
                if not parent.shutting_down and not parent.task.should_stop:
                    quota_event = parent.agent_scheduler.quota_changed
                    await parent.wait_for_first_signal(
                        quota_event.wait(),
                        parent.stop_requested.wait(),
                        parent.task.wait_for_stop(),
                    )
        finally:
            if not stop_watcher.done():
                stop_watcher.cancel()
            if not run_task.done():
                if mounted:
                    mounted[0].request_operator_stop("Parent session stopping")
                run_task.cancel()
                await asyncio.gather(run_task, return_exceptions=True)


def build_watchdog_sidecar_submission(
    parent: TaskPoolWorkflow,
    revision: TaskRevision,
) -> TaskSubmission | None:
    """Derive a budget-neutral `TaskSubmission` for `SidecarWatchdogWorkflow`, or `None` if disabled."""
    parent_sub = revision.task_submission
    effective_roles = parent.effective_team_roles(parent_sub.agent_team.roles)
    raw_watchdog_allocs = list(effective_roles.get("Watchdog", ()))
    if not any(alloc.quota != 0 for alloc in raw_watchdog_allocs):
        return None
    raw_checker_allocs = list(effective_roles.get("Checker", ()))
    if not any(alloc.quota != 0 for alloc in raw_checker_allocs):
        active_wd = next(alloc for alloc in raw_watchdog_allocs if alloc.quota != 0)
        raw_checker_allocs = [active_wd.model_copy(update={"quota": 1}), *raw_checker_allocs]

    sidecar_team = parent_sub.agent_team.model_copy(
        update={
            "roles": {
                AuditorAgent.role_name: [
                    alloc.model_copy(update={"quota": 1 if alloc.quota != 0 else 0})
                    for alloc in raw_watchdog_allocs
                ],
                CheckerAgent.role_name: [
                    alloc.model_copy(update={"quota": 1 if alloc.quota != 0 else 0})
                    for alloc in raw_checker_allocs
                ],
            },
        }
    )
    sidecar_constraints = parent_sub.constraints.model_copy(
        update={
            "time_budget": None,
            "token_budget": None,
            "cost_budget": None,
        }
    )
    return parent_sub.model_copy(
        update={
            "agent_team": sidecar_team,
            "constraints": sidecar_constraints,
        }
    )

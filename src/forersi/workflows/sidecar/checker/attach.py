# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Resident `AttachedCheckerSidecar` mounting `SidecarCheckerWorkflow` onto parent workflows."""

from __future__ import annotations

import asyncio
import json
import subprocess
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any

from forersi.agent_runtimes import canonical_harness_name
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation, infer_model_family
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.subworkflows import subworkflows_directory
from forersi.workflow_runtimes.task import TaskRevision, TaskSubmission
from forersi.workflow_runtimes.turn_errors import (
    AgentQuotaExhaustedError,
    AgentTransientTurnError,
    is_closed_runtime_turn_race,
)
from forersi.workflow_runtimes.workspace_provisioning import remove_provisioned_workspace

from .checker import (
    CheckerAgent,
    ConclusionValidator,
    PublicationCandidateSpec,
    PublicationCheck,
    provision_verification_workspace,
)
from .workflow import SidecarCheckerWorkflow

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.subworkflows import SubworkflowResult
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow
    from forersi.workflow_runtimes.workgroup import Workgroup

__all__ = [
    "ATTACHED_SIDECAR_NAME",
    "AttachedCheckerSidecar",
    "build_checker_sidecar_submission",
]

ATTACHED_SIDECAR_NAME = "sidecar-checker"
REVIEW_DURATIONS_FILENAME = "review_durations.jsonl"
FAST_APPROVAL_SECONDS_THRESHOLD = 45.0
FAST_APPROVAL_DRIFT_STREAK = 3


class AttachedCheckerSidecar:
    """Mount and drive concurrent cross-family blind `Checker` turns under `<session>/subworkflows/sidecar-checker/`."""

    def __init__(
        self,
        parent: TaskPoolWorkflow,
        *,
        parent_prompts_getter: Callable[[], Sequence[Path]] | None = None,
        validate_conclusion_fn: ConclusionValidator | None = None,
    ) -> None:
        self.parent = parent
        self.parent_prompts_getter = parent_prompts_getter
        self.validate_conclusion_fn = validate_conclusion_fn

        self.subworkflow: SidecarCheckerWorkflow | None = None
        self.runner_task: asyncio.Task[SubworkflowResult] | None = None
        self.start_lock = asyncio.Lock()
        self.sync_lock = asyncio.Lock()
        self.lease_lock = asyncio.Lock()
        self.pool_condition = asyncio.Condition(self.lease_lock)
        self.busy_checkers: set[CheckerAgent] = set()
        self.spawning_checkers = 0
        self.synced_revision_number = -1
        self.synced_checker_allocations: tuple[AgentAllocation, ...] = ()
        self.synced_prompts_dirs: tuple[Path, ...] = ()
        self.verification_seq = 0
        self.fast_approval_streak = 0
        self.closing = False

    # ------------------------------------------------------------------
    # Primary public review and shutdown entry points
    # ------------------------------------------------------------------

    async def review_publication(
        self,
        specs: Sequence[PublicationCandidateSpec],
        *,
        author: BaseAgent | None = None,
    ) -> tuple[PublicationCheck, str, str | None]:
        """Run fresh blind `Checker` verification with isolated checkouts for `#1+` candidates.

        Called by `ExplorerPoolDriver.execute_blind_check_step`. Always removes temporary read-only
        verification workspaces on exit and wakes `Watchdog` if repeated `<45s` approvals suggest
        rubber-stamp drift:

            ensure_started() + sync_with_parent()
                --> provision isolated verification checkout(s) for #1+
                --> execute_with_failover(acquire cross-family Checker -> verify_publication_batch)
                --> record_review_duration() --> remove verification checkout(s) in finally
        """
        sub_wf = await self.ensure_started()
        await self.sync_with_parent(self.parent.task.current_task)

        provisioned_dirs: list[Path] = []
        enriched_specs: list[PublicationCandidateSpec] = []
        pool = self.parent.exploration_pool
        try:
            for spec in specs:
                verify_ws: Path | None = None
                if not spec.is_baseline and spec.exploration_id != BASELINE_ID:
                    item = pool.get(spec.exploration_id)
                    if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
                        self.verification_seq += 1
                        verify_ws = await asyncio.to_thread(
                            provision_verification_workspace,
                            sub_wf.workspaces_directory,
                            Path(item.code_workspace_path),
                            sequence_number=self.verification_seq,
                            exploration_id=spec.exploration_id,
                        )
                        if verify_ws is not None:
                            provisioned_dirs.append(verify_ws)
                enriched_specs.append(replace(spec, verification_workspace=verify_ws))

            t0 = monotonic()
            checker, check = await self.execute_with_failover(
                author=author,
                run_fn=lambda c: c.verify_publication_batch(
                    enriched_specs,
                    validate_conclusion_fn=self.validate_conclusion_fn,
                ),
            )
            elapsed_s = round(monotonic() - t0, 3)
            self.record_review_duration(checker, enriched_specs, check, elapsed_s)
            return check, checker.get_full_name(), checker.agent_runtime.agent_config.model
        finally:
            for verify_dir in provisioned_dirs:
                with suppress(OSError, subprocess.SubprocessError):
                    await asyncio.to_thread(remove_provisioned_workspace, verify_dir)

    async def review_reference_adoption(
        self,
        explorer: BaseAgent,
        plan_summary: str,
    ) -> tuple[bool, str, str, str | None]:
        """Run a fresh blind `Checker` verification on a `--reference` frontier adoption plan."""
        await self.ensure_started()
        await self.sync_with_parent(self.parent.task.current_task)
        checker, decision = await self.execute_with_failover(
            author=explorer,
            run_fn=lambda c: c.verify_reference_adoption(plan_summary),
        )
        return (
            decision.approved,
            decision.reason,
            checker.get_full_name(),
            checker.agent_runtime.agent_config.model,
        )

    async def close(self) -> None:
        """Shut down the resident `SidecarCheckerWorkflow` cleanly when parent exits."""
        self.closing = True
        sub_wf = self.subworkflow
        if sub_wf is not None:
            sub_wf.attached_close_event.set()
            sub_wf.request_operator_stop("Parent session closing")
        if self.runner_task is not None and not self.runner_task.done():
            with suppress(TimeoutError, asyncio.CancelledError, OSError, RuntimeError):
                await asyncio.wait_for(self.runner_task, timeout=10.0)
            if not self.runner_task.done():
                self.runner_task.cancel()
                await asyncio.gather(self.runner_task, return_exceptions=True)
        self.runner_task = None
        self.subworkflow = None

    # ------------------------------------------------------------------
    # Read-only prompt root resolution
    # ------------------------------------------------------------------

    def resolve_parent_prompts(self) -> tuple[Path, ...]:
        """Resolve active parent/overlay prompt roots."""
        raw = (
            self.parent_prompts_getter()
            if self.parent_prompts_getter is not None
            else self.parent.prompts_dirs
        )
        return tuple(Path(p).resolve() for p in raw)

    # ------------------------------------------------------------------
    # Sidecar startup, parent sync, cross-family leasing, and telemetry
    # ------------------------------------------------------------------

    async def ensure_started(self) -> SidecarCheckerWorkflow:
        """Lazily start `<session>/subworkflows/sidecar-checker/` on first verification demand."""
        async with self.start_lock:
            revision = self.parent.task.current_task
            if revision is None:
                raise RuntimeError("Cannot start `sidecar-checker` before a TaskRevision exists.")
            if (
                self.subworkflow is not None
                and self.runner_task is not None
                and not self.runner_task.done()
                and not self.subworkflow.shutting_down
            ):
                await self.sync_with_parent(revision)
                return self.subworkflow

            self.closing = False
            submission = build_checker_sidecar_submission(self.parent, revision)
            prompts_dirs = self.resolve_parent_prompts()

            def configure(sub_base: BaseWorkflow) -> None:
                assert isinstance(sub_base, SidecarCheckerWorkflow)
                sub_base.attached_parent = self.parent
                sub_base.cached_standby_targets = self.parent.cached_standby_targets
                sub_base.parent_prompts_dirs = prompts_dirs
                self.subworkflow = sub_base

            existing_record = (
                subworkflows_directory(self.parent.session_directory)
                / ATTACHED_SIDECAR_NAME
                / WorkflowConfig.RUNTIME_DIR_NAME
                / WorkflowConfig.SESSION_RECORD_NAME
            )
            self.runner_task = asyncio.create_task(
                self.parent.run_subworkflow(
                    SidecarCheckerWorkflow,
                    task=submission,
                    name=ATTACHED_SIDECAR_NAME,
                    resume=True if existing_record.is_file() else None,
                    configure_workflow=configure,
                )
            )
            loop = asyncio.get_running_loop()
            deadline = loop.time() + 30.0
            while True:
                if self.subworkflow is not None and self.subworkflow.attached_ready.is_set():
                    break
                if self.runner_task.done():
                    self.runner_task.result()
                    raise RuntimeError("`sidecar-checker` exited before becoming ready.")
                if loop.time() >= deadline:
                    raise TimeoutError("Timed out waiting for `sidecar-checker` startup.")
                await asyncio.sleep(0.02)

            assert self.subworkflow is not None
            self.synced_revision_number = revision.revision_number
            self.synced_checker_allocations = tuple(
                submission.agent_team.roles.get(CheckerAgent.role_name, ())
            )
            self.synced_prompts_dirs = prompts_dirs
            await self.sync_with_parent(revision)
            return self.subworkflow

    async def sync_with_parent(self, revision: TaskRevision | None = None) -> None:
        """Synchronize `TaskRevision`, role quotas, model exhaustion, and overlay prompts."""
        async with self.sync_lock:
            sub_wf = self.subworkflow
            if sub_wf is None or sub_wf.shutting_down or self.closing:
                return
            active_rev = revision or self.parent.task.current_task
            if active_rev is not None:
                prompts_dirs = self.resolve_parent_prompts()
                if prompts_dirs != self.synced_prompts_dirs:
                    sub_wf.parent_prompts_dirs = prompts_dirs
                    self.synced_prompts_dirs = prompts_dirs
                new_sub = build_checker_sidecar_submission(self.parent, active_rev)
                next_checker_allocs = tuple(
                    new_sub.agent_team.roles.get(CheckerAgent.role_name, ())
                )
                if (
                    active_rev.revision_number != self.synced_revision_number
                    or next_checker_allocs != self.synced_checker_allocations
                ):
                    sub_wf.cached_standby_targets = self.parent.cached_standby_targets
                    effective = await sub_wf.with_standby_harness_allocations(
                        sub_wf.effective_team_roles(new_sub.agent_team.roles),
                        constraints=active_rev.task_submission.constraints,
                    )
                    async with sub_wf.agent_scheduler.role_quota_update(
                        effective,
                        auto_compact_tokens=new_sub.agent_team.effective_auto_compact_tokens,
                        elastic_slots=new_sub.agent_team.elastic_slots,
                    ):
                        sub_wf.task.publish_task(new_sub)
                    self.synced_revision_number = active_rev.revision_number
                    self.synced_checker_allocations = next_checker_allocs
            await sub_wf.agent_scheduler.sync_exhaustion_from(self.parent.agent_scheduler)
            if (
                group := sub_wf.workgroups.workgroups_by_name.get(sub_wf.checker_workgroup_name)
            ) is not None:
                async with self.pool_condition:
                    idle_members = [
                        m
                        for m in list(group.members_of_role(CheckerAgent))
                        if m not in self.busy_checkers
                    ]
                for member in idle_members:
                    member.sync_extra_role_tools(sub_wf.extra_role_tools(member))
                    prior_name = member.agent_name
                    if await member.retire_if_over_quota():
                        max_cap = sub_wf.agent_scheduler.max_concurrent_role(CheckerAgent)
                        live_count = sum(
                            1
                            for m in group.members_of_role(CheckerAgent)
                            if m.state not in (AgentState.RETIRED, AgentState.FAILED)
                        )
                        if max_cap == "unlimited" or live_count < max(1, int(max_cap)):
                            next_name = group.allocate_successor_member_name(prior_name)
                            if next_name not in group.saved_member_names:
                                group.saved_member_names.append(next_name)

    async def acquire_checker(self, *, author: BaseAgent | None = None) -> CheckerAgent:
        """Lease a cross-family `CheckerAgent` up to active `Checker` quota."""
        sub_wf = await self.ensure_started()
        author_family: str | None = None
        if author is not None:
            cfg = author.agent_runtime.agent_config
            author_family = infer_model_family(canonical_harness_name(cfg.harness), cfg.model)

        group = sub_wf.workgroups.ensure(sub_wf.checker_workgroup_name)
        while True:
            await group.reactivate_members(sub_wf)
            async with self.pool_condition:
                idle_candidates = [
                    m
                    for m in list(group.members_of_role(CheckerAgent))
                    if m not in self.busy_checkers
                    and not m.agent_runtime.closed
                    and not m.state.is_terminal
                    and m.state != AgentState.RUNNING
                ]
            for member in idle_candidates:
                prior_name = member.agent_name
                if await member.retire_if_over_quota():
                    max_cap = sub_wf.agent_scheduler.max_concurrent_role(CheckerAgent)
                    live_count = sum(
                        1
                        for m in group.members_of_role(CheckerAgent)
                        if not m.agent_runtime.closed and not m.state.is_terminal
                    )
                    if max_cap == "unlimited" or live_count < max(1, int(max_cap)):
                        next_name = group.allocate_successor_member_name(prior_name)
                        if next_name not in group.saved_member_names:
                            group.saved_member_names.append(next_name)
            async with self.pool_condition:
                candidates = [
                    m
                    for m in group.members_of_role(CheckerAgent)
                    if m not in self.busy_checkers
                    and not m.agent_runtime.closed
                    and m.state.is_dispatchable_idle
                ]
                if candidates:
                    chosen = next(
                        (
                            m
                            for m in candidates
                            if author_family is None
                            or infer_model_family(
                                canonical_harness_name(m.agent_runtime.agent_config.harness),
                                m.agent_runtime.agent_config.model,
                            )
                            != author_family
                        ),
                        candidates[0],
                    )
                    self.busy_checkers.add(chosen)
                    return chosen

                max_cap = sub_wf.agent_scheduler.max_concurrent_role(CheckerAgent)
                live_members = [
                    m
                    for m in group.members_of_role(CheckerAgent)
                    if not m.agent_runtime.closed
                    and m.state not in (AgentState.RETIRED, AgentState.FAILED)
                ]
                current_count = len(live_members) + self.spawning_checkers
                can_spawn = max_cap == "unlimited" or current_count < max(1, int(max_cap))
                if not can_spawn:
                    await self.pool_condition.wait()
                    continue
                self.spawning_checkers += 1

            created: CheckerAgent | None = None
            try:
                created = await sub_wf.agent_scheduler.create_agent(
                    agent_class=CheckerAgent,
                    workgroup=group,
                    workflow=sub_wf,
                    workspace_id=sub_wf.active_workspace_id or "",
                    is_entry_agent=False,
                    preferred_exclude_family=author_family,
                )
            finally:
                active_names: frozenset[str] = frozenset()
                persist_created_name = False
                async with self.pool_condition:
                    self.spawning_checkers = max(0, self.spawning_checkers - 1)
                    if created is not None:
                        self.busy_checkers.add(created)
                        active_names = frozenset(
                            m.agent_name
                            for m in group.members_of_role(CheckerAgent)
                            if m.state not in (AgentState.RETIRED, AgentState.FAILED)
                        )
                        if (
                            sub_wf.checkpoint.checker_name is None
                            or sub_wf.checkpoint.checker_name not in active_names
                        ):
                            persist_created_name = True
                    self.pool_condition.notify_all()
                if persist_created_name and created is not None:
                    await sub_wf.record_active_checker_name(created.agent_name, active_names)
            assert created is not None
            return created

    async def release_checker(self, checker: CheckerAgent) -> None:
        """Release a leased `CheckerAgent` and wake queued verification callers."""
        async with self.pool_condition:
            self.busy_checkers.discard(checker)
            self.pool_condition.notify_all()

    async def execute_with_failover[T](
        self,
        *,
        author: BaseAgent | None,
        run_fn: Callable[[CheckerAgent], Any],
    ) -> tuple[CheckerAgent, T]:
        """Run `run_fn(checker)` with transient retry and cross-account/model quota failover."""
        sub_wf = await self.ensure_started()
        attempts = 0
        while True:
            checker: CheckerAgent | None = None
            try:
                checker = await self.acquire_checker(author=author)
                result: T = await run_fn(checker)
                return checker, result
            except AgentTransientTurnError:
                attempts += 1
                if attempts >= sub_wf.config.max_attempts:
                    raise
                await asyncio.sleep(2.0)
            except AgentQuotaExhaustedError as quota_err:
                before_replace: Callable[[], None] | None = None
                if checker is not None:

                    def assign_checker_successor(
                        prior_name: str = checker.agent_name,
                        checker_group: Workgroup = checker.workgroup,
                    ) -> None:
                        next_name = checker_group.allocate_successor_member_name(prior_name)
                        if next_name not in checker_group.saved_member_names:
                            checker_group.saved_member_names.append(next_name)
                        if sub_wf.checkpoint.checker_name == prior_name:
                            sub_wf.checkpoint.checker_name = next_name

                    before_replace = assign_checker_successor

                if not await sub_wf.resolve_quota_exhaustion(
                    checker,
                    quota_err,
                    required_roles=(CheckerAgent,),
                    sync_target_scheduler=self.parent.agent_scheduler,
                    before_replace=before_replace,
                ):
                    raise
            except RuntimeError as rt_err:
                if is_closed_runtime_turn_race(
                    rt_err,
                    checker,
                    workflow_stopping=(
                        self.closing or sub_wf.shutting_down or sub_wf.stop_requested.is_set()
                    ),
                ):
                    if checker is not None and checker.agent_name in checker.workgroup.agents:
                        await checker.workgroup.discard_member(checker)
                    continue
                raise
            finally:
                if checker is not None:
                    await self.release_checker(checker)

    def record_review_duration(
        self,
        checker: CheckerAgent,
        specs: Sequence[PublicationCandidateSpec],
        check: PublicationCheck,
        elapsed_seconds: float,
    ) -> None:
        """Append `review_durations.jsonl` and notify urgent Watchdog anomaly on fast-approval streaks."""
        sub_wf = self.subworkflow
        if sub_wf is None:
            return
        non_base = [v for v in check.verdicts if v.exploration_item_id != BASELINE_ID]
        if non_base:
            log_path = sub_wf.workflow_runtime_directory / REVIEW_DURATIONS_FILENAME
            log_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            row = {
                "timestamp": datetime.now(UTC).isoformat(),
                "checker": checker.get_full_name(),
                "model": checker.agent_runtime.agent_config.model,
                "candidates": [s.exploration_id for s in specs],
                "elapsed_seconds": elapsed_seconds,
                "all_approved": all(v.approved for v in non_base),
            }
            with suppress(OSError), log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            if (
                all(v.approved for v in non_base)
                and elapsed_seconds < FAST_APPROVAL_SECONDS_THRESHOLD
            ):
                self.fast_approval_streak += 1
                if self.fast_approval_streak >= FAST_APPROVAL_DRIFT_STREAK:
                    notify_fn = getattr(self.parent, "request_watchdog_review", None)
                    if callable(notify_fn):
                        notify_fn(
                            f"Checker fast-approval streak ({self.fast_approval_streak} approvals under "
                            f"{FAST_APPROVAL_SECONDS_THRESHOLD:.0f}s); audit recent `mature` nodes for rubber-stamp drift.",
                            urgent=True,
                        )
            else:
                self.fast_approval_streak = 0


def build_checker_sidecar_submission(
    parent: TaskPoolWorkflow,
    revision: TaskRevision,
) -> TaskSubmission:
    """Derive a budget-neutral `TaskSubmission` for `SidecarCheckerWorkflow` from `parent`."""
    parent_sub = revision.task_submission
    effective_roles = parent.effective_team_roles(parent_sub.agent_team.roles)
    live_companion_checker = parent.agent_scheduler.companion_allocations.get("Checker", ())
    source_checker = live_companion_checker or effective_roles.get("Checker", ())
    checker_allocs = [a for a in source_checker if a.quota != 0]
    if not checker_allocs:
        for fallback_role in ("Explorer", "Supervisor", "Watchdog"):
            candidates = [a for a in effective_roles.get(fallback_role, ()) if a.quota != 0]
            if candidates:
                checker_allocs = [candidates[0].model_copy(update={"quota": 1})]
                break
    default_harness = canonical_harness_name(parent.default_agent_config.harness)
    seen_models = {
        (
            canonical_harness_name(a.harness) if a.harness is not None else default_harness,
            a.model,
            a.effort,
        )
        for a in checker_allocs
    }
    for donor_role, donor_allocs in effective_roles.items():
        if donor_role in ("Coordinator", "Checker"):
            continue
        for donor in donor_allocs:
            donor_key = (
                canonical_harness_name(donor.harness)
                if donor.harness is not None
                else default_harness,
                donor.model,
                donor.effort,
            )
            if donor_key in seen_models:
                continue
            seen_models.add(donor_key)
            checker_allocs.append(
                donor.model_copy(update={"quota": 0, "specialty": "", "skills": ()})
            )
    sidecar_team = parent_sub.agent_team.model_copy(
        update={"roles": {CheckerAgent.role_name: checker_allocs}}
    )
    sidecar_constraints = parent_sub.constraints.model_copy(
        update={"time_budget": None, "token_budget": None, "cost_budget": None}
    )
    return parent_sub.model_copy(
        update={"agent_team": sidecar_team, "constraints": sidecar_constraints}
    )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Resident companion `AttachedCheckerSidecar` mounting `SidecarCheckerWorkflow` onto task workflows."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.usage import collect_single_member_usage, normalize_short_harness
from forersi.agent_runtimes.usage_store import TokenUsage
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.agent_scheduler import (
    AgentAllocation,
    infer_model_family,
)
from forersi.workflow_runtimes.base_agent import (
    AgentQuotaExhaustedError,
    AgentState,
    AgentTransientTurnError,
    BaseAgent,
)
from forersi.workflow_runtimes.checker_challenge import format_challenge_injection
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.subworkflows import subworkflows_directory
from forersi.workflow_runtimes.task import TaskRevision, TaskSubmission
from forersi.workflow_runtimes.workspace_provisioning import remove_provisioned_workspace
from forersi.workflows.principles import PrincipleTopic

from .agents.checker import CheckerAgent, PublicationCandidateSpec
from .agents.checker.tools import ConclusionValidator
from .subflows.checker_subflow import provision_verification_workspace
from .workflow import SidecarCheckerWorkflow

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.subworkflows import SubworkflowResult
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "ATTACHED_SIDECAR_NAME",
    "AttachedCheckerSidecar",
    "build_checker_sidecar_submission",
]

ATTACHED_SIDECAR_NAME = "sidecar-checker"
REVIEW_DURATIONS_FILENAME = "review_durations.jsonl"


class AttachedCheckerSidecar:
    """Mount and drive `SidecarCheckerWorkflow` under `<session>/subworkflows/sidecar-checker/`.

    Verification pipeline (supports concurrent blind `Checker` turns up to configured `Checker` quota):
        `review_reference_adoption` / `#0` `review_publication` / Socratic `challenge_member`
            --> 1-step fresh-context blind cross-family `Checker` turn
        candidate `#1+` `review_publication` (`publish=True` or `is_finish=True`)
            --> dedicated fresh-context cross-family blind `Checker` turn with an isolated
                `<sidecar>/workspaces/<n>-verify-node-<id>/` checkout provisioned directly for
                adversarial, holdout, and workload-parity probes (cleaned up on turn exit)
            --> two-phase `commit_publication_check` / `confirm_stop_condition`
    """

    def __init__(
        self,
        parent: TaskPoolWorkflow,
        workspace_id: str,
        *,
        parent_prompts_getter: Callable[[], Sequence[Path]] | None = None,
        conversation_records_getter: Callable[[], dict[str, tuple[str, tuple[Path, ...]]]]
        | None = None,
        validate_conclusion_fn: ConclusionValidator | None = None,
    ) -> None:
        """Bind `parent` task workflow hooks and initialize lazy concurrent sidecar state."""
        self.parent = parent
        self.workspace_id = workspace_id
        self.parent_prompts_getter = parent_prompts_getter
        self.conversation_records_getter = conversation_records_getter
        self.validate_conclusion_fn = validate_conclusion_fn

        self.subworkflow: SidecarCheckerWorkflow | None = None
        self.runner_task: asyncio.Task[SubworkflowResult] | None = None
        self.start_lock = asyncio.Lock()
        self.sync_lock = asyncio.Lock()
        self.pool_condition = asyncio.Condition()
        self.busy_checkers: set[CheckerAgent] = set()
        self.synced_revision_number: int = -1
        self.synced_prompts_dirs: tuple[Path, ...] = ()
        self.closing = False

    async def ensure_started(self) -> SidecarCheckerWorkflow:
        """Lazily launch `<session>/subworkflows/sidecar-checker/` on first verification demand."""
        async with self.start_lock:
            revision = self.parent.task.current_task
            if revision is None:
                raise RuntimeError(
                    "Cannot start `sidecar-checker` before a TaskRevision is active."
                )

            if (
                self.subworkflow is not None
                and self.runner_task is not None
                and not self.runner_task.done()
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
                if sub_base.task.recorded_stop is not None:
                    sub_base.task.clear_stop()
                if sub_base.prior_state == WorkflowState.COMPLETED:
                    sub_base.prior_state = WorkflowState.STOPPED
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
            while True:
                if self.subworkflow is not None and self.subworkflow.attached_ready.is_set():
                    break
                if self.runner_task.done():
                    self.runner_task.result()
                    raise RuntimeError("`sidecar-checker` exited before becoming ready.")
                await asyncio.sleep(0.02)

            assert self.subworkflow is not None
            self.synced_revision_number = revision.revision_number
            self.synced_prompts_dirs = prompts_dirs
            return self.subworkflow

    async def sync_with_parent(self, revision: TaskRevision | None = None) -> None:
        """Synchronize `TaskRevision`, role allocations, and overlay prompt directories onto `subworkflow`."""
        async with self.sync_lock:
            sub_wf = self.subworkflow
            if sub_wf is None or sub_wf.shutting_down or self.closing:
                return
            sub_wf.agent_scheduler.exhausted_models.update(
                self.parent.agent_scheduler.exhausted_models
            )
            active_rev = revision or self.parent.task.current_task
            if active_rev is None:
                return
            prompts_dirs = self.resolve_parent_prompts()
            if prompts_dirs != self.synced_prompts_dirs:
                sub_wf.parent_prompts_dirs = prompts_dirs
                self.synced_prompts_dirs = prompts_dirs
                for member in (
                    *sub_wf.agent_scheduler.active_agents,
                    *sub_wf.agent_scheduler.dormant_agents,
                ):
                    if isinstance(member, CheckerAgent) and member not in self.busy_checkers:
                        member.refresh_system_prompt()

            if active_rev.revision_number != self.synced_revision_number:
                new_sub = build_checker_sidecar_submission(self.parent, active_rev)
                sub_wf.cached_standby_targets = self.parent.cached_standby_targets
                effective_roles = await sub_wf.with_standby_harness_allocations(
                    sub_wf.effective_team_roles(new_sub.agent_team.roles),
                    constraints=active_rev.task_submission.constraints,
                )
                async with sub_wf.agent_scheduler.role_quota_update(
                    effective_roles,
                    context_window_tokens=new_sub.agent_team.effective_context_window_tokens,
                    auto_compact_percent=new_sub.agent_team.effective_auto_compact_percent,
                    elastic_slots=new_sub.agent_team.elastic_slots,
                ):
                    sub_wf.task.publish_task(new_sub)
                self.synced_revision_number = active_rev.revision_number
                await self.reconcile_idle_members()

    async def reconcile_idle_members(self) -> None:
        """Close idle `Checker` members whose model/config no longer matches active quota."""
        sub_wf = self.subworkflow
        if sub_wf is None or sub_wf.shutting_down:
            return
        async with self.pool_condition:
            group = sub_wf.workgroups.workgroups_by_name.get(sub_wf.checker_workgroup_name)
            if group is None:
                return
            for member in list(group.members_of_role(CheckerAgent)):
                if (
                    member not in self.busy_checkers
                    and member.state != AgentState.RUNNING
                    and not sub_wf.agent_scheduler.can_keep_slot_agent(member)
                ):
                    await group.discard_member(member)
            self.pool_condition.notify_all()

    async def review_reference_adoption(
        self,
        explorer: BaseAgent,
        plan_summary: str,
    ) -> tuple[bool, str, str, str | None]:
        """Run a fast 1-step blind `Checker` audit on a `--reference` adoption plan."""
        sub_wf = await self.ensure_started()
        revision = self.parent.task.current_task
        assert revision is not None
        author_family = agent_model_family(explorer)

        checker, verdict = await self.run_distinct_checker_turn(
            sub_wf,
            prefer_exclude_family=author_family,
            node_ids=(BASELINE_ID,),
            invoke=lambda active_checker: active_checker.review_reference_adoption(
                target_session_dir=self.parent.session_directory,
                revision=revision,
                plan_summary=plan_summary,
                reference_sessions=self.parent.reference_sessions,
            ),
        )
        checker_model, _ = checker.agent_runtime.model_selection()
        approved, reason = verdict
        return approved, reason, checker.agent_name, checker_model

    async def challenge_member(
        self,
        target_agent: BaseAgent | None,
        *,
        target_member: str,
        trigger_reason: str,
        transcript_paths: Sequence[Path | str] = (),
        artifact_paths: Sequence[Path | str] = (),
        topics: Sequence[PrincipleTopic] = ("eval", "oversight"),
        node_ids: Sequence[str] = (),
    ) -> str | None:
        """Run a brief fresh cross-family Socratic challenge using strictly file paths."""
        if self.parent.task.should_stop or self.parent.shutting_down or self.closing:
            return None
        sub_wf = await self.ensure_started()
        revision = self.parent.task.current_task
        if revision is None:
            return None
        target_family = agent_model_family(target_agent)
        effective_transcripts = list(transcript_paths)
        if not effective_transcripts and target_agent is not None:
            effective_transcripts.extend(target_agent.agent_runtime.conversation_files())
        checker, challenge = await self.run_distinct_checker_turn(
            sub_wf,
            prefer_exclude_family=target_family,
            node_ids=node_ids,
            invoke=lambda active_checker: active_checker.challenge_member(
                target_session_dir=self.parent.session_directory,
                revision=revision,
                target_member=target_member,
                trigger_reason=trigger_reason,
                transcript_paths=effective_transcripts,
                artifact_paths=artifact_paths,
                topics=topics,
            ),
        )
        return format_challenge_injection(
            challenge,
            challenger_label=checker.agent_name,
        )

    async def review_publication(
        self,
        explorer: BaseAgent,
        item_id: str,
        conclusion: str,
        *,
        publish: bool,
        is_finish: bool = False,
    ) -> tuple[dict[str, Any] | None, bool]:
        """Verify `item_id` in 1 fresh cross-family blind `Checker` turn (with isolated workspace for `#1+`)."""
        if self.parent.task.should_stop or self.parent.shutting_down or self.closing:
            return None, False

        sub_wf = await self.ensure_started()
        revision = self.parent.task.current_task
        if revision is None or self.parent.task.should_stop or self.closing:
            return None, False

        await self.sync_with_parent(revision)
        spec = PublicationCandidateSpec(
            item_id=item_id,
            publish=publish,
            is_finish=is_finish,
            is_baseline=(item_id == BASELINE_ID),
            conclusion=conclusion,
        )
        specs = (spec,)
        author_family: str | None = None
        with suppress(FileNotFoundError, KeyError):
            candidate_model = self.parent.exploration_pool.get(item_id).explorer_model
            if candidate_model:
                inferred = infer_model_family("", candidate_model)
                if inferred != "unknown":
                    author_family = inferred
        if author_family is None:
            author_family = agent_model_family(explorer)

        conv_records = (
            self.conversation_records_getter()
            if self.conversation_records_getter is not None
            else {}
        )
        turn_started = monotonic()

        async def run_isolated_checker_attempt(
            active_checker: CheckerAgent,
        ) -> tuple[dict[str, dict[str, Any]], Any]:
            verify_dirs: dict[str, Path] = {}
            try:
                if not spec.is_baseline and (spec.publish or spec.is_finish):
                    candidate = self.parent.exploration_pool.get(spec.item_id)
                    verify_dir = await provision_verification_workspace(sub_wf, candidate)
                    if verify_dir is not None:
                        verify_dirs[spec.item_id] = verify_dir
                return await active_checker.review_publication_batch(
                    target_session_dir=self.parent.session_directory,
                    target_pool=self.parent.exploration_pool,
                    revision=revision,
                    specs=specs,
                    verification_workspaces=verify_dirs,
                    conversation_records=conv_records,
                    validate_conclusion_fn=self.validate_conclusion_fn,
                )
            finally:
                for verify_dir in verify_dirs.values():
                    await asyncio.to_thread(remove_provisioned_workspace, verify_dir)

        active_checker, (results_by_id, stop_conf) = await self.run_distinct_checker_turn(
            sub_wf,
            prefer_exclude_family=author_family,
            node_ids=(item_id,),
            invoke=run_isolated_checker_attempt,
        )
        elapsed_seconds = monotonic() - turn_started
        self.record_publication_review_telemetry(
            sub_wf,
            checker=active_checker,
            specs=specs,
            results_by_id=results_by_id,
            elapsed_seconds=elapsed_seconds,
        )

        stopped_by_checker = False
        if stop_conf is not None:
            verdict_row = results_by_id.get(spec.item_id)
            if verdict_row is not None and verdict_row.get("approved"):
                made_prog = bool(verdict_row.get("made_progress"))
                label = (
                    "Published mature"
                    if spec.publish
                    else ("Progress" if made_prog else "No new progress")
                )
                if spec.is_baseline:
                    self.parent.exploration_pool.append_record(
                        BASELINE_ID,
                        f"\n**{label}:** {verdict_row['reason']}\n",
                    )
                    self.parent.exploration_pool.update(BASELINE_ID, status="mature")
                else:
                    self.parent.exploration_pool.update(
                        spec.item_id,
                        record_entry=f"\n**{label}:** {verdict_row['reason']}\n",
                        status="mature" if spec.publish else "retired",
                    )
            stopped_by_checker = self.parent.task.confirm_stop_condition(
                revision,
                stop_conf.stop_condition,
                stop_conf.reason,
            )

        sub_wf.save_checkpoint()
        return results_by_id.get(spec.item_id), stopped_by_checker

    async def close(self) -> None:
        """Wake waiting callers and stop the resident `SidecarCheckerWorkflow` cleanly."""
        self.closing = True
        async with self.pool_condition:
            self.pool_condition.notify_all()
        if self.subworkflow is not None:
            # Mark resident sidecar STOPPED (never terminal COMPLETED) so `forersi resume`
            # always reuses `subworkflows/sidecar-checker/` in place without spawning `-2/-3`.
            self.subworkflow.request_operator_stop("Parent session stopping")
            self.subworkflow.attached_close_event.set()
        if self.runner_task is not None:
            with suppress(asyncio.CancelledError):
                await self.runner_task
            self.runner_task = None
        self.subworkflow = None

    # ------------------------------------------------------------------
    # Concurrent Checker pool acquisition, usage attribution, and failover
    # ------------------------------------------------------------------

    async def acquire_checker_member(
        self,
        sub_wf: SidecarCheckerWorkflow,
        *,
        prefer_exclude_family: str | None,
    ) -> CheckerAgent:
        """Acquire an idle `CheckerAgent` or spawn one up to `Checker` quota, preferring cross-family."""
        async with self.pool_condition:
            while True:
                if self.closing or self.parent.shutting_down or sub_wf.shutting_down:
                    raise asyncio.CancelledError("`sidecar-checker` is closing.")
                group = sub_wf.workgroups.ensure(sub_wf.checker_workgroup_name)
                await group.reactivate_members(sub_wf)
                for member in list(group.members_of_role(CheckerAgent)):
                    if (
                        member not in self.busy_checkers
                        and member.state != AgentState.RUNNING
                        and not sub_wf.agent_scheduler.can_keep_slot_agent(member)
                    ):
                        await group.discard_member(member)

                existing = group.members_of_role(CheckerAgent)
                idle = [member for member in existing if member not in self.busy_checkers]
                quota = sub_wf.agent_scheduler.max_concurrent_role(CheckerAgent)
                has_spawn_capacity = quota == "unlimited" or len(existing) < int(quota)
                has_alt_family = (
                    prefer_exclude_family is not None
                    and has_alternative_checker_family(sub_wf, prefer_exclude_family)
                )

                chosen: CheckerAgent | None = None
                if prefer_exclude_family is not None:
                    chosen = next(
                        (
                            member
                            for member in idle
                            if agent_model_family(member) != prefer_exclude_family
                        ),
                        None,
                    )
                elif idle:
                    chosen = idle[0]

                if chosen is None and has_spawn_capacity:
                    saved_name = sub_wf.checkpoint.checker_name if not existing else None
                    chosen = await sub_wf.agent_scheduler.create_agent(
                        agent_class=CheckerAgent,
                        workgroup=group,
                        workflow=sub_wf,
                        workspace_id="",
                        is_entry_agent=False,
                        saved_agent_name=saved_name,
                        preferred_exclude_family=prefer_exclude_family,
                    )
                    if sub_wf.checkpoint.checker_name is None:
                        sub_wf.checkpoint.checker_name = chosen.agent_name

                if chosen is None and idle:
                    candidate = idle[0]
                    if (
                        prefer_exclude_family is not None
                        and agent_model_family(candidate) == prefer_exclude_family
                        and has_alt_family
                    ):
                        await group.discard_member(candidate)
                        saved_name = (
                            sub_wf.checkpoint.checker_name
                            if not group.members_of_role(CheckerAgent)
                            else None
                        )
                        chosen = await sub_wf.agent_scheduler.create_agent(
                            agent_class=CheckerAgent,
                            workgroup=group,
                            workflow=sub_wf,
                            workspace_id="",
                            is_entry_agent=False,
                            saved_agent_name=saved_name,
                            preferred_exclude_family=prefer_exclude_family,
                        )
                        if sub_wf.checkpoint.checker_name is None:
                            sub_wf.checkpoint.checker_name = chosen.agent_name
                    else:
                        chosen = candidate

                if chosen is not None:
                    self.busy_checkers.add(chosen)
                    return chosen

                await self.pool_condition.wait()

    async def release_checker_member(self, checker: CheckerAgent) -> None:
        """Release `checker` back to the idle pool and wake queued callers."""
        async with self.pool_condition:
            self.busy_checkers.discard(checker)
            self.pool_condition.notify_all()

    async def run_distinct_checker_turn[VerdictT](
        self,
        sub_wf: SidecarCheckerWorkflow,
        *,
        prefer_exclude_family: str | None,
        invoke: Callable[[CheckerAgent], Any],
        node_ids: Sequence[str] = (),
    ) -> tuple[CheckerAgent, VerdictT]:
        """Acquire a blind `CheckerAgent` (preferring cross-family), attribute usage, and run `invoke`."""
        transient_failures = 0
        while True:
            checker = await self.acquire_checker_member(
                sub_wf,
                prefer_exclude_family=prefer_exclude_family,
            )
            usage_before = member_usage_snapshot(sub_wf, checker)
            try:
                verdict = await invoke(checker)
                return checker, verdict
            except AgentTransientTurnError as transient_err:
                transient_failures += 1
                sub_wf.save_checkpoint()
                if transient_failures >= self.parent.config.max_attempts:
                    raise
                logger.warning(
                    "Checker audit hit transient error ({}/{}); retrying in 15s: {}",
                    transient_failures,
                    self.parent.config.max_attempts,
                    transient_err,
                )
                await asyncio.sleep(15.0)
            except AgentQuotaExhaustedError as quota_err:
                self.propagate_exhausted_model(quota_err)
                if not await sub_wf.failover_exhausted_agent(
                    quota_err,
                    required_roles=(CheckerAgent,),
                ):
                    raise
            finally:
                self.attribute_checker_delta(sub_wf, checker, usage_before, node_ids)
                await self.release_checker_member(checker)

    def propagate_exhausted_model(self, error: AgentQuotaExhaustedError) -> None:
        """Mirror depleted `(harness, model)` keys onto `parent.agent_scheduler` for unified tracking."""
        if error.agent is not None:
            cfg = error.agent.agent_runtime.agent_config
            self.parent.agent_scheduler.exhausted_models.add(
                (canonical_harness_name(cfg.harness), cfg.model)
            )

    def attribute_checker_delta(
        self,
        sub_wf: SidecarCheckerWorkflow,
        checker: CheckerAgent,
        usage_before: TokenUsage,
        node_ids: Sequence[str],
    ) -> None:
        """Fold `checker`'s exact per-member turn delta across `node_ids` in `parent.by_node_usage`."""
        clean_ids = tuple(dict.fromkeys(nid for nid in node_ids if nid))
        if not clean_ids or self.parent.storage_abandoned:
            return
        with suppress(OSError, ValueError):
            delta = member_usage_snapshot(sub_wf, checker).subtract(usage_before)
            if delta.total_tokens <= 0 and delta.cost_usd <= 0.0:
                return
            self.parent.ensure_node_usage_loaded()
            for nid, share in zip(clean_ids, delta.split(len(clean_ids)), strict=True):
                self.parent.by_node_usage[nid] = self.parent.by_node_usage.get(
                    nid, TokenUsage()
                ).add(share)
            self.parent.refresh_from_subworkflow_usage()

    def record_publication_review_telemetry(
        self,
        sub_wf: SidecarCheckerWorkflow,
        *,
        checker: CheckerAgent,
        specs: Sequence[PublicationCandidateSpec],
        results_by_id: dict[str, dict[str, Any]],
        elapsed_seconds: float,
    ) -> None:
        """Record factual blind-review durations under `sidecar-checker/runtime/` for causal Watchdog audits."""
        promotable_specs = [
            spec for spec in specs if not spec.is_baseline and (spec.publish or spec.is_finish)
        ]
        if not promotable_specs:
            return
        approved_ids = [
            spec.item_id
            for spec in promotable_specs
            if (results_by_id.get(spec.item_id) or {}).get("approved")
        ]
        rejected_ids = [
            spec.item_id
            for spec in promotable_specs
            if not (results_by_id.get(spec.item_id) or {}).get("approved")
        ]
        logger.info(
            "Checker {} audited {} in {:.1f}s (approved={}, rejected={}).",
            checker.get_full_name(),
            [spec.item_id for spec in promotable_specs],
            elapsed_seconds,
            approved_ids,
            rejected_ids,
        )
        telemetry_path = (
            sub_wf.session_directory / WorkflowConfig.RUNTIME_DIR_NAME / REVIEW_DURATIONS_FILENAME
        )
        record = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "checker": checker.get_full_name(),
            "node_ids": [spec.item_id for spec in promotable_specs],
            "approved_ids": approved_ids,
            "rejected_ids": rejected_ids,
            "elapsed_seconds": round(max(0.0, elapsed_seconds), 2),
            "transcript_paths": [str(p) for p in checker.agent_runtime.conversation_files()],
        }
        with suppress(OSError):
            telemetry_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with telemetry_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def resolve_parent_prompts(self) -> tuple[Path, ...]:
        """Return active parent/overlay prompt directories for `checker/` overrides."""
        if self.parent_prompts_getter is not None:
            return tuple(Path(p).resolve() for p in self.parent_prompts_getter())
        return tuple(Path(p).resolve() for p in self.parent.prompts_dirs)


def build_checker_sidecar_submission(
    parent: TaskPoolWorkflow,
    revision: TaskRevision,
) -> TaskSubmission:
    """Derive a budget-neutral `TaskSubmission` for `SidecarCheckerWorkflow` from `revision`."""
    parent_sub = revision.task_submission
    effective_parent_roles = parent.effective_team_roles(parent_sub.agent_team.roles)
    raw_checker_allocs = list(effective_parent_roles.get("Checker", ()))
    if not any(alloc.quota != 0 for alloc in raw_checker_allocs):
        fallback_kwargs: dict[str, object] = {"quota": 1}
        if parent.config.harness in ("pi", "codex", "claude", "agy", "antigravity"):
            fallback_kwargs["harness"] = parent.config.harness
        if parent.config.entry_model:
            fallback_kwargs["model"] = parent.config.entry_model
        if parent.config.entry_effort is not None:
            fallback_kwargs["effort"] = parent.config.entry_effort
        raw_checker_allocs = [AgentAllocation.model_validate(fallback_kwargs), *raw_checker_allocs]

    sidecar_team = parent_sub.agent_team.model_copy(
        update={
            "roles": {
                CheckerAgent.role_name: raw_checker_allocs,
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


def member_usage_snapshot(sub_wf: SidecarCheckerWorkflow, checker: CheckerAgent) -> TokenUsage:
    """Read O(1) cumulative `TokenUsage` for `checker` so concurrent turns never cross-attribute."""
    short_harness = normalize_short_harness(checker.agent_runtime.harness_name)
    member = collect_single_member_usage(
        sub_wf.session_directory,
        workgroup=checker.workgroup.workgroup_name,
        agent=checker.agent_name,
        harness=short_harness,
        role_names=sub_wf.agent_roles.keys(),
    )
    return member.usage if member is not None else TokenUsage()


def has_alternative_checker_family(
    sub_wf: SidecarCheckerWorkflow,
    exclude_family: str,
) -> bool:
    """Return True when `Checker` allocations include a healthy model outside `exclude_family`."""
    revision = sub_wf.task.current_task
    if revision is None:
        return False
    allocs = sub_wf.effective_team_roles(revision.task_submission.agent_team.roles).get(
        CheckerAgent.role_name,
        (),
    )
    for alloc in allocs:
        if alloc.quota == 0:
            continue
        harness = canonical_harness_name(alloc.harness or sub_wf.config.harness_or_default)
        if sub_wf.agent_scheduler.is_pair_exhausted(harness, alloc.model):
            continue
        fam = infer_model_family(harness, alloc.model)
        if fam is not None and fam != exclude_family:
            return True
    return False


def agent_model_family(agent: BaseAgent | None) -> str | None:
    """Return the inferred vendor/model family of `agent`, or `None`."""
    if agent is None:
        return None
    cfg = agent.agent_runtime.agent_config
    return infer_model_family(canonical_harness_name(cfg.harness), cfg.model)

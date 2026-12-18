# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Attached standby host and standalone audit loop for `SidecarCheckerWorkflow`."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.session_monitor import summarize_session_agent_conversations
from forersi.workflow_runtimes.task import Task, TaskRevision
from forersi.workflow_runtimes.workspace_provisioning import (
    provision_workspace_checkout,
    remove_provisioned_workspace,
)

from ..agents.checker import (
    CheckerAgent,
    PublicationCandidateSpec,
)

if TYPE_CHECKING:
    from ..workflow import SidecarCheckerWorkflow

__all__ = [
    "provision_verification_workspace",
    "run_checker_subflow",
]


async def run_checker_subflow(workflow: SidecarCheckerWorkflow, workspace_id: str) -> None:
    """Host resident companion reviews when attached, or audit `--reference` nodes standalone."""
    if workflow.attached_parent is not None:
        workflow.attached_ready.set()
        await workflow.wait_for_first_signal(
            workflow.attached_close_event.wait(),
            workflow.stop_requested.wait(),
        )
        return

    revision = workflow.task.current_task
    if revision is None:
        return

    target_dir = workflow.resolve_target_session_dir()
    if (
        target_dir == workflow.session_directory.resolve()
        or not (target_dir / "explorations" / "lineage.sqlite3").is_file()
    ):
        workflow.report_outcome = "Attach a target session via `--reference <session>` to run standalone `sidecar-checker` audits."
        return

    workflow.checkpoint.target_session = str(target_dir)
    target_pool = ExplorationPool(target_dir, read_only=True)
    target_task = Task(target_dir, auto_start_clock=False)
    target_revision = target_task.current_task or revision
    conv_records = summarize_session_agent_conversations(target_dir)
    mapped_convs: dict[str, tuple[str, tuple[Path, ...]]] = {}
    for entry in conv_records:
        if not isinstance(entry, dict) or not entry.get("member"):
            continue
        raw_paths = entry.get("all_transcript_paths")
        paths = (
            tuple(Path(p) for p in raw_paths if isinstance(p, str))
            if isinstance(raw_paths, (list, tuple))
            else ()
        )
        mapped_convs[str(entry["member"])] = (str(entry.get("state") or "saved"), paths)

    candidates = [
        item
        for item in target_pool.list()
        if item.exploration_id
        and item.exploration_id != BASELINE_ID
        and item.status in ("mature", "pending_confirmation")
    ]
    if not candidates:
        candidates = [item for item in target_pool.list() if item.exploration_id == BASELINE_ID]
    if not candidates:
        workflow.report_outcome = (
            f"Target session `{target_dir.name}` has no candidate nodes to verify."
        )
        return

    if workflow.exploration_pool.is_empty():
        workflow.exploration_pool.add(
            ExplorationItem(
                exploration_id=BASELINE_ID,
                name=f"Target session `{target_dir.name}` audit baseline",
                description=f"Read-only verification baseline for `{target_dir}`.",
                status="mature",
                parent_exploration_ids=[],
                analysis_summary=f"Auditing {len(candidates)} node(s) in `{target_dir.name}`.",
            ),
            task_revision_number=revision.revision_number,
        )

    completed_by_source = {
        item.reused_from: item.status
        for item in workflow.exploration_pool.list()
        if item.task_revision_number == revision.revision_number and item.reused_from
    }
    approved_count = 0
    rejected_count = 0
    for cand in candidates:
        if workflow.shutting_down or workflow.task.should_stop:
            break
        assert cand.exploration_id is not None
        source_tag = f"{target_dir.name} #{cand.exploration_id}"
        if source_tag in completed_by_source:
            if completed_by_source[source_tag] == "mature":
                approved_count += 1
            else:
                rejected_count += 1
            continue
        spec = PublicationCandidateSpec(
            item_id=cand.exploration_id,
            publish=True,
            is_finish=False,
            is_baseline=cand.exploration_id == BASELINE_ID,
            conclusion=cand.analysis_summary or cand.description,
        )

        pending_feedback = workflow.checkpoint.pending_feedback
        if pending_feedback is not None:
            workflow.checkpoint.pending_feedback = None
            workflow.save_checkpoint()

        async def run_isolated_standalone_attempt(
            active_checker: CheckerAgent,
            *,
            bound_cand: ExplorationItem = cand,
            bound_spec: PublicationCandidateSpec = spec,
            bound_feedback: str | None = pending_feedback,
        ):
            verify_dir = (
                await provision_verification_workspace(workflow, bound_cand)
                if bound_cand.exploration_id != BASELINE_ID
                else None
            )
            try:
                assert isinstance(target_revision, TaskRevision)
                return await active_checker.audit_publication_batch(
                    target_session_dir=target_dir,
                    target_pool=target_pool,
                    revision=target_revision,
                    specs=(bound_spec,),
                    verification_workspaces=(
                        {bound_spec.item_id: verify_dir} if verify_dir is not None else None
                    ),
                    conversation_records=mapped_convs,
                    enforce_workspace_fingerprint=False,
                    operator_feedback=bound_feedback,
                )
            finally:
                if verify_dir is not None:
                    await asyncio.to_thread(remove_provisioned_workspace, verify_dir)

        try:
            checker, submission = await workflow.run_resilient_checker_turn(
                workspace_id,
                run_isolated_standalone_attempt,
                retry_delay_seconds=15.0,
            )
        except BaseException:
            if pending_feedback:
                existing = workflow.checkpoint.pending_feedback
                workflow.checkpoint.pending_feedback = (
                    f"{pending_feedback}\n\n{existing}" if existing else pending_feedback
                )
                workflow.save_checkpoint()
            raise
        verdict = submission.verdicts[0]
        checker_model, _ = checker.agent_runtime.model_selection()
        if verdict.approved:
            approved_count += 1
        else:
            rejected_count += 1
        record_standalone_audit_item(
            workflow,
            revision_number=revision.revision_number,
            source_tag=source_tag,
            candidate=cand,
            approved=verdict.approved,
            summary=verdict.reason,
            checker_name=checker.agent_name,
            checker_model=checker_model,
        )

    workflow.report_outcome = (
        f"Standalone verification of `{target_dir.name}` completed: "
        f"{approved_count} verified clean, {rejected_count} flagged for rework."
    )


async def provision_verification_workspace(
    workflow: SidecarCheckerWorkflow,
    candidate: ExplorationItem,
) -> Path | None:
    """Clone `candidate.code_workspace_path` into `<sidecar>/workspaces/<n>-verify-node-<id>/`."""
    if not candidate.code_workspace_path:
        return None
    source_workspace = Path(candidate.code_workspace_path).expanduser()
    if not source_workspace.is_dir() or source_workspace.is_symlink():
        return None
    workflow.checkpoint.verification_count += 1
    verification_index = workflow.checkpoint.verification_count
    candidate_id = candidate.exploration_id or "node"
    destination_workspace = (
        workflow.workspaces_directory / f"{verification_index}-verify-node-{candidate_id}"
    ).resolve()
    if destination_workspace.exists():
        await asyncio.to_thread(remove_provisioned_workspace, destination_workspace)
    provisioned = await asyncio.to_thread(
        provision_workspace_checkout, source_workspace.resolve(), destination_workspace
    )
    if not provisioned:
        await asyncio.to_thread(remove_provisioned_workspace, destination_workspace)
        return None
    return destination_workspace


def record_standalone_audit_item(
    workflow: SidecarCheckerWorkflow,
    *,
    revision_number: int,
    source_tag: str,
    candidate: ExplorationItem,
    approved: bool,
    summary: str,
    checker_name: str,
    checker_model: str | None,
) -> str:
    """Record one standalone verification verdict in `SidecarCheckerWorkflow.exploration_pool`."""
    pool = workflow.exploration_pool
    audit_id = pool.add(
        ExplorationItem(
            exploration_id=None,
            name=f"Audit target #{candidate.exploration_id}: {candidate.name}",
            description=candidate.description,
            status="mature" if approved else "retired",
            parent_exploration_ids=[BASELINE_ID],
            analysis_summary=summary,
            checker_name=checker_name,
            checker_model=checker_model,
            reused_from=source_tag,
        ),
        task_revision_number=revision_number,
    )
    pool.append_record(
        audit_id,
        f"## Verification Verdict (`approved={approved}`)\n\n{summary}",
    )
    workflow.save_checkpoint()
    workflow.request_report_refresh()
    return audit_id

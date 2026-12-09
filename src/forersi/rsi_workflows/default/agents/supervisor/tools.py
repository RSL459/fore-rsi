# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Transactional MCP tools for `SupervisorAgent` (baseline registration, candidate save, turn commit).

`Supervisor` operates as the unified Layer-2 workflow architect and inner-session lead: workflow
authoring, primary `transcript.jsonl` / source / artifact reads, and inner-session lifecycle
commands (`forersi run --detach`, `forersi stop`, `forersi resume --detach --workflow <dir>`, and
`runtime/.workflow-switch`) execute directly via native file and Bash tools, while these MCP tools
handle transactional `ExplorationPool` registration, preflight-verified revision archival, and
turn state transitions.
"""

import inspect
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import ValidationError

from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.experiment_report import (
    ExperimentMetricResult,
    MetricTarget,
)
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationSubmission,
)
from forersi.workflow_runtimes.loader import BUILTIN_WORKFLOWS, load_workflow_class
from forersi.workflow_runtimes.types import RequiredText

from ...archival import (
    archive_candidate_snapshot,
    archive_workflow_revision,
    copy_workflow_tree,
    materialize_starter_workflow,
    require_candidate_item,
    resolve_parent_workspace_path,
)
from ...checkpoint import RsiSwitchMode
from ...preflight import preflight_workflow_directory

if TYPE_CHECKING:
    from .agent import SupervisorAgent

__all__ = [
    "SupervisionAction",
    "SupervisionTurnDecision",
    "register_baseline_workflow",
    "save_workflow_candidate",
    "submit_supervision_turn",
]

type SupervisionAction = Literal[
    "observe",
    "retire_candidate",
    "promote_candidate",
    "finish",
]


@dataclass(frozen=True, slots=True)
class SupervisionTurnDecision:
    """Validated turn decision submitted by `Supervisor` via `submit_supervision_turn`."""

    action: SupervisionAction
    report_path: Path
    next_check_after_seconds: int = 600
    wake_after_inner_events: int = 1
    active_inner_session: str | None = None
    observing_candidate_id: str | None = None
    candidate_id: str | None = None
    analysis_summary: str | None = None
    experiment_summary: str | None = None
    measurements: tuple[ExperimentMetricResult, ...] = ()
    confirmed_stop_condition: str | None = None


async def register_baseline_workflow(
    workflow_dir: RequiredText,
    name: RequiredText,
    description: RequiredText,
    profile_markdown: RequiredText,
    target_inner_session: str | None = None,
    target_metrics: list[MetricTarget] | None = None,
    measurements: list[ExperimentMetricResult] | None = None,
    *,
    supervisor: "SupervisorAgent",
) -> dict[str, object]:
    """Snapshot an existing starting workflow as `#0` (`mature`), archive `rev-1`, and write `shared/workflow_profile.md`.

    Use this tool when an initial workflow already exists (`workflow_dir` as an existing directory
    path, `'inference'`, `'default'`, or `'rsi-default'`). When NO initial workflow exists yet (cold
    start from scratch), skip `register_baseline_workflow`, author the initial workflow directory
    under `workspaces/`, and call `save_workflow_candidate(parent_exploration_ids=[], ...)` to
    register `#0` (`v1`) directly. Keep `name <= 28` display cells.
    """
    workflow = supervisor.workflow
    revision = workflow.task.current_task
    if revision is None:
        raise ToolError("Cannot register baseline `#0` before a task revision is active.")
    if not workflow.exploration_pool.is_empty():
        base_item = workflow.exploration_pool.get(BASELINE_ID)
        raise ToolError(
            f"Baseline #0 is already registered at {base_item.code_workspace_path}. "
            "Create or update `#1..#N` via `save_workflow_candidate`."
        )

    try:
        submission = ExplorationSubmission(
            name=name,
            description=description,
            parent_exploration_ids=[],
            target_metrics=list(target_metrics or ()),
        )
    except ValidationError as error:
        raise ToolError(f"Invalid baseline metadata: {error}") from error

    source_spec = workflow_dir.strip()
    if source_spec == "cold_start":
        raise ToolError(
            "When no starting workflow exists (`cold_start`), do not register a dummy `#0`; author "
            "the initial workflow directory and call `save_workflow_candidate(parent_exploration_ids=[], ...)`."
        )
    source_dir: Path | None = None
    if source_spec == "default" and not Path(source_spec).exists():
        source_dir = None
    elif source_spec in BUILTIN_WORKFLOWS and not Path(source_spec).exists():
        source_dir = Path(inspect.getfile(load_workflow_class(source_spec))).resolve().parent
    else:
        candidate_src = Path(source_spec).expanduser()
        if not candidate_src.is_absolute():
            in_session = (workflow.session_directory / candidate_src).resolve()
            candidate_src = in_session if in_session.exists() else candidate_src.resolve()
        else:
            candidate_src = candidate_src.resolve()
        if not candidate_src.is_dir():
            raise ToolError(
                f"Baseline workflow directory does not exist: {candidate_src} "
                "(pass an existing directory path, 'inference', 'default', or 'rsi-default', or use "
                "`save_workflow_candidate(parent_exploration_ids=[], ...)` for cold-start creation)."
            )
        source_dir = candidate_src

    if target_inner_session and target_inner_session.strip():
        workflow.bind_active_inner_session(target_inner_session.strip())
        workflow.record_candidate_inner_session(
            BASELINE_ID,
            target_inner_session.strip(),
            register_managed=True,
        )
    for ref in workflow.reference_sessions:
        workflow.record_candidate_inner_session(BASELINE_ID, ref.name)

    cfg = supervisor.agent_runtime.agent_config
    valid_conditions = list(
        dict.fromkeys(m.condition for m in (measurements or ()) if m.status == "valid")
    )
    item = ExplorationItem(
        **submission.model_dump(),
        status="mature",
        experiment_result="succeeded",
        experiment_summary=f"Baseline workflow snapshot ({source_spec}).",
        analysis_summary="Registered starting workflow baseline #0 and high-level workflow profile.",
        measurements=list(measurements or ()),
        adopted_conditions=valid_conditions,
        workgroup_name=supervisor.workgroup.workgroup_name,
        explorer_name=supervisor.agent_name,
        explorer_model=cfg.model,
        checker_name=supervisor.agent_name,
        checker_model=cfg.model,
        workflow_source=source_spec,
    )
    workflow.workspaces_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    assigned_id = workflow.exploration_pool.add(
        item,
        task_revision_number=revision.revision_number,
        record_entry=(
            f"# Baseline #0 — {submission.name}\n\n"
            f"- Source spec: `{source_spec}`\n\n{submission.description}\n"
        ),
        workspace_root=workflow.workspaces_directory,
    )
    assert item.code_workspace_path is not None
    snapshot_dir = Path(item.code_workspace_path).resolve()
    if source_dir is not None:
        copy_workflow_tree(source_dir, snapshot_dir)
    else:
        materialize_starter_workflow(snapshot_dir, workflow_slug="custom-default")

    preflight = await preflight_workflow_directory(
        str(snapshot_dir),
        replay_session_path=workflow.checkpoint.active_inner_session,
        caller=supervisor,
    )
    if not preflight.get("ok"):
        issues = format_preflight_issues(preflight)
        raise ToolError(f"Baseline workflow at {snapshot_dir} failed preflight: {issues}")

    item_dir = workflow.exploration_pool.item_directory(assigned_id, item.name)
    archive_info = archive_workflow_revision(
        item_dir,
        snapshot_dir,
        parent_dir=snapshot_dir,
        reason="baseline_snapshot",
    )
    workflow.checkpoint.cold_start_baseline = False
    workflow.shared_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(workflow.profile_path, profile_markdown.rstrip("\n") + "\n")
    workflow.save_checkpoint()
    return {
        "exploration_id": assigned_id,
        "workspace_path": str(snapshot_dir),
        "profile_path": str(workflow.profile_path),
        "archive": archive_info,
        "preflight": preflight,
    }


async def save_workflow_candidate(
    summary: RequiredText,
    forward_deduction: RequiredText,
    code_workspace_path: str | None = None,
    candidate_id: str | None = None,
    name: str | None = None,
    description: str | None = None,
    parent_exploration_ids: list[str] | None = None,
    record_markdown: str | None = None,
    recommended_switch_tier: RsiSwitchMode = "hot_switch",
    target_metrics: list[MetricTarget] | None = None,
    updated_profile_markdown: str | None = None,
    *,
    supervisor: "SupervisorAgent",
) -> dict[str, object]:
    """Preflight, register or update, and archive a candidate workflow directory (`archive/rev-<k>/`).

    Supports three clean flows:
    1. Cold-start initial workflow (`ExplorationPool` is empty): pass `code_workspace_path`, `name`,
       `description`, `parent_exploration_ids=[]`, and `updated_profile_markdown` to register `#0`
       (`status='exploring'`) ready for live trial and independent `Checker` promotion.
    2. New candidate workflow (`#1..#N`): pass `code_workspace_path`, `name`, `description`, and
       `parent_exploration_ids=['0']` (or existing parent IDs); runs `<3s` preflight before
       allocating an ID, copies into canonical `workspaces/<id>-<slug>/`, and snapshots `archive/rev-1/`
       + `workspace.patch`.
    3. In-place candidate revision (`candidate_id='<id>'`): after editing `workspaces/<id>-<slug>/`
       during inner testing or `Checker` rework, validates preflight and snapshots `archive/rev-<k>/`
       + `rev-<k>.from-rev-<k-1>.patch` while preserving earlier `rev-1..rev-<k-1>` directories intact.
    """
    workflow = supervisor.workflow
    revision = workflow.task.current_task
    if revision is None:
        raise ToolError("Cannot save a workflow candidate before a task revision is active.")

    clean_cid = candidate_id.strip() if candidate_id and candidate_id.strip() else None
    clean_profile = (
        updated_profile_markdown.strip()
        if updated_profile_markdown and updated_profile_markdown.strip()
        else None
    )

    if clean_cid is not None:
        item = require_candidate_item(workflow, clean_cid)
        if item.status in ("mature", "retired"):
            raise ToolError(
                f"Candidate #{clean_cid} is already settled (`status={item.status!r}`); branch a "
                f"new child candidate with `parent_exploration_ids=[{clean_cid!r}]` instead of "
                "mutating a settled workflow."
            )
        if not item.code_workspace_path:
            raise ToolError(f"Candidate #{clean_cid} has no workspace path recorded.")
        canonical_ws = Path(item.code_workspace_path).resolve()
        source_ws = (
            resolve_candidate_workspace_dir(workflow, code_workspace_path)
            if code_workspace_path and code_workspace_path.strip()
            else canonical_ws
        )
        if not source_ws.is_dir():
            raise ToolError(f"Candidate workflow directory does not exist: {source_ws}")

        base_dir = workflow.baseline_workspace_path() if clean_cid != BASELINE_ID else None
        preflight = await preflight_workflow_directory(
            str(source_ws),
            baseline_dir=str(base_dir) if base_dir is not None else None,
            replay_session_path=workflow.checkpoint.active_inner_session,
            caller=supervisor,
        )
        if not preflight.get("ok"):
            issues = format_preflight_issues(preflight)
            raise ToolError(f"Candidate #{clean_cid} failed deterministic preflight: {issues}")

        if source_ws != canonical_ws:
            copy_workflow_tree(source_ws, canonical_ws)
            remove_staging_dir_if_owned(workflow.workspaces_directory, source_ws, canonical_ws)

        archive_info = archive_candidate_snapshot(workflow, item, reason="candidate_saved")
        raw_rev = archive_info.get("revision")
        rev_num = raw_rev if isinstance(raw_rev, int) else 1
        entry_parts = [
            (
                f"\n## Revision {rev_num} ({recommended_switch_tier})\n\n"
                f"- Summary: {summary.strip()}\n"
                f"- Forward deduction: {forward_deduction.strip()}\n"
            )
        ]
        if record_markdown and record_markdown.strip():
            entry_parts.append(f"\n{record_markdown.strip()}\n")
        workflow.exploration_pool.update(
            clean_cid,
            record_entry="".join(entry_parts),
        )
        if clean_profile is not None:
            workflow.shared_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            write_private_text(workflow.profile_path, clean_profile + "\n")
        supervisor.active_candidate_id = clean_cid
        workflow.save_checkpoint()
        return {
            "candidate_id": clean_cid,
            "workspace_path": str(canonical_ws),
            "revision": rev_num,
            "recommended_switch_tier": recommended_switch_tier,
            "compatible_switch_tiers": preflight.get("compatible_switch_tiers", []),
            "archive": archive_info,
            "preflight": preflight,
        }

    if not code_workspace_path or not code_workspace_path.strip():
        raise ToolError(
            "`code_workspace_path` is required when creating a new workflow candidate."
        )
    if not name or not name.strip() or not description or not description.strip():
        raise ToolError("`name` and `description` are required when creating a new candidate.")

    raw_parents = [p.strip() for p in (parent_exploration_ids or ()) if p and p.strip()]
    is_cold_start = workflow.exploration_pool.is_empty()
    if is_cold_start:
        if raw_parents:
            raise ToolError(
                "ExplorationPool is currently empty (cold-start mode): pass "
                "`parent_exploration_ids=[]` to create `#0` (`v1`), or call "
                "`register_baseline_workflow` first when an initial workflow already exists."
            )
        if clean_profile is None and not workflow.profile_path.is_file():
            raise ToolError(
                "Cold-start `#0` creation requires `updated_profile_markdown` so "
                "`shared/workflow_profile.md` is initialized alongside `#0`."
            )
        parent_ids: list[str] = []
    else:
        parent_ids = list(dict.fromkeys(raw_parents or [BASELINE_ID]))
        for pid in parent_ids:
            require_candidate_item(workflow, pid)

    try:
        submission = ExplorationSubmission(
            name=name.strip(),
            description=description.strip(),
            parent_exploration_ids=parent_ids,
            target_metrics=list(target_metrics or ()),
        )
    except ValidationError as error:
        raise ToolError(f"Invalid candidate metadata: {error}") from error

    source_ws = resolve_candidate_workspace_dir(workflow, code_workspace_path)
    if not source_ws.is_dir():
        raise ToolError(f"Candidate workflow directory does not exist: {source_ws}")

    base_dir = workflow.baseline_workspace_path() if not is_cold_start else None
    preflight = await preflight_workflow_directory(
        str(source_ws),
        baseline_dir=str(base_dir) if base_dir is not None else None,
        replay_session_path=workflow.checkpoint.active_inner_session,
        caller=supervisor,
    )
    if not preflight.get("ok"):
        issues = format_preflight_issues(preflight)
        raise ToolError(f"Candidate workflow at {source_ws} failed deterministic preflight: {issues}")

    cfg = supervisor.agent_runtime.agent_config
    item = ExplorationItem(
        **submission.model_dump(),
        status="exploring",
        workgroup_name=supervisor.workgroup.workgroup_name,
        explorer_name=supervisor.agent_name,
        explorer_model=cfg.model,
        workflow_source=workflow.active_workflow_source(),
    )
    workflow.workspaces_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    header_body = (
        record_markdown.strip()
        if record_markdown and record_markdown.strip()
        else f"# Candidate — {submission.name}\n\n{submission.description}"
    )
    initial_record = (
        f"{header_body}\n\n"
        f"## Revision 1 ({recommended_switch_tier})\n\n"
        f"- Summary: {summary.strip()}\n"
        f"- Forward deduction: {forward_deduction.strip()}\n"
    )
    assigned_id = workflow.exploration_pool.add(
        item,
        task_revision_number=revision.revision_number,
        record_entry=initial_record,
        workspace_root=workflow.workspaces_directory,
    )
    assert item.code_workspace_path is not None
    canonical_ws = Path(item.code_workspace_path).resolve()
    if source_ws != canonical_ws:
        copy_workflow_tree(source_ws, canonical_ws)
        remove_staging_dir_if_owned(workflow.workspaces_directory, source_ws, canonical_ws)

    item_dir = workflow.exploration_pool.item_directory(assigned_id, item.name)
    parent_ws = resolve_parent_workspace_path(workflow, item)
    archive_info = archive_workflow_revision(
        item_dir,
        canonical_ws,
        parent_dir=parent_ws,
        reason="candidate_created",
    )
    if is_cold_start and assigned_id == BASELINE_ID:
        workflow.checkpoint.cold_start_baseline = True
    if clean_profile is not None:
        workflow.shared_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(workflow.profile_path, clean_profile + "\n")
    supervisor.active_candidate_id = assigned_id
    workflow.save_checkpoint()
    raw_new_rev = archive_info.get("revision")
    return {
        "candidate_id": assigned_id,
        "workspace_path": str(canonical_ws),
        "revision": raw_new_rev if isinstance(raw_new_rev, int) else 1,
        "recommended_switch_tier": recommended_switch_tier,
        "compatible_switch_tiers": preflight.get("compatible_switch_tiers", []),
        "archive": archive_info,
        "preflight": preflight,
    }


async def submit_supervision_turn(
    report_path: RequiredText,
    action: SupervisionAction,
    next_check_after_seconds: int = 600,
    wake_after_inner_events: int = 1,
    active_inner_session: str | None = None,
    observing_candidate_id: str | None = None,
    candidate_id: str | None = None,
    analysis_summary: str | None = None,
    experiment_summary: str | None = None,
    measurements: list[ExperimentMetricResult] | None = None,
    confirmed_stop_condition: str | None = None,
    *,
    supervisor: "SupervisorAgent",
) -> dict[str, object]:
    """Publish this turn's Markdown supervision report and commit the next supervision decision.

    First complete any candidate saves (`save_workflow_candidate`) and inner lifecycle shell
    operations (`forersi` CLI / `runtime/.workflow-switch`), write your supervision report to
    `review_path` (`report_path`), pass `active_inner_session` (and `observing_candidate_id` when
    a candidate workflow directory is running on that inner session), and choose `action`:
    - `'observe'`: continue zero-LLM reactive monitoring (`next_check_after_seconds >= 10`), waking
      immediately on inner-session anomalies, lifecycle events, or scheduled windows.
    - `'retire_candidate'`: retire `candidate_id` (`status='retired'`, archiving prior code and
      unified diff before reclaiming its workspace) when falsified or superseded.
    - `'promote_candidate'`: submit `candidate_id` for independent `Checker` audit to promote it to
      `'mature'` after verifying post-switch inner `workflow_cohorts`, raw trajectories/artifacts,
      and symmetric paths.
    - `'finish'`: request independent `Checker` audit to conclude the RSI workflow session once at
      least one authored or refined workflow directory has been promoted to `'mature'`.
    """
    supervisor.require_tool_submission(submit_supervision_turn.__name__)
    workflow = supervisor.workflow
    if workflow.exploration_pool.is_empty():
        raise ToolError(
            "Before ending bootstrap, either snapshot an existing starting workflow via "
            "`register_baseline_workflow` or author and save a cold-start `#0` workflow via "
            "`save_workflow_candidate(parent_exploration_ids=[], ...)`."
        )
    if isinstance(next_check_after_seconds, bool) or next_check_after_seconds < 10:
        raise ToolError("`next_check_after_seconds` must be an integer >= 10 seconds.")
    if isinstance(wake_after_inner_events, bool) or wake_after_inner_events < 1:
        raise ToolError("`wake_after_inner_events` must be an integer >= 1.")

    clean_inner = (
        active_inner_session.strip()
        if active_inner_session and active_inner_session.strip()
        else workflow.checkpoint.active_inner_session
    )
    clean_obs = (
        observing_candidate_id.strip()
        if observing_candidate_id and observing_candidate_id.strip()
        else None
    )
    clean_cid = candidate_id.strip() if candidate_id and candidate_id.strip() else None

    if clean_obs is not None:
        obs_item = require_candidate_item(workflow, clean_obs)
        if obs_item.status == "retired":
            raise ToolError(
                f"Candidate #{clean_obs} is `retired` and cannot be observed; branch a new "
                "candidate via `save_workflow_candidate`."
            )
        if obs_item.status in ("exploring", "experimenting") and obs_item.code_workspace_path:
            base_dir = workflow.baseline_workspace_path() if clean_obs != BASELINE_ID else None
            pf_obs = await preflight_workflow_directory(
                obs_item.code_workspace_path,
                baseline_dir=str(base_dir) if base_dir is not None else None,
                replay_session_path=clean_inner,
                caller=supervisor,
            )
            if not pf_obs.get("ok"):
                issues = format_preflight_issues(pf_obs)
                raise ToolError(
                    f"Cannot deploy or observe #{clean_obs}; preflight failed: {issues}"
                )
            archive_candidate_snapshot(workflow, obs_item, reason="inner_deployment")

    clean_stop = (
        confirmed_stop_condition.strip()
        if confirmed_stop_condition and confirmed_stop_condition.strip()
        else None
    )
    if clean_stop is not None:
        if action not in ("promote_candidate", "finish"):
            raise ToolError(
                "`confirmed_stop_condition` may only be set with `action='promote_candidate'` "
                "or `action='finish'`."
            )
        revision = workflow.task.current_task
        declared = (
            revision.task_submission.constraints.stop_conditions if revision is not None else ()
        )
        if clean_stop not in declared:
            raise ToolError(
                f"`confirmed_stop_condition` {clean_stop!r} does not match any declared "
                f"`constraints.stop_conditions`: {list(declared)}."
            )

    if action in ("retire_candidate", "promote_candidate"):
        if not clean_cid:
            raise ToolError(f"`{action}` requires `candidate_id`.")
        item = require_candidate_item(workflow, clean_cid)
        if item.status in ("mature", "retired"):
            raise ToolError(f"Candidate #{clean_cid} is already finalized ({item.status}).")
        if action == "retire_candidate" and clean_cid == BASELINE_ID:
            raise ToolError(
                "Cold-start baseline `#0` cannot be retired; refine `#0` in place via "
                "`save_workflow_candidate(candidate_id='0', ...)` or promote `#0` to `'mature'` "
                "and branch `#1` from `#0`."
            )
        if not analysis_summary or not analysis_summary.strip():
            raise ToolError(f"`{action}` requires a non-empty `analysis_summary`.")
        if action == "promote_candidate":
            if not item.code_workspace_path or not Path(item.code_workspace_path).is_dir():
                raise ToolError(f"Candidate #{clean_cid} has no workflow directory on disk.")
            base_dir = workflow.baseline_workspace_path() if clean_cid != BASELINE_ID else None
            pf = await preflight_workflow_directory(
                item.code_workspace_path,
                baseline_dir=str(base_dir) if base_dir is not None else None,
                replay_session_path=clean_inner,
                caller=supervisor,
            )
            if not pf.get("ok"):
                issues = format_preflight_issues(pf)
                raise ToolError(
                    f"Cannot promote #{clean_cid} to `mature`; preflight failed: {issues}"
                )

    elif action == "finish":
        pool_items = workflow.exploration_pool.list()
        verified_authored_mature = [
            it
            for it in pool_items
            if it.status == "mature"
            and (it.exploration_id != BASELINE_ID or workflow.checkpoint.cold_start_baseline)
        ]
        if not verified_authored_mature:
            raise ToolError(
                "Promote at least one authored or refined workflow directory to `mature` via "
                "`action='promote_candidate'` (audited by `Checker`) before calling `finish`."
            )

    try:
        published_path = supervisor.reports.publish(Path(report_path), supervisor.review_path)
    except (OSError, ValueError) as error:
        raise ToolError(str(error)) from error

    if clean_obs is not None:
        obs_item = require_candidate_item(workflow, clean_obs)
        sup_cfg = supervisor.agent_runtime.agent_config
        if clean_inner:
            workflow.record_candidate_inner_session(
                clean_obs,
                clean_inner,
                register_managed=True,
            )
        workflow.checkpoint.observing_candidate_id = (
            None if obs_item.status == "mature" else clean_obs
        )
        if obs_item.status == "exploring":
            workflow.exploration_pool.update(
                clean_obs,
                status="experimenting",
                experimenter_name=supervisor.agent_name,
                experimenter_model=sup_cfg.model,
                experiment_summary=f"Deployed onto inner session `{clean_inner or 'inner'}`.",
                record_entry=(
                    f"\n## Supervisor Inner Deployment\n\n"
                    f"Activated on inner session `{clean_inner or 'inner'}`.\n"
                ),
            )
    if action in ("retire_candidate", "promote_candidate") and clean_cid and clean_inner:
        workflow.record_candidate_inner_session(
            clean_cid,
            clean_inner,
            register_managed=True,
        )

    supervisor.last_decision = SupervisionTurnDecision(
        action=action,
        report_path=published_path,
        next_check_after_seconds=int(next_check_after_seconds),
        wake_after_inner_events=int(wake_after_inner_events),
        active_inner_session=clean_inner,
        observing_candidate_id=clean_obs,
        candidate_id=clean_cid,
        analysis_summary=analysis_summary.strip() if analysis_summary else None,
        experiment_summary=experiment_summary.strip() if experiment_summary else None,
        measurements=tuple(measurements or ()),
        confirmed_stop_condition=clean_stop,
    )
    return {
        "published_report": str(published_path),
        "action": action,
        "candidate_id": clean_cid,
    }


def format_preflight_issues(preflight: dict[str, object]) -> str:
    """Format `preflight['issues']` into a concise semicolon-joined error string."""
    raw_issues = preflight.get("issues")
    if isinstance(raw_issues, list):
        return "; ".join(str(x) for x in raw_issues)
    return "unknown preflight failure"


def resolve_candidate_workspace_dir(workflow: object, raw_path: str) -> Path:
    """Resolve `raw_path` relative to `<session>/`, `<session>/workspaces/`, or current cwd."""
    from ...workflow import DefaultRsiWorkflow

    candidate = Path(raw_path.strip()).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    if isinstance(workflow, DefaultRsiWorkflow):
        in_session = (workflow.session_directory / candidate).resolve()
        if in_session.exists():
            return in_session
        in_workspaces = (workflow.workspaces_directory / candidate).resolve()
        if in_workspaces.exists():
            return in_workspaces
    return candidate.resolve()


def remove_staging_dir_if_owned(
    workspaces_root: Path,
    source_ws: Path,
    canonical_ws: Path,
) -> None:
    """Clean up a temporary staging folder under `workspaces/` once copied to `canonical_ws`."""
    resolved_root = workspaces_root.resolve()
    if (
        source_ws != canonical_ws
        and source_ws.parent == resolved_root
        and not source_ws.is_symlink()
        and source_ws.is_dir()
    ):
        shutil.rmtree(source_ws, ignore_errors=True)

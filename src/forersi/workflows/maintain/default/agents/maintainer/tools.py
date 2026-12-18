# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Transactional worktree allocation and adaptive 3-stage turn schemas for `MaintainerAgent`."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.reporting import BASELINE_ID
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationSubmission,
)
from forersi.workflow_runtimes.hygiene import (
    check_workflow_hygiene,
    find_stray_build_artifacts,
)
from forersi.workflow_runtimes.session_monitor import filter_non_report_primary_paths
from forersi.workflow_runtimes.types import RequiredText
from forersi.workflow_runtimes.workspace_provisioning import (
    acquire_git_worktree_lock,
    provision_workspace_checkout,
    resolve_git_common_dir,
)

if TYPE_CHECKING:
    from ...workflow import ForersiMaintainWorkflow
    from .agent import MaintainerAgent

__all__ = [
    "MaintenanceAction",
    "MaintenanceMode",
    "MaintenanceScope",
    "MaintenanceTurnDecision",
    "ScopeAndDesignPlan",
    "WorktreeExecutionAndAudit",
    "commit_maintenance_turn",
    "create_maintenance_candidate",
    "resolve_active_maintainer_worktree",
    "validate_scope_and_design_plan",
    "validate_worktree_execution_and_audit",
]

SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")
REMOTE_PR_COMMAND_RE = re.compile(
    r"(?:^|[;&|]\s*|\s)(?:git\s+(?:\S+\s+)*push\b|gh\s+pr\s+(?:create|edit|merge|review|comment|close|reopen|ready)\b|gh\s+api\b[^\n]*\s(?:-X|--method)\s*(?:POST|PUT|PATCH|DELETE)\b)",
    re.IGNORECASE,
)

type MaintenanceMode = Literal["evolve", "audit", "review_pr"]
type MaintenanceScope = Literal["small_local", "major_structural"]
type MaintenanceAction = Literal[
    "continue_iteration",
    "retire_candidate",
    "promote_candidate",
    "finish",
]


class ScopeAndDesignPlan(BaseModel):
    """Stage-1 primary archaeology, canary sweep, scope classification, and 3-route blank-slate plan."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_scope_and_design_plan"

    mode: MaintenanceMode = Field(
        description="'evolve' for code/workflow/doc edits, 'audit' for read-only discovery, or 'review_pr' for PR review."
    )
    scope: MaintenanceScope = Field(
        default="major_structural",
        description=(
            "'small_local' for isolated <=2-file fixes outside runtime/workflows/prompts/terminal/packaging; "
            "'major_structural' for cross-module, workflow, prompt, UI, CLI, terminal, or PR changes "
            "(triggers a brief fresh-context pre-edit Socratic challenge)."
        ),
    )
    repository_root: RequiredText = Field(
        description="Absolute path of the ForeRSI Git repository root."
    )
    inspected_primary_paths: list[str] = Field(
        default_factory=list,
        description="Real source modules, `git log` outputs, `--reference` transcripts, or `upstream_graduation.md` paths read.",
    )
    historical_invariants: RequiredText = Field(
        description="Concrete OS, harness, lifecycle, or UX invariants uncovered from `git log` and docs to keep intact."
    )
    symmetric_surfaces: list[str] = Field(
        default_factory=list,
        description="Sibling lifecycle, view, harness, OS, packaging, and EN/ZH surfaces to sweep together.",
    )
    design_and_routes: RequiredText = Field(
        description=(
            "First-principles design comparing Route A (upstream dissolution), Route B (agent autonomy), "
            "and Route C (deterministic boundary), including single-owner module boundaries and any sibling "
            "defects uncovered by canary sweep."
        )
    )
    superseded_paths_to_delete: list[str] = Field(
        default_factory=list,
        description="Superseded files, shims, dead helpers, or stale paths to delete in the same cut.",
    )
    verification_plan: list[str] = Field(
        default_factory=list,
        description="Concrete local checks (`scripts/verify_local.py`, `pre-commit`, Rust/wheel/E2E commands) to run.",
    )
    requires_new_worktree_execution: bool = Field(
        default=True,
        description="False only when an already-`mature` candidate worktree already satisfies the goal for `finish`.",
    )


class WorktreeExecutionAndAudit(BaseModel):
    """Stage-2 isolated Git worktree implementation, full-module dead-code subtraction, and verification report."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_worktree_execution_and_audit"

    candidate_id: RequiredText = Field(
        description="Candidate `#ID` allocated via `create_maintenance_candidate` holding the worktree or PR checkout."
    )
    touched_or_reviewed_files: list[str] = Field(
        default_factory=list,
        description="Existing modified, added, or reviewed files inside the candidate worktree.",
    )
    deleted_paths: list[str] = Field(
        default_factory=list,
        description="Superseded files, shims, or ghost directories deleted inside the worktree.",
    )
    complete_modules_read: list[str] = Field(
        default_factory=list,
        description="Complete modified/owning modules read end to end during dead-code subtraction and style review.",
    )
    commands_executed: list[str] = Field(
        default_factory=list,
        description="Actual local check commands executed inside the candidate worktree.",
    )
    local_verification_passed: bool = Field(
        description="True only when every required lint, 3-OS typecheck, repo hygiene, packaging, and E2E check passed."
    )
    remote_pr_action_taken: str | None = Field(
        default=None,
        description="Null when strictly local; otherwise the exact authorized `git push` / `gh pr` action taken.",
    )
    unresolved_defects: list[str] = Field(
        default_factory=list,
        description="Remaining defects (`[]` in `evolve` mode after fixing all hits; concrete findings in `audit`/`review_pr`).",
    )
    summary_of_evidence: RequiredText = Field(
        description="Concise summary of blank-slate changes, subtracted dead paths, symmetry sweep, and check outcomes."
    )


class MaintenanceTurnDecision(BaseModel):
    """Stage-3 final settlement decision for this `Maintainer` cycle."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_maintenance_turn"

    action: MaintenanceAction = Field(
        description="'continue_iteration', 'retire_candidate', 'promote_candidate', or 'finish'."
    )
    candidate_id: str | None = Field(
        default=None,
        description="Target candidate `#ID` for `retire_candidate`, `promote_candidate`, or `finish`.",
    )
    report_path: str | None = Field(
        default=None,
        description="Optional absolute path of the Markdown review written for this cycle.",
    )
    analysis_summary: RequiredText = Field(
        description="Plain-language summary of what changed or was reviewed, why it holds, and verification proof."
    )
    experiment_summary: str | None = Field(
        default=None,
        description="Short single-line outcome label recorded on the candidate node.",
    )
    confirmed_stop_condition: str | None = Field(
        default=None,
        description="Exact string from `constraints.stop_conditions` when `promote_candidate` or `finish` satisfies one.",
    )
    finalize_session: bool = Field(
        default=False,
        description="When True on `promote_candidate`, conclude the session once blind `Checker` approves this candidate.",
    )


async def create_maintenance_candidate(
    name: RequiredText,
    description: RequiredText,
    repository_path: str | None = None,
    git_revision: str = "HEAD",
    parent_exploration_ids: list[str] | None = None,
    *,
    maintainer: MaintainerAgent,
) -> dict[str, object]:
    """Allocate `#0` baseline reference or an isolated Git worktree candidate under `workspaces/<id>-<slug>/`."""
    workflow = maintainer.workflow
    revision = workflow.task.current_task
    if revision is None:
        raise ToolError("Cannot allocate a candidate before a task revision is active.")

    raw_repository = (
        repository_path.strip()
        if repository_path and repository_path.strip()
        else (workflow.checkpoint.repository_root or str(Path.cwd()))
    )
    repository_root = resolve_git_repository_root(Path(raw_repository))
    workflow.checkpoint.repository_root = str(repository_root)

    if workflow.exploration_pool.is_empty():
        baseline_item = ExplorationItem(
            exploration_id=BASELINE_ID,
            name="ForeRSI repository baseline",
            description=f"Clean `HEAD` baseline of `{repository_root}`.",
            status="mature",
            parent_exploration_ids=[],
            code_workspace_path=str(repository_root),
            experiment_result="succeeded",
            experiment_summary=f"Repository root `{repository_root.name}`.",
            analysis_summary="Registered ForeRSI repository baseline `#0`.",
            workgroup_name=maintainer.workgroup.workgroup_name,
            explorer_name=maintainer.agent_name,
            explorer_model=maintainer.agent_runtime.agent_config.model,
        )
        workflow.exploration_pool.add(
            baseline_item,
            task_revision_number=revision.revision_number,
            record_entry=f"# Baseline #0\n\n- Repository: `{repository_root}`\n",
        )

    parent_ids = list(
        dict.fromkeys(
            [
                parent_id.strip()
                for parent_id in (parent_exploration_ids or ())
                if parent_id and parent_id.strip()
            ]
            or [BASELINE_ID]
        )
    )
    for parent_id in parent_ids:
        parent_item = require_maintenance_candidate_item(workflow, parent_id)
        if parent_item.status != "mature":
            raise ToolError(
                f"Parent #{parent_id} has status {parent_item.status!r}; branch from a `'mature'` parent."
            )

    try:
        submission = ExplorationSubmission(
            name=name.strip(),
            description=description.strip(),
            parent_exploration_ids=parent_ids,
        )
    except ValidationError as error:
        raise ToolError(f"Invalid candidate metadata: {error}") from error

    clean_revision = git_revision.strip() or "HEAD"
    if clean_revision.startswith("-"):
        raise ToolError(
            f"Invalid `git_revision` {git_revision!r}; revision must not start with `-`."
        )

    existing_ids = [
        int(pool_item.exploration_id)
        for pool_item in workflow.exploration_pool.list()
        if pool_item.exploration_id is not None and pool_item.exploration_id.isdigit()
    ]
    next_id = str((max(existing_ids) + 1) if existing_ids else 1)
    slug = (
        SLUG_CLEAN_RE.sub("-", submission.name.lower()).strip("-")[:36].strip("-")
        or "maintenance-change"
    )
    worktree_directory = (workflow.workspaces_directory / f"{next_id}-{slug}").resolve()
    workflow.workspaces_directory.mkdir(mode=0o700, parents=True, exist_ok=True)

    primary_parent = require_maintenance_candidate_item(workflow, parent_ids[0])
    parent_workspace = (
        Path(primary_parent.code_workspace_path).resolve()
        if primary_parent.code_workspace_path and Path(primary_parent.code_workspace_path).is_dir()
        else repository_root
    )
    if clean_revision == "HEAD" and parent_ids[0] != BASELINE_ID and parent_workspace.is_dir():
        if not provision_workspace_checkout(
            parent_workspace, worktree_directory, overwrite_non_empty=True
        ):
            raise ToolError(
                f"Failed to provision candidate worktree from parent #{parent_ids[0]} (`{parent_workspace}`)."
            )
    else:
        common_directory = resolve_git_common_dir(repository_root) or repository_root
        with acquire_git_worktree_lock(common_directory):
            subprocess.run(
                ["git", "-C", str(repository_root), "worktree", "prune"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=15,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            completed_process = subprocess.run(
                [
                    "git",
                    "-C",
                    str(repository_root),
                    "worktree",
                    "add",
                    "--detach",
                    str(worktree_directory),
                    clean_revision,
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
        if completed_process.returncode != 0:
            raise ToolError(
                f"`git worktree add` failed for revision {clean_revision!r}: "
                f"{(completed_process.stderr or completed_process.stdout).strip()}"
            )

    candidate_item = ExplorationItem(
        exploration_id=next_id,
        name=submission.name,
        description=submission.description,
        status="exploring",
        parent_exploration_ids=parent_ids,
        code_workspace_path=str(worktree_directory),
        workgroup_name=maintainer.workgroup.workgroup_name,
        explorer_name=maintainer.agent_name,
        explorer_model=maintainer.agent_runtime.agent_config.model,
    )
    created_id = workflow.exploration_pool.add(
        candidate_item,
        task_revision_number=revision.revision_number,
        record_entry=f"# Candidate #{next_id}: {submission.name}\n\n{submission.description}\n",
    )
    maintainer.active_candidate_id = created_id
    workflow.checkpoint.active_candidate_id = created_id
    workflow.save_checkpoint()
    record_path = (
        workflow.exploration_pool.item_directory(created_id, candidate_item.name)
        / candidate_item.exploration_record_path
    )
    return {
        "candidate_id": created_id,
        "worktree_path": str(worktree_directory),
        "repository_root": str(repository_root),
        "record_path": str(record_path),
        "allow_remote_pr_actions": workflow.checkpoint.allow_remote_pr_actions,
    }


def validate_scope_and_design_plan(
    maintainer: MaintainerAgent,
    plan: ScopeAndDesignPlan,
) -> ScopeAndDesignPlan:
    """Verify Stage-1 repository root, real primary paths, symmetric sweep, and verification plan."""
    repository_root = resolve_git_repository_root(Path(plan.repository_root))
    maintainer.workflow.checkpoint.repository_root = str(repository_root)
    maintainer.workflow.checkpoint.active_mode = plan.mode
    cleaned_inspected = [
        entry.strip() for entry in plan.inspected_primary_paths if entry and entry.strip()
    ]
    if not cleaned_inspected:
        raise ToolError(
            "Inspect real target modules, `git log -S/-L`, or `--reference` transcripts firsthand "
            "and list them in `inspected_primary_paths`."
        )
    if not filter_non_report_primary_paths(cleaned_inspected):
        raise ToolError(
            "`inspected_primary_paths` lists only derived summary reports (`report.md`, `record.md`, "
            "or `watchdog/` reviews); inspect underlying source modules, `git log`, or raw transcripts."
        )
    cleaned_surfaces = [
        surface.strip() for surface in plan.symmetric_surfaces if surface and surface.strip()
    ]
    if not cleaned_surfaces:
        raise ToolError("List the symmetric sibling surfaces affected in `symmetric_surfaces`.")
    cleaned_verification = [cmd.strip() for cmd in plan.verification_plan if cmd and cmd.strip()]
    if not cleaned_verification:
        raise ToolError("Specify concrete local verification commands in `verification_plan`.")
    if not plan.requires_new_worktree_execution:
        has_mature_derived = any(
            pool_item.exploration_id != BASELINE_ID and pool_item.status == "mature"
            for pool_item in maintainer.workflow.exploration_pool.list()
        )
        if not has_mature_derived:
            raise ToolError(
                "`requires_new_worktree_execution=False` is valid only after a derived candidate "
                "worktree is already `'mature'`."
            )
    return plan.model_copy(
        update={
            "repository_root": str(repository_root),
            "inspected_primary_paths": cleaned_inspected,
            "symmetric_surfaces": cleaned_surfaces,
            "verification_plan": cleaned_verification,
        }
    )


def validate_worktree_execution_and_audit(
    maintainer: MaintainerAgent,
    report: WorktreeExecutionAndAudit,
) -> WorktreeExecutionAndAudit:
    """Verify Stage-2 candidate worktree edits, mechanical hygiene, clean tree, and PR auth."""
    workflow = maintainer.workflow
    candidate_id = report.candidate_id.strip().lstrip("#")
    if candidate_id == BASELINE_ID:
        raise ToolError(
            "Allocate a dedicated candidate worktree `#1+` via `create_maintenance_candidate`."
        )
    candidate_item = require_maintenance_candidate_item(workflow, candidate_id)
    if (
        not candidate_item.code_workspace_path
        or not Path(candidate_item.code_workspace_path).is_dir()
    ):
        raise ToolError(f"Candidate #{candidate_id} worktree directory is missing on disk.")
    worktree_base = Path(candidate_item.code_workspace_path).resolve()

    cleaned_touched = resolve_worktree_paths(
        report.touched_or_reviewed_files,
        worktree_base=worktree_base,
        label="Touched/reviewed path",
    )
    cleaned_deleted = [path.strip() for path in report.deleted_paths if path and path.strip()]
    if not cleaned_touched and not cleaned_deleted:
        raise ToolError(
            "Record the real files modified, added, reviewed, or deleted "
            "(`touched_or_reviewed_files` / `deleted_paths`)."
        )
    cleaned_modules = resolve_worktree_paths(
        report.complete_modules_read,
        worktree_base=worktree_base,
        label="Complete module read",
    )
    if not cleaned_modules or not filter_non_report_primary_paths(cleaned_modules):
        raise ToolError(
            "Read complete modified/owning source modules end to end during Stage 2 and list them "
            "in `complete_modules_read`."
        )
    cleaned_commands = [cmd.strip() for cmd in report.commands_executed if cmd and cmd.strip()]
    if not cleaned_commands:
        raise ToolError(
            "Execute and record concrete local verification commands in `commands_executed`."
        )
    cleaned_defects = [d.strip() for d in report.unresolved_defects if d and d.strip()]

    active_mode = (
        maintainer.current_plan.mode
        if maintainer.current_plan is not None
        else workflow.checkpoint.active_mode
    )
    if active_mode == "evolve" and not cleaned_defects:
        deleted_targets = [
            *(
                maintainer.current_plan.superseded_paths_to_delete
                if maintainer.current_plan is not None
                else ()
            ),
            *cleaned_deleted,
        ]
        hygiene_report = check_workflow_hygiene(
            worktree_base,
            target_paths=cleaned_touched or cleaned_modules,
            expected_deleted_paths=deleted_targets,
        )
        if hygiene_report.violations:
            raise ToolError(
                "Mechanical hygiene checks failed "
                f"{list(hygiene_report.violations)}; fix them in place inside `{worktree_base}`."
            )
    if active_mode == "evolve" and report.local_verification_passed:
        stray_artifacts = find_stray_build_artifacts(worktree_base)
        if stray_artifacts:
            raise ToolError(
                "Remove temporary packaging/build artifacts before submitting green verification "
                f"({stray_artifacts})."
            )

    if not workflow.checkpoint.allow_remote_pr_actions:
        unauthorized_command = next(
            (command for command in cleaned_commands if REMOTE_PR_COMMAND_RE.search(command)),
            None,
        )
        if report.remote_pr_action_taken or unauthorized_command is not None:
            raise ToolError(
                "Remote `git push` / `gh pr` actions are NOT authorized (`allow_remote_pr_actions=False`). "
                "Keep all commits and verification strictly local until explicitly authorized."
            )

    maintainer.active_candidate_id = candidate_id
    return report.model_copy(
        update={
            "candidate_id": candidate_id,
            "touched_or_reviewed_files": cleaned_touched,
            "deleted_paths": cleaned_deleted,
            "complete_modules_read": cleaned_modules,
            "commands_executed": cleaned_commands,
            "unresolved_defects": cleaned_defects,
        }
    )


def commit_maintenance_turn(
    maintainer: MaintainerAgent,
    decision: MaintenanceTurnDecision,
) -> MaintenanceTurnDecision:
    """Validate final Stage-3 turn settlement before retiring or invoking blind `Checker`."""
    workflow = maintainer.workflow
    clean_candidate_id = (
        decision.candidate_id.strip().lstrip("#")
        if decision.candidate_id and decision.candidate_id.strip()
        else maintainer.active_candidate_id
    )
    if decision.action in ("retire_candidate", "promote_candidate"):
        if not clean_candidate_id or clean_candidate_id == BASELINE_ID:
            raise ToolError(f"`{decision.action}` requires a derived candidate `#1+`.")
        candidate_item = require_maintenance_candidate_item(workflow, clean_candidate_id)
        if candidate_item.status in ("mature", "retired"):
            raise ToolError(
                f"Candidate #{clean_candidate_id} is already settled ({candidate_item.status})."
            )
        if decision.action == "promote_candidate":
            active_mode = (
                maintainer.current_plan.mode
                if maintainer.current_plan is not None
                else workflow.checkpoint.active_mode
            )
            if active_mode == "evolve":
                execution = maintainer.current_execution
                if execution is not None and not execution.local_verification_passed:
                    raise ToolError(
                        "Cannot promote candidate to `mature` in `evolve` mode while "
                        "`local_verification_passed` is False; fix local checks or use `continue_iteration`."
                    )
                if execution is not None and execution.unresolved_defects:
                    raise ToolError(
                        "Cannot promote candidate in `evolve` mode while `unresolved_defects` remain "
                        f"({execution.unresolved_defects}); fix them or use `continue_iteration`."
                    )
                if (
                    candidate_item.code_workspace_path
                    and Path(candidate_item.code_workspace_path).is_dir()
                ):
                    worktree_path = Path(candidate_item.code_workspace_path)
                    deleted_targets = [
                        *(
                            maintainer.current_plan.superseded_paths_to_delete
                            if maintainer.current_plan is not None
                            else ()
                        ),
                        *(execution.deleted_paths if execution is not None else ()),
                    ]
                    hygiene_report = check_workflow_hygiene(
                        worktree_path,
                        target_paths=(
                            execution.touched_or_reviewed_files if execution is not None else None
                        ),
                        expected_deleted_paths=deleted_targets,
                    )
                    if hygiene_report.violations:
                        raise ToolError(
                            "Cannot promote candidate in `evolve` mode; mechanical hygiene "
                            f"violations remain: {list(hygiene_report.violations)}"
                        )
                    stray_artifacts = find_stray_build_artifacts(worktree_path)
                    if stray_artifacts:
                        raise ToolError(
                            "Cannot promote candidate while temporary build artifacts remain "
                            f"({stray_artifacts}); remove them first."
                        )
    elif decision.action == "finish":
        mature_derived = [
            pool_item
            for pool_item in workflow.exploration_pool.list()
            if pool_item.exploration_id != BASELINE_ID and pool_item.status == "mature"
        ]
        if not mature_derived:
            raise ToolError(
                "Promote at least one verified candidate or review report to `mature` via "
                "`promote_candidate` before calling `finish`."
            )
        if clean_candidate_id:
            chosen_item = require_maintenance_candidate_item(workflow, clean_candidate_id)
            if chosen_item.exploration_id == BASELINE_ID or chosen_item.status != "mature":
                clean_candidate_id = mature_derived[-1].exploration_id
        else:
            clean_candidate_id = mature_derived[-1].exploration_id

    clean_stop_condition = (
        decision.confirmed_stop_condition.strip()
        if decision.confirmed_stop_condition and decision.confirmed_stop_condition.strip()
        else None
    )
    if clean_stop_condition is not None:
        if decision.action not in ("promote_candidate", "finish"):
            raise ToolError(
                "`confirmed_stop_condition` is only valid on `promote_candidate` or `finish`."
            )
        revision = workflow.task.current_task
        declared_conditions = (
            revision.task_submission.constraints.stop_conditions if revision is not None else ()
        )
        if clean_stop_condition not in declared_conditions:
            raise ToolError(
                f"`confirmed_stop_condition` {clean_stop_condition!r} is not in declared "
                f"`stop_conditions`: {list(declared_conditions)}."
            )

    published_report_path: str | None = None
    raw_report = (
        decision.report_path.strip()
        if decision.report_path and decision.report_path.strip()
        else None
    )
    if raw_report is not None:
        try:
            published = maintainer.reports.publish(Path(raw_report), maintainer.review_path)
            published_report_path = str(published)
        except (OSError, ValueError) as error:
            raise ToolError(str(error)) from error

    return decision.model_copy(
        update={
            "candidate_id": clean_candidate_id,
            "report_path": published_report_path,
            "confirmed_stop_condition": clean_stop_condition,
        }
    )


def resolve_active_maintainer_worktree(maintainer: MaintainerAgent) -> Path:
    """Resolve the active candidate worktree directory (or fallback repository root) on disk."""
    candidate_id = (
        maintainer.current_execution.candidate_id
        if maintainer.current_execution is not None
        else maintainer.active_candidate_id
    )
    if candidate_id:
        try:
            item = maintainer.workflow.exploration_pool.get(candidate_id.strip().lstrip("#"))
            if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
                return Path(item.code_workspace_path).resolve()
        except FileNotFoundError:
            pass
    if maintainer.workflow.checkpoint.repository_root:
        repo_path = Path(maintainer.workflow.checkpoint.repository_root).expanduser().resolve()
        if repo_path.is_dir():
            return repo_path
    return Path.cwd().resolve()


def resolve_worktree_paths(
    raw_paths: list[str],
    *,
    worktree_base: Path,
    label: str,
) -> list[str]:
    """Validate and resolve relative or absolute existing file paths against `worktree_base`."""
    resolved_list: list[str] = []
    for raw_path in raw_paths:
        cleaned = raw_path.strip()
        if not cleaned:
            continue
        candidate = Path(cleaned).expanduser()
        if not candidate.is_absolute():
            candidate = (worktree_base / candidate).resolve()
        if not candidate.exists():
            raise ToolError(
                f"{label} `{cleaned}` does not exist inside `{worktree_base}` "
                "(place deleted files in `deleted_paths`)."
            )
        resolved_list.append(str(candidate))
    return resolved_list


def resolve_git_repository_root(candidate_path: Path) -> Path:
    """Resolve `candidate_path` to its enclosing Git repository top-level directory."""
    resolved = candidate_path.expanduser().resolve()
    if not resolved.exists():
        raise ToolError(f"Repository path does not exist: {resolved}")
    completed_process = subprocess.run(
        ["git", "-C", str(resolved), "rev-parse", "--show-toplevel"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        creationflags=BACKGROUND_PROCESS_FLAGS,
    )
    if completed_process.returncode != 0 or not completed_process.stdout.strip():
        raise ToolError(f"`{resolved}` is not inside a Git repository.")
    return Path(completed_process.stdout.strip()).resolve()


def require_maintenance_candidate_item(
    workflow: ForersiMaintainWorkflow, candidate_id: str
) -> ExplorationItem:
    """Look up `candidate_id` in `workflow.exploration_pool` or raise a `ToolError`."""
    try:
        return workflow.exploration_pool.get(candidate_id)
    except FileNotFoundError as error:
        known_ids = [pool_item.exploration_id for pool_item in workflow.exploration_pool.list()]
        raise ToolError(
            f"Candidate #{candidate_id} not found (existing IDs: {known_ids})."
        ) from error

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Two-pass zero-poisoning blind review schemas and validators for `ForersiMaintainWorkflow`'s `CheckerAgent`."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.hygiene import (
    check_workflow_hygiene,
    find_stray_build_artifacts,
)
from forersi.workflow_runtimes.session_monitor import filter_non_report_primary_paths
from forersi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from ...workflow import ForersiMaintainWorkflow

__all__ = [
    "BlindTechnicalReview",
    "MaintenanceCheckDecision",
    "validate_blind_technical_review",
    "validate_maintenance_check",
]


class BlindTechnicalReview(BaseModel):
    """Pass-1 zero-poisoning blind review: Pass-0 premise, independent reconstruction, adversarial probe, and architecture."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_blind_technical_review"

    premise_and_scope_sound: bool = Field(
        description=(
            "True when Pass 0 confirms the underlying problem is real, solved at the single natural "
            "owner via Route A/B over Route C, and free of over-engineered wrappers."
        )
    )
    zero_ceremony_ux: bool = Field(
        default=True,
        description="True when no unnecessary CLI commands, flags, or ceremonies were added.",
    )
    independent_reconstruction: RequiredText = Field(
        description="Independent reconstruction from raw diff and full files of what changed and why it works."
    )
    adversarial_probe_attempted: RequiredText = Field(
        description="Concrete failure, boundary, concurrency, or symmetric-path probe run to challenge the change."
    )
    complete_modules_read: list[str] = Field(
        default_factory=list,
        description="Complete modified, owning, and caller files read end to end on disk (never diff-only).",
    )
    historical_and_symmetry_verified: bool = Field(
        description=(
            "True when `git log -S/-L` invariants and symmetric surfaces (`run/attach/standby/resume`, "
            "4 harnesses, 3 OSes, packaging manifests) hold."
        )
    )
    blank_slate_and_agnostic_verified: bool = Field(
        description=(
            "True when dead code/retired paths are subtracted, single-owner layout holds, zero invented "
            "magic caps exist, and general layers remain optimization-task-agnostic."
        )
    )
    blocking_defects: list[str] = Field(
        default_factory=list,
        description="Concrete defects that MUST block approval (`[]` only when zero blocking flaws exist).",
    )
    followup_notes: list[str] = Field(
        default_factory=list,
        description="Non-blocking polish notes or future improvements (permitted alongside `approved=True`).",
    )


class MaintenanceCheckDecision(BaseModel):
    """Pass-2 final blind verdict covering code quality, bilingual docs, local verification, and PR auth."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_maintenance_check"

    approved: bool = Field(
        description=(
            "True only when Pass 1 and Pass 2 recorded zero `blocking_defects`, PR authorization holds, "
            "and (in `evolve` mode) style, docs, and real local verification checks pass."
        )
    )
    checks_executed: list[str] = Field(
        default_factory=list,
        description="Concrete `rg`, `scripts/verify_local.py`, `pre-commit`, or test commands run directly in Pass 2.",
    )
    code_style_and_docs_clean: bool = Field(
        default=True,
        description="True when naming, top-down layout, SPDX/docstrings, UI copy, and bold-free EN/ZH docs hold.",
    )
    local_verification_passed: bool = Field(
        default=True,
        description="True when real local lint, 3-OS typecheck, packaging, E2E, and worktree cleanliness hold.",
    )
    blocking_defects: list[str] = Field(
        default_factory=list,
        description="Pass-2 blocking defects (`[]` only when zero blocking flaws remain).",
    )
    followup_notes: list[str] = Field(
        default_factory=list,
        description="Optional non-blocking suggestions that do not invalidate `approved=True`.",
    )
    reason: RequiredText = Field(
        description="Concise evidence-backed justification or concrete rework instructions."
    )
    confirmed_stop_condition: str | None = Field(
        default=None,
        description="Exact declared string from `constraints.stop_conditions` when `approved=True` satisfies one.",
    )


def validate_blind_technical_review(
    workflow: ForersiMaintainWorkflow,
    review: BlindTechnicalReview,
    *,
    base_directory: Path | None = None,
) -> BlindTechnicalReview:
    """Require Pass 1 to read complete modified/owning modules on disk."""
    verified_paths = resolve_existing_audit_paths(
        review.complete_modules_read,
        base_directory=base_directory,
    )
    if not verified_paths:
        raise ToolError(
            "Pass 1 requires reading complete modified and caller modules on disk; record existing "
            "paths in `complete_modules_read`."
        )
    if not filter_non_report_primary_paths(verified_paths):
        raise ToolError(
            "`complete_modules_read` lists only derived summary reports (`record.md`, `report.md`, "
            "or `watchdog/` digests); read actual worktree source modules, templates, or docs directly."
        )
    if (
        workflow.checkpoint.active_mode == "evolve"
        and base_directory is not None
        and (base_directory / ".git").exists()
    ):
        base_revision = resolve_candidate_base_revision(workflow, base_directory)
        changed_paths = {
            str(changed_path.resolve())
            for changed_path in discover_git_changed_paths(
                base_directory,
                git_base=base_revision,
            )
            if changed_path.suffix in {".py", ".rs", ".j2", ".md"}
        }
        if changed_paths and not (set(verified_paths) & changed_paths):
            sample_changed = sorted(changed_paths)[:5]
            raise ToolError(
                "`complete_modules_read` does not include any modified file from the candidate diff "
                f"({sample_changed}); read the actual changed modules end to end."
            )
    cleaned_blocking = [item.strip() for item in review.blocking_defects if item and item.strip()]
    cleaned_followups = [item.strip() for item in review.followup_notes if item and item.strip()]
    return review.model_copy(
        update={
            "complete_modules_read": verified_paths,
            "blocking_defects": cleaned_blocking,
            "followup_notes": cleaned_followups,
        }
    )


def validate_maintenance_check(
    workflow: ForersiMaintainWorkflow,
    decision: MaintenanceCheckDecision,
    *,
    pass1: BlindTechnicalReview | None = None,
    base_directory: Path | None = None,
    inspected_paths: Sequence[str] = (),
) -> MaintenanceCheckDecision:
    """Enforce zero blocking defects, clean worktree, mechanical hygiene, and stop conditions."""
    cleaned_checks = [
        check.strip() for check in decision.checks_executed if check and check.strip()
    ]
    cleaned_blocking = [item.strip() for item in decision.blocking_defects if item and item.strip()]
    cleaned_followups = [item.strip() for item in decision.followup_notes if item and item.strip()]

    if decision.approved:
        active_mode = workflow.checkpoint.active_mode
        enforce_worktree_cleanliness = active_mode == "evolve"
        failed_checks: list[str] = []
        accumulated_blocking: list[str] = list(cleaned_blocking)

        if pass1 is not None:
            if not pass1.premise_and_scope_sound:
                failed_checks.append("Pass 1 `premise_and_scope_sound=False`")
            if enforce_worktree_cleanliness:
                if not pass1.zero_ceremony_ux:
                    failed_checks.append("Pass 1 `zero_ceremony_ux=False`")
                if not pass1.historical_and_symmetry_verified:
                    failed_checks.append("Pass 1 `historical_and_symmetry_verified=False`")
                if not pass1.blank_slate_and_agnostic_verified:
                    failed_checks.append("Pass 1 `blank_slate_and_agnostic_verified=False`")
            accumulated_blocking.extend(pass1.blocking_defects)

        if enforce_worktree_cleanliness:
            if not decision.code_style_and_docs_clean:
                failed_checks.append("Pass 2 `code_style_and_docs_clean=False`")
            if not decision.local_verification_passed:
                failed_checks.append("Pass 2 `local_verification_passed=False`")

        if failed_checks or accumulated_blocking:
            raise ToolError(
                "Cannot approve (`approved=True`) while blocking defects or failed checks exist "
                f"(failed={failed_checks}, blocking_defects={accumulated_blocking}). Set "
                "`approved=False` and return actionable rework instructions."
            )
        if enforce_worktree_cleanliness and base_directory is not None:
            hygiene_report = check_workflow_hygiene(
                base_directory,
                target_paths=list(inspected_paths) if inspected_paths else None,
            )
            if hygiene_report.violations:
                raise ToolError(
                    "Mechanical hygiene checks failed "
                    f"({list(hygiene_report.violations)}); set `approved=False`."
                )
            stray_artifacts = find_stray_build_artifacts(base_directory)
            if stray_artifacts:
                raise ToolError(
                    "Cannot approve while temporary packaging/build artifacts remain in "
                    f"`{base_directory}` ({stray_artifacts}); bounce back to `Maintainer`."
                )

    clean_stop_condition = (
        decision.confirmed_stop_condition.strip()
        if decision.confirmed_stop_condition and decision.confirmed_stop_condition.strip()
        else None
    )
    if clean_stop_condition is not None:
        if not decision.approved:
            raise ToolError("`confirmed_stop_condition` may only be set when `approved=True`.")
        revision = workflow.task.current_task
        declared_conditions = (
            revision.task_submission.constraints.stop_conditions if revision is not None else ()
        )
        if clean_stop_condition not in declared_conditions:
            raise ToolError(
                f"`confirmed_stop_condition` {clean_stop_condition!r} does not match declared "
                f"`constraints.stop_conditions`: {list(declared_conditions)}."
            )
    return decision.model_copy(
        update={
            "checks_executed": cleaned_checks,
            "blocking_defects": cleaned_blocking,
            "followup_notes": cleaned_followups,
            "reason": decision.reason.strip(),
            "confirmed_stop_condition": clean_stop_condition,
        }
    )


def discover_git_changed_paths(root_directory: Path, git_base: str | None = None) -> list[Path]:
    """Return existing modified, added, or untracked files under `root_directory` via `git`."""
    discovered: set[Path] = set()
    commands: list[list[str]] = []
    if git_base:
        commands.append(["git", "-C", str(root_directory), "diff", "--name-only", git_base])
    commands.extend(
        [
            ["git", "-C", str(root_directory), "diff", "--name-only", "HEAD"],
            ["git", "-C", str(root_directory), "ls-files", "--others", "--exclude-standard"],
        ]
    )
    for command in commands:
        completed = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        if completed.returncode != 0:
            continue
        for raw_line in completed.stdout.splitlines():
            cleaned = raw_line.strip()
            if cleaned:
                candidate = (root_directory / cleaned).resolve()
                if candidate.is_file():
                    discovered.add(candidate)
    return sorted(discovered)


def resolve_candidate_base_revision(
    workflow: ForersiMaintainWorkflow,
    base_directory: Path,
) -> str | None:
    """Return the primary repository `HEAD` commit SHA when auditing a separate candidate worktree."""
    raw_repository = workflow.checkpoint.repository_root
    if not raw_repository:
        return None
    repository_root = Path(raw_repository).expanduser().resolve()
    if not repository_root.is_dir() or repository_root == base_directory.expanduser().resolve():
        return None
    completed = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        creationflags=BACKGROUND_PROCESS_FLAGS,
    )
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


def resolve_existing_audit_paths(
    raw_paths: list[str],
    *,
    base_directory: Path | None = None,
) -> list[str]:
    """Return existing resolved disk paths from `raw_paths`."""
    verified_paths: list[str] = []
    for raw_path in raw_paths:
        cleaned = raw_path.strip()
        if not cleaned:
            continue
        candidate_path = Path(cleaned).expanduser()
        if not candidate_path.is_absolute() and base_directory is not None:
            candidate_path = base_directory / candidate_path
        if candidate_path.exists():
            verified_paths.append(str(candidate_path.resolve()))
    return verified_paths

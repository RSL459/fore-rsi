# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Two-pass independent `Checker` schemas and validators for `RsiDefaultWorkflow`."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from forersi.workflow_runtimes.hygiene import check_workflow_hygiene
from forersi.workflow_runtimes.session_monitor import filter_non_report_primary_paths
from forersi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from ...workflow import RsiDefaultWorkflow

__all__ = [
    "WorkflowCheckDecision",
    "WorkflowCodeAndCraftAudit",
    "validate_workflow_check",
    "validate_workflow_code_and_craft_audit",
]


class WorkflowCodeAndCraftAudit(BaseModel):
    """Pass-1 blind audit of candidate workflow Python/prompt code, three-way split, and task-agnostic craft."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_workflow_code_and_craft_audit"

    inspected_candidate_files: list[str] = Field(
        default_factory=list,
        description="Complete candidate `.py`, `.j2`, `knowledge_base/`, or inherited prompt files read on disk.",
    )
    verification_commands_run: list[str] = Field(
        default_factory=list,
        description="Actual Bash commands run to verify standalone workflow loading, template rendering, and lints.",
    )
    blank_slate_and_three_way_split_clean: bool = Field(
        description=(
            "True when candidate code enforces clean single-owner modularity, preserves continuous "
            "working-role conversations, keeps MCP tools minimal, and works standalone and via hot-switch."
        )
    )
    optimization_task_agnostic_and_craft_clean: bool = Field(
        description=(
            "True when general-workflow changes hold across inference, design, and Kaggle without "
            "single-task bias, dead code, legacy shims, or bloated prompts."
        )
    )
    code_and_prompt_findings: RequiredText = Field(
        description="Concrete Pass-1 findings across candidate architecture, symmetric paths, and code/prompt craft."
    )
    code_and_prompt_defects: list[str] = Field(
        default_factory=list,
        description="Every concrete architectural, load/hot-switch, task-bias, or prompt defect uncovered in Pass 1 (`[]` only when zero defects exist).",
    )


class WorkflowCheckDecision(BaseModel):
    """Pass-2 inner-evidence audit and final blind `Checker` verdict."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_workflow_check"

    inspected_inner_records: list[str] = Field(
        default_factory=list,
        description=(
            "Underlying primary inner records inspected firsthand on disk (`runtime/harnesses/` "
            "transcripts, raw `artifacts/`, `lineage.sqlite3`, `shared/` scripts, or candidate "
            "workspaces/patches—never `report.md`, `frontier_brief.md`, or `record.md` alone)."
        ),
    )
    evaluation_workload_parity_verified: bool = Field(
        default=True,
        description=(
            "True when `#0` and candidate evaluations satisfy 100% workload or deliverable completion "
            "parity without timeout truncation or leakage (vacuously True for a cold-start `#0` workflow)."
        ),
    )
    substantive_velocity_and_synthesis_verified: bool = Field(
        default=True,
        description=(
            "True when inner dynamics demonstrate genuine frontier/behavioral/deliverable progress "
            "(or a verified cold-start/foundation milestone) rather than shallow micro-tweaks or unmerged wins."
        ),
    )
    evidence_and_dynamics_defects: list[str] = Field(
        default_factory=list,
        description="Every concrete evaluation-accuracy, stagnation, unmerged-win, fixable-failure, or deliverable defect uncovered in Pass 2.",
    )
    approved: bool = Field(
        description="True only when Pass 1 and Pass 2 both passed with zero defects; False to request rework."
    )
    reason: RequiredText = Field(
        description="Concrete code-and-evidence justification or actionable rework instructions synthesizing Passes 1 and 2."
    )
    followup_notes: list[str] = Field(
        default_factory=list,
        description="Optional non-blocking improvements permitted alongside `approved=True`.",
    )
    confirmed_stop_condition: str | None = Field(
        default=None,
        description="Exact declared string from `constraints.stop_conditions` when `approved=True` satisfies one.",
    )


def resolve_existing_checker_paths(
    raw_paths: list[str],
    *,
    base_directories: Sequence[Path] = (),
) -> list[str]:
    """Return existing resolved disk paths from `raw_paths` checked against `base_directories`."""
    verified_paths: list[str] = []
    for raw_path in raw_paths:
        cleaned = raw_path.strip()
        if not cleaned:
            continue
        candidate_path = Path(cleaned).expanduser()
        if candidate_path.is_absolute():
            if candidate_path.exists():
                verified_paths.append(str(candidate_path.resolve()))
            continue
        matched = False
        for base_directory in base_directories:
            resolved_candidate = base_directory / candidate_path
            if resolved_candidate.exists():
                verified_paths.append(str(resolved_candidate.resolve()))
                matched = True
                break
        if not matched and candidate_path.exists():
            verified_paths.append(str(candidate_path.resolve()))
    return list(dict.fromkeys(verified_paths))


def validate_workflow_code_and_craft_audit(
    workflow: RsiDefaultWorkflow,
    audit: WorkflowCodeAndCraftAudit,
    *,
    candidate_directory: Path | None = None,
) -> WorkflowCodeAndCraftAudit:
    """Require Pass 1 to read real candidate files on disk and verify mechanical hygiene."""
    search_bases: list[Path] = []
    for maybe_base in (
        candidate_directory,
        workflow.baseline_workspace_path(),
        workflow.session_directory,
    ):
        if maybe_base is not None and maybe_base.exists() and maybe_base not in search_bases:
            search_bases.append(maybe_base)
    if candidate_directory is not None or workflow.baseline_workspace_path() is not None:
        verified_files = resolve_existing_checker_paths(
            audit.inspected_candidate_files,
            base_directories=search_bases,
        )
        if not verified_files:
            raise ToolError(
                "Pass 1 requires reading actual candidate `.py`, `.j2`, or `knowledge_base/` files on disk; "
                "pass existing file paths in `inspected_candidate_files`."
            )
        if not filter_non_report_primary_paths(verified_files):
            raise ToolError(
                "`inspected_candidate_files` lists only derived summary reports (`record.md` / `report.md`); "
                "read the actual candidate `.py`, `.j2`, or `knowledge_base/` files directly."
            )
    else:
        verified_files = [
            path.strip() for path in audit.inspected_candidate_files if path and path.strip()
        ]
    cleaned_commands = [
        command.strip()
        for command in audit.verification_commands_run
        if command and command.strip()
    ]
    if not cleaned_commands:
        raise ToolError(
            "Run concrete Bash load, template-render, and lint checks on the candidate workflow in Pass 1 "
            "and record them in `verification_commands_run`."
        )
    cleaned_defects = [
        defect.strip() for defect in audit.code_and_prompt_defects if defect and defect.strip()
    ]
    if (
        candidate_directory is not None
        and candidate_directory.is_dir()
        and (
            audit.blank_slate_and_three_way_split_clean
            or audit.optimization_task_agnostic_and_craft_clean
        )
        and not cleaned_defects
    ):
        report = check_workflow_hygiene(candidate_directory, knowledge_source="builtin")
        if report.violations:
            raise ToolError(
                f"Mechanical hygiene check detected violations in `{candidate_directory}` "
                f"({list(report.violations)}); mark the failing cleanliness flag `False` "
                "and list them in `code_and_prompt_defects`."
            )
    return audit.model_copy(
        update={
            "inspected_candidate_files": verified_files,
            "verification_commands_run": cleaned_commands,
            "code_and_prompt_defects": cleaned_defects,
        }
    )


def validate_workflow_check(
    workflow: RsiDefaultWorkflow,
    decision: WorkflowCheckDecision,
    *,
    pass1: WorkflowCodeAndCraftAudit | None = None,
    has_inner_records: bool = False,
    inner_session_directory: Path | None = None,
) -> WorkflowCheckDecision:
    """Validate Pass-2 primary inner-record inspection, cross-pass consistency, and stop condition."""
    search_bases: list[Path] = []
    for maybe_base in (
        inner_session_directory,
        workflow.session_directory.parent,
        workflow.session_directory,
    ):
        if maybe_base is not None and maybe_base.exists() and maybe_base not in search_bases:
            search_bases.append(maybe_base)
    verified_records = resolve_existing_checker_paths(
        decision.inspected_inner_records,
        base_directories=search_bases,
    )
    if has_inner_records and not verified_records:
        raise ToolError(
            "Inner session records exist on disk, but `inspected_inner_records` has no existing paths; "
            "read raw inner transcripts, `artifacts/`, `lineage.sqlite3`, or deliverables firsthand."
        )
    if verified_records and not filter_non_report_primary_paths(verified_records):
        raise ToolError(
            "`inspected_inner_records` lists only derived summary reports (`report.md`, "
            "`frontier_brief.md`, `record.md`, `experiment_report.md`, or `watchdog/` digests). "
            "Inspect underlying `runtime/harnesses/` transcripts, `lineage.sqlite3`, raw `artifacts/`, "
            "`shared/` harnesses, or candidate workspaces/patches directly."
        )

    cleaned_pass2_defects = [
        defect.strip()
        for defect in decision.evidence_and_dynamics_defects
        if defect and defect.strip()
    ]
    if decision.approved:
        failed_checks: list[str] = []
        accumulated_defects: list[str] = []
        if pass1 is not None:
            if not pass1.blank_slate_and_three_way_split_clean:
                failed_checks.append("Pass 1 `blank_slate_and_three_way_split_clean=False`")
            if not pass1.optimization_task_agnostic_and_craft_clean:
                failed_checks.append("Pass 1 `optimization_task_agnostic_and_craft_clean=False`")
            accumulated_defects.extend(pass1.code_and_prompt_defects)
        if not decision.evaluation_workload_parity_verified:
            failed_checks.append("Pass 2 `evaluation_workload_parity_verified=False`")
        if not decision.substantive_velocity_and_synthesis_verified:
            failed_checks.append("Pass 2 `substantive_velocity_and_synthesis_verified=False`")
        accumulated_defects.extend(cleaned_pass2_defects)
        if failed_checks or accumulated_defects:
            raise ToolError(
                "Cannot approve (`approved=True`) while Pass 1 or Pass 2 reported failed checks or defects "
                f"(failed={failed_checks}, defects={accumulated_defects}). Set `approved=False` and "
                "return actionable rework instructions to `Supervisor`."
            )

    clean_stop = (
        decision.confirmed_stop_condition.strip()
        if decision.confirmed_stop_condition and decision.confirmed_stop_condition.strip()
        else None
    )
    if clean_stop is not None:
        if not decision.approved:
            raise ToolError("`confirmed_stop_condition` may only be set when `approved=True`.")
        revision = workflow.task.current_task
        declared = (
            revision.task_submission.constraints.stop_conditions if revision is not None else ()
        )
        if clean_stop not in declared:
            raise ToolError(
                f"`confirmed_stop_condition` {clean_stop!r} does not match any declared "
                f"`constraints.stop_conditions`: {list(declared)}."
            )
    return decision.model_copy(
        update={
            "inspected_inner_records": verified_records
            or [path.strip() for path in decision.inspected_inner_records if path and path.strip()],
            "evidence_and_dynamics_defects": cleaned_pass2_defects,
            "reason": decision.reason.strip(),
            "followup_notes": [
                item.strip() for item in decision.followup_notes if item and item.strip()
            ],
            "confirmed_stop_condition": clean_stop,
        }
    )

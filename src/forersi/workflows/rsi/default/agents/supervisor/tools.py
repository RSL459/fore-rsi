# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Transactional MCP tools and turn submission schema for `SupervisorAgent`."""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError

from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.utils.text import contains_cjk
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.experiment_report import (
    ExperimentMetricResult,
    ExperimentReport,
    MetricTarget,
)
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationSubmission,
)
from forersi.workflow_runtimes.hygiene import check_workflow_hygiene
from forersi.workflow_runtimes.knowledge_base import KNOWLEDGE_BASE_DIR_NAME
from forersi.workflow_runtimes.knowledge_trees import copy_knowledge_tree
from forersi.workflow_runtimes.loader import (
    copy_workflow_tree,
    discover_builtin_workflows,
    load_workflow_class,
    load_workflow_class_from_directory,
)
from forersi.workflow_runtimes.session_monitor import filter_non_report_primary_paths
from forersi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from ...workflow import RsiDefaultWorkflow
    from .agent import SupervisorAgent

__all__ = [
    "DeepIssueExcavation",
    "EvidenceAndDynamicsReview",
    "SupervisionAction",
    "SupervisionTurnDecision",
    "WorkflowChangeExecution",
    "WorkflowDeploymentMode",
    "WorkflowDesignPlan",
    "commit_supervision_turn",
    "create_workflow_candidate",
    "measure_workflow_prompt_volume",
    "require_candidate_item",
    "resolve_parent_workspace_path",
    "validate_deep_issue_excavation",
    "validate_evidence_and_dynamics_review",
    "validate_workflow_change_execution",
    "validate_workflow_design_plan",
    "verify_workflow_directory",
]

type SupervisionAction = Literal[
    "observe",
    "retire_candidate",
    "promote_candidate",
    "finish",
]

type WorkflowDeploymentMode = Literal[
    "hot_switch",
    "resume_reload",
    "clean_relaunch",
    "ready_for_promotion",
    "retire_falsified",
]


class EvidenceAndDynamicsReview(BaseModel):
    """Step-1 merged primary evidence audit and research-dynamics diagnosis."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    tool_name: ClassVar[str] = "submit_evidence_and_dynamics_review"

    inspected_files: list[str] = Field(
        default_factory=list,
        description="Absolute paths of raw inner transcripts, evaluation logs, deliverables, or source files read firsthand.",
    )
    evaluation_complete_and_accurate: bool = Field(
        description=(
            "True only when `#0` and candidate runs verify the complete target workload or "
            "deliverable criteria accurately without premature cutoffs, missing samples, or shortcuts."
        )
    )
    inaccurate_node_ids: list[str] = Field(
        default_factory=list,
        description="Inner node `#ID`s whose recorded results or checks were incomplete, truncated, or incomparable against `#0`.",
    )
    primary_objective_making_substantive_gains: bool = Field(
        validation_alias=AliasChoices(
            "primary_objective_making_substantive_gains",
            "primary_metric_making_substantive_gains",
        ),
        description=(
            "True when recent settled inner nodes deliver meaningful forward progress toward the "
            "task's performance, generalization, or design/UX ceiling."
        ),
    )
    prior_workflow_effect: RequiredText = Field(
        description="Factual assessment of how the currently running workflow affected inner agent behavior and outcomes."
    )
    exploration_depth_assessment: RequiredText = Field(
        description="Whether Explorers build on strong open-source floors and multi-step foundations or stall in shallow local tweaks."
    )
    synthesis_and_speed_assessment: RequiredText = Field(
        description="Whether complementary `mature` wins merge promptly and `shared/` fast checks eliminate slow evaluation waits."
    )
    resource_and_deliverable_assessment: RequiredText = Field(
        description="Health of role quotas, execution slots, disk headroom, continuous conversations, code quality, and deliverables."
    )
    discovered_issues: list[str] = Field(
        default_factory=list,
        description="Concrete workflow, evaluation, synthesis, turnaround, quota, or deliverable issues spotted in Step 1.",
    )
    requires_workflow_change: bool = Field(
        description="True when modifying reusable workflow code, prompts, or built-in `knowledge_base/` is warranted this turn."
    )
    target_bottleneck_summary: str | None = Field(
        default=None,
        description="Root-cause mechanism to fix when `requires_workflow_change=True`.",
    )

    @property
    def primary_metric_making_substantive_gains(self) -> bool:
        """Expose alias accessor for callers checking primary objective progress."""
        return self.primary_objective_making_substantive_gains


class DeepIssueExcavation(BaseModel):
    """Conditional Step-2 canary sweep across untouched collaborating roles and earlier records."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_deep_issue_excavation"

    additional_inspected_files: list[str] = Field(
        default_factory=list,
        description=(
            "Absolute paths of untouched collaborating role prompts/hooks, earlier inner node records, "
            "or `shared/` / `knowledge_base/` files newly audited during this deep sweep."
        ),
    )
    earlier_missed_issues: list[str] = Field(
        default_factory=list,
        description="Concrete earlier-turn or sibling defects uncovered across collaborating roles or symmetric paths.",
    )
    deeper_root_cause: RequiredText = Field(
        description="Underlying structural workflow, code, or incentive root cause explaining the discovered issues."
    )
    unified_fix_surfaces: list[str] = Field(
        default_factory=list,
        description="Complete list of workflow Python hooks, collaborating `.j2` prompts, and symmetric paths to fix together.",
    )
    requires_workflow_change: bool = Field(
        description=(
            "True whenever workflow authoring/deployment is needed after deep inspection; "
            "may be set back to False if deep reads show the issue belongs to current-session state or already resolved."
        ),
    )


class WorkflowDesignPlan(BaseModel):
    """Principle-guided blank-slate design step executed before editing workflow files."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_workflow_design_plan"

    is_structural_change: bool = Field(
        default=True,
        description=(
            "True for structural Python, multi-role, lifecycle, or cross-module edits (runs pre-edit "
            "cross-family Socratic check); False for narrow prompt wording or knowledge-base fixes."
        ),
    )
    root_causes_addressed: list[str] = Field(
        default_factory=list,
        description="All initial findings and excavated earlier/sibling root causes resolved together by this design.",
    )
    historical_designs_and_pitfalls_checked: RequiredText = Field(
        description=(
            "Historical rationale (`git log -S/-L`, child template/hook inheritance, hot-switch "
            "contracts) protected by existing code plus previously falsified pitfalls avoided."
        ),
    )
    three_way_ownership_plan: RequiredText = Field(
        description=(
            "Clean blank-slate partition across single-owner workflow Python modules/hooks, "
            "concise `.j2` role prompts (template inheritance), and `knowledge_base/`."
        ),
    )
    optimization_task_agnostic_check: RequiredText = Field(
        description="Verification that general workflow mechanics hold across disparate tasks (`inference`, `design`, `Kaggle`)."
    )
    superseded_rules_or_shims_to_delete: list[str] = Field(
        default_factory=list,
        description="Stacked prompt rules, redundant helpers, or legacy shims to subtract in the same cut.",
    )
    forward_simulation_and_verification_plan: RequiredText = Field(
        description="Adversarial multi-hour multi-agent check plus exact local Bash verification and deployment plan."
    )


class WorkflowChangeExecution(BaseModel):
    """Repair, local verification, and deployment record for a candidate workflow directory."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_workflow_change_execution"

    candidate_id: RequiredText = Field(
        description="Candidate workflow `#ID` created or refined during execution (or settled candidate `#ID`)."
    )
    changed_files: list[str] = Field(
        default_factory=list,
        description="Workflow `.py`, `.j2`, or `knowledge_base/` files modified or verified.",
    )
    verification_commands: list[str] = Field(
        default_factory=list,
        description="Local Bash verification commands executed to confirm clean imports and template rendering.",
    )
    deployment_mode: WorkflowDeploymentMode = Field(
        description="How the candidate was applied: 'hot_switch', 'resume_reload', 'clean_relaunch', 'ready_for_promotion', or 'retire_falsified'."
    )
    deployed_inner_session: str | None = Field(
        default=None,
        description="Inner session name or directory launched or switched in this step (required for `deployment_mode='clean_relaunch'` so budgets and shutdown track it immediately).",
    )
    expected_behavior_shift: RequiredText = Field(
        description="Observable change in inner agent behavior and target outcome advance rate expected on the next wakeup."
    )


class SupervisionTurnDecision(BaseModel):
    """Commit this turn's supervision decision, post-edit subtraction check, and optional report.

    - `'observe'`: sleep at zero LLM cost on `SessionMonitor` (`next_check_after_seconds >= 10`).
    - `'retire_candidate'`: retire `candidate_id` (`status='retired'`) and archive/reclaim its workspace.
    - `'promote_candidate'`: submit `candidate_id` for independent blind `Checker` audit (`mature`).
      Set `finalize_session=True` to conclude the outer RSI session in the same audit without a second `finish` call.
    - `'finish'`: request independent blind `Checker` audit to conclude the RSI session once at least one
      authored or refined workflow directory has been promoted to `'mature'`.
    """

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_supervision_turn"

    action: SupervisionAction = Field(
        description="Turn outcome: 'observe', 'retire_candidate', 'promote_candidate', or 'finish'."
    )
    report_path: str | None = Field(
        default=None,
        description="Absolute path of the supervision Markdown review written for this turn, if any.",
    )
    inspected_candidate_modules: list[str] = Field(
        default_factory=list,
        description="Complete modified candidate `.py`/`.j2` files re-read end to end for dead-code subtraction before committing.",
    )
    next_check_after_seconds: int = Field(
        default=1800,
        description="Maximum zero-token fallback sleep interval in seconds (`>= 10`) when `action='observe'`.",
    )
    wake_after_inner_events: int = Field(
        default=4,
        description="Number of inner stage/node settlements (`>= 1`) triggering routine wakeup.",
    )
    active_inner_session: str | None = Field(
        default=None,
        description="Inner session name or directory monitored by `SessionMonitor`.",
    )
    observing_candidate_id: str | None = Field(
        default=None,
        description="Candidate workflow `#ID` currently deployed onto `active_inner_session`.",
    )
    candidate_id: str | None = Field(
        default=None,
        description="Target candidate workflow `#ID` for `retire_candidate` or `promote_candidate`.",
    )
    analysis_summary: str | None = Field(
        default=None,
        description="Causal mechanism and empirical summary for `retire_candidate`, `promote_candidate`, or `finish`.",
    )
    experiment_summary: str | None = Field(
        default=None,
        description="Short single-line empirical outcome label recorded on the candidate node.",
    )
    measurements: list[ExperimentMetricResult] = Field(
        default_factory=list,
        description="Quantitative inner-run metrics recorded when settling `candidate_id`.",
    )
    confirmed_stop_condition: str | None = Field(
        default=None,
        description="Exact string from `constraints.stop_conditions` when `action='finish'` or `finalize_session=True` satisfies one.",
    )
    finalize_session: bool = Field(
        default=False,
        description="When True on `action='promote_candidate'`, conclude the outer RSI session in the same `Checker` audit once approved.",
    )
    continue_immediately: bool = Field(
        default=False,
        description="When True on `promote_candidate` or `retire_candidate`, wake `Supervisor` immediately (`0s`) to branch the next stage.",
    )


async def create_workflow_candidate(
    name: RequiredText,
    description: RequiredText,
    source_workflow: str | None = None,
    parent_exploration_ids: list[str] | None = None,
    target_inner_session: str | None = None,
    target_metrics: list[MetricTarget] | None = None,
    measurements: list[ExperimentMetricResult] | None = None,
    *,
    supervisor: SupervisorAgent,
) -> dict[str, object]:
    """Allocate `#0` or a branched candidate workflow directory `workspaces/<id>-<slug>/`."""
    workflow = supervisor.workflow
    revision = workflow.task.current_task
    if revision is None:
        raise ToolError("Cannot create a workflow candidate before a task revision is active.")

    clean_source = source_workflow.strip() if source_workflow and source_workflow.strip() else None
    raw_parents = [
        parent_id.strip()
        for parent_id in (parent_exploration_ids or ())
        if parent_id and parent_id.strip()
    ]
    is_pool_empty = workflow.exploration_pool.is_empty()

    source_directory: Path | None = None
    builtin_declaration = (
        discover_builtin_workflows().get(clean_source)
        if clean_source is not None and not Path(clean_source).exists()
        else None
    )
    builtin_workflow_class: type[BaseWorkflow] | None = None
    if is_pool_empty:
        if raw_parents:
            raise ToolError(
                "ExplorationPool is empty: omit `parent_exploration_ids` and either pass "
                "`source_workflow` to snapshot an existing starting workflow as `#0` or leave "
                "`source_workflow` unset to create `#0` from scratch."
            )
        parent_ids: list[str] = []
        if clean_source is not None:
            if builtin_declaration is not None:
                builtin_workflow_class = load_workflow_class(clean_source)
                source_directory = Path(inspect.getfile(builtin_workflow_class)).resolve().parent
            else:
                candidate_source = Path(clean_source).expanduser()
                if not candidate_source.is_absolute():
                    in_session = (workflow.session_directory / candidate_source).resolve()
                    candidate_source = (
                        in_session if in_session.exists() else candidate_source.resolve()
                    )
                else:
                    candidate_source = candidate_source.resolve()
                if not candidate_source.is_dir():
                    raise ToolError(
                        f"Baseline workflow directory does not exist: {candidate_source} "
                        "(pass an existing directory path, a built-in workflow name such as "
                        "'task-default', 'task-inference', 'rsi-default', 'forersi-maintain', "
                        "or 'sidecar-*', or omit `source_workflow` for cold-start creation)."
                    )
                source_directory = candidate_source
            try:
                if builtin_workflow_class is None:
                    verify_workflow_directory(source_directory)
            except Exception as error:
                raise ToolError(
                    f"Baseline workflow at {source_directory} could not be loaded: {error}"
                ) from error
    else:
        if clean_source is not None:
            baseline_item = workflow.exploration_pool.get(BASELINE_ID)
            raise ToolError(
                f"Baseline #0 is already registered at {baseline_item.code_workspace_path}; "
                "omit `source_workflow` and branch `#1..#N` via `parent_exploration_ids`."
            )
        parent_ids = list(dict.fromkeys(raw_parents or [BASELINE_ID]))
        for parent_id in parent_ids:
            parent_item = require_candidate_item(workflow, parent_id)
            if parent_item.status != "mature":
                raise ToolError(
                    f"Parent workflow #{parent_id} has status {parent_item.status!r} (only 'mature' "
                    f"workflows may be branched). Refine #{parent_id} in place inside "
                    f"`{parent_item.code_workspace_path}`, promote a verified #{parent_id} to 'mature' "
                    "first via `submit_supervision_turn(action='promote_candidate', "
                    f"candidate_id={parent_id!r}, continue_immediately=True)`, or retire a falsified "
                    "draft and branch from a 'mature' ancestor."
                )

    try:
        submission = ExplorationSubmission(
            name=name.strip(),
            description=description.strip(),
            parent_exploration_ids=parent_ids,
            target_metrics=list(target_metrics or ()),
        )
    except ValidationError as error:
        raise ToolError(f"Invalid candidate metadata: {error}") from error

    supervisor_config = supervisor.agent_runtime.agent_config
    is_seeded_baseline = is_pool_empty and source_directory is not None and clean_source is not None
    if is_seeded_baseline:
        assert clean_source is not None
        valid_conditions = list(
            dict.fromkeys(
                measurement.condition
                for measurement in (measurements or ())
                if measurement.status == "valid"
            )
        )
        is_chinese = contains_cjk(
            revision.task_submission.goal if revision is not None else submission.name
        )
        candidate_item = ExplorationItem(
            **submission.model_dump(),
            status="mature",
            experiment_result="succeeded",
            experiment_summary=(
                f"基线工作流快照（{clean_source}）。"
                if is_chinese
                else f"Baseline workflow snapshot ({clean_source})."
            ),
            analysis_summary=(
                "已登记初始工作流基线 #0。"
                if is_chinese
                else "Registered starting workflow baseline #0."
            ),
            measurements=list(measurements or ()),
            adopted_conditions=valid_conditions,
            workgroup_name=supervisor.workgroup.workgroup_name,
            explorer_name=supervisor.agent_name,
            explorer_model=supervisor_config.model,
            checker_name=supervisor.agent_name,
            checker_model=supervisor_config.model,
            workflow_source=clean_source,
        )
        record_entry = (
            f"# Baseline #0 — {submission.name}\n\n"
            f"- Source spec: `{clean_source}`\n\n{submission.description}\n"
        )
    else:
        candidate_item = ExplorationItem(
            **submission.model_dump(),
            status="exploring",
            workgroup_name=supervisor.workgroup.workgroup_name,
            explorer_name=supervisor.agent_name,
            explorer_model=supervisor_config.model,
            workflow_source=workflow.active_workflow_source(),
        )
        record_entry = (
            f"# Candidate #{len(workflow.exploration_pool.list())}: {submission.name}\n\n"
            f"{submission.description}\n"
        )

    workflow.workspaces_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    assigned_id = workflow.exploration_pool.add(
        candidate_item,
        task_revision_number=revision.revision_number,
        record_entry=record_entry,
        workspace_root=workflow.workspaces_directory,
    )
    assert candidate_item.code_workspace_path is not None
    canonical_workspace = Path(candidate_item.code_workspace_path).resolve()
    if source_directory is not None:
        if (
            builtin_declaration is not None
            and clean_source is not None
            and builtin_workflow_class is not None
        ):
            scaffold_overlay_workflow_directory(
                canonical_workspace,
                builtin_name=clean_source,
                builtin_target=builtin_declaration.target,
                builtin_workflow_class=builtin_workflow_class,
                source_directory=source_directory,
            )
        else:
            copy_workflow_tree(source_directory, canonical_workspace)
    else:
        parent_workspace = resolve_parent_workspace_path(workflow, candidate_item)
        if parent_workspace is not None and parent_workspace.is_dir():
            copy_workflow_tree(parent_workspace, canonical_workspace)
        else:
            canonical_workspace.mkdir(mode=0o700, parents=True, exist_ok=True)

    if target_inner_session and target_inner_session.strip():
        clean_target = target_inner_session.strip()
        workflow.bind_active_inner_session(clean_target)
        workflow.record_candidate_inner_session(
            assigned_id,
            clean_target,
            register_managed=True,
        )
    if assigned_id == BASELINE_ID:
        workflow.checkpoint.cold_start_baseline = not is_seeded_baseline
    if not is_seeded_baseline:
        supervisor.active_candidate_id = assigned_id

    workflow.shared_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    record_path = (
        workflow.exploration_pool.item_directory(assigned_id, candidate_item.name)
        / candidate_item.exploration_record_path
    )
    workflow.save_checkpoint()
    return {
        "candidate_id": assigned_id,
        "status": candidate_item.status,
        "workspace_path": str(canonical_workspace),
        "record_path": str(record_path),
    }


def validate_evidence_and_dynamics_review(
    supervisor: SupervisorAgent,
    review: EvidenceAndDynamicsReview,
    *,
    has_inner_records: bool,
) -> EvidenceAndDynamicsReview:
    """Verify Step 1 inspected real primary files on disk and kept parity/bottleneck fields consistent."""
    cleaned_paths: list[str] = []
    for raw_path in review.inspected_files:
        candidate_path = raw_path.strip()
        if not candidate_path:
            continue
        resolved = Path(candidate_path).expanduser()
        if not resolved.is_absolute():
            resolved = (supervisor.workflow.session_directory / resolved).resolve()
        if not resolved.exists():
            raise ToolError(
                f"Inspected path `{candidate_path}` does not exist on disk; read real inner "
                "transcripts, artifacts, or database files and pass their actual paths."
            )
        cleaned_paths.append(str(resolved))
    if has_inner_records and not cleaned_paths:
        raise ToolError(
            "Active inner session records exist on disk, but `inspected_files` is empty. "
            "Read primary inner transcripts and evaluation logs firsthand before submitting Step 1."
        )
    if cleaned_paths and not filter_non_report_primary_paths(cleaned_paths):
        raise ToolError(
            "`inspected_files` lists only derived summary reports (`report.md`, `frontier_brief.md`, "
            "`record.md`, `experiment_report.md`, or `watchdog/` digests). Read raw `runtime/harnesses/` "
            "transcripts, `lineage.sqlite3`, raw `artifacts/` outputs, `shared/` scripts, or candidate checkouts directly."
        )
    if not review.evaluation_complete_and_accurate and not review.inaccurate_node_ids:
        raise ToolError(
            "Specify which inner node `#ID`s had incomplete or inaccurate results in "
            "`inaccurate_node_ids` (use `['0']` when `#0` itself is affected)."
        )
    if review.requires_workflow_change and not (
        review.target_bottleneck_summary and review.target_bottleneck_summary.strip()
    ):
        raise ToolError(
            "Provide a concrete `target_bottleneck_summary` whenever `requires_workflow_change=True`."
        )
    return review.model_copy(
        update={
            "inspected_files": cleaned_paths,
            "discovered_issues": [
                issue.strip() for issue in review.discovered_issues if issue and issue.strip()
            ],
        }
    )


def validate_deep_issue_excavation(
    supervisor: SupervisorAgent,
    excavation: DeepIssueExcavation,
    *,
    has_inner_records: bool,
) -> DeepIssueExcavation:
    """Verify Step-2 canary excavation read real sibling/historical files (allowing edit revocation)."""
    cleaned_paths: list[str] = []
    for raw_path in excavation.additional_inspected_files:
        candidate_path = raw_path.strip()
        if not candidate_path:
            continue
        resolved = Path(candidate_path).expanduser()
        if not resolved.is_absolute():
            resolved = (supervisor.workflow.session_directory / resolved).resolve()
        if not resolved.exists():
            raise ToolError(
                f"Inspected path `{candidate_path}` does not exist on disk; read real sibling "
                "workflow files, earlier inner transcripts, or node records and pass their actual paths."
            )
        cleaned_paths.append(str(resolved))
    has_candidate_directories = any(
        bool(item.code_workspace_path and Path(item.code_workspace_path).exists())
        for item in supervisor.workflow.exploration_pool.list()
    )
    if (has_inner_records or has_candidate_directories) and not cleaned_paths:
        raise ToolError(
            "`additional_inspected_files` is empty: inspect untouched collaborating role "
            "prompts/hooks or earlier inner node records on disk before proceeding."
        )
    if cleaned_paths and not filter_non_report_primary_paths(cleaned_paths):
        raise ToolError(
            "`additional_inspected_files` lists only derived summary reports; inspect untouched "
            "workflow `.py`/`.j2` files, raw inner transcripts, `shared/` harnesses, or `artifacts/` directly."
        )
    cleaned_surfaces = [
        surface.strip()
        for surface in excavation.unified_fix_surfaces
        if surface and surface.strip()
    ]
    if excavation.requires_workflow_change and not cleaned_surfaces:
        raise ToolError(
            "List collaborating files, role prompts, and symmetric paths to update together "
            "in `unified_fix_surfaces` whenever `requires_workflow_change=True`."
        )
    return excavation.model_copy(
        update={
            "additional_inspected_files": cleaned_paths,
            "earlier_missed_issues": [
                issue.strip()
                for issue in excavation.earlier_missed_issues
                if issue and issue.strip()
            ],
            "unified_fix_surfaces": cleaned_surfaces,
        }
    )


def validate_workflow_design_plan(
    supervisor: SupervisorAgent,
    design_plan: WorkflowDesignPlan,
) -> WorkflowDesignPlan:
    """Ensure principle-guided blank-slate design names concrete root causes before editing code."""
    _ = supervisor
    cleaned_causes = [
        cause.strip() for cause in design_plan.root_causes_addressed if cause and cause.strip()
    ]
    if not cleaned_causes:
        raise ToolError(
            "Specify the structural root causes addressed by this design in `root_causes_addressed`."
        )
    return design_plan.model_copy(
        update={
            "root_causes_addressed": cleaned_causes,
            "superseded_rules_or_shims_to_delete": [
                item.strip()
                for item in design_plan.superseded_rules_or_shims_to_delete
                if item and item.strip()
            ],
        }
    )


def validate_workflow_change_execution(
    supervisor: SupervisorAgent,
    execution: WorkflowChangeExecution,
) -> WorkflowChangeExecution:
    """Verify candidate directory loads and passes mechanical hygiene cleanly."""
    workflow = supervisor.workflow
    candidate_id = execution.candidate_id.strip().lstrip("#")
    candidate_item = require_candidate_item(workflow, candidate_id)
    if execution.deployment_mode != "retire_falsified":
        if (
            not candidate_item.code_workspace_path
            or not Path(candidate_item.code_workspace_path).is_dir()
        ):
            raise ToolError(f"Candidate #{candidate_id} has no workflow directory on disk.")
        expected_deleted = (
            supervisor.current_design_plan.superseded_rules_or_shims_to_delete
            if supervisor.current_design_plan is not None
            else ()
        )
        try:
            verify_workflow_directory(
                Path(candidate_item.code_workspace_path),
                expected_deleted_paths=expected_deleted,
            )
        except Exception as error:
            raise ToolError(
                f"Candidate #{candidate_id} failed `verify_workflow_directory`: {error}"
            ) from error
        if not execution.verification_commands:
            raise ToolError(
                "Run at least one local Bash check verifying candidate load/template rendering "
                "and record it in `verification_commands`."
            )
    clean_deployed_inner = (
        execution.deployed_inner_session.strip()
        if execution.deployed_inner_session and execution.deployed_inner_session.strip()
        else None
    )
    if execution.deployment_mode == "clean_relaunch" and clean_deployed_inner is None:
        raise ToolError(
            "Provide `deployed_inner_session` when `deployment_mode='clean_relaunch'` so the "
            "newly launched detached inner session is tracked in outer budgets and stopped on exit."
        )
    if clean_deployed_inner is not None:
        workflow.register_managed_inner_session(clean_deployed_inner, make_active=True)
        workflow.record_candidate_inner_session(
            candidate_id,
            clean_deployed_inner,
            register_managed=True,
        )
        workflow.save_checkpoint()
    supervisor.active_candidate_id = candidate_id
    return execution.model_copy(
        update={
            "candidate_id": candidate_id,
            "deployed_inner_session": clean_deployed_inner,
        }
    )


def commit_supervision_turn(
    supervisor: SupervisorAgent,
    raw_decision: SupervisionTurnDecision,
) -> SupervisionTurnDecision:
    """Validate `raw_decision`, optionally publish `report_path`, and update `ExplorationPool` observation state."""
    workflow = supervisor.workflow
    if workflow.exploration_pool.is_empty():
        raise ToolError(
            "Before ending bootstrap, initialize `#0` via `create_workflow_candidate` "
            "(pass `source_workflow` for an existing starting workflow, or omit `source_workflow` "
            "to author `#0` from scratch)."
        )
    if raw_decision.next_check_after_seconds < 10:
        raise ToolError("`next_check_after_seconds` must be an integer >= 10 seconds.")
    if raw_decision.wake_after_inner_events < 1:
        raise ToolError("`wake_after_inner_events` must be an integer >= 1.")

    clean_candidate_id = (
        raw_decision.candidate_id.strip().lstrip("#")
        if raw_decision.candidate_id and raw_decision.candidate_id.strip()
        else None
    )
    if raw_decision.measurements:
        known_ids = {
            pool_item.exploration_id
            for pool_item in workflow.exploration_pool.list()
            if pool_item.exploration_id is not None
        }
        ancestor_ids = (
            workflow.exploration_pool.ancestor_ids(clean_candidate_id)
            if clean_candidate_id and clean_candidate_id in known_ids
            else known_ids
        )
        try:
            ExperimentReport(
                text="",
                summary=None,
                resources_released=True,
                measurements=list(raw_decision.measurements),
            ).validate_measurements(ancestor_ids)
        except ValueError as error:
            raise ToolError(f"Invalid `measurements`: {error}") from error

    prior_observed_id = workflow.checkpoint.observing_candidate_id
    clean_inner_session = (
        raw_decision.active_inner_session.strip()
        if raw_decision.active_inner_session and raw_decision.active_inner_session.strip()
        else workflow.checkpoint.active_inner_session
    )
    evolved_observed_id = (
        supervisor.current_evolution.candidate_id
        if (
            supervisor.current_evolution is not None
            and supervisor.current_evolution.deployment_mode != "retire_falsified"
        )
        else None
    )
    clean_observed_id = (
        raw_decision.observing_candidate_id.strip().lstrip("#")
        if raw_decision.observing_candidate_id and raw_decision.observing_candidate_id.strip()
        else (
            (evolved_observed_id or prior_observed_id) if raw_decision.action == "observe" else None
        )
    )

    evolved_workspace_path = (
        require_candidate_item(workflow, evolved_observed_id).code_workspace_path
        if evolved_observed_id is not None
        else None
    )
    evolved_item_dir = Path(evolved_workspace_path) if evolved_workspace_path else None
    if (
        evolved_observed_id is not None
        and supervisor.current_evolution is not None
        and raw_decision.action in ("observe", "promote_candidate")
    ):
        existing_modified_modules = [
            rel
            for rel in supervisor.current_evolution.changed_files
            if Path(rel).suffix in {".py", ".j2"}
            and evolved_item_dir is not None
            and (
                Path(rel).is_file()
                if Path(rel).is_absolute()
                else (evolved_item_dir / rel).is_file()
            )
        ]
        cleaned_inspected = [
            entry.strip()
            for entry in raw_decision.inspected_candidate_modules
            if entry and entry.strip()
        ]
        if existing_modified_modules and not cleaned_inspected:
            raise ToolError(
                "Re-read the modified candidate `.py`/`.j2` files end to end for dead-code "
                "subtraction and list them in `inspected_candidate_modules` before committing."
            )
        for inspected_entry in cleaned_inspected:
            inspected_path = Path(inspected_entry).expanduser()
            if not inspected_path.is_absolute() and evolved_item_dir is not None:
                inspected_path = evolved_item_dir / inspected_path
            if not inspected_path.is_file():
                raise ToolError(
                    f"`inspected_candidate_modules` path does not exist on disk: {inspected_entry}"
                )

    if clean_observed_id is not None:
        observed_item = require_candidate_item(workflow, clean_observed_id)
        if observed_item.status == "retired":
            raise ToolError(
                f"Candidate #{clean_observed_id} is `retired` and cannot be observed; branch a new "
                "candidate via `create_workflow_candidate`."
            )
        if (
            observed_item.status in ("exploring", "experimenting")
            and observed_item.code_workspace_path
        ):
            try:
                verify_workflow_directory(Path(observed_item.code_workspace_path))
            except Exception as error:
                raise ToolError(
                    f"Candidate #{clean_observed_id} workflow directory failed load verification: {error}"
                ) from error

    revision = workflow.task.current_task
    clean_stop_condition = (
        raw_decision.confirmed_stop_condition.strip()
        if raw_decision.confirmed_stop_condition and raw_decision.confirmed_stop_condition.strip()
        else None
    )
    if clean_stop_condition is not None:
        if raw_decision.action not in ("promote_candidate", "finish"):
            raise ToolError(
                "`confirmed_stop_condition` may only be set with `action='promote_candidate'` "
                "or `action='finish'`."
            )
        declared_conditions = (
            revision.task_submission.constraints.stop_conditions if revision is not None else ()
        )
        if clean_stop_condition not in declared_conditions:
            raise ToolError(
                f"`confirmed_stop_condition` {clean_stop_condition!r} does not match any declared "
                f"`constraints.stop_conditions`: {list(declared_conditions)}."
            )

    if raw_decision.finalize_session and raw_decision.action != "promote_candidate":
        raise ToolError("`finalize_session=True` is only valid with `action='promote_candidate'`.")

    if raw_decision.action in ("retire_candidate", "promote_candidate"):
        if not clean_candidate_id:
            raise ToolError(f"`{raw_decision.action}` requires `candidate_id`.")
        candidate_item = require_candidate_item(workflow, clean_candidate_id)
        if candidate_item.status in ("mature", "retired"):
            raise ToolError(
                f"Candidate #{clean_candidate_id} is already finalized ({candidate_item.status})."
            )
        if raw_decision.action == "retire_candidate" and clean_candidate_id == BASELINE_ID:
            raise ToolError(
                "Cold-start baseline `#0` cannot be retired; refine `#0` in place inside "
                f"`{candidate_item.code_workspace_path}` or promote `#0` to `'mature'` and branch `#1`."
            )
        if not raw_decision.analysis_summary or not raw_decision.analysis_summary.strip():
            raise ToolError(f"`{raw_decision.action}` requires a non-empty `analysis_summary`.")
        if raw_decision.action == "promote_candidate":
            if (
                not candidate_item.code_workspace_path
                or not Path(candidate_item.code_workspace_path).is_dir()
            ):
                raise ToolError(
                    f"Candidate #{clean_candidate_id} has no workflow directory on disk."
                )
            try:
                verify_workflow_directory(Path(candidate_item.code_workspace_path))
            except Exception as error:
                raise ToolError(
                    f"Cannot promote #{clean_candidate_id} to `mature`; workflow load failed: {error}"
                ) from error

    elif raw_decision.action == "finish":
        if (
            supervisor.current_review is not None
            and not supervisor.current_review.evaluation_complete_and_accurate
        ):
            raise ToolError(
                "Step 1 reported `evaluation_complete_and_accurate=False`; repair and re-verify "
                "the inner evaluation harness before calling `finish`."
            )
        pool_items = workflow.exploration_pool.list()
        verified_authored_mature = [
            pool_item
            for pool_item in pool_items
            if pool_item.status == "mature"
            and (pool_item.exploration_id != BASELINE_ID or workflow.checkpoint.cold_start_baseline)
        ]
        if not verified_authored_mature:
            raise ToolError(
                "Promote at least one authored or refined workflow directory to `mature` via "
                "`action='promote_candidate'` (audited by `Checker`) before calling `finish`."
            )

    resolved_observed_id = clean_observed_id
    observed_item_target = (
        require_candidate_item(workflow, clean_observed_id)
        if clean_observed_id is not None
        else None
    )
    if prior_observed_id and prior_observed_id != clean_observed_id:
        previous_observed_item: ExplorationItem | None = None
        with suppress(ToolError):
            previous_observed_item = require_candidate_item(workflow, prior_observed_id)
        if (
            previous_observed_item is not None
            and previous_observed_item.status == "experimenting"
            and raw_decision.action == "observe"
            and observed_item_target is not None
            and observed_item_target.status not in ("mature", "retired")
        ):
            raise ToolError(
                f"Candidate #{prior_observed_id} is still actively deployed (`experimenting`); "
                f"settle it via `promote_candidate` or `retire_candidate` before switching "
                f"`observe` to #{clean_observed_id} (never leave silent zombie drafts)."
            )

    published_report_path: str | None = None
    raw_report = (
        raw_decision.report_path.strip()
        if raw_decision.report_path and raw_decision.report_path.strip()
        else None
    )
    if raw_report is not None:
        try:
            published = supervisor.reports.publish(Path(raw_report), supervisor.review_path)
            published_report_path = str(published)
        except (OSError, ValueError) as error:
            raise ToolError(str(error)) from error
    elif (
        supervisor.review_path is not None
        and supervisor.review_path.is_file()
        and supervisor.review_path.stat().st_size > 0
    ):
        try:
            published = supervisor.reports.publish(supervisor.review_path, supervisor.review_path)
            published_report_path = str(published)
        except (OSError, ValueError) as error:
            raise ToolError(str(error)) from error

    if clean_observed_id is not None:
        assert observed_item_target is not None
        observed_item = observed_item_target
        supervisor_config = supervisor.agent_runtime.agent_config
        if clean_inner_session:
            workflow.record_candidate_inner_session(
                clean_observed_id,
                clean_inner_session,
                register_managed=True,
            )
        resolved_observed_id = (
            None if observed_item.status in ("mature", "retired") else clean_observed_id
        )
        workflow.checkpoint.observing_candidate_id = resolved_observed_id
        if raw_decision.action == "observe" and observed_item.status == "exploring":
            is_chinese = contains_cjk(
                revision.task_submission.goal if revision is not None else observed_item.name
            )
            target_label = clean_inner_session or "inner"
            workflow.exploration_pool.update(
                clean_observed_id,
                status="experimenting",
                experimenter_name=supervisor.agent_name,
                experimenter_model=supervisor_config.model,
                experiment_summary=(
                    f"已部署至内层会话 `{target_label}`。"
                    if is_chinese
                    else f"Deployed onto inner session `{target_label}`."
                ),
                record_entry=(
                    f"\n## Supervisor Inner Deployment\n\n"
                    f"Activated on inner session `{clean_inner_session or 'inner'}`.\n"
                ),
            )
    elif raw_decision.action == "observe":
        workflow.checkpoint.observing_candidate_id = None
    if (
        raw_decision.action in ("retire_candidate", "promote_candidate")
        and clean_candidate_id
        and clean_inner_session
    ):
        workflow.record_candidate_inner_session(
            clean_candidate_id,
            clean_inner_session,
            register_managed=True,
        )

    return raw_decision.model_copy(
        update={
            "report_path": published_report_path,
            "active_inner_session": clean_inner_session,
            "observing_candidate_id": resolved_observed_id,
            "candidate_id": clean_candidate_id,
            "analysis_summary": (
                raw_decision.analysis_summary.strip() if raw_decision.analysis_summary else None
            ),
            "experiment_summary": (
                raw_decision.experiment_summary.strip() if raw_decision.experiment_summary else None
            ),
            "confirmed_stop_condition": clean_stop_condition,
        }
    )


def verify_workflow_directory(
    workflow_directory: Path,
    *,
    expected_deleted_paths: Sequence[str | Path] = (),
) -> type[BaseWorkflow]:
    """Verify `<workflow_directory>/workflow.py` imports cleanly and passes mechanical hygiene."""
    resolved = workflow_directory.expanduser().resolve()
    if not resolved.is_dir():
        raise ValueError(f"Workflow directory does not exist: {resolved}")
    workflow_class = load_workflow_class_from_directory(resolved)
    if not getattr(workflow_class, "workflow_name", "").strip():
        raise ValueError(f"{workflow_class.__name__} must define a non-empty `workflow_name`.")
    agent_roles = getattr(workflow_class, "agent_roles", None)
    if not isinstance(agent_roles, Mapping) or not agent_roles:
        raise ValueError(
            f"{workflow_class.__name__} must register at least one role in `agent_roles`."
        )
    for role_key, role_class in agent_roles.items():
        if not isinstance(role_class, type) or not issubclass(role_class, BaseAgent):
            raise TypeError(
                f"{workflow_class.__name__}.agent_roles[{role_key!r}] must subclass `BaseAgent`."
            )
    hygiene_report = check_workflow_hygiene(
        resolved,
        expected_deleted_paths=expected_deleted_paths,
        knowledge_source="builtin",
    )
    if hygiene_report.violations:
        raise ValueError(
            f"Candidate workflow `{resolved}` failed hygiene checks: "
            + "; ".join(hygiene_report.violations)
        )
    return workflow_class


def measure_workflow_prompt_volume(
    workflow_directory: Path,
    *,
    baseline_directory: Path | None = None,
    max_line_chars: int = 900,
) -> dict[str, object]:
    """Measure total `.j2` template bytes and flag >900-char single-line walls vs baseline."""
    prompts_dir = workflow_directory / "prompts"
    template_files = sorted(prompts_dir.rglob("*.j2")) if prompts_dir.is_dir() else []
    total_bytes = 0
    long_lines: list[str] = []
    for template_path in template_files:
        text = template_path.read_text(encoding="utf-8", errors="replace")
        total_bytes += len(text.encode("utf-8"))
        for lineno, raw_line in enumerate(text.splitlines(), start=1):
            if len(raw_line) > max_line_chars:
                rel = template_path.relative_to(workflow_directory).as_posix()
                long_lines.append(f"{rel}:{lineno} ({len(raw_line)} chars)")
                break
    baseline_bytes: int | None = None
    delta_bytes: int | None = None
    if baseline_directory is not None and (baseline_directory / "prompts").is_dir():
        baseline_bytes = sum(
            len(path.read_text(encoding="utf-8", errors="replace").encode("utf-8"))
            for path in (baseline_directory / "prompts").rglob("*.j2")
        )
        delta_bytes = total_bytes - baseline_bytes
    return {
        "template_count": len(template_files),
        "total_bytes": total_bytes,
        "baseline_bytes": baseline_bytes,
        "delta_bytes": delta_bytes,
        "long_lines": long_lines,
    }


def require_candidate_item(workflow: RsiDefaultWorkflow, candidate_id: str) -> ExplorationItem:
    """Fetch `candidate_id` from `ExplorationPool` or raise an actionable `ToolError`."""
    try:
        return workflow.exploration_pool.get(candidate_id)
    except FileNotFoundError as error:
        raise ToolError(f"Candidate #{candidate_id} does not exist in ExplorationPool.") from error


def resolve_parent_workspace_path(
    workflow: RsiDefaultWorkflow,
    item: ExplorationItem,
) -> Path | None:
    """Resolve `item`'s primary parent workflow directory on disk (or `#0` / `None` for cold start)."""
    for parent_id in item.parent_exploration_ids:
        try:
            parent_item = workflow.exploration_pool.get(parent_id)
        except FileNotFoundError:
            parent_item = None
        if (
            parent_item is not None
            and parent_item.code_workspace_path
            and Path(parent_item.code_workspace_path).is_dir()
        ):
            return Path(parent_item.code_workspace_path).resolve()
    if item.exploration_id != BASELINE_ID:
        return workflow.baseline_workspace_path()
    return None


def scaffold_overlay_workflow_directory(
    destination_directory: Path,
    *,
    builtin_name: str,
    builtin_target: str,
    builtin_workflow_class: type[BaseWorkflow],
    source_directory: Path,
) -> None:
    """Scaffold a clean hot-switchable and standalone workflow directory extending any built-in workflow."""
    destination_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    prompts_root = destination_directory / "prompts"
    prompts_root.mkdir(mode=0o700, parents=True, exist_ok=True)

    discovered_role_subdirs: list[str] = ["common"]
    for prompt_dir in getattr(builtin_workflow_class, "prompts_dirs", ()):
        prompt_path = Path(prompt_dir)
        if not prompt_path.is_dir():
            continue
        for child in sorted(prompt_path.iterdir()):
            if (
                child.is_dir()
                and not child.name.startswith(".")
                and child.name != "__pycache__"
                and child.name not in discovered_role_subdirs
            ):
                discovered_role_subdirs.append(child.name)
    if builtin_name in ("task-default", "task-inference"):
        for sidecar_subdir in ("checker", "auditor"):
            if sidecar_subdir not in discovered_role_subdirs:
                discovered_role_subdirs.append(sidecar_subdir)
    for role_subdir in discovered_role_subdirs:
        (prompts_root / role_subdir).mkdir(mode=0o700, parents=True, exist_ok=True)

    module_path, _, base_class_name = builtin_target.partition(":")
    if not module_path or not base_class_name:
        module_path = builtin_workflow_class.__module__
        base_class_name = builtin_workflow_class.__name__
    subclass_name = f"Evolved{base_class_name}"
    has_knowledge_dirs = hasattr(builtin_workflow_class, "knowledge_base_dirs")

    lines = [
        "# SPDX-License-Identifier: Apache-2.0",
        "# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project",
        "",
        f'"""Runnable and hot-switchable workflow candidate derived from `{builtin_name}`."""',
        "",
        "from pathlib import Path",
        "from typing import ClassVar",
        "",
        f"from {module_path} import {base_class_name}",
        "",
        f'__all__ = ["{subclass_name}"]',
        "",
        "WORKFLOW_DIR = Path(__file__).resolve().parent",
        "",
        "",
        f"class {subclass_name}({base_class_name}):",
        f'    """Customize `{base_class_name}` hooks, sibling modules, `prompts/`, and `knowledge_base/`."""',
        "",
        f'    workflow_name = "{builtin_name}"',
        "    prompts_dirs: ClassVar[tuple[Path, ...]] = (",
        '        WORKFLOW_DIR / "prompts",',
        f"        *{base_class_name}.prompts_dirs,",
        "    )",
    ]
    if has_knowledge_dirs:
        lines.extend(
            [
                "    knowledge_base_dirs: ClassVar[tuple[Path, ...]] = (",
                '        WORKFLOW_DIR / "knowledge_base",',
                f"        *{base_class_name}.knowledge_base_dirs,",
                "    )",
            ]
        )
    write_private_text(
        destination_directory / "workflow.py",
        "\n".join(lines) + "\n",
        newline="\n",
    )
    source_knowledge_directory = source_directory / KNOWLEDGE_BASE_DIR_NAME
    if source_knowledge_directory.is_dir():
        copy_knowledge_tree(
            source_knowledge_directory,
            destination_directory / KNOWLEDGE_BASE_DIR_NAME,
        )

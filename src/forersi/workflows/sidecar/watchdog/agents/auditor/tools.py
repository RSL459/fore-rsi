# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Turn submission schemas and validators for `SidecarWatchdogWorkflow`'s `AuditorAgent`."""

from __future__ import annotations

import json
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from forersi.agent_runtimes.saved_transcript import discover_saved_members
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.exploration_pool import ExplorationPool
from forersi.workflow_runtimes.knowledge_base import validate_knowledge_tree
from forersi.workflow_runtimes.session_monitor import filter_non_report_primary_paths
from forersi.workflow_runtimes.types import RequiredText

from .staging import (
    StagedDiffSummary,
    collect_staged_changes,
    resolve_watchdog_path,
)

if TYPE_CHECKING:
    from .agent import AuditorAgent

__all__ = [
    "MatureNodeDemotionSpec",
    "MeasurementInvalidationSpec",
    "QueuedExperimentCancellationSpec",
    "WatchdogAction",
    "WatchdogAuditDecision",
    "WatchdogDeepIssueExcavation",
    "WatchdogInspectionAudit",
    "commit_watchdog_audit",
    "is_urgent_watchdog_incident",
    "validate_staged_knowledge_tree",
    "validate_watchdog_deep_issue_excavation",
    "validate_watchdog_inspection",
]

FORBIDDEN_NUDGE_PREFIXES = ("coordinator", "global/coordinator", "checkers/", "watchdogs/")
URGENT_INCIDENT_MARKERS: tuple[str, ...] = (
    "fast_crash",
    "cleanup_pending",
    "time-weighted multi-unit utilization",
    "stall horizon",
    "hardware",
    "experiment_blocker",
    "execution slots remained idle",
    "process_tree_stall",
)

type WatchdogAction = Literal["observe", "intervene"]


class MeasurementInvalidationSpec(BaseModel):
    """Identify distorted measurements on an exploration node to downgrade to `status='failed'`."""

    model_config = ConfigDict(extra="forbid")

    exploration_item_id: RequiredText = Field(
        description="Target exploration `#ID` whose recorded measurements violated parity or truncated."
    )
    conditions: list[str] | None = Field(
        default=None,
        description="Optional subset of condition names to invalidate (omit to invalidate all conditions on the item).",
    )
    reason: RequiredText = Field(
        description="Primary artifact/log evidence proving truncation, wrong binary, or broken parity."
    )


class MatureNodeDemotionSpec(BaseModel):
    """Identify a tainted non-`#0` `'mature'` node to demote to `'retired'`."""

    model_config = ConfigDict(extra="forbid")

    exploration_item_id: RequiredText = Field(
        description=(
            "Non-`#0` `'mature'` `#ID` (including `adopted_conditions=[]` foundations or qualitative "
            "`design` milestones) that violated task/`operator_intent.md` rules, copied precompiled "
            "artifacts instead of editable source, leaked evaluation splits, or failed deliverable craft."
        )
    )
    reason: RequiredText = Field(
        description="Primary file/artifact/transcript evidence justifying demotion from `'mature'` to `'retired'`."
    )


class QueuedExperimentCancellationSpec(BaseModel):
    """Identify an unstarted `queued_for_experiment` item to retire from the pending queue."""

    model_config = ConfigDict(extra="forbid")

    exploration_item_id: RequiredText = Field(
        description="Unstarted `queued_for_experiment` `#ID` (never `#0` or an active running job)."
    )
    reason: RequiredText = Field(
        description="Concrete reason for retiring the queued item (duplicate collision, broken spec, or falsified premise)."
    )


class WatchdogInspectionAudit(BaseModel):
    """Step-1 primary evidence inspection, contract check, all-role health, and portfolio diagnosis."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_watchdog_inspection"

    inspected_paths: list[str] = Field(
        default_factory=list,
        description=(
            "Primary transcripts, `artifacts/`, `shared/` harnesses, `operator_intent.md`, "
            "checkouts, `knowledge_base/` files, or `lineage.sqlite3` paths inspected directly."
        ),
    )
    contract_and_intent_audit: str = Field(
        default="",
        description=(
            "Check of hard rules in `task_file` and `shared/operator_intent.md` (editable source "
            "vs precompiled shortcuts, split leak-freedom, baseline parity, and whether `Checker` "
            "let any substandard `mature` node slip through)."
        ),
    )
    evaluation_complete_and_accurate: bool = Field(
        description="True when `#0` and candidate evaluations satisfy 100% workload or deliverable parity without truncation or leakage."
    )
    inaccurate_node_ids: list[str] = Field(
        default_factory=list,
        description="Exploration `#ID`s whose recorded `valid`/`reference` measurements violated parity, truncated early, or leaked target data.",
    )
    tainted_mature_node_ids: list[str] = Field(
        default_factory=list,
        description="Non-`#0` `'mature'` `#ID`s that violated task/`operator_intent.md` contracts or deliverable standards.",
    )
    abandoned_fixable_failure_ids: list[str] = Field(
        default_factory=list,
        description="Exploration `#ID`s where fixable startup/script/environment failures were abandoned without repair.",
    )
    external_sota_and_ceiling_notes: str = Field(
        default="",
        description=(
            "Optional external SOTA, `--reference` heritage, or physical/mathematical ceiling "
            "check — populate on Wave-1 foundation launch or when the team hits a plateau or new bottleneck."
        ),
    )
    frontier_depth_and_plateau_diagnosis: RequiredText = Field(
        description=(
            "Whether branches pursue high-ceiling breakthroughs (protecting genuine deep work) "
            "or spin in shallow micro-tweaks, plus any Explorer/Experimenter/Checker drift."
        )
    )
    unmerged_component_synthesis_diagnosis: str = Field(
        default="",
        description="Whether distinct `mature` or `reference` leaders hold complementary wins needing multi-parent synthesis.",
    )
    screening_speed_and_resource_diagnosis: str = Field(
        default="",
        description="Health of `shared/` fast pre-screens, runbooks, execution resources, role quotas, duplicate queue items, and `knowledge_base/` accuracy.",
    )
    unstaffed_or_neglected_objectives: list[str] = Field(
        default_factory=list,
        description="High-sensitivity sub-objectives or bottleneck components currently left with zero active Explorers.",
    )
    unmerged_leader_ids: list[str] = Field(
        default_factory=list,
        description="Distinct `mature` or `reference`-leading `#ID`s holding orthogonal unmerged wins.",
    )
    stagnating_in_shallow_tweaks: bool = Field(
        default=False,
        description="True when 3+ settled nodes cluster around minor variations without substantive frontier progress.",
    )
    discovered_issues: list[str] = Field(
        default_factory=list,
        description="Every concrete contract, role-health, portfolio, resource, or `knowledge_base/` issue spotted in Step 1.",
    )
    summary: RequiredText = Field(
        description="Factual summary of primary transcript, artifact, contract, and team dynamics findings."
    )


class WatchdogDeepIssueExcavation(BaseModel):
    """Conditional Step-2 canary excavation across untouched roles, earlier nodes, and `knowledge_base/`."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_watchdog_deep_issue_excavation"

    additional_inspected_paths: list[str] = Field(
        default_factory=list,
        description="Additional untouched role transcripts, earlier node records, `shared/` scripts, or `knowledge_base/` files inspected.",
    )
    earlier_missed_issues: list[str] = Field(
        default_factory=list,
        description="Sibling or earlier-node defects uncovered by treating the initial finding as a canary.",
    )
    cleared_false_alarm_ids: list[str] = Field(
        default_factory=list,
        description="Optional Step-1 `inaccurate_node_ids` or `tainted_mature_node_ids` disproved by deeper inspection.",
    )
    deeper_root_cause: RequiredText = Field(
        description="Underlying root cause explaining why the quality lapse, `Checker` miss, plateau, or unmerged gap occurred."
    )
    planned_actions: list[str] = Field(
        default_factory=list,
        description="Concrete `nudges`, `requested_directions`, staged `shared/`/`knowledge_base/` edits, or pool/quota repairs for settlement.",
    )


class WatchdogAuditDecision(BaseModel):
    """Final Watchdog oversight report, wakeup schedule, and staged/live action submission."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_watchdog_audit"

    action: WatchdogAction = Field(
        description=(
            "`'observe'` to publish the review directly without waking `Checker` (including peer "
            "`nudges` and companion `requested_directions`); `'intervene'` whenever staging edits "
            "under `<staging_root>/{shared,knowledge_base}/`, invalidating measurements, demoting "
            "tainted `mature` nodes, cancelling queued experiments, or rebalancing quotas/resources "
            "so blind `Checker` verifies them before commit."
        )
    )
    summary: RequiredText = Field(
        description="Concise 1–3 sentence factual summary of progress, dominant drag, and actions taken."
    )
    nudges: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Optional direct peer guidance keyed by plain `<workgroup>/<agent>` (e.g. "
            "`explorers/explorer-2`, `experimenters/experimenter-1`; never Coordinator or Checker)."
        ),
    )
    modified_paths: list[str] = Field(
        default_factory=list,
        description=(
            "Relative paths edited inside `<staging_root>/` (`shared/...` or `knowledge_base/...`). "
            "Auto-populated from the staged directory diff; never `.workflow-switch` or `workspaces/`."
        ),
    )
    invalidate_measurements: list[MeasurementInvalidationSpec] = Field(
        default_factory=list,
        description="Distorted measurements to downgrade via `ExplorationPool.invalidate_measurements`.",
    )
    demote_mature_nodes: list[MatureNodeDemotionSpec] = Field(
        default_factory=list,
        description="Tainted non-`#0` `'mature'` nodes to demote to `'retired'`.",
    )
    cancel_queued_experiments: list[QueuedExperimentCancellationSpec] = Field(
        default_factory=list,
        description="Unstarted `queued_for_experiment` items to retire from the pending queue.",
    )
    role_quotas: dict[str, int | Literal["unlimited"]] | None = Field(
        default=None,
        description="Optional live quota scaling across `Explorer`, `Checker`, or `Experimenter`.",
    )
    role_allocations: dict[str, list[AgentAllocation]] | None = Field(
        default=None,
        description="Optional full model allocation rebalance across `Explorer`, `Checker`, or `Experimenter`.",
    )
    experiment_resource_units: dict[str, str] | None = Field(
        default=None,
        description="Optional live `experiment_resources.units` map matching verified execution resources.",
    )
    requested_directions: list[str] = Field(
        default_factory=list,
        description="High-leverage orthogonal or multi-parent synthesis directions to enqueue on stagnation.",
    )
    next_review_after_seconds: int | None = Field(
        default=None,
        ge=300,
        description=(
            "Optional fallback timer ceiling in seconds (>= 300); omit (`None`) to inherit the "
            "session's `watchdog_interval_seconds` (default 1800s)."
        ),
    )
    wake_after_settled_nodes: int | None = Field(
        default=4,
        ge=1,
        description="Optional number of newly settled candidate nodes (>= 1) triggering an earlier wakeup.",
    )


def is_urgent_watchdog_incident(wake_reasons: Sequence[str]) -> bool:
    """Return `True` only for real crash/stall/hardware/utilization emergencies (never plateaus)."""
    for reason in wake_reasons:
        lowered = reason.lower()
        if any(marker in lowered for marker in URGENT_INCIDENT_MARKERS):
            return True
    return False


def validate_watchdog_inspection(
    auditor: AuditorAgent,
    inspection: WatchdogInspectionAudit,
    *,
    target_dir: Path,
    has_target_records: bool,
) -> WatchdogInspectionAudit:
    """Require Step 1 to read real primary target files and keep parity flags consistent."""
    _ = auditor
    verified_paths = resolve_existing_watchdog_paths(
        inspection.inspected_paths,
        target_dir=target_dir,
    )
    if has_target_records and not verified_paths:
        raise ToolError(
            "Target session records exist on disk, but `inspected_paths` contains no existing files; "
            "read primary transcripts, `artifacts/`, `shared/` harnesses, or `lineage.sqlite3` directly."
        )
    if verified_paths and not filter_non_report_primary_paths(verified_paths):
        raise ToolError(
            "`inspected_paths` lists only derived summary reports (`report.md`, `frontier_brief.md`, "
            "`record.md`, `experiment_report.md`, or `watchdog/` digests). Inspect underlying "
            "`runtime/harnesses/` transcripts, `lineage.sqlite3`, raw `artifacts/`, `shared/` "
            "harnesses, or candidate workspaces directly."
        )
    inaccurate_ids = normalize_watchdog_node_ids(inspection.inaccurate_node_ids)
    if inaccurate_ids and inspection.evaluation_complete_and_accurate:
        raise ToolError(
            "Set `evaluation_complete_and_accurate=False` whenever `inaccurate_node_ids` is non-empty."
        )
    tainted_mature_ids = [
        node_id
        for node_id in normalize_watchdog_node_ids(inspection.tainted_mature_node_ids)
        if node_id != BASELINE_ID
    ]
    return inspection.model_copy(
        update={
            "inspected_paths": verified_paths
            or [path.strip() for path in inspection.inspected_paths if path and path.strip()],
            "inaccurate_node_ids": inaccurate_ids,
            "tainted_mature_node_ids": tainted_mature_ids,
            "abandoned_fixable_failure_ids": normalize_watchdog_node_ids(
                inspection.abandoned_fixable_failure_ids
            ),
            "unstaffed_or_neglected_objectives": [
                obj.strip()
                for obj in inspection.unstaffed_or_neglected_objectives
                if obj and obj.strip()
            ],
            "unmerged_leader_ids": normalize_watchdog_node_ids(inspection.unmerged_leader_ids),
            "discovered_issues": [
                issue.strip() for issue in inspection.discovered_issues if issue and issue.strip()
            ],
        }
    )


def validate_watchdog_deep_issue_excavation(
    auditor: AuditorAgent,
    excavation: WatchdogDeepIssueExcavation,
    *,
    target_dir: Path,
    has_target_records: bool,
) -> WatchdogDeepIssueExcavation:
    """Require Step 2 canary excavation to inspect untouched primary records on disk."""
    _ = auditor
    verified_paths = resolve_existing_watchdog_paths(
        excavation.additional_inspected_paths,
        target_dir=target_dir,
    )
    if has_target_records and not verified_paths:
        raise ToolError(
            "Step-2 excavation requires inspecting untouched role transcripts, earlier node records, "
            "`shared/` scripts, or `knowledge_base/` files on disk; list existing paths in `additional_inspected_paths`."
        )
    if verified_paths and not filter_non_report_primary_paths(verified_paths):
        raise ToolError(
            "`additional_inspected_paths` lists only derived summary reports; inspect untouched "
            "`runtime/harnesses/` transcripts, `shared/` scripts, raw `artifacts/`, candidate checkouts, "
            "or `knowledge_base/` entries directly."
        )
    return excavation.model_copy(
        update={
            "additional_inspected_paths": verified_paths
            or [
                path.strip()
                for path in excavation.additional_inspected_paths
                if path and path.strip()
            ],
            "earlier_missed_issues": [
                issue.strip()
                for issue in excavation.earlier_missed_issues
                if issue and issue.strip()
            ],
            "cleared_false_alarm_ids": normalize_watchdog_node_ids(
                excavation.cleared_false_alarm_ids
            ),
            "planned_actions": [
                action.strip() for action in excavation.planned_actions if action and action.strip()
            ],
        }
    )


def commit_watchdog_audit(
    auditor: AuditorAgent,
    decision: WatchdogAuditDecision,
) -> WatchdogAuditDecision:
    """Validate `decision` against staged file diffs, single-owner scope, nudges, and target stores."""
    workflow = auditor.workflow
    target_dir = workflow.resolve_target_session_dir()
    if target_dir is None:
        raise ToolError("Target session directory could not be resolved.")

    reject_disallowed_declared_paths(
        decision.modified_paths,
        target_dir=target_dir,
        staging_root=(
            auditor.current_staging.staging_root if auditor.current_staging is not None else None
        ),
    )
    staged_diff = (
        collect_staged_changes(auditor.current_staging)
        if auditor.current_staging is not None
        else StagedDiffSummary()
    )
    if decision.modified_paths and not staged_diff.has_changes:
        raise ToolError(
            "Listed `modified_paths` were not changed inside the staging directory. "
            "Write file edits strictly inside `<staging_root>/shared/` or `<staging_root>/knowledge_base/` "
            "(never directly under `<target_session>`), or clear `modified_paths` if no files were edited."
        )
    cleaned_modified_paths = list(staged_diff.all_relative_paths)

    clean_nudges = normalize_watchdog_nudges(auditor, decision.nudges, target_dir)
    clean_directions = [
        direction.strip()
        for direction in decision.requested_directions
        if direction and direction.strip()
    ]
    has_rebalance = bool(
        decision.role_quotas
        or decision.role_allocations
        or decision.experiment_resource_units is not None
    )
    has_state_mutation = bool(
        cleaned_modified_paths
        or decision.invalidate_measurements
        or decision.demote_mature_nodes
        or decision.cancel_queued_experiments
        or has_rebalance
    )
    has_any_intervention = bool(has_state_mutation or clean_directions)

    if decision.action == "observe" and has_state_mutation:
        raise ToolError(
            "Staged file modifications (`shared/`, `knowledge_base/`) and state-mutating interventions "
            "(`invalidate_measurements`, `demote_mature_nodes`, `cancel_queued_experiments`, or "
            "quota/resource rebalancing) require `action='intervene'` so blind `Checker` verifies "
            "them before commit. (`nudges` and `requested_directions` may be submitted on `action='observe'`.)"
        )
    if decision.action == "intervene" and not has_any_intervention:
        raise ToolError(
            "`action='intervene'` requires at least one concrete intervention (staged file edits, "
            "`invalidate_measurements`, `demote_mature_nodes`, `cancel_queued_experiments`, "
            "quota/resource rebalancing, or `requested_directions`); use `action='observe'` for "
            "observational reviews and peer `nudges`."
        )

    if (
        staged_diff.touches_knowledge_base
        and auditor.current_staging is not None
        and any(auditor.current_staging.knowledge_base_dir.rglob("*"))
    ):
        validate_staged_knowledge_tree(auditor.current_staging.knowledge_base_dir)

    parent = workflow.attached_parent
    target_pool = (
        parent.exploration_pool
        if parent is not None
        else (
            ExplorationPool(target_dir, read_only=True)
            if (target_dir / "explorations" / "lineage.sqlite3").is_file()
            else None
        )
    )
    normalized_invalidations, normalized_demotions, normalized_cancels = (
        validate_watchdog_pool_mutations(decision, target_pool)
    )
    verify_watchdog_integrity_findings(
        auditor,
        decision,
        target_pool=target_pool,
        normalized_invalidations=normalized_invalidations,
        normalized_demotions=normalized_demotions,
    )

    if parent is None and (decision.cancel_queued_experiments or has_rebalance or clean_directions):
        raise ToolError(
            "Standalone `sidecar-watchdog` operates over saved/external session files and supports "
            "staged `shared/` & `knowledge_base/` edits, `invalidate_measurements`, "
            "`demote_mature_nodes`, and `nudges`; live queue cancellation, quota rebalancing, and "
            "`requested_directions` require companion mode."
        )

    if parent is not None and has_rebalance:
        validator = getattr(parent, "validate_watchdog_rebalance_inputs", None)
        if callable(validator):
            try:
                validator(
                    role_quotas=decision.role_quotas,
                    role_allocations=decision.role_allocations,
                    experiment_resource_units=decision.experiment_resource_units,
                )
            except ValueError as error:
                raise ToolError(str(error)) from error

    draft_path = auditor.current_draft_report_path
    if draft_path is not None and (not draft_path.is_file() or draft_path.stat().st_size == 0):
        draft_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(
            draft_path,
            f"# Watchdog Review #{auditor.review_number}\n\n{decision.summary}\n",
        )

    return decision.model_copy(
        update={
            "nudges": clean_nudges,
            "modified_paths": cleaned_modified_paths,
            "invalidate_measurements": normalized_invalidations,
            "demote_mature_nodes": normalized_demotions,
            "cancel_queued_experiments": normalized_cancels,
            "requested_directions": clean_directions,
        }
    )


def validate_staged_knowledge_tree(knowledge_base_directory: Path) -> None:
    """Validate structural `index.md` and article schema parity on a staged `knowledge_base/`."""
    resolved = knowledge_base_directory.expanduser().resolve()
    if not resolved.is_dir():
        raise ToolError(f"`knowledge_base/` directory does not exist: {resolved}")
    try:
        validate_knowledge_tree(resolved, source="session")
    except ValueError as error:
        raise ToolError(f"`knowledge_base/` validation failed at `{resolved}`: {error}") from error


def reject_disallowed_declared_paths(
    raw_paths: Sequence[str],
    *,
    target_dir: Path | None = None,
    staging_root: Path | None = None,
) -> None:
    """Reject `.workflow-switch` (Layer-2 owned) and `workspaces/` (Explorer owned) edits."""
    resolved_bases = tuple(
        base.expanduser().resolve() for base in (staging_root, target_dir) if base is not None
    )
    for raw_path in raw_paths:
        normalized = raw_path.strip().replace("\\", "/")
        if not normalized:
            continue
        if ".workflow-switch" in normalized:
            raise ToolError(
                "Watchdog does not write `runtime/.workflow-switch`: Layer-2 `rsi-default` "
                "exclusively owns workflow code changes and live switches. Record workflow "
                "improvement recommendations in your review report instead."
            )
        candidate = Path(normalized)
        rel_parts: tuple[str, ...] = candidate.parts
        if candidate.is_absolute() and resolved_bases:
            resolved_candidate = candidate.expanduser().resolve()
            for base in resolved_bases:
                if resolved_candidate.is_relative_to(base):
                    rel_parts = resolved_candidate.relative_to(base).parts
                    break
        if "workspaces" in rel_parts:
            raise ToolError(
                f"Watchdog cannot edit candidate workspace path `{raw_path}` directly: Explorers "
                "own candidate workspaces. Steer Explorers via `nudges`/`requested_directions` or "
                "demote/invalidate broken nodes instead."
            )


def normalize_watchdog_nudges(
    auditor: AuditorAgent,
    raw_nudges: dict[str, str],
    target_dir: Path,
) -> dict[str, str]:
    """Validate and normalize `<workgroup>/<agent>` peer nudge recipients."""
    valid_workgroups = allowed_nudge_workgroups(auditor, target_dir)
    clean_nudges: dict[str, str] = {}
    for raw_target, raw_message in raw_nudges.items():
        target = raw_target.strip().strip("'\"`").strip()
        message = raw_message.strip()
        if not target or not message:
            continue
        lowered = target.lower()
        if (
            lowered.startswith(FORBIDDEN_NUDGE_PREFIXES)
            or "/checker-" in lowered
            or lowered.startswith(("checker-", "auditor-"))
        ):
            raise ToolError(
                f"Watchdog nudges cannot target Coordinator, Checker, or Watchdog (`{target}`); "
                "address working teammates such as `explorers/explorer-1` or `experimenters/experimenter-1`."
            )
        if "/" in target:
            workgroup_prefix, member_name = target.split("/", 1)
            if (
                not workgroup_prefix.strip()
                or not member_name.strip()
                or workgroup_prefix.strip() not in valid_workgroups
            ):
                raise ToolError(
                    f"Unknown Watchdog nudge workgroup in `{target}`; use plain `<workgroup>/<agent>` "
                    f"under {sorted(valid_workgroups)} (for example `explorers/explorer-1`)."
                )
        clean_nudges[target] = message
    return clean_nudges


def validate_watchdog_pool_mutations(
    decision: WatchdogAuditDecision,
    target_pool: ExplorationPool | None,
) -> tuple[
    list[MeasurementInvalidationSpec],
    list[MatureNodeDemotionSpec],
    list[QueuedExperimentCancellationSpec],
]:
    """Validate and normalize measurement invalidations, mature demotions, and queue cancellations."""
    normalized_invalidations: list[MeasurementInvalidationSpec] = []
    for invalidation in decision.invalidate_measurements:
        item_id = invalidation.exploration_item_id.strip().lstrip("#").strip()
        if not item_id:
            raise ToolError("`invalidate_measurements.exploration_item_id` must not be empty.")
        if target_pool is not None:
            try:
                target_pool.get(item_id)
            except FileNotFoundError as error:
                raise ToolError(
                    f"Exploration #{item_id} does not exist in target ExplorationPool."
                ) from error
        normalized_invalidations.append(
            invalidation.model_copy(update={"exploration_item_id": item_id})
        )

    normalized_demotions: list[MatureNodeDemotionSpec] = []
    for demotion in decision.demote_mature_nodes:
        item_id = demotion.exploration_item_id.strip().lstrip("#").strip()
        if not item_id or item_id == BASELINE_ID:
            raise ToolError(
                "Cannot demote baseline `#0` via `demote_mature_nodes`; repair `#0` through the team."
            )
        if target_pool is not None:
            try:
                demote_target = target_pool.get(item_id)
            except FileNotFoundError as error:
                raise ToolError(
                    f"Exploration #{item_id} does not exist in target ExplorationPool."
                ) from error
            if demote_target.status != "mature":
                raise ToolError(
                    f"Exploration #{item_id} has status {demote_target.status!r}; `demote_mature_nodes` applies only to `'mature'` items."
                )
        normalized_demotions.append(demotion.model_copy(update={"exploration_item_id": item_id}))

    normalized_cancels: list[QueuedExperimentCancellationSpec] = []
    for cancel in decision.cancel_queued_experiments:
        item_id = cancel.exploration_item_id.strip().lstrip("#").strip()
        if not item_id or item_id == BASELINE_ID:
            raise ToolError("Cannot cancel baseline `#0` from the experiment queue.")
        if target_pool is not None:
            try:
                item = target_pool.get(item_id)
            except FileNotFoundError as error:
                raise ToolError(
                    f"Exploration #{item_id} does not exist in ExplorationPool."
                ) from error
            if item.status != "queued_for_experiment":
                raise ToolError(
                    f"Exploration #{item_id} has status {item.status!r}; only unstarted `'queued_for_experiment'` items can be cancelled."
                )
        normalized_cancels.append(cancel.model_copy(update={"exploration_item_id": item_id}))

    return normalized_invalidations, normalized_demotions, normalized_cancels


def verify_watchdog_integrity_findings(
    auditor: AuditorAgent,
    decision: WatchdogAuditDecision,
    *,
    target_pool: ExplorationPool | None,
    normalized_invalidations: list[MeasurementInvalidationSpec],
    normalized_demotions: list[MatureNodeDemotionSpec],
) -> None:
    """Require confirmed Step-1 inaccurate measurements or tainted mature nodes to be addressed."""
    if auditor.current_inspection is None:
        return
    cleared_ids = set(
        normalize_watchdog_node_ids(auditor.current_excavation.cleared_false_alarm_ids)
        if auditor.current_excavation is not None
        else ()
    )
    demoted_ids = {demotion.exploration_item_id for demotion in normalized_demotions}
    invalidated_ids = {
        invalidation.exploration_item_id for invalidation in normalized_invalidations
    } | demoted_ids

    if auditor.current_inspection.inaccurate_node_ids:
        required_invalidation_ids: list[str] = []
        for node_id in normalize_watchdog_node_ids(auditor.current_inspection.inaccurate_node_ids):
            if node_id in cleared_ids:
                continue
            if target_pool is None:
                required_invalidation_ids.append(node_id)
                continue
            try:
                target_item = target_pool.get(node_id)
            except FileNotFoundError:
                continue
            if any(
                measurement.status in ("valid", "reference")
                for measurement in target_item.measurements
            ):
                required_invalidation_ids.append(node_id)
        missing_invalidations = [
            node_id for node_id in required_invalidation_ids if node_id not in invalidated_ids
        ]
        if required_invalidation_ids and (decision.action != "intervene" or missing_invalidations):
            targets = missing_invalidations or required_invalidation_ids
            raise ToolError(
                "Step-1 `inaccurate_node_ids` identified distorted active measurements on "
                f"{targets!r}; submit `action='intervene'` with "
                f"`invalidate_measurements` (or `demote_mature_nodes`) covering {targets!r}."
            )

    if auditor.current_inspection.tainted_mature_node_ids:
        required_demotion_ids: list[str] = []
        for node_id in normalize_watchdog_node_ids(
            auditor.current_inspection.tainted_mature_node_ids
        ):
            if node_id == BASELINE_ID or node_id in cleared_ids:
                continue
            if target_pool is None:
                required_demotion_ids.append(node_id)
                continue
            try:
                target_item = target_pool.get(node_id)
            except FileNotFoundError:
                continue
            if target_item.status == "mature":
                required_demotion_ids.append(node_id)
        missing_demotions = [
            node_id for node_id in required_demotion_ids if node_id not in demoted_ids
        ]
        if required_demotion_ids and (decision.action != "intervene" or missing_demotions):
            targets = missing_demotions or required_demotion_ids
            raise ToolError(
                "Step-1 `tainted_mature_node_ids` identified tainted `'mature'` promotions on "
                f"{targets!r}; submit `action='intervene'` with `demote_mature_nodes` covering {targets!r}."
            )


def resolve_existing_watchdog_paths(
    raw_paths: list[str],
    *,
    target_dir: Path | None = None,
) -> list[str]:
    """Return existing resolved disk paths from `raw_paths`."""
    verified_paths: list[str] = []
    for raw_path in raw_paths:
        cleaned = raw_path.strip()
        if not cleaned:
            continue
        candidate_path = resolve_watchdog_path(cleaned, target_dir=target_dir)
        if candidate_path.exists():
            verified_paths.append(str(candidate_path.resolve()))
    return verified_paths


def normalize_watchdog_node_ids(raw_ids: list[str]) -> list[str]:
    """Normalize exploration `#ID` strings into deduplicated bare IDs."""
    normalized: list[str] = []
    for raw_id in raw_ids:
        cleaned = raw_id.strip().lstrip("#").strip()
        if cleaned and cleaned not in normalized:
            normalized.append(cleaned)
    return normalized


def allowed_nudge_workgroups(auditor: AuditorAgent, target_dir: Path) -> set[str]:
    """Return valid working-teammate `<workgroup>` names for `nudges` on `target_dir`."""
    forbidden = {"global", "checkers", "watchdogs", "auditors", "workgroups", "direct"}
    allowed: set[str] = {"explorers", "experimenters"}
    parent = auditor.workflow.attached_parent
    if parent is not None:
        forbidden.add(parent.config.GLOBAL_WORKGROUP_NAME)
        for workgroup_name in parent.workgroups.workgroups_by_name:
            if workgroup_name not in forbidden:
                allowed.add(workgroup_name)

    with suppress(OSError):
        for workgroup_name, _ in discover_saved_members(target_dir):
            if workgroup_name and workgroup_name not in forbidden:
                allowed.add(workgroup_name)

    states_path = target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
    if states_path.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            raw_states = json.loads(states_path.read_text(encoding="utf-8"))
            if isinstance(raw_states, dict):
                for member_entry in raw_states.get("members", ()) or ():
                    if isinstance(member_entry, dict):
                        workgroup_name = str(member_entry.get("workgroup") or "").strip()
                        if workgroup_name and workgroup_name not in forbidden:
                            allowed.add(workgroup_name)

    shared_workgroups_dir = target_dir / "shared" / "workgroups"
    if shared_workgroups_dir.is_dir():
        with suppress(OSError):
            for child in shared_workgroups_dir.iterdir():
                if child.is_dir() and child.name not in forbidden:
                    allowed.add(child.name)

    workgroup_messages_dir = target_dir / "shared" / "messages" / "workgroups"
    if workgroup_messages_dir.is_dir():
        with suppress(OSError):
            for child in workgroup_messages_dir.iterdir():
                if child.is_file() and child.suffix == ".md" and child.stem not in forbidden:
                    allowed.add(child.stem)

    direct_messages_dir = target_dir / "shared" / "messages" / "direct"
    if direct_messages_dir.is_dir():
        with suppress(OSError):
            for child in direct_messages_dir.iterdir():
                if child.is_file() and child.suffix == ".md" and "--" in child.stem:
                    workgroup_prefix = child.stem.split("--", 1)[0].strip()
                    if workgroup_prefix and workgroup_prefix not in forbidden:
                        allowed.add(workgroup_prefix)
    return allowed

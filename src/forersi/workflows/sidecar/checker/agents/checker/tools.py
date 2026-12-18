# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Structured submission schemas and deterministic validators for `SidecarCheckerWorkflow`'s `CheckerAgent`."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.session_monitor import filter_non_report_primary_paths
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.types import RequiredText
from forersi.workflow_runtimes.workspace_provisioning import (
    compute_workspace_fingerprint,
    validate_deliverable_workspace_fingerprint,
)

__all__ = [
    "ConclusionValidator",
    "PublicationCandidateSpec",
    "PublicationCheck",
    "PublicationVerdict",
    "ReferenceCheckDecision",
    "TaskStopConfirmation",
    "commit_publication_check",
    "normalize_item_id",
    "validate_publication_check",
]

type ConclusionValidator = Callable[..., None]


class ReferenceCheckDecision(BaseModel):
    """Submit the blind verification verdict for a `--reference` frontier adoption plan."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_reference_check"

    approved: bool = Field(
        description=(
            "True only when every adopted node's workspace/patch, benchmark parity with the current "
            "task revision, and provenance hold cleanly without stale or incompatible assumptions."
        )
    )
    reason: RequiredText = Field(
        description="Audit justification, or specific defects requiring revision when `approved=False`."
    )


class PublicationCandidateSpec(BaseModel):
    """Immutable metadata for one candidate item inside a blind `Checker` publication batch."""

    model_config = ConfigDict(extra="forbid")

    item_id: str
    publish: bool
    is_finish: bool = False
    is_baseline: bool = False
    conclusion: str = ""


class PublicationVerdict(BaseModel):
    """Audit verdict for one exploration item in a `PublicationCheck` batch."""

    model_config = ConfigDict(extra="forbid")

    exploration_item_id: RequiredText = Field(
        description="Exact exploration item ID being judged (e.g. '0', '1', '12')."
    )
    approved: bool = Field(
        description=(
            "True when the candidate's claims, invariants, code quality, and measurement parity hold "
            "(either advancing at least one condition or landing a verified clean architectural / "
            "component / evaluation-turnaround foundation milestone with `adopted_conditions=[]`)."
        )
    )
    made_progress: bool = Field(
        description="True when the branch yielded a verified metric gain, foundation milestone, or new quantitative insight."
    )
    adopted_conditions: list[str] | None = Field(
        default=None,
        description=(
            "Optional override of the candidate's `adopted_conditions` on `approved=True` non-baseline "
            "`publish=True` items: omit (`None`) to accept the author's proposed `adopted_conditions` "
            "unchanged, pass a subset of `adoptable_conditions` to narrow condition adoption, or pass "
            "`[]` for a foundation stepping stone."
        ),
    )
    invalidate_measurements: bool = Field(
        default=False,
        description=(
            "Set True only when `approved=False` and recorded measurements on this node are distorted "
            "(truncated workload, wrong condition/dataset, leaked target, or broken parity) and must "
            "be downgraded to `status='failed'`."
        ),
    )
    independent_reconstruction: str = Field(
        default="",
        description="Independent reconstruction from raw diffs and logs of what changed and why it works.",
    )
    adversarial_probe_attempted: str = Field(
        default="",
        description="Concrete boundary, parity, or failure probe attempted to challenge the candidate.",
    )
    inspected_primary_paths: list[str] = Field(
        default_factory=list,
        description=(
            "Underlying candidate/parent source files, `workspace.patch`, `shared/` scripts, or raw "
            "`artifacts/` outputs inspected directly (never `record.md` or `experiment_report.md` alone)."
        ),
    )
    followup_notes: list[str] = Field(
        default_factory=list,
        description="Optional non-blocking improvements permitted alongside `approved=True`.",
    )
    reason: RequiredText = Field(
        description=(
            "Quantitative causal audit findings, forward boundary analysis, and concrete rework "
            "instructions when `approved=False`."
        )
    )


class TaskStopConfirmation(BaseModel):
    """Optional whole-task `stop_conditions` confirmation attached to an approved `is_finish` batch."""

    model_config = ConfigDict(extra="forbid")

    stop_condition: RequiredText = Field(
        description="Exact string from `constraints.stop_conditions` verified by primary evidence."
    )
    reason: RequiredText = Field(
        description="Primary quantitative evidence proving the declared stop condition holds."
    )


class PublicationCheck(BaseModel):
    """Submit independent blind `Checker` verdicts for all candidates in the active review batch."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_publication_check"

    verdicts: list[PublicationVerdict] = Field(
        min_length=1,
        description="One `PublicationVerdict` per candidate in the active review batch.",
    )
    stop_confirmation: TaskStopConfirmation | None = Field(
        default=None,
        description=(
            "Populate only when approving an `is_finish=True` candidate that genuinely satisfies an "
            "exact string declared in `constraints.stop_conditions`."
        ),
    )


def normalize_item_id(raw_id: str) -> str:
    """Strip whitespace and any leading `#` prefix from an exploration item ID."""
    cleaned = raw_id.strip()
    return cleaned[1:].strip() if cleaned.startswith("#") else cleaned


def validate_publication_check(
    *,
    target_pool: ExplorationPool,
    target_revision: TaskRevision,
    active_specs: Sequence[PublicationCandidateSpec],
    submission: PublicationCheck,
    validate_conclusion_fn: ConclusionValidator | None = None,
    enforce_workspace_fingerprint: bool = True,
    current_fingerprints: Mapping[str, str | None] | None = None,
) -> PublicationCheck:
    """Deterministically validate `PublicationCheck` coverage, condition parity, and stop contracts."""
    spec_by_id = {spec.item_id: spec for spec in active_specs}
    expected_ids = list(spec_by_id)
    seen_ids: set[str] = set()
    normalized_verdicts: list[PublicationVerdict] = []

    for verdict in submission.verdicts:
        cid = normalize_item_id(verdict.exploration_item_id)
        if cid not in spec_by_id:
            raise ToolError(
                f"Unexpected `exploration_item_id` {verdict.exploration_item_id!r}; "
                f"expected exact coverage of {expected_ids!r}."
            )
        if cid in seen_ids:
            raise ToolError(f"Duplicate verdict submitted for exploration #{cid}.")
        seen_ids.add(cid)

        spec = spec_by_id[cid]
        if verdict.approved and verdict.invalidate_measurements:
            raise ToolError(
                f"Cannot set `invalidate_measurements=True` when approving exploration #{cid}."
            )
        cleaned_primary_paths = [
            path.strip() for path in verdict.inspected_primary_paths if path and path.strip()
        ]
        if cleaned_primary_paths and not filter_non_report_primary_paths(cleaned_primary_paths):
            raise ToolError(
                f"Exploration #{cid} `inspected_primary_paths` lists only derived summary reports "
                "(`record.md`, `experiment_report.md`, `report.md`, or `frontier_brief.md`); "
                "inspect underlying source files, `shared/` scripts, or raw `artifacts/` directly."
            )

        item: ExplorationItem = target_pool.get(cid)
        raw_adopted = (
            item.adopted_conditions
            if verdict.adopted_conditions is None
            else verdict.adopted_conditions
        )
        clean_adopted = list(
            dict.fromkeys(cond.strip() for cond in raw_adopted if cond and cond.strip())
        )
        if not verdict.approved or not spec.publish or spec.is_baseline:
            if spec.is_baseline and verdict.adopted_conditions is not None and clean_adopted:
                raise ToolError(
                    "Baseline #0 establishes the reference frontier directly; omit `adopted_conditions` or pass `[]`."
                )
            clean_adopted = []
        else:
            adoptable = set(item.adoptable_conditions)
            invalid_named = [cond for cond in clean_adopted if cond not in adoptable]
            if invalid_named:
                raise ToolError(
                    f"Exploration #{cid} `adopted_conditions` names condition(s) {invalid_named!r} "
                    f"outside `adoptable_conditions` ({sorted(adoptable)!r}; pass `[]` for "
                    "a verified component/architectural or evaluation-turnaround foundation milestone)."
                )

        if (
            enforce_workspace_fingerprint
            and verdict.approved
            and not spec.is_baseline
            and (spec.publish or spec.is_finish)
        ):
            checkout_path = Path(item.code_workspace_path) if item.code_workspace_path else None
            has_expected_fp = (
                item.verified_workspace_fingerprint is not None
                or item.submitted_workspace_fingerprint is not None
            )
            current_fp: str | None = None
            if has_expected_fp and checkout_path is not None and checkout_path.is_dir():
                current_fp = (
                    current_fingerprints[cid]
                    if current_fingerprints is not None and cid in current_fingerprints
                    else compute_workspace_fingerprint(checkout_path)
                )
            try:
                validate_deliverable_workspace_fingerprint(item, checkout_path, current_fp)
            except ValueError as error:
                raise ToolError(f"Cannot approve exploration #{cid}: {error}") from error

        if validate_conclusion_fn is not None:
            try:
                validate_conclusion_fn(
                    item=item,
                    publish=spec.publish,
                    is_finish=spec.is_finish,
                    approved=verdict.approved,
                    adopted_conditions=clean_adopted,
                    conclusion=spec.conclusion,
                )
            except (ValueError, ToolError) as error:
                raise ToolError(str(error)) from error

        normalized_verdicts.append(
            verdict.model_copy(
                update={
                    "exploration_item_id": cid,
                    "adopted_conditions": clean_adopted,
                    "inspected_primary_paths": cleaned_primary_paths,
                }
            )
        )

    missing_ids = [cid for cid in expected_ids if cid not in seen_ids]
    if missing_ids:
        raise ToolError(f"Missing verdict(s) for exploration item(s): {missing_ids!r}.")

    if submission.stop_confirmation is not None:
        allowed_stops = tuple(target_revision.task_submission.constraints.stop_conditions)
        if not allowed_stops:
            raise ToolError(
                "Current task declares no `constraints.stop_conditions`; omit `stop_confirmation`."
            )
        if submission.stop_confirmation.stop_condition not in allowed_stops:
            raise ToolError(
                f"`stop_confirmation.stop_condition` must match one of {allowed_stops!r}."
            )
        has_approved_finish = any(
            spec_by_id[v.exploration_item_id].is_finish and v.approved for v in normalized_verdicts
        )
        if not has_approved_finish:
            raise ToolError(
                "`stop_confirmation` may only be populated when approving an `is_finish=True` item in this batch."
            )

    return submission.model_copy(update={"verdicts": normalized_verdicts})


def commit_publication_check(
    *,
    target_pool: ExplorationPool,
    active_specs: Sequence[PublicationCandidateSpec],
    checker_name: str,
    checker_model: str | None,
    submission: PublicationCheck,
) -> tuple[dict[str, dict[str, Any]], TaskStopConfirmation | None]:
    """Persist `checker_name`, `checker_model`, and `adopted_conditions` onto `target_pool`."""
    spec_by_id = {spec.item_id: spec for spec in active_specs}
    results_by_id: dict[str, dict[str, Any]] = {}
    for verdict in submission.verdicts:
        cid = verdict.exploration_item_id
        spec = spec_by_id[cid]
        adopted = (
            list(verdict.adopted_conditions or ())
            if (verdict.approved and spec.publish and cid != BASELINE_ID)
            else []
        )
        target_pool.update(
            cid,
            checker_name=checker_name,
            checker_model=checker_model,
            adopted_conditions=adopted,
        )
        results_by_id[cid] = {
            "approved": verdict.approved,
            "made_progress": verdict.made_progress,
            "adopted_conditions": adopted,
            "invalidate_measurements": verdict.invalidate_measurements,
            "independent_reconstruction": verdict.independent_reconstruction,
            "adversarial_probe_attempted": verdict.adversarial_probe_attempted,
            "followup_notes": [n.strip() for n in verdict.followup_notes if n and n.strip()],
            "reason": verdict.reason,
        }
    return results_by_id, submission.stop_confirmation

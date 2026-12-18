# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers and Markdown draft readers for `ExplorerAgent`.

Explorers write long Markdown bodies (`record`, `experiment_spec`) directly to assigned `.md`
files on disk and pass lightweight structured metadata as typed MCP tool parameters so multi-KB
prose and code blocks never require JSON string escaping. MCP tool docstrings are presented
directly to the Explorer LLM; candidate workspace claim guards live in
`workflows.task.default.workspaces` and patch archival/reclamation lives in
`forersi.workflow_runtimes.workspace_patches`.
"""

import asyncio
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, PositiveInt, ValidationError

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.experiment_report import (
    MetricTarget,
    validate_local_evidence,
)
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationSubmission,
)
from forersi.workflow_runtimes.types import RequiredText, SingleLineText
from forersi.workflow_runtimes.workspace_patches import (
    replace_provisioned_workspace_from_parent,
    resolve_parent_checkout_source,
)
from forersi.workflow_runtimes.workspace_provisioning import (
    compute_workspace_fingerprint,
    is_populated_checkout_directory,
    same_directory,
    validate_deliverable_workspace_fingerprint,
)

from ...checkpoint import EvaluationMode
from ...reference_adoption import (
    ReferenceAdoptionSubmission,
    ReferenceNodeSelection,
    plan_reference_adoption,
)
from ...workspaces import (
    check_workspace_claim,
    release_empty_checkout,
    require_populated_checkout,
)
from .lineage import (
    compute_switched_parent_ids,
    ensure_exclusive_managed_workspace,
    resolve_ancestors_with_parents,
    validate_candidate_parent_ids,
    validate_primary_parent_checkout,
)

if TYPE_CHECKING:
    from .agent import ExplorerAgent

__all__ = [
    "ConclusionDecision",
    "NextAction",
    "announce_exploration_focus",
    "report_no_viable_direction",
    "submit_exploration_item",
    "submit_exploration_update",
    "submit_next_action",
    "submit_reference_adoption",
    "switch_primary_parent",
]


type NextAction = Literal[
    "continue_exploration",
    "start_new_round",
    "advance_experiment",
    "retry_experiment",
    "finish",
]

MAX_MARKDOWN_DRAFT_BYTES = 1024 * 1024


@dataclass(frozen=True)
class ConclusionDecision:
    """Validated Explorer conclusion decision returned by `submit_next_action`."""

    action: NextAction
    summary: str
    publish: bool


class ParentNote(BaseModel):
    """Attributed observation about an ancestor configuration discovered while implementing a child item."""

    model_config = ConfigDict(extra="forbid", strict=True)

    exploration_id: RequiredText
    note: RequiredText
    evidence: RequiredText


# ------------------------------------------------------------------
# Explorer MCP tools
# ------------------------------------------------------------------


async def submit_exploration_item(
    name: SingleLineText,
    description: RequiredText,
    parent_exploration_ids: list[RequiredText] | None = None,
    code_workspace_path: str | None = None,
    required_units: PositiveInt = 1,
    target_metrics: list[MetricTarget] | None = None,
    *,
    explorer: "ExplorerAgent",
) -> dict[str, str]:
    """Register baseline `#0` or a proposed direction after writing your Markdown record draft file.

    Write the proposal/baseline Markdown directly to your assigned `record` `.md` file (and for
    `#0`, write the baseline `experiment_spec` Markdown to your assigned `spec` `.md` file when a
    baseline benchmark applies), then pass `name` (short everyday action title of `6-16` Chinese
    chars or `3-8` English words using Arabic digits, without coined compound pileups or cryptic
    abbreviations), `description` (2-3 short everyday sentences without internal symbol dumps),
    `parent_exploration_ids` (ordered direct parent IDs where `parent_exploration_ids[0]` is the
    primary parent whose checkout initializes the candidate workspace—for multi-parent merges, place
    the chosen starting base first), `code_workspace_path` (absolute path for `#0`, or `null` to
    auto-allocate `<session>/workspaces/<id>-<name>`), `required_units` (minimum units required by
    one candidate instance—`1` for single-device deliverables; `Experimenter` dynamically claims
    extra idle units when parallelizing conditions), and `target_metrics`. For candidate branches
    (`#1+`), immediately CoW-provisions the isolated workspace from `parent_exploration_ids[0]` and
    returns `exploration_id`, `code_workspace_path`, `exploration_record_path`, and (during unified
    turns) `record_draft_path` + `spec_draft_path` so you can implement, locally verify, and call
    `submit_exploration_update` in the same turn.
    """
    explorer.require_tool_submission(submit_exploration_item.__name__)
    if explorer.current_exploration_item_id is not None:
        raise ToolError(
            f"Exploration #{explorer.current_exploration_item_id} is already registered in this turn; "
            "implement inside its provisioned workspace and call `submit_exploration_update` instead."
        )
    if explorer.workflow.task.should_stop:
        raise ToolError("The task has stopped; no new exploration can be registered.")
    try:
        record_text = read_markdown_draft(explorer.record_draft_path, required=True, label="record")
        assert record_text is not None
        spec_text = (
            read_markdown_draft(explorer.spec_draft_path, required=False, label="experiment_spec")
            if explorer.spec_draft_path is not None
            else None
        )
        item = ExplorationSubmission(
            name=name,
            description=description,
            parent_exploration_ids=list(parent_exploration_ids or ()),
            code_workspace_path=code_workspace_path,
            experiment_spec=spec_text,
            required_units=required_units,
            target_metrics=list(target_metrics or ()),
        )
        item.parent_exploration_ids = list(dict.fromkeys(item.parent_exploration_ids))
    except (OSError, ValidationError, ValueError) as error:
        raise ToolError(str(error)) from error

    exploration_pool = explorer.workflow.exploration_pool
    revision = explorer.workflow.task.current_task
    assert revision is not None
    try:
        validate_required_units(revision.task_submission, item.required_units)
    except ValueError as error:
        raise ToolError(str(error)) from error

    checkout: Path | None = None
    if item.code_workspace_path is not None:
        if not Path(item.code_workspace_path).is_absolute():
            raise ToolError(
                "Supply an absolute code_workspace_path, or null for an auto-allocated workspace."
            )
        checkout = Path(item.code_workspace_path).resolve()

    # Stage 1: Validate parent lineage and workspace exclusivity (baseline `#0` vs candidate branch).
    reused_parent_id: str | None = None
    persisted_required_parent_id: str | None = None
    if exploration_pool.is_empty():
        if checkout is None:
            raise ToolError("Supply an absolute code_workspace_path for baseline #0.")
        if same_directory(checkout, explorer.workspaces_directory):
            raise ToolError("Use a baseline checkout, not the shared workspaces directory itself.")
        if item.parent_exploration_ids:
            raise ToolError("The baseline must be the first item and have no parents.")
        require_populated_checkout(checkout)
        status = "exploring"  # Baseline `#0` enters static Checker review and optional measurement.
    else:
        required_parent_id = explorer.required_parent_exploration_id
        existing_items = exploration_pool.list()
        items_by_id = {
            existing_item.exploration_id: existing_item
            for existing_item in existing_items
            if existing_item.exploration_id is not None
        }
        item.parent_exploration_ids, _ = validate_candidate_parent_ids(
            exploration_pool,
            item.parent_exploration_ids,
            items_by_id=items_by_id,
            required_parent_id=required_parent_id,
        )
        if required_parent_id is not None and required_parent_id in item.parent_exploration_ids:
            persisted_required_parent_id = required_parent_id
        if checkout is not None:
            check_workspace_claim(
                checkout, existing_items, required_parent_id, explorer.workspaces_directory
            )
            if (
                required_parent_id is not None
                and (required_parent := items_by_id.get(required_parent_id)) is not None
                and required_parent.code_workspace_path
                and same_directory(checkout, Path(required_parent.code_workspace_path).resolve())
            ):
                if item.parent_exploration_ids[0] != required_parent_id:
                    raise ToolError(
                        f"Reusing retired parent #{required_parent_id}'s checkout in place requires "
                        f"placing #{required_parent_id} first in `parent_exploration_ids`; pass "
                        f"`code_workspace_path=null` to clone a fresh workspace from "
                        f"#{item.parent_exploration_ids[0]}."
                    )
                reused_parent_id = required_parent_id
        if reused_parent_id is None:
            await validate_primary_parent_checkout(
                exploration_pool,
                item.parent_exploration_ids,
                items_by_id=items_by_id,
                exclude_workspace=checkout,
            )
        normalized_name = " ".join(item.name.split()).casefold()
        for existing_item in existing_items:
            if existing_item.status == "rejected":
                continue
            if " ".join(existing_item.name.split()).casefold() == normalized_name:
                raise ToolError(
                    f"Direction name {item.name!r} duplicates existing item #{existing_item.exploration_id} "
                    f"({existing_item.status}, parents={existing_item.parent_exploration_ids}): "
                    f"{existing_item.description}. Re-check active in-flight siblings "
                    f"{exploration_pool.active_items_summary()} and either pursue an orthogonal direction "
                    "or give a genuinely distinct mechanism its own specific name."
                )
        try:
            explorer.workflow.validate_direction_submission(item, record_text)
        except ValueError as error:
            raise ToolError(str(error)) from error
        status = "exploring"

    # Stage 2: Reserve or auto-allocate `<session>/workspaces/<id>-<name>` and register the node in SQLite.
    subflow = getattr(explorer.workflow, "exploration", None)
    slot = subflow.slot_for_explorer(explorer) if subflow is not None else None
    round_started_at = slot.round_started_at if slot is not None else None
    exploration_item = ExplorationItem.model_validate(
        item.model_dump()
        | {
            "code_workspace_path": str(checkout) if checkout is not None else None,
            "required_parent_exploration_id": persisted_required_parent_id,
            "provisioned_from_parent_id": reused_parent_id,
            "workgroup_name": explorer.workgroup.workgroup_name,
            "explorer_name": explorer.agent_name,
            "explorer_model": explorer.agent_runtime.agent_config.model,
            "workflow_source": explorer.workflow.active_workflow_source(),
            "started_at_seconds": round(round_started_at, 3)
            if round_started_at is not None
            else None,
            "status": status,
        }
    )
    try:
        with ExitStack() as rollback:
            if not exploration_pool.is_empty() and checkout is not None and not checkout.exists():
                checkout.mkdir(parents=True, exist_ok=True)
                rollback.callback(
                    release_empty_checkout, str(checkout), explorer.workspaces_directory
                )
            exploration_item_id = exploration_pool.add(
                exploration_item,
                task_revision_number=revision.revision_number,
                record_entry=record_text,
                workspace_root=explorer.workspaces_directory if checkout is None else None,
            )
            rollback.pop_all()
    except (OSError, ValueError) as error:
        raise ToolError(str(error)) from error
    if exploration_item_id != BASELINE_ID and subflow is not None:
        try:
            await subflow.ensure_candidate_workspace_provisioned(exploration_item_id)
        except OSError as error:
            await subflow.retire_pending_direction(
                exploration_item_id,
                f"Workspace provisioning failed: {error}",
            )
            raise ToolError(str(error)) from error
        exploration_item = exploration_pool.get(exploration_item_id)
    if slot is not None:
        slot.round_started_at = None
        slot.working_focus = None
    explorer.workflow.pin_node_workflow(exploration_item_id)
    explorer.current_exploration_item_id = exploration_item_id
    await explorer.workflow.refresh_frontier_brief()
    if exploration_item_id != BASELINE_ID:
        explorer.workflow.maybe_request_foundation_watchdog_review()
    exploration_record_path = exploration_pool.exploration_record_path(
        exploration_item_id, name=item.name
    )
    result: dict[str, str] = {
        "exploration_id": exploration_item_id,
        "code_workspace_path": str(exploration_item.code_workspace_path or ""),
        "exploration_record_path": str(exploration_record_path),
    }
    if exploration_item_id != BASELINE_ID:
        if exploration_item.provisioned_from_parent_id:
            result["provisioned_from_parent_id"] = exploration_item.provisioned_from_parent_id
        if (
            exploration_item.parent_exploration_ids
            and exploration_item.provisioned_from_parent_id
            and exploration_item.provisioned_from_parent_id
            != exploration_item.parent_exploration_ids[0]
        ):
            result["primary_parent_fallback_warning"] = (
                f"Requested primary parent #{exploration_item.parent_exploration_ids[0]} had no usable checkout; "
                f"workspace fell back to #{exploration_item.provisioned_from_parent_id}. "
                "Verify your merge plan or call switch_primary_parent before editing."
            )
        active_calls = explorer.active_step_calls
        if (
            active_calls is not None
            and submit_exploration_update.__name__ in active_calls.expected.tools
        ):
            if explorer.record_draft_path is not None:
                explorer.record_draft_path.unlink(missing_ok=True)
            impl_record_draft = (
                explorer.drafts_directory / f"item-{exploration_item_id}-record.md"
            ).resolve()
            impl_spec_draft = (
                explorer.drafts_directory / f"item-{exploration_item_id}-spec.md"
            ).resolve()
            impl_record_draft.unlink(missing_ok=True)
            impl_spec_draft.unlink(missing_ok=True)
            explorer.record_draft_path = impl_record_draft
            explorer.spec_draft_path = impl_spec_draft
            result["record_draft_path"] = str(impl_record_draft)
            result["spec_draft_path"] = str(impl_spec_draft)
            result["next_step"] = (
                "Workspace is provisioned and ready to edit. Continue in this same turn: implement and "
                "locally verify your changes inside code_workspace_path, write implementation notes to "
                "record_draft_path (and experiment_spec to spec_draft_path if has_experiment=true), "
                "then call submit_exploration_update."
            )
    return result


async def announce_exploration_focus(
    focus: SingleLineText,
    *,
    explorer: "ExplorerAgent",
) -> dict[str, str]:
    """Broadcast a 1-line summary of the bottleneck or synthesis you are currently investigating.

    Call or update this freely while investigating or running quick probes during direction
    selection so concurrent peer Explorers immediately see your active area and avoid duplicating
    the same direction before you formally register a node.
    """
    cleaned = focus.strip()[:160]
    if hasattr(explorer.workflow, "exploration"):
        slot = explorer.workflow.exploration.slot_for_explorer(explorer)
        if slot is not None:
            slot.working_focus = cleaned or None
    await explorer.workflow.refresh_frontier_brief()
    active_branches = [
        f"#{it.exploration_id} {it.name} ({it.explorer_name or 'unassigned'})"
        for it in explorer.workflow.exploration_pool.list()
        if it.status in ACTIVE_EXPLORATION_STATUSES and it.exploration_id != BASELINE_ID
    ]
    return {
        "working_focus": cleaned,
        "selecting_peers": (
            ", ".join(explorer.workflow.exploration.selecting_peer_names(exclude=explorer))
            if hasattr(explorer.workflow, "exploration")
            else ""
        ),
        "active_in_flight_branches": ", ".join(active_branches),
    }


async def report_no_viable_direction(
    reason: RequiredText, *, explorer: "ExplorerAgent"
) -> dict[str, bool]:
    """End this direction search without creating an item. Explain why no distinct, feasible work remains."""
    explorer.require_tool_submission(report_no_viable_direction.__name__)
    if explorer.current_exploration_item_id is not None:
        raise ToolError(
            f"Exploration #{explorer.current_exploration_item_id} is already registered in this turn; "
            "finish it via `submit_exploration_update` instead of `report_no_viable_direction`."
        )
    explorer.reported_no_viable_direction = True
    logger.info("{} found no viable direction: {}", explorer.get_full_name(), reason)
    return {"submitted": True}


async def submit_reference_adoption(
    rationale: RequiredText,
    nodes: list[ReferenceNodeSelection] | None = None,
    knowledge_sessions: list[SingleLineText] | None = None,
    *,
    explorer: "ExplorerAgent",
) -> dict[str, object]:
    """Stage selected `mature` or `valid`-verified nodes and/or `knowledge_base/` sessions from `--reference`.

    Pass `nodes=[{"session": "<ref>", "exploration_id": "<strongest_id>"}]` to seed `#0` directly
    from the strongest verified prior node without re-benchmarking old `#0` (or include `'0'`
    alongside orthogonal unmerged frontier nodes; use `[]` when importing only
    `knowledge_sessions`), `knowledge_sessions=["<ref>", ...]`, and a concise `rationale`
    justifying constraint and evaluation parity.
    """
    explorer.require_tool_submission(submit_reference_adoption.__name__)
    if explorer.workflow.task.should_stop:
        raise ToolError("The task has stopped; no reference adoption can be submitted.")
    if not explorer.workflow.exploration_pool.is_empty():
        raise ToolError("Reference nodes can only be adopted before baseline #0 is registered.")
    try:
        submission = ReferenceAdoptionSubmission(
            nodes=list(nodes or ()),
            knowledge_sessions=list(knowledge_sessions or ()),
            rationale=rationale,
        )
        plan = plan_reference_adoption(submission, workflow=explorer.workflow)
    except (ValidationError, ValueError) as error:
        raise ToolError(str(error)) from error
    explorer.staged_reference_adoption = plan
    return {
        "staged_nodes": [
            {
                "reference_session": node.reference.name,
                "source_id": node.source_id,
                "new_id": node.new_id,
                "projected_parents": node.remapped_parents,
            }
            for node in plan.nodes
        ],
        "knowledge_sessions": [ref.name for ref in plan.knowledge_sessions],
    }


async def submit_exploration_update(
    exploration_id: RequiredText,
    has_experiment: bool = True,
    required_units: PositiveInt | None = None,
    evaluation_mode: EvaluationMode | None = None,
    target_metrics: list[MetricTarget] | None = None,
    parent_notes: list[ParentNote] | None = None,
    supersede_queued_ids: list[SingleLineText] | None = None,
    parent_exploration_ids: list[RequiredText] | None = None,
    *,
    explorer: "ExplorerAgent",
) -> dict[str, str]:
    """Submit an item's Markdown implementation notes and optional experiment spec.

    Write implementation notes directly to your assigned `record` `.md` file, and when
    `has_experiment=True`, write the evaluation request directly to your assigned `spec` `.md` file
    (pass `has_experiment=False` when no measurement run is needed). Optionally set
    `evaluation_mode` to `"screen"` for a fast targeted single-unit `reference` probe or `"full"`
    for full task evaluation, pass `parent_exploration_ids` to reconcile actual integrated
    secondary sources (adding cherry-picked completed retired nodes or omitting dropped secondary
    parents while keeping the provisioned primary parent first), and pass `supersede_queued_ids`
    to withdraw any of your own still-queued weaker branches when compute slots are scarce.
    """
    explorer.require_tool_submission(submit_exploration_update.__name__)
    exploration_item_id = explorer.current_exploration_item_id
    if exploration_item_id is None:
        raise ToolError(
            "Register a direction via `submit_exploration_item` before calling `submit_exploration_update`."
        )
    exploration_pool = explorer.workflow.exploration_pool
    exploration_item = exploration_pool.get(exploration_item_id)
    if exploration_item.status != "exploring":
        raise ToolError("Only an active exploration item can submit work for review.")

    # Stage 1: Verify the claimed workspace still resolves to the registered path.
    assert exploration_item.code_workspace_path is not None
    checkout = Path(exploration_item.code_workspace_path)
    if checkout.resolve() != checkout:
        raise ToolError("Restore the registered checkout; its path now resolves elsewhere.")
    if exploration_item_id == BASELINE_ID:
        require_populated_checkout(checkout)
    elif not checkout.is_dir():
        raise ToolError(f"Prepare the registered workspace directory {checkout} before submitting.")

    # Stage 2: Read `.md` draft files, run workflow submission checks, and persist to `ExplorationPool`.
    try:
        if exploration_id != exploration_item_id:
            raise ValueError(
                f"Submission must target active exploration {exploration_item_id!r}, not {exploration_id!r}."
            )
        record_text = read_markdown_draft(explorer.record_draft_path, required=True, label="record")
        assert record_text is not None
        experiment_spec = (
            read_markdown_draft(explorer.spec_draft_path, required=True, label="experiment_spec")
            if has_experiment
            else None
        )
        effective_units = (
            (required_units or exploration_item.required_units) if has_experiment else 1
        )
        revision = explorer.workflow.task.current_task
        if has_experiment and revision is not None:
            validate_required_units(revision.task_submission, effective_units)
        exp_subflow = getattr(explorer.workflow, "experiments", None)
        superseded_targets: list[str] = []
        for raw_sid in supersede_queued_ids or ():
            sid = raw_sid.strip().lstrip("#")
            if not sid or sid in (BASELINE_ID, exploration_item_id):
                raise ValueError(f"Invalid `supersede_queued_ids` entry {raw_sid!r}.")
            try:
                queued_item = exploration_pool.get(sid)
            except (FileNotFoundError, KeyError) as exc:
                raise ValueError(
                    f"Unknown exploration item {sid!r} in `supersede_queued_ids`."
                ) from exc
            if queued_item.explorer_name and queued_item.explorer_name != explorer.agent_name:
                raise ValueError(
                    f"Cannot supersede #{sid} owned by peer {queued_item.explorer_name!r}; "
                    "only your own unstarted queued branches may be superseded."
                )
            if sid not in superseded_targets:
                superseded_targets.append(sid)

        effective_parents = list(exploration_item.parent_exploration_ids)
        parents_changed = False
        if parent_exploration_ids is not None:
            if exploration_item_id == BASELINE_ID:
                raise ValueError("Baseline #0 cannot declare `parent_exploration_ids`.")
            items_by_id = {
                existing_item.exploration_id: existing_item
                for existing_item in exploration_pool.list()
                if existing_item.exploration_id is not None
            }
            required_parent_id = (
                exploration_item.required_parent_exploration_id
                if exploration_item.required_parent_exploration_id
                in exploration_item.parent_exploration_ids
                else None
            )
            effective_parents, _ = validate_candidate_parent_ids(
                exploration_pool,
                parent_exploration_ids,
                items_by_id=items_by_id,
                required_parent_id=required_parent_id,
                self_item_id=exploration_item_id,
                allowed_existing_parent_ids=exploration_item.parent_exploration_ids,
                preserve_primary_parent=True,
            )
            parents_changed = effective_parents != exploration_item.parent_exploration_ids
        if parents_changed:
            record_path = exploration_pool.exploration_record_path(
                exploration_item_id, name=exploration_item.name
            )
            prior_record = record_path.read_text(encoding="utf-8") if record_path.is_file() else ""
            updated_submission = ExplorationSubmission(
                name=exploration_item.name,
                description=exploration_item.description,
                parent_exploration_ids=effective_parents,
                code_workspace_path=exploration_item.code_workspace_path,
                experiment_spec=experiment_spec,
                required_units=effective_units,
                target_metrics=(
                    target_metrics
                    if target_metrics is not None
                    else list(exploration_item.target_metrics)
                ),
            )
            explorer.workflow.validate_direction_submission(
                updated_submission,
                f"{prior_record}\n{record_text}".strip() if prior_record else record_text,
            )
        submitted_fingerprint = (
            await asyncio.to_thread(compute_workspace_fingerprint, checkout)
            if is_populated_checkout_directory(checkout)
            else None
        )

        effective_item = (
            exploration_item.model_copy(update={"parent_exploration_ids": effective_parents})
            if parents_changed
            else exploration_item
        )
        explorer.workflow.validate_exploration_submission(
            effective_item,
            record_markdown=record_text,
            experiment_spec=experiment_spec,
            evaluation_mode=evaluation_mode,
        )
        notes_list = list(parent_notes or ())
        ancestors = (
            resolve_ancestors_with_parents(exploration_pool, effective_parents)
            if notes_list
            else set()
        )
        notes: dict[str, list[str]] = {}
        for note in notes_list:
            if note.exploration_id not in ancestors:
                raise ValueError(
                    f"Exploration {note.exploration_id!r} is not an ancestor of {exploration_item_id!r}."
                )
            validate_local_evidence(
                note.evidence,
                local_roots=(explorer.workflow.session_directory, checkout),
                relative_base=exploration_pool.item_directory(
                    exploration_item_id, exploration_item.name
                ),
            )
            notes.setdefault(note.exploration_id, []).append(
                f"{note.note}\n\nEvidence: {note.evidence}"
            )
        parent_entries = {parent_id: "\n\n".join(entries) for parent_id, entries in notes.items()}
        if exploration_item_id == BASELINE_ID:
            heading = "Baseline evaluation request"
        else:
            stage_number = len(exploration_item.prior_stage_durations) + 1
            if exploration_item.experiment_result is not None:
                heading = "Experiment request revision"
            elif exploration_item.prior_stage_durations and has_experiment:
                heading = f"Stage {stage_number} submission"
            elif exploration_item.prior_stage_durations and not has_experiment:
                heading = f"Stage {stage_number} submission (no experiment)"
            else:
                heading = "Exploration submission"

        record = f"\n## {heading}\n\n{record_text}\n"
        if parents_changed:
            old_p = ", ".join(f"#{pid}" for pid in exploration_item.parent_exploration_ids)
            new_p = ", ".join(f"#{pid}" for pid in effective_parents)
            record += f"\n**Reconciled parents:** {old_p} -> {new_p}\n"
        for parent_id, entry in parent_entries.items():
            record += f"\n**Finding about parent #{parent_id}:**\n\n{entry}\n"
        if exploration_item.experiment_result is not None:
            if not experiment_spec:
                raise ValueError(
                    f"Experiment retry requires has_experiment=true and a non-empty spec file; conclude item #{exploration_item_id} instead if no run is needed."
                )
            exploration_pool.prepare_experiment_retry(
                exploration_item_id,
                experiment_spec=experiment_spec,
                record_entry=record,
                required_units=effective_units,
                target_metrics=target_metrics,
                parent_exploration_ids=effective_parents if parents_changed else None,
                submitted_workspace_fingerprint=submitted_fingerprint,
                parent_entries=parent_entries or None,
            )
        else:
            extra: dict[str, object] = {
                "experiment_spec": experiment_spec,
                "required_units": effective_units,
                "submitted_workspace_fingerprint": submitted_fingerprint,
            }
            if parents_changed:
                extra["parent_exploration_ids"] = effective_parents
            if not has_experiment:
                extra["estimated_seconds"] = None
            if target_metrics is not None:
                extra["target_metrics"] = target_metrics
            exploration_pool.update(
                exploration_item_id,
                extra,
                record_entry=record,
                parent_entries=parent_entries or None,
            )
    except (OSError, ValidationError, ValueError) as error:
        raise ToolError(str(error)) from error
    if parents_changed:
        await explorer.workflow.refresh_frontier_brief()
    if exp_subflow is not None and superseded_targets:
        for sid in superseded_targets:
            exp_subflow.cancel_queued_experiment(
                sid,
                f"Superseded by #{exploration_item_id} ({exploration_item.name})",
                actor=explorer.agent_name,
            )
    explorer.submitted_evaluation_mode = evaluation_mode if has_experiment else None
    explorer.turn_submitted_update_id = exploration_item_id
    return {"exploration_id": exploration_item_id}


async def switch_primary_parent(
    exploration_id: RequiredText,
    primary_parent_id: RequiredText,
    reason: RequiredText,
    target_metrics: list[MetricTarget] | None = None,
    *,
    explorer: "ExplorerAgent",
) -> dict[str, object]:
    """Switch the active item's primary parent (`parent_exploration_ids[0]`) and reprovision its checkout.

    Available only during an active initial `exploration` step before any submission, experiment,
    or rework has occurred. Places `primary_parent_id` first (preserving non-subsumed secondary and
    continuation parents), atomically swaps the managed workspace with rollback on failure,
    optionally updates `target_metrics`, records `reason` in `record.md`, and returns the updated
    lineage and workspace path (re-enter with `cd` in shell sessions after switching).

    Switch flow:
        verify active pre-submission `exploration` step & exclusive managed checkout
            --> validate `primary_parent_id` eligibility, acyclicity, & direction hook
            --> replace managed checkout via `replace_provisioned_workspace_from_parent`
            --> update `parent_exploration_ids`, `provisioned_from_parent_id`, optional `target_metrics`, & `record.md`
            --> refresh `frontier_brief.md` & report
    """
    if explorer.workflow.task.should_stop:
        raise ToolError("The task has stopped; primary parent cannot be switched.")
    calls = explorer.active_step_calls
    in_implement_window = calls is not None and (
        calls.expected.step == "exploration"
        or (
            calls.expected.step == "select_direction"
            and explorer.current_exploration_item_id is not None
        )
    )
    if (
        not in_implement_window
        or calls is None
        or submit_exploration_update.__name__ in calls.successful_tools
        or (
            explorer.current_exploration_item_id is not None
            and explorer.turn_submitted_update_id == explorer.current_exploration_item_id
        )
    ):
        raise ToolError(
            "`switch_primary_parent` can only be called during active implementation before `submit_exploration_update`."
        )
    item_id = explorer.current_exploration_item_id
    requested_id = exploration_id.strip().lstrip("#")
    if item_id is None or requested_id != item_id:
        raise ToolError(
            f"Primary parent switch must target active exploration {item_id!r}, not {exploration_id!r}."
        )
    if item_id == BASELINE_ID:
        raise ToolError("Baseline #0 has no parent checkout to switch.")

    pool = explorer.workflow.exploration_pool
    item = pool.get(item_id)
    if item.status != "exploring":
        raise ToolError(
            f"Only an active `exploring` node can switch its primary parent (status={item.status!r})."
        )
    if (
        item.cleanup_pending
        or item.experiment_result is not None
        or item.experiment_spec is not None
        or item.submitted_workspace_fingerprint is not None
        or bool(item.experiment_commands)
        or item.analysis_summary is not None
        or item.measurements
        or item.prior_stage_durations
        or item.prior_stage_evaluations
        or pool.archived_attempt_count(item_id, name=item.name) > 0
    ):
        raise ToolError(
            f"Cannot switch primary parent on #{item_id} after implementation submission, rework, "
            "or experiments have been recorded; open a fresh exploration node on the preferred base."
        )

    existing_items = pool.list()
    items_by_id = {
        existing_item.exploration_id: existing_item
        for existing_item in existing_items
        if existing_item.exploration_id is not None
    }
    checkout = ensure_exclusive_managed_workspace(
        item.code_workspace_path,
        explorer.workspaces_directory,
        item_id=item_id,
        existing_items=existing_items,
    )

    new_primary_id = primary_parent_id.strip().lstrip("#")
    if not new_primary_id:
        raise ToolError("Provide a non-empty `primary_parent_id`.")
    if new_primary_id == item_id:
        raise ToolError(f"Exploration #{item_id} cannot use itself as its primary parent.")
    _, settled_trunk_ids = validate_candidate_parent_ids(
        pool,
        [new_primary_id],
        items_by_id=items_by_id,
        self_item_id=item_id,
        allowed_existing_parent_ids=item.parent_exploration_ids,
    )
    if (
        item.parent_exploration_ids
        and item.parent_exploration_ids[0] == new_primary_id
        and item.provisioned_from_parent_id == new_primary_id
    ):
        raise ToolError(
            f"Parent #{new_primary_id} is already the active provisioned primary parent for #{item_id}."
        )
    if (
        await asyncio.to_thread(
            resolve_parent_checkout_source,
            pool,
            new_primary_id,
            exclude_workspace=checkout,
        )
        is None
    ):
        raise ToolError(
            f"Parent #{new_primary_id} has no live checkout and cannot be reconstructed cleanly from "
            "`workspace.patch`; choose a parent with an available checkout."
        )

    clean_reason = reason.strip()
    if not clean_reason:
        raise ToolError("Provide a concise non-empty `reason` for switching the primary parent.")
    validated_targets: list[MetricTarget] | None = None
    if target_metrics is not None:
        try:
            validated_targets = [MetricTarget.model_validate(target) for target in target_metrics]
        except ValidationError as error:
            raise ToolError(str(error)) from error

    new_parents = compute_switched_parent_ids(
        pool,
        existing_parents=item.parent_exploration_ids,
        new_primary_id=new_primary_id,
        items_by_id=items_by_id,
        settled_trunk_ids=settled_trunk_ids,
        required_parent_id=item.required_parent_exploration_id,
    )
    record_path = pool.exploration_record_path(item_id, name=item.name)
    record_text = record_path.read_text(encoding="utf-8") if record_path.is_file() else ""
    try:
        updated_submission = ExplorationSubmission(
            name=item.name,
            description=item.description,
            parent_exploration_ids=new_parents,
            code_workspace_path=item.code_workspace_path,
            experiment_spec=item.experiment_spec,
            required_units=item.required_units,
            target_metrics=validated_targets
            if validated_targets is not None
            else list(item.target_metrics),
        )
        explorer.workflow.validate_direction_submission(updated_submission, record_text)
    except (ValidationError, ValueError) as error:
        raise ToolError(str(error)) from error

    if not await asyncio.to_thread(
        replace_provisioned_workspace_from_parent,
        pool,
        new_primary_id,
        checkout,
    ):
        raise ToolError(
            f"Failed to reprovision workspace {checkout} from primary parent #{new_primary_id} "
            "(previous workspace left intact; ensure no process holds open handles inside it)."
        )

    prior_parents = (
        ", ".join(f"#{parent_id}" for parent_id in item.parent_exploration_ids) or "none"
    )
    updated_parents = ", ".join(f"#{parent_id}" for parent_id in new_parents)
    update_fields: dict[str, object] = {
        "parent_exploration_ids": new_parents,
        "provisioned_from_parent_id": new_primary_id,
    }
    if validated_targets is not None:
        update_fields["target_metrics"] = validated_targets
    try:
        pool.update(
            item_id,
            update_fields,
            record_entry=(
                f"\n**Primary parent switched to `#{new_primary_id}`** "
                f"(parents: {prior_parents} -> {updated_parents}): {clean_reason}\n"
            ),
        )
    except (OSError, ValidationError, ValueError) as error:
        raise ToolError(str(error)) from error

    await explorer.workflow.refresh_frontier_brief()
    explorer.workflow.request_report_refresh()
    return {
        "exploration_id": item_id,
        "primary_parent_id": new_primary_id,
        "parent_exploration_ids": new_parents,
        "provisioned_from_parent_id": new_primary_id,
        "code_workspace_path": str(checkout),
        "note": f"Workspace replaced at {checkout}; run `cd {checkout}` before further shell commands.",
    }


async def submit_next_action(
    exploration_id: RequiredText,
    action: NextAction,
    analysis_summary: RequiredText,
    adopted_conditions: list[SingleLineText],
    publish: bool,
    *,
    explorer: "ExplorerAgent",
) -> dict[str, str]:
    """Record an item's conclusion, adopted conditions, and requested next workflow action.

    Write concise quantitative diagnostics and scoped boundary assumptions directly to your
    assigned `conclusion` `.md` file before calling this tool; pass a 1-2 sentence plain-language
    `analysis_summary`, `adopted_conditions` (`valid`-measured conditions where this node improves
    target metrics over `#0` and the frontier, or `[]` when banking any verified non-metric
    milestone—such as `shared/` evaluation/diagnostic infrastructure, a verified conceptual or
    theoretical paradigm, or a clean component/architectural foundation—without overwriting
    `best_value`), `publish` (`true` to promote any verified, durable milestone into `mature` via
    batch Checker review, `false` to self-retire), and `action`.
    """
    explorer.require_tool_submission(submit_next_action.__name__)
    item_id = explorer.current_exploration_item_id
    assert item_id is not None
    pool = explorer.workflow.exploration_pool
    item = pool.get(item_id)

    # Validate conclusion invariants, ensure every adopted condition has all-valid metrics,
    # and persist `analysis_summary` and `adopted_conditions` before returning `action` to `conclude_item`.
    try:
        if exploration_id != item_id:
            raise ValueError(
                f"Submission must target active exploration {item_id!r}, not {exploration_id!r}."
            )
        conclusion_record = read_markdown_draft(
            explorer.record_draft_path, required=False, label="conclusion record"
        )
        clear_empty_workspace = False
        if action in ("retry_experiment", "advance_experiment"):
            if item_id == BASELINE_ID and action == "advance_experiment":
                raise ValueError(
                    "Baseline item '0' cannot use 'advance_experiment'; use 'retry_experiment' to revise "
                    "baseline setup or finalize '#0' with publish=true."
                )
            if action == "retry_experiment" and item.experiment_result is None:
                raise ValueError(
                    "Cannot use 'retry_experiment' when no experiment report has been recorded on this item; "
                    "use 'advance_experiment' to continue to the next stage in place."
                )
            if adopted_conditions:
                raise ValueError(
                    f"Do not adopt conditions while requesting {action!r}; continue iterating first and adopt when finalizing the node."
                )
            if item_id != BASELINE_ID and publish:
                raise ValueError(
                    f"Set publish=false when requesting {action!r}; publish only when finalizing the node."
                )
        elif item_id == BASELINE_ID and not publish:
            raise ValueError(
                "Baseline item '0' must set publish=true so descendants retain the root reference node "
                "(or use action='retry_experiment' to fix broken baseline setup)."
            )
        elif item_id != BASELINE_ID and publish:
            checkout = Path(item.code_workspace_path) if item.code_workspace_path else None
            has_populated_checkout = is_populated_checkout_directory(checkout)
            if adopted_conditions and not has_populated_checkout:
                raise ValueError(
                    f"Workspace {checkout} is empty; populate the candidate source checkout before adopting conditions ({adopted_conditions})."
                )
            has_recorded_fingerprint = (
                item.verified_workspace_fingerprint is not None
                or item.submitted_workspace_fingerprint is not None
            )
            if (
                not has_populated_checkout
                and item.code_workspace_path
                and not has_recorded_fingerprint
            ):
                release_empty_checkout(item.code_workspace_path, explorer.workspaces_directory)
                clear_empty_workspace = True
        adoptable_conditions = item.adoptable_conditions if item.experiment_result else []
        if unknown := set(adopted_conditions).difference(adoptable_conditions):
            raise ValueError(
                f"Only conditions with valid measurements can be adopted. Check: {', '.join(sorted(unknown))}."
            )
        dedup_adopted = list(dict.fromkeys(adopted_conditions))
        checkout_path = (
            Path(item.code_workspace_path)
            if item.code_workspace_path and not clear_empty_workspace
            else None
        )
        if item_id != BASELINE_ID and (publish or action == "finish"):
            current_fp = (
                await asyncio.to_thread(compute_workspace_fingerprint, checkout_path)
                if checkout_path is not None and checkout_path.is_dir()
                else None
            )
            validate_deliverable_workspace_fingerprint(item, checkout_path, current_fp)
        explorer.workflow.validate_conclusion_submission(
            item,
            action=action,
            analysis_summary=analysis_summary,
            adopted_conditions=dedup_adopted,
            publish=publish,
            conclusion_markdown=conclusion_record,
        )
        record = f"\n**Next action — {action}:** {analysis_summary}\n"
        if conclusion_record:
            record += f"\n{conclusion_record}\n"
        update_fields: dict[str, object] = {
            "analysis_summary": analysis_summary,
            "adopted_conditions": dedup_adopted,
        }
        if clear_empty_workspace:
            update_fields["code_workspace_path"] = None
        pool.update(
            item_id,
            update_fields,
            record_entry=record,
        )
    except (OSError, ValidationError, ValueError) as error:
        raise ToolError(str(error)) from error
    explorer.next_action = ConclusionDecision(
        action=action,
        summary=analysis_summary,
        publish=publish,
    )
    return {"action": action}


# ------------------------------------------------------------------
# Markdown draft and resource-unit validation helpers
# ------------------------------------------------------------------


def read_markdown_draft(path: Path | None, *, required: bool, label: str) -> str | None:
    """Read a regular UTF-8 Markdown draft file (`<= 1 MiB`), enforcing `required` non-emptiness."""
    if path is None or path.is_symlink() or not path.is_file():
        if required:
            raise ValueError(
                f"Write the Markdown {label} directly to `{path}` before calling this tool."
            )
        return None
    size = path.stat().st_size
    if size > MAX_MARKDOWN_DRAFT_BYTES:
        raise ValueError(
            f"Markdown {label} file `{path}` ({size} bytes) exceeds the 1 MiB limit; keep raw logs in artifacts or remote storage."
        )
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        if required:
            raise ValueError(f"Markdown {label} file `{path}` must not be empty.")
        return None
    return content


def validate_required_units(task_submission: object, required_units: int) -> None:
    """Verify `required_units` fits within `experiment_resources.units` when Experimenters run in-team."""
    from forersi.workflow_runtimes.task import TaskSubmission

    assert isinstance(task_submission, TaskSubmission)
    if task_submission.agent_team.roles.get("Experimenter"):
        configured_units = max(
            1, len(task_submission.constraints.resources.experiment_resources.units)
        )
        if required_units > configured_units:
            raise ValueError(
                f"required_units ({required_units}) exceeds the {configured_units} configured "
                "experiment_resources.units; keep required_units within the declared pool."
            )

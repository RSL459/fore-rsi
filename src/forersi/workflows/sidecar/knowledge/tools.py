# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Role agents, schemas, MCP tools, and knowledge-tree validators for `SidecarKnowledgeWorkflow`."""

from __future__ import annotations

import asyncio
import difflib
import re
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationSubmission,
)
from forersi.workflow_runtimes.knowledge_base import (
    KNOWLEDGE_BASE_DIR_NAME,
    KNOWLEDGE_KIND,
    META_KNOWLEDGE_KIND,
    knowledge_template_path,
    validate_knowledge_tree,
)
from forersi.workflow_runtimes.knowledge_trees import (
    KnowledgeTreeDiff,
    copy_knowledge_tree,
    diff_knowledge_trees,
    initialize_empty_knowledge_tree,
    mirror_knowledge_tree,
    resolve_source_knowledge_dir,
)
from forersi.workflow_runtimes.lead_checker_workflow import (
    steer_lead_member_tool,
    submit_lead_checker_task,
)
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.task_pool_workflow import (
    BaseCoordinatorAgent,
    SubmissionFileInput,
    TaskSubmissionInput,
    resume_pool_workflow,
    stop_pool_workflow,
)
from forersi.workflow_runtimes.types import RequiredText
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.working_register import (
    append_working_register_reminder,
    should_replenish_full_principles,
)
from forersi.workflow_runtimes.workspace_provisioning import compute_workspace_fingerprint
from forersi.workflows.principles import resolve_principle_paths

if TYPE_CHECKING:
    from .workflow import SidecarKnowledgeWorkflow

__all__ = [
    "CheckerAgent",
    "CoordinatorAgent",
    "CurationAction",
    "CurationTurnDecision",
    "CuratorAgent",
    "KnowledgeCheckDecision",
    "KnowledgeFootprintSummary",
    "commit_curation_turn",
    "create_knowledge_batch",
    "effective_sync_target_dir",
    "require_batch_item",
    "resolve_curator_kb_footprint",
    "resolve_parent_knowledge_dir",
    "resolve_parent_knowledge_dirs",
    "validate_knowledge_check",
]

SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")
BOLD_MARKDOWN_RE = re.compile(r"\*\*[^*\n]+\*\*")
INLINE_CODE_SPAN_RE = re.compile(r"`[^`]*`")
UNATTENDED_KNOWLEDGE_CHECK_TIMEOUT_SECONDS = 1800.0
_INDEX_REL_PATHS: frozenset[str] = frozenset(
    {
        f"{KNOWLEDGE_KIND}/index.md",
        f"{META_KNOWLEDGE_KIND}/index.md",
    }
)

type CurationAction = Literal[
    "continue_curation",
    "promote_batch",
    "retire_batch",
    "finish",
]


@dataclass(frozen=True, slots=True)
class KnowledgeFootprintSummary:
    """Article count and `+added / -removed` line delta between two `knowledge_base/` trees."""

    target_label: str
    reference_label: str
    article_count: int
    net_article_delta: str
    added_lines: int
    removed_lines: int
    net_line_delta: str


@dataclass(frozen=True, slots=True)
class _NeutralPoolBatch:
    """Author-rationale-free batch summary exposed to blind `Checker` in `check_batch.j2`."""

    exploration_id: str
    name: str
    status: str
    parent_exploration_ids: tuple[str, ...]
    scope_description: str
    tree_diff_badge: str


# ------------------------------------------------------------------
# Structured curation and blind-verification Pydantic models
# ------------------------------------------------------------------


class CurationTurnDecision(BaseModel):
    """Commit this turn's knowledge-curation decision."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_curation_turn"

    action: CurationAction = Field(
        description="Turn outcome: 'promote_batch', 'continue_curation', 'retire_batch', or 'finish'."
    )
    analysis_summary: RequiredText = Field(
        description="Concise summary of primary sources verified, entries added/merged/pruned, and invariants preserved."
    )
    candidate_id: str | None = Field(
        default=None,
        description="Target batch `#ID` for `promote_batch`, `continue_curation`, or `retire_batch`.",
    )
    sync_target_dir: str | None = Field(
        default=None,
        description=(
            "Optional formal target `knowledge_base/` directory (or workflow directory) to mirror the "
            "verified `mature` knowledge tree into after independent `Checker` approval."
        ),
    )
    confirmed_stop_condition: str | None = Field(
        default=None,
        description="Exact string from `constraints.stop_conditions` when `action='finish'` satisfies one.",
    )


class KnowledgeCheckDecision(BaseModel):
    """Submit the independent audit verdict for a knowledge batch promotion or session finish."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_knowledge_check"

    approved: bool = Field(
        description=(
            "True only when every added/updated entry is backed by primary code, paper, or empirical "
            "evidence, free of single-incident noise or duplicate bloat, and `knowledge_base/` is valid."
        )
    )
    summary: RequiredText = Field(
        description=(
            "Audit findings: primary sources verified, signal-to-noise assessment, and concrete fixes "
            "required when `approved=False`."
        )
    )
    confirmed_stop_condition: str | None = Field(
        default=None,
        description=(
            "Exact string from `constraints.stop_conditions` verified by Checker when approving "
            "`action='finish'`, or None."
        ),
    )


# ------------------------------------------------------------------
# Role agents (`CoordinatorAgent`, `CuratorAgent`, `CheckerAgent`)
# ------------------------------------------------------------------


class CoordinatorAgent(BaseCoordinatorAgent):
    """User-facing entry agent publishing knowledge-curation tasks and relaying live steering."""

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: SidecarKnowledgeWorkflow,
    ) -> None:
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            coordinator_tools=(
                self.submit_task,
                self.steer_curator,
                self.resume_workflow,
                self.stop_workflow,
            ),
        )

    async def submit_task(
        self,
        task_submission: TaskSubmissionInput = None,
        submission_file: SubmissionFileInput = None,
        *,
        workflow: SidecarKnowledgeWorkflow,
    ) -> dict[str, int]:
        """Convert the user's knowledge-curation goal, sources, and target directory into a task declaration."""
        return await submit_lead_checker_task(
            task_submission,
            submission_file,
            workflow=workflow,
            role_guidance="(`Curator` and `Checker`).",
        )

    async def steer_curator(
        self,
        note: RequiredText,
        interpreted_intent: str | None = None,
        expanded_checks: list[str] | None = None,
        *,
        workflow: SidecarKnowledgeWorkflow,
    ) -> dict[str, str]:
        """Deliver an immediate operator steering instruction or topic priority update to Curator."""
        return await steer_lead_member_tool(
            note,
            interpreted_intent=interpreted_intent,
            expanded_checks=expanded_checks,
            workflow=workflow,
        )

    async def resume_workflow(self, *, workflow: SidecarKnowledgeWorkflow) -> dict[str, object]:
        """Resume execution of a paused, stopped, or standby knowledge-curation session."""
        revision = await resume_pool_workflow(workflow)
        await workflow.activate_from_coordinator()
        workflow.notify_operator_interrupt()
        return {"resumed": True, "revision_number": revision.revision_number}

    async def stop_workflow(
        self,
        reason: RequiredText,
        *,
        finish_task: bool = False,
        workflow: SidecarKnowledgeWorkflow,
    ) -> dict[str, object]:
        """Pause resumably (`finish_task=false`) or terminate (`finish_task=true`) this session."""
        return stop_pool_workflow(workflow, reason, finish_task=finish_task)


class CuratorAgent(BaseAgent):
    """Stateful knowledge architect and primary-source researcher in `SidecarKnowledgeWorkflow`."""

    role_name = "Curator"
    step_models = (CurationTurnDecision,)

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: SidecarKnowledgeWorkflow,
    ) -> None:
        self.workflow = workflow
        self.active_candidate_id: str | None = None
        self.last_validated_diff: KnowledgeTreeDiff | None = None
        tools = [
            register_agent_tool(create_knowledge_batch, curator=self),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2", {"role_name": self.role_name}),
                workflow.render_role_prompt(
                    "curator/system.j2",
                    {
                        "role_name": self.role_name,
                        "domain_template_path": knowledge_template_path(
                            KNOWLEDGE_KIND, language="en"
                        ),
                        "meta_template_path": knowledge_template_path(
                            META_KNOWLEDGE_KIND, language="en"
                        ),
                    },
                ),
            ]
        )

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute curation token spend to the active batch `#ID`."""
        cid = self.active_candidate_id or self.workflow.checkpoint.active_candidate_id
        return (cid,) if cid else ()

    async def run_curation_turn(
        self,
        revision: TaskRevision,
        *,
        wake_reasons: tuple[str, ...],
        feedback: str | None = None,
    ) -> CurationTurnDecision:
        """Execute one continuous curation turn to create, refine, promote, or finish knowledge batches."""
        self.active_candidate_id = self.workflow.checkpoint.active_candidate_id
        await self.workflow.ensure_fresh_report()
        pool_items: list[ExplorationItem] = self.workflow.exploration_pool.list()
        latest_mature = self.workflow.latest_mature_item()
        latest_mature_kb_dir = (
            self.workflow.item_knowledge_dir(latest_mature) if latest_mature is not None else None
        )
        active_cid = self.workflow.checkpoint.active_candidate_id
        continue_count = (
            self.workflow.checkpoint.active_candidate_continue_turns if active_cid else 0
        )
        kb_footprint = await asyncio.to_thread(
            resolve_curator_kb_footprint,
            self.workflow,
            active_candidate_id=active_cid,
            latest_mature=latest_mature,
            latest_mature_kb_dir=latest_mature_kb_dir,
        )
        compacted_now = self.reanchor_due
        principle_paths = resolve_principle_paths(("doc_style", "ui_copy"))
        context = {
            "revision": revision.revision_number,
            "task_file": revision.revision_file_path.resolve(),
            "wake_reasons": wake_reasons,
            "feedback": feedback,
            "active_candidate_id": active_cid,
            "active_batch_continue_count": continue_count,
            "kb_footprint": kb_footprint,
            "sync_target_dir": self.workflow.checkpoint.sync_target_dir,
            "latest_mature": latest_mature,
            "latest_mature_kb_dir": latest_mature_kb_dir,
            "pool_items": pool_items,
            "workspaces_directory": self.workflow.workspaces_directory,
            "session_knowledge_dir": (self.workflow.session_directory / "knowledge_base").resolve(),
            "reference_sessions": self.workflow.reference_sessions,
            "stop_conditions": tuple(revision.task_submission.constraints.stop_conditions),
            "budget_status": self.workflow.task.budget_status(),
            "compaction_reanchor_due": compacted_now,
            "principle_reanchor_paths": [str(p) for p in principle_paths],
            "replenish_full_principles": should_replenish_full_principles(
                turn_index=len(pool_items) + 1,
                compacted=compacted_now,
                stage_inflection=bool(feedback),
            ),
            "create_tool": create_knowledge_batch.__name__,
            "tool": CurationTurnDecision.tool_name,
        }
        rendered_prompt = merge_prompts(
            [
                self.workflow.render_role_prompt(
                    "common/user.j2",
                    {
                        "viewer_workgroup": self.workgroup.workgroup_name,
                        "viewer_member": self.get_full_name(),
                    },
                ),
                self.workflow.render_role_prompt("curator/curate.j2", context),
            ]
        )
        prompt = await asyncio.to_thread(
            append_working_register_reminder,
            rendered_prompt,
            self.workflow.session_directory,
            active_step="curate_knowledge",
            active_member=self.get_full_name(),
            compaction_events=self.observed_compaction_events,
            compaction_reanchor_due=compacted_now,
            latest_steers=[feedback] if feedback else (),
            dynamic_sections=(
                (
                    "Active Knowledge Curation State",
                    [
                        (
                            f"- Active batch candidate: `#{active_cid}` "
                            f"(`{continue_count}` consecutive `continue_curation` turn(s) unsettled)"
                            if active_cid
                            else "- Active batch candidate: `none`"
                        ),
                        (
                            f"- Knowledge tree footprint ({kb_footprint.target_label} vs "
                            f"{kb_footprint.reference_label}): `{kb_footprint.article_count}` articles "
                            f"(`{kb_footprint.net_article_delta}` net), lines "
                            f"`+{kb_footprint.added_lines} / -{kb_footprint.removed_lines}` "
                            f"(`{kb_footprint.net_line_delta}` net)"
                        ),
                        f"- Sync target directory: `{self.workflow.checkpoint.sync_target_dir or 'session knowledge_base/'}`",
                    ],
                ),
            ),
            default_topics=("doc_style", "ui_copy"),
        )
        return await self.ask(
            prompt,
            CurationTurnDecision,
            step="curate_knowledge",
            validate=lambda item: asyncio.to_thread(commit_curation_turn, self, item),
            retry_prompt=(
                "Your visible curation analysis is already in context: address any validation "
                f"error above and call `{CurationTurnDecision.tool_name}` directly now without "
                "repeating prior searches or prose."
            ),
        )


class CheckerAgent(BaseAgent):
    """Independent blind auditor verifying primary-source accuracy, signal-to-noise, and tree integrity."""

    role_name = "Checker"
    mounts_session_skills = False
    mounts_session_knowledge_bases = False
    allows_team_messaging = False
    turn_timeout_seconds = UNATTENDED_KNOWLEDGE_CHECK_TIMEOUT_SECONDS
    turn_timeout_retry_limit = 0
    activity_kind = "reviewing"
    step_models = (KnowledgeCheckDecision,)

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: SidecarKnowledgeWorkflow,
    ) -> None:
        self.workflow = workflow
        self.active_candidate_id: str | None = None
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=())
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2", {"role_name": self.role_name}),
                workflow.render_role_prompt(
                    "checker/system.j2",
                    {"role_name": self.role_name},
                ),
            ]
        )

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute audit token spend to the knowledge batch currently under review."""
        return (self.active_candidate_id,) if self.active_candidate_id else ()

    async def review_curation_submission(
        self,
        revision: TaskRevision,
        *,
        decision: CurationTurnDecision,
        candidate: ExplorationItem | None,
        tree_diff: KnowledgeTreeDiff | None,
    ) -> KnowledgeCheckDecision:
        """Run a fresh-context independent audit on `candidate` (`promote_batch`) or `finish`."""
        await self.reset_conversation()
        self.active_candidate_id = candidate.exploration_id if candidate is not None else None
        try:
            candidate_kb_dir = None
            parent_kb_dir = None
            parent_kb_dirs: list[tuple[str, object]] = []
            if candidate is not None and candidate.exploration_id is not None:
                candidate_kb_dir = self.workflow.item_knowledge_dir(candidate)
                parent_kb_dir = resolve_parent_knowledge_dir(self.workflow, candidate)
                parent_kb_dirs = list(resolve_parent_knowledge_dirs(self.workflow, candidate))
            else:
                latest_mature = self.workflow.latest_mature_item()
                if latest_mature is not None:
                    candidate_kb_dir = self.workflow.item_knowledge_dir(latest_mature)

            baseline_item = self.workflow.baseline_item()
            baseline_kb_dir = (
                self.workflow.item_knowledge_dir(baseline_item)
                if baseline_item is not None
                else None
            )
            sync_target = effective_sync_target_dir(self.workflow, decision)
            self.workflow.pending_review_sync_target_dir = sync_target
            stop_conditions = tuple(revision.task_submission.constraints.stop_conditions)
            is_finish = decision.action == "finish"
            neutral_pool_batches = await asyncio.to_thread(
                _build_neutral_pool_batches,
                self.workflow,
                self.workflow.exploration_pool.list(),
            )
            # Stage: omit Curator's persuasive `analysis_summary` and raw pool summaries so blind Checker audits primary files.
            context = {
                "revision": revision.revision_number,
                "task_file": revision.revision_file_path.resolve(),
                "is_finish": is_finish,
                "candidate": candidate,
                "candidate_kb_dir": candidate_kb_dir,
                "parent_kb_dir": parent_kb_dir,
                "parent_kb_dirs": parent_kb_dirs,
                "baseline_kb_dir": baseline_kb_dir,
                "tree_diff": tree_diff,
                "sync_target_dir": sync_target,
                "stop_conditions": stop_conditions,
                "confirmed_stop_condition": decision.confirmed_stop_condition,
                "reference_sessions": self.workflow.reference_sessions,
                "neutral_pool_batches": neutral_pool_batches,
                "tool": KnowledgeCheckDecision.tool_name,
            }
            prompt = merge_prompts(
                [
                    self.workflow.render_role_prompt(
                        "common/user.j2",
                        {
                            "viewer_workgroup": self.workgroup.workgroup_name,
                            "viewer_member": self.get_full_name(),
                            "include_shared_messages": False,
                        },
                    ),
                    self.workflow.render_role_prompt("checker/check_batch.j2", context),
                ]
            )
            return await self.ask(
                prompt,
                KnowledgeCheckDecision,
                step="check_knowledge_batch",
                validate=lambda item: asyncio.to_thread(
                    validate_knowledge_check,
                    candidate_kb_dir=candidate_kb_dir,
                    allowed_stop_conditions=stop_conditions,
                    is_finish=is_finish,
                    decision=item,
                ),
                retry_prompt=(
                    "Your visible review analysis is already in context: address any validation "
                    f"error above and call `{KnowledgeCheckDecision.tool_name}` directly now "
                    "without repeating prior reads or prose."
                ),
            )
        finally:
            self.active_candidate_id = None
            self.workflow.pending_review_sync_target_dir = None


# ------------------------------------------------------------------
# Knowledge batch MCP tool and deterministic turn/check validators
# ------------------------------------------------------------------


async def create_knowledge_batch(
    name: RequiredText,
    description: RequiredText,
    parent_exploration_ids: list[str] | None = None,
    source_knowledge: str | None = None,
    *,
    curator: CuratorAgent,
) -> dict[str, object]:
    """Create `#0` baseline (snapshotting `source_knowledge` or empty indices) or branch a new batch `#ID`."""
    workflow = curator.workflow
    revision = workflow.task.current_task
    if revision is None:
        raise ToolError("No active task revision exists yet.")

    parent_ids = [pid.strip() for pid in (parent_exploration_ids or ()) if pid and pid.strip()]
    slug = SLUG_CLEAN_RE.sub("-", name.lower()).strip("-")[:36].strip("-") or "knowledge"
    try:
        validated_sub = ExplorationSubmission(name=name, description=description)
    except ValidationError as error:
        raise ToolError(str(error)) from error

    if workflow.exploration_pool.is_empty():
        return await asyncio.to_thread(
            initialize_baseline_knowledge_batch,
            curator,
            revision=revision,
            submission=validated_sub,
            slug=slug,
            parent_ids=parent_ids,
            source_knowledge=source_knowledge,
        )
    return await asyncio.to_thread(
        branch_derived_knowledge_batch,
        curator,
        revision=revision,
        submission=validated_sub,
        slug=slug,
        parent_ids=parent_ids,
        source_knowledge=source_knowledge,
    )


def commit_curation_turn(
    curator: CuratorAgent,
    decision: CurationTurnDecision,
) -> CurationTurnDecision:
    """Validate `decision` deterministically against `ExplorationPool` and `validate_knowledge_tree`."""
    workflow = curator.workflow
    curator.last_validated_diff = None
    pool = workflow.exploration_pool
    if pool.is_empty():
        raise ToolError(
            f"Create baseline `#0` via `{create_knowledge_batch.__name__}` before submitting the turn."
        )

    if decision.sync_target_dir is not None:
        if not decision.sync_target_dir.strip():
            decision = decision.model_copy(update={"sync_target_dir": ""})
        else:
            resolved_sync = resolve_sync_target_path(decision.sync_target_dir)
            if resolved_sync == (workflow.session_directory / KNOWLEDGE_BASE_DIR_NAME).resolve():
                decision = decision.model_copy(update={"sync_target_dir": ""})
            else:
                decision = decision.model_copy(update={"sync_target_dir": str(resolved_sync)})

    if decision.action == "continue_curation":
        if decision.sync_target_dir is not None:
            workflow.checkpoint.sync_target_dir = decision.sync_target_dir or None
        cid = (
            (
                decision.candidate_id
                or curator.active_candidate_id
                or workflow.checkpoint.active_candidate_id
                or ""
            )
            .strip()
            .lstrip("#")
        )
        if cid:
            cand = require_batch_item(workflow, cid)
            if cand.status == "exploring":
                if workflow.checkpoint.active_candidate_id != cid:
                    workflow.checkpoint.active_candidate_continue_turns = 0
                workflow.checkpoint.active_candidate_id = cid
                curator.active_candidate_id = cid
            return decision.model_copy(update={"candidate_id": cid})
        return decision

    if decision.action == "retire_batch":
        cid = (
            (
                decision.candidate_id
                or curator.active_candidate_id
                or workflow.checkpoint.active_candidate_id
                or ""
            )
            .strip()
            .lstrip("#")
        )
        if not cid or cid == BASELINE_ID:
            raise ToolError("Pass a non-baseline `candidate_id` when `action='retire_batch'`.")
        cand = require_batch_item(workflow, cid)
        if cand.status == "mature":
            raise ToolError(f"Batch #{cid} is already `'mature'` and cannot be retired.")
        curator.active_candidate_id = cid
        return decision.model_copy(update={"candidate_id": cid})

    if decision.action == "promote_batch":
        cid = (
            (
                decision.candidate_id
                or curator.active_candidate_id
                or workflow.checkpoint.active_candidate_id
                or ""
            )
            .strip()
            .lstrip("#")
        )
        if not cid or cid == BASELINE_ID:
            raise ToolError(
                "Pass a non-baseline `candidate_id` (`#1`, `#2`, ...) when `action='promote_batch'`."
            )
        cand = require_batch_item(workflow, cid)
        if cand.status not in ("exploring", "pending_confirmation"):
            raise ToolError(f"Batch #{cid} has status {cand.status!r} and cannot be promoted.")
        kb_dir = workflow.item_knowledge_dir(cand)
        if kb_dir is None or not kb_dir.is_dir():
            raise ToolError(f"Batch #{cid} has no `knowledge_base/` directory on disk.")
        parent_kb = resolve_parent_knowledge_dir(workflow, cand)
        try:
            diff = diff_knowledge_trees(parent_kb, kb_dir)
        except ValueError as error:
            raise ToolError(f"Knowledge tree validation failed in `{kb_dir}`: {error}") from error
        if not diff.has_changes:
            raise ToolError(
                f"Batch #{cid} makes zero entry additions, updates, or removals relative to its parent; "
                "edit `knowledge_base/` before promoting or use `action='retire_batch'`."
            )
        validate_clean_knowledge_markdown(kb_dir)
        curator.active_candidate_id = cid
        curator.last_validated_diff = diff
        return decision.model_copy(update={"candidate_id": cid})

    active_items = [
        f"#{it.exploration_id} ({it.status})"
        for it in pool.list()
        if it.exploration_id and it.status in ("exploring", "pending_confirmation")
    ]
    if active_items:
        raise ToolError(
            f"Settle or retire active batches before `action='finish'`: {', '.join(active_items)}."
        )
    mature_batches = [
        it
        for it in pool.list()
        if it.exploration_id and it.exploration_id != BASELINE_ID and it.status == "mature"
    ]
    if not mature_batches:
        raise ToolError(
            "Promote at least one curated knowledge batch (`#1` or later) to `'mature'` before `action='finish'`."
        )
    consumed_parent_ids = {
        pid for it in pool.list() if it.status == "mature" for pid in it.parent_exploration_ids
    }
    mature_leaves = [it for it in mature_batches if it.exploration_id not in consumed_parent_ids]
    if len(mature_leaves) > 1:
        leaf_labels = ", ".join(f"#{it.exploration_id}" for it in mature_leaves)
        raise ToolError(
            f"Multiple unmerged `mature` knowledge leaves exist ({leaf_labels}); "
            "branch and promote one unified synthesis batch merging them before `action='finish'`."
        )
    final_kb = workflow.item_knowledge_dir(mature_leaves[0])
    if final_kb is None or not final_kb.is_dir():
        raise ToolError(
            f"Final mature batch #{mature_leaves[0].exploration_id} has no `knowledge_base/` directory on disk."
        )
    try:
        validate_knowledge_tree(final_kb, source="builtin")
    except ValueError as error:
        raise ToolError(f"Knowledge tree validation failed in `{final_kb}`: {error}") from error
    validate_clean_knowledge_markdown(final_kb)
    revision = workflow.task.current_task
    if decision.confirmed_stop_condition and revision is not None:
        allowed = tuple(revision.task_submission.constraints.stop_conditions)
        if decision.confirmed_stop_condition not in allowed:
            raise ToolError(
                f"`confirmed_stop_condition` must match one of {allowed!r} or be omitted."
            )
    return decision


def validate_knowledge_check(
    *,
    candidate_kb_dir: Path | None,
    allowed_stop_conditions: tuple[str, ...] = (),
    is_finish: bool = False,
    decision: KnowledgeCheckDecision,
) -> KnowledgeCheckDecision:
    """Ensure `Checker` never approves a malformed `knowledge_base/` or unverified `stop_condition`."""
    if decision.confirmed_stop_condition:
        if not decision.approved:
            raise ToolError("Omit `confirmed_stop_condition` when `approved=False`.")
        if not is_finish:
            raise ToolError(
                "`confirmed_stop_condition` is only valid when auditing `action='finish'`."
            )
        if decision.confirmed_stop_condition not in allowed_stop_conditions:
            raise ToolError(
                f"`confirmed_stop_condition` must match one of {allowed_stop_conditions!r} or be omitted."
            )
    if decision.approved:
        if candidate_kb_dir is None or not candidate_kb_dir.is_dir():
            raise ToolError("Cannot approve: candidate `knowledge_base/` directory is missing.")
        try:
            validate_knowledge_tree(candidate_kb_dir, source="builtin")
        except ValueError as error:
            raise ToolError(
                f"Cannot approve invalid `knowledge_base/` at {candidate_kb_dir}: {error}"
            ) from error
        validate_clean_knowledge_markdown(candidate_kb_dir)
    return decision


# ------------------------------------------------------------------
# Batch initialization, branching, and path-resolution helpers
# ------------------------------------------------------------------


def initialize_baseline_knowledge_batch(
    curator: CuratorAgent,
    *,
    revision: TaskRevision,
    submission: ExplorationSubmission,
    slug: str,
    parent_ids: list[str],
    source_knowledge: str | None,
) -> dict[str, object]:
    """Snapshot `source_knowledge` (or create an empty tree) and settle `#0` as `'mature'`."""
    if parent_ids:
        raise ToolError("Baseline `#0` must be created first with `parent_exploration_ids=[]`.")
    workflow = curator.workflow
    pool = workflow.exploration_pool
    curator_model, _ = curator.agent_runtime.model_selection()
    ws_dir = (workflow.workspaces_directory / f"{BASELINE_ID}-{slug}").resolve()
    kb_dir = ws_dir / KNOWLEDGE_BASE_DIR_NAME
    resolved_source_str: str | None = None
    try:
        if source_knowledge and source_knowledge.strip():
            src_kb = resolve_source_knowledge_dir(source_knowledge)
            resolved_source_str = str(src_kb)
            copy_knowledge_tree(src_kb, kb_dir)
            validated_tree = validate_knowledge_tree(kb_dir, source="builtin")
            domain_n = len(validated_tree.get(KNOWLEDGE_KIND, ()))
            meta_n = sum(len(v) for k, v in validated_tree.items() if k != KNOWLEDGE_KIND)
        else:
            initialize_empty_knowledge_tree(kb_dir)
            domain_n = 0
            meta_n = 0
    except ValueError as error:
        raise ToolError(f"Cannot initialize `#0` knowledge base: {error}") from error

    total_n = domain_n + meta_n
    summary = (
        f"Snapshotted baseline knowledge tree from {resolved_source_str} "
        f"({total_n} entries: {domain_n} domain, {meta_n} meta-knowledge)."
        if resolved_source_str
        else "Initialized clean empty baseline knowledge tree (0 entries)."
    )
    mirror_knowledge_tree(kb_dir, workflow.session_directory / KNOWLEDGE_BASE_DIR_NAME)
    baseline_fp = compute_workspace_fingerprint(ws_dir)
    baseline_item = ExplorationItem(
        exploration_id=BASELINE_ID,
        name=submission.name,
        description=submission.description,
        status="mature",
        parent_exploration_ids=[],
        code_workspace_path=str(ws_dir),
        verified_workspace_fingerprint=baseline_fp,
        workflow_source=resolved_source_str,
        experiment_summary=f"{total_n} baseline entries ({domain_n} domain, {meta_n} meta)",
        analysis_summary=summary,
        workgroup_name=curator.workgroup.workgroup_name,
        explorer_name=curator.agent_name,
        explorer_model=curator_model,
    )
    pool.add(baseline_item, task_revision_number=revision.revision_number)
    curator.attribute_unbound_turn_work(BASELINE_ID)
    pool.append_record(BASELINE_ID, f"## Baseline Inventory\n\n{summary}")
    workflow.request_report_refresh()
    return {
        "exploration_id": BASELINE_ID,
        "status": "mature",
        "workspace_dir": str(ws_dir),
        "workspace_knowledge_dir": str(kb_dir),
        "source_knowledge_dir": resolved_source_str,
        "domain_entries": domain_n,
        "meta_entries": meta_n,
        "total_entries": total_n,
    }


def branch_derived_knowledge_batch(
    curator: CuratorAgent,
    *,
    revision: TaskRevision,
    submission: ExplorationSubmission,
    slug: str,
    parent_ids: list[str],
    source_knowledge: str | None,
) -> dict[str, object]:
    """Clone a `'mature'` parent's `knowledge_base/` into `workspaces/<id>-<slug>/knowledge_base/`."""
    if source_knowledge and source_knowledge.strip():
        raise ToolError(
            "`source_knowledge` is only accepted when creating baseline `#0`; "
            "branch derived batches from an existing `mature` batch via `parent_exploration_ids`."
        )
    workflow = curator.workflow
    pool = workflow.exploration_pool
    if not parent_ids:
        latest = workflow.latest_mature_item()
        if latest is None or latest.exploration_id is None:
            raise ToolError("Pass `parent_exploration_ids` naming at least one `mature` batch.")
        parent_ids = [latest.exploration_id]

    parent_items: list[ExplorationItem] = []
    for pid in dict.fromkeys(parent_ids):
        p_item = require_batch_item(workflow, pid)
        if p_item.status != "mature":
            raise ToolError(
                f"Parent batch #{pid} has status {p_item.status!r}; only `'mature'` batches can be branched."
            )
        parent_items.append(p_item)

    primary_parent_kb = workflow.item_knowledge_dir(parent_items[0])
    if primary_parent_kb is None or not primary_parent_kb.is_dir():
        raise ToolError(
            f"Parent batch #{parent_items[0].exploration_id} has no readable `knowledge_base/` directory."
        )

    existing_ids = [
        int(it.exploration_id)
        for it in pool.list()
        if it.exploration_id is not None and it.exploration_id.isdigit()
    ]
    next_id = str((max(existing_ids) + 1) if existing_ids else 1)
    ws_dir = (workflow.workspaces_directory / f"{next_id}-{slug}").resolve()
    kb_dir = ws_dir / KNOWLEDGE_BASE_DIR_NAME
    copy_knowledge_tree(primary_parent_kb, kb_dir)

    curator_model, _ = curator.agent_runtime.model_selection()
    resolved_parents = [p.exploration_id for p in parent_items if p.exploration_id]
    created_id = pool.add(
        ExplorationItem(
            exploration_id=next_id,
            name=submission.name,
            description=submission.description,
            status="exploring",
            parent_exploration_ids=resolved_parents,
            provisioned_from_parent_id=resolved_parents[0] if resolved_parents else BASELINE_ID,
            code_workspace_path=str(ws_dir),
            workgroup_name=curator.workgroup.workgroup_name,
            explorer_name=curator.agent_name,
            explorer_model=curator_model,
        ),
        task_revision_number=revision.revision_number,
    )
    curator.active_candidate_id = created_id
    workflow.checkpoint.active_candidate_id = created_id
    workflow.checkpoint.active_candidate_continue_turns = 0
    workflow.save_checkpoint()
    workflow.request_report_refresh()
    return {
        "exploration_id": created_id,
        "status": "exploring",
        "parent_exploration_ids": resolved_parents,
        "workspace_dir": str(ws_dir),
        "workspace_knowledge_dir": str(kb_dir),
    }


def require_batch_item(workflow: SidecarKnowledgeWorkflow, candidate_id: str) -> ExplorationItem:
    """Fetch `candidate_id` from `ExplorationPool` or raise an actionable `ToolError`."""
    try:
        return workflow.exploration_pool.get(candidate_id)
    except FileNotFoundError as error:
        raise ToolError(f"Batch #{candidate_id} does not exist in ExplorationPool.") from error


def resolve_parent_knowledge_dirs(
    workflow: SidecarKnowledgeWorkflow,
    item: ExplorationItem,
) -> list[tuple[str, Path]]:
    """Resolve all readable `(parent_id, knowledge_base_dir)` pairs for `item`."""
    resolved: list[tuple[str, Path]] = []
    for pid in dict.fromkeys(item.parent_exploration_ids):
        try:
            parent = workflow.exploration_pool.get(pid)
        except FileNotFoundError:
            parent = None
        if parent is not None:
            kb_dir = workflow.item_knowledge_dir(parent)
            if kb_dir is not None and kb_dir.is_dir():
                resolved.append((pid, kb_dir))
    return resolved


def resolve_parent_knowledge_dir(
    workflow: SidecarKnowledgeWorkflow,
    item: ExplorationItem,
) -> Path | None:
    """Resolve `item`'s primary parent `knowledge_base/` directory on disk, or `None` for `#0`."""
    parent_dirs = resolve_parent_knowledge_dirs(workflow, item)
    return parent_dirs[0][1] if parent_dirs else None


def effective_sync_target_dir(
    workflow: SidecarKnowledgeWorkflow,
    decision: CurationTurnDecision,
) -> str | None:
    """Resolve the formal write-back `knowledge_base/` path for `decision` (`''` clears stored target)."""
    if decision.sync_target_dir is not None:
        return decision.sync_target_dir or None
    if decision.action in ("promote_batch", "finish"):
        return workflow.checkpoint.sync_target_dir
    return None


def resolve_sync_target_path(raw_target: str) -> Path:
    """Validate an optional formal `knowledge_base/` or `knowledge/<pkg>` write-back target path."""
    from forersi.workflow_runtimes.knowledge import (
        PUBLIC_KNOWLEDGE_DIR_NAME,
        is_knowledge_tree_leaf_dir,
        resolve_knowledge_base_specs,
    )

    cleaned = raw_target.strip()
    if not cleaned:
        raise ToolError("`sync_target_dir` must not be blank when supplied.")
    candidate = Path(cleaned).expanduser()
    if not candidate.exists() and "/" not in cleaned and "\\" not in cleaned:
        with suppress(ValueError):
            resolved_pkgs = resolve_knowledge_base_specs((cleaned,))
            if len(resolved_pkgs) == 1:
                return resolved_pkgs[0].source_directory
    target = candidate.resolve()
    if target.is_file():
        raise ToolError(f"`sync_target_dir` must be a directory path, not a file: {target}")
    if (target / "workflow.py").is_file() and target.name != KNOWLEDGE_BASE_DIR_NAME:
        target = (target / KNOWLEDGE_BASE_DIR_NAME).resolve()
    is_named_package_target = (
        target.name == KNOWLEDGE_BASE_DIR_NAME
        or is_knowledge_tree_leaf_dir(target)
        or PUBLIC_KNOWLEDGE_DIR_NAME in target.parent.parts
    )
    if not is_named_package_target:
        raise ToolError(
            f"`sync_target_dir` must point to a `{KNOWLEDGE_BASE_DIR_NAME}` directory, an existing "
            f"knowledge package, or a package under `{PUBLIC_KNOWLEDGE_DIR_NAME}/` "
            f"(or a workflow directory containing `workflow.py`), got `{target}`."
        )
    if not target.parent.is_dir():
        raise ToolError(f"Parent directory of `sync_target_dir` does not exist: {target.parent}")
    return target


def validate_clean_knowledge_markdown(knowledge_base_dir: Path) -> None:
    """Reject `**bold**` Markdown emphasis inside curated knowledge articles."""
    for md_file in sorted(knowledge_base_dir.rglob("*.md")):
        if not md_file.is_file():
            continue
        in_fence = False
        for line_no, raw_line in enumerate(
            md_file.read_text(encoding="utf-8", errors="replace").splitlines(),
            start=1,
        ):
            stripped = raw_line.strip()
            if stripped.startswith(("```", "~~~")):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            plain = INLINE_CODE_SPAN_RE.sub("", raw_line)
            if BOLD_MARKDOWN_RE.search(plain):
                rel = md_file.relative_to(knowledge_base_dir).as_posix()
                raise ToolError(
                    f"Curated knowledge article `{rel}:{line_no}` uses `**bold**` emphasis; "
                    "keep entries plain-text and bold-free before approval."
                )


def _read_kb_article_lines_map(kb_dir: Path | None) -> dict[str, list[str]]:
    """Read `{relative_posix_path: lines}` for all non-index Markdown articles under `kb_dir`."""
    if kb_dir is None or not kb_dir.is_dir():
        return {}
    articles: dict[str, list[str]] = {}
    for md_file in sorted(kb_dir.rglob("*.md")):
        if not md_file.is_file():
            continue
        rel = md_file.relative_to(kb_dir).as_posix()
        if rel in _INDEX_REL_PATHS:
            continue
        with suppress(OSError):
            articles[rel] = md_file.read_text(encoding="utf-8", errors="replace").splitlines()
    return articles


def _compute_kb_tree_footprint(
    target_kb_dir: Path | None,
    *,
    target_label: str,
    reference_kb_dir: Path | None,
    reference_label: str,
) -> KnowledgeFootprintSummary:
    """Compute article count and `+added / -removed` line delta between two `knowledge_base/` trees."""
    target_articles = _read_kb_article_lines_map(target_kb_dir)
    ref_articles = _read_kb_article_lines_map(reference_kb_dir)
    added_lines = 0
    removed_lines = 0
    for rel_path in sorted(set(ref_articles) | set(target_articles)):
        ref_lines = ref_articles.get(rel_path)
        cur_lines = target_articles.get(rel_path)
        if ref_lines is None and cur_lines is not None:
            added_lines += len(cur_lines)
        elif cur_lines is None and ref_lines is not None:
            removed_lines += len(ref_lines)
        elif ref_lines is not None and cur_lines is not None and ref_lines != cur_lines:
            matcher = difflib.SequenceMatcher(None, ref_lines, cur_lines)
            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                if tag == "insert":
                    added_lines += j2 - j1
                elif tag == "delete":
                    removed_lines += i2 - i1
                elif tag == "replace":
                    removed_lines += i2 - i1
                    added_lines += j2 - j1
    article_delta = len(target_articles) - len(ref_articles)
    line_delta = added_lines - removed_lines
    return KnowledgeFootprintSummary(
        target_label=target_label,
        reference_label=reference_label,
        article_count=len(target_articles),
        net_article_delta=f"{article_delta:+d}",
        added_lines=added_lines,
        removed_lines=removed_lines,
        net_line_delta=f"{line_delta:+d}",
    )


def resolve_curator_kb_footprint(
    workflow: SidecarKnowledgeWorkflow,
    *,
    active_candidate_id: str | None,
    latest_mature: ExplorationItem | None,
    latest_mature_kb_dir: Path | None,
) -> KnowledgeFootprintSummary:
    """Resolve the active batch (or latest mature tree) footprint relative to `<latest_mature_kb_dir>` or `#0`."""
    baseline = workflow.baseline_item()
    baseline_kb_dir = workflow.item_knowledge_dir(baseline) if baseline is not None else None
    if active_candidate_id:
        active_item: ExplorationItem | None = None
        with suppress(FileNotFoundError):
            active_item = workflow.exploration_pool.get(active_candidate_id)
        active_kb_dir = (
            workflow.item_knowledge_dir(active_item) if active_item is not None else None
        )
        if latest_mature is not None and latest_mature_kb_dir is not None:
            ref_dir: Path | None = latest_mature_kb_dir
            ref_label = f"latest mature #{latest_mature.exploration_id}"
        elif baseline_kb_dir is not None:
            ref_dir = baseline_kb_dir
            ref_label = "baseline #0"
        else:
            ref_dir = None
            ref_label = "empty baseline"
        return _compute_kb_tree_footprint(
            active_kb_dir,
            target_label=f"batch #{active_candidate_id}",
            reference_kb_dir=ref_dir,
            reference_label=ref_label,
        )
    if latest_mature is not None and latest_mature_kb_dir is not None:
        return _compute_kb_tree_footprint(
            latest_mature_kb_dir,
            target_label=f"latest mature #{latest_mature.exploration_id}",
            reference_kb_dir=baseline_kb_dir,
            reference_label="baseline #0" if baseline_kb_dir is not None else "empty baseline",
        )
    return _compute_kb_tree_footprint(
        None,
        target_label="session knowledge_base/",
        reference_kb_dir=None,
        reference_label="empty baseline",
    )


def _build_neutral_pool_batches(
    workflow: SidecarKnowledgeWorkflow,
    pool_items: list[ExplorationItem],
) -> tuple[_NeutralPoolBatch, ...]:
    """Project `pool_items` to neutral batch scope and deterministic on-disk entry diff badges only."""
    batches: list[_NeutralPoolBatch] = []
    for item in pool_items:
        eid = item.exploration_id
        if not eid:
            continue
        scope_desc = " ".join((item.description or "").split())
        kb_dir = workflow.item_knowledge_dir(item)
        badge = ""
        if eid == BASELINE_ID:
            if kb_dir is not None and kb_dir.is_dir():
                with suppress(ValueError, OSError):
                    validated = validate_knowledge_tree(kb_dir, source="builtin")
                    domain_n = len(validated.get(KNOWLEDGE_KIND, ()))
                    meta_n = sum(len(v) for k, v in validated.items() if k != KNOWLEDGE_KIND)
                    badge = (
                        f"{domain_n + meta_n} baseline entries ({domain_n} domain, {meta_n} meta)"
                    )
        elif kb_dir is not None and kb_dir.is_dir():
            with suppress(ValueError, OSError):
                badge = diff_knowledge_trees(
                    resolve_parent_knowledge_dir(workflow, item),
                    kb_dir,
                ).compact_badge()
        batches.append(
            _NeutralPoolBatch(
                exploration_id=eid,
                name=item.name,
                status=item.status,
                parent_exploration_ids=tuple(item.parent_exploration_ids),
                scope_description=scope_desc,
                tree_diff_badge=badge,
            )
        )
    return tuple(batches)

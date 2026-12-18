# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Explorer role driving baseline preparation, direction proposals, implementation, and conclusions.

When `shared/target_profile.md` is not yet on disk, `explorer-1` in `explorers` distills a reusable
target profile once before registering baseline `#0` (or adopting `--reference` nodes); each
`Explorer` maintains one continuous auto-compacted conversation across nodes so codebase knowledge,
external research, and probe findings compound over the session, reading `frontier_brief.md`,
`shared/`, and `knowledge_base/` via native file tools and submitting typed metadata via MCP tools.
"""

from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.agent_runtimes.tool_mcp import (
    AgentTool,
    register_agent_tool,
)
from forersi.config import AgentConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from forersi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
)
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspace_provisioning import is_populated_checkout_directory

from .lineage import find_unmerged_component_leaders
from .tools import (
    ConclusionDecision,
    announce_exploration_focus,
    report_no_viable_direction,
    submit_exploration_item,
    submit_exploration_update,
    submit_next_action,
    submit_reference_adoption,
    switch_primary_parent,
)

if TYPE_CHECKING:
    from ...checkpoint import EvaluationMode
    from ...reference_adoption import ReferenceAdoptionPlan
    from ...workflow import TaskDefaultWorkflow

__all__ = ["ExplorerAgent"]


class ExplorerAgent(BaseAgent):
    """Own one Explorer conversation in `explorers`; `ExplorationPool` and `ExplorationSubflow` own items.

    Step progression across per-node Explorer sessions:
        [explorer-1] `study_framework` (when `target_profile.md` absent) --> `prepare_baseline` (`#0`)
                         --> [optional `#0` measurement & `conclude_exploration`] --> candidate rounds
        [explorer-k] `propose_direction` (1-turn register + implement fast path, or fallback `explore_item`)
                         --> [async experiment queue] --> `conclude_exploration`
    """

    role_name = "Explorer"

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: "TaskDefaultWorkflow",
    ) -> None:
        """Bind Explorer MCP tools to `self` and configure pool-scoped system instructions."""
        self.workflow = workflow
        self.workspaces_directory = workflow.workspaces_directory
        self.drafts_directory = workflow.workflow_runtime_directory / "drafts"
        self.current_exploration_item_id: str | None = None
        self.required_parent_exploration_id: str | None = None
        self.reported_no_viable_direction = False
        self.record_draft_path: Path | None = None
        self.spec_draft_path: Path | None = None
        self.submitted_evaluation_mode: EvaluationMode | None = None
        self.turn_submitted_update_id: str | None = None
        self.next_action: ConclusionDecision | None = None
        self.staged_reference_adoption: ReferenceAdoptionPlan | None = None
        self.unadopted_reflection: dict[str, object] | None = None
        tools: list[AgentTool] = [
            announce_exploration_focus,
            submit_exploration_item,
            report_no_viable_direction,
            switch_primary_parent,
            submit_exploration_update,
            submit_next_action,
        ]
        if workflow.reference_sessions:
            tools.append(submit_reference_adoption)
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            tools=[register_agent_tool(tool, explorer=self) for tool in tools],
        )
        self.refresh_system_prompt()

    def refresh_system_prompt(self) -> None:
        """Synchronize `system_prompt` with the active workflow or overlay when unbound to a node."""
        if self.current_exploration_item_id is not None:
            return
        rendered = merge_prompts(
            [
                self.workflow.render_role_prompt("common/system.j2"),
                self.workflow.render_role_prompt(
                    "explorer/system.j2",
                    {
                        "exploration_database": self.workflow.exploration_pool.database_path.resolve(),
                        "shared_cache": self.workflow.shared_cache,
                    },
                ),
            ]
        )
        self.update_system_prompt(rendered)

    # ------------------------------------------------------------------
    # Target-profile bootstrap and per-round exploration steps
    # ------------------------------------------------------------------

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute Explorer turns to `current_exploration_item_id` when bound to a node."""
        return (
            (self.current_exploration_item_id,)
            if self.current_exploration_item_id is not None
            else ()
        )

    async def study_framework(self, task_file: Path) -> None:
        """Distill or refresh task invariants, codebase architecture, and hot paths into `shared/target_profile.md`.

        Called once by `ExplorationSubflow.ensure_target_profile` when `target_profile.md` is
        absent or freshly inherited from an earlier `--reference` session.
        """
        refresh_existing = self.workflow.has_target_profile()
        baseline_workspace: str | None = None
        with suppress(FileNotFoundError, KeyError):
            baseline_workspace = self.workflow.exploration_pool.get(BASELINE_ID).code_workspace_path
        prompt = merge_prompts(
            [
                self.workflow.render_role_prompt(
                    "common/user.j2",
                    {
                        "viewer_workgroup": self.workgroup.workgroup_name,
                        "viewer_member": self.get_full_name(),
                    },
                ),
                self.workflow.render_role_prompt(
                    "explorer/study_framework.j2",
                    {
                        "task_file": task_file,
                        "shared_cache": self.workflow.shared_cache,
                        "refresh_existing": refresh_existing,
                        "baseline_workspace_path": baseline_workspace,
                    },
                ),
            ]
        )
        await self.run_unstructured_turn(prompt, step="study_framework")
        if not self.workflow.has_target_profile() and not self.workflow.task.should_stop:
            await self.run_unstructured_turn(
                f"Write the distilled codebase and target profile directly to `{self.workflow.target_profile_path}` "
                "now so all Explorers, Checkers, Experimenters, and Watchdogs can consult it on demand.",
                step="study_framework",
            )
        self.workflow.request_report_refresh()
        self.workflow.maybe_request_foundation_watchdog_review()

    async def prepare_baseline(
        self,
        *,
        allow_reference_adoption: bool = True,
        feedback: str | None = None,
    ) -> None:
        """Prepare the starting `#0` checkout or stage compatible `--reference` nodes for review.

        Called on the lead `Explorer` in `explorers` by `initialize_empty_pool`.
        """
        self.workspaces_directory.mkdir(parents=True, exist_ok=True)
        self.current_exploration_item_id = None
        self.refresh_system_prompt()
        self.staged_reference_adoption = None
        can_adopt = allow_reference_adoption and bool(self.workflow.reference_sessions)
        alternatives = (submit_reference_adoption,) if can_adopt else ()
        prefix = f"{self.workgroup.workgroup_name}-{self.agent_name}"
        if not await self.request_step(
            "prepare_baseline",
            submit_exploration_item,
            *alternatives,
            record_draft_path=self.drafts_directory / f"{prefix}-record.md",
            spec_draft_path=self.drafts_directory / f"{prefix}-spec.md",
            can_adopt_references=can_adopt,
            adoption_tool=submit_reference_adoption.__name__,
            feedback=feedback,
        ):
            raise RuntimeError(f"{self.agent_name} did not register the baseline.")

    async def propose_direction(
        self,
        feedback: str | None,
        required_parent_exploration_id: str | None,
    ) -> str | None:
        """Select, register, and (in the same turn) implement a candidate node, or return `None`.

        Called concurrently across workgroups by `ExplorationSubflow.select_direction`:
            prompt `select_direction.j2`
                +-- `submit_exploration_item` (provisions workspace immediately)
                |     --> edit + local preflight + `submit_exploration_update` (1-turn fast path)
                |     --> or return after registration for fallback `implement_item`
                +-- calls `report_no_viable_direction` --> `None`
                +-- attempts exhausted without tool call --> `None`
        """
        self.current_exploration_item_id = None
        self.required_parent_exploration_id = required_parent_exploration_id
        self.reported_no_viable_direction = False
        self.submitted_evaluation_mode = None
        self.turn_submitted_update_id = None
        try:
            prefix = f"{self.workgroup.workgroup_name}-{self.agent_name}"
            selecting_peers = (
                self.workflow.exploration.selecting_peer_names(exclude=self)
                if hasattr(self.workflow, "exploration")
                else []
            )
            explorer_lane: str | None = None
            if hasattr(self.workflow, "exploration"):
                slot_names = sorted(
                    {self.agent_name, *self.workflow.exploration.slots.keys()},
                    key=lambda name: (
                        (0, int(name.rsplit("-", 1)[-1]))
                        if "-" in name and name.rsplit("-", 1)[-1].isdecimal()
                        else (1, name)
                    ),
                )
                quota = self.workflow.exploration.explorer_pool_quota()
                lane_total = max(len(slot_names), quota if isinstance(quota, int) else 0)
                if lane_total > 1 and self.agent_name in slot_names:
                    explorer_lane = f"{slot_names.index(self.agent_name) + 1}/{lane_total}"
            if await self.request_step(
                "select_direction",
                submit_exploration_item,
                submit_exploration_update,
                report_no_viable_direction,
                record_draft_path=self.drafts_directory / f"{prefix}-record.md",
                is_step_complete=lambda: (
                    self.reported_no_viable_direction
                    or (
                        self.current_exploration_item_id is not None
                        and self.turn_submitted_update_id == self.current_exploration_item_id
                    )
                ),
                exploration_item_id=required_parent_exploration_id,
                feedback=feedback,
                explorer_name=self.agent_name,
                explorer_lane=explorer_lane,
                selecting_peers=selecting_peers,
                active_items=self.workflow.exploration_pool.active_items_summary(),
                unmerged_component_leaders=find_unmerged_component_leaders(
                    self.workflow.exploration_pool
                ),
                unadopted_reflection=self.unadopted_reflection,
            ):
                return self.current_exploration_item_id
            return None
        finally:
            self.required_parent_exploration_id = None

    async def explore_item(self, exploration_item_id: str, feedback: str | None) -> bool:
        """Implement or revise `exploration_item_id` and submit its `.md` notes + optional spec."""
        self.current_exploration_item_id = exploration_item_id
        self.submitted_evaluation_mode = None
        self.turn_submitted_update_id = None
        ancestors = sorted(
            self.workflow.exploration_pool.ancestor_ids(exploration_item_id),
            key=lambda key: (0, int(key)) if key.isdecimal() else (1, key),
        )
        return await self.request_step(
            "exploration",
            submit_exploration_update,
            record_draft_path=self.drafts_directory / f"item-{exploration_item_id}-record.md",
            spec_draft_path=self.drafts_directory / f"item-{exploration_item_id}-spec.md",
            feedback=feedback,
            exploration_item_id=exploration_item_id,
            ancestor_ids=ancestors,
        )

    async def conclude_exploration(
        self, exploration_item_id: str, feedback: str | None
    ) -> ConclusionDecision | None:
        """Submit `ConclusionDecision` after analyzing the item's recorded evidence.

        Called by `ExplorationSubflow.conclude_item`. Re-binds `current_exploration_item_id`
        explicitly because a group resuming after a quota pause may have recreated its Explorer.
        """
        self.current_exploration_item_id = exploration_item_id
        self.next_action = None
        if await self.request_step(
            "conclude_exploration",
            submit_next_action,
            record_draft_path=self.drafts_directory / f"item-{exploration_item_id}-conclusion.md",
            exploration_item_id=exploration_item_id,
            feedback=feedback,
        ):
            return self.next_action
        return None

    # ------------------------------------------------------------------
    # Shared Markdown-draft + MCP submission step runner
    # ------------------------------------------------------------------

    async def request_step(
        self,
        step: str,
        tool: AgentTool,
        *alternatives: AgentTool,
        record_draft_path: Path,
        spec_draft_path: Path | None = None,
        exploration_item_id: str | None = None,
        is_step_complete: Callable[[], bool] | None = None,
        **context: object,
    ) -> bool:
        """Prepare `.md` draft paths under `runtime/workflow/drafts/`, render prompt, and await MCP call.

        Step execution flow:
            clear stale `.md` draft(s) --> render prompt with task, cache, pool item & `.md` paths
                --> `request_submission` (keeps `.md` draft files intact across validation retries)
                --> unlink consumed `.md` draft(s) on success & clear draft pointers on exit
        """
        name = tool.__name__
        self.drafts_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        record_draft_path = record_draft_path.resolve()
        record_draft_path.unlink(missing_ok=True)
        if spec_draft_path is not None:
            spec_draft_path = spec_draft_path.resolve()
            spec_draft_path.unlink(missing_ok=True)

        await self.workflow.ensure_fresh_report()
        exploration_pool = self.workflow.exploration_pool
        context.update(
            task_file=self.workflow.task.current_revision_file,
            workspaces_directory=self.workspaces_directory,
            shared_cache=self.workflow.shared_cache,
            tool=name,
            record_draft_path=record_draft_path,
            spec_draft_path=spec_draft_path,
            comparison_catalog=exploration_pool.comparison_catalog(),
        )
        if exploration_item_id is not None:
            exploration_item = exploration_pool.get(exploration_item_id)
            item_dir = exploration_pool.item_directory(exploration_item_id, exploration_item.name)
            record_path = exploration_pool.exploration_record_path(
                exploration_item_id,
                name=exploration_item.name,
            )
            prior_retries = exploration_pool.archived_attempt_count(
                exploration_item_id, name=exploration_item.name
            )
            primary_parent_id = (
                exploration_item.parent_exploration_ids[0]
                if exploration_item.parent_exploration_ids
                else None
            )
            provisioned_from_parent_id = exploration_item.provisioned_from_parent_id
            primary_parent_fallback = bool(
                primary_parent_id is not None
                and provisioned_from_parent_id is not None
                and provisioned_from_parent_id != primary_parent_id
            )
            expected_primary_parent_id = provisioned_from_parent_id or primary_parent_id
            primary_parent_workspace: str | None = None
            parent_workspaces: list[tuple[str, str]] = []
            parent_lookup_ids = list(
                dict.fromkeys(
                    [
                        *exploration_item.parent_exploration_ids,
                        *([provisioned_from_parent_id] if provisioned_from_parent_id else []),
                    ]
                )
            )
            for parent_id in parent_lookup_ids:
                with suppress(FileNotFoundError):
                    parent_item = exploration_pool.get(parent_id)
                    if is_populated_checkout_directory(parent_item.code_workspace_path):
                        assert parent_item.code_workspace_path is not None
                        if parent_id == expected_primary_parent_id:
                            primary_parent_workspace = parent_item.code_workspace_path
                        parent_workspaces.append((parent_id, parent_item.code_workspace_path))
                    else:
                        patch_path = (
                            exploration_pool.item_directory(parent_id, parent_item.name)
                            / "workspace.patch"
                        )
                        if patch_path.is_file():
                            parent_workspaces.append((parent_id, str(patch_path.resolve())))
            report_md = item_dir / EXPERIMENT_REPORT_MARKDOWN_FILENAME
            context.update(
                exploration_item=exploration_item,
                exploration_record_path=record_path,
                primary_parent_id=primary_parent_id,
                provisioned_from_parent_id=provisioned_from_parent_id,
                primary_parent_fallback=primary_parent_fallback,
                parent_workspace_path=primary_parent_workspace,
                parent_workspaces=parent_workspaces,
                experiment_report_markdown_path=report_md.resolve()
                if report_md.is_file()
                else None,
                artifacts_directory=(item_dir / "artifacts").resolve(),
                prior_retries=prior_retries,
                in_node_rounds=len(exploration_item.prior_stage_durations) + prior_retries,
                node_spend=self.workflow.node_spend_telemetry(exploration_item_id),
            )
        pinned_node_id = exploration_item_id if step != "select_direction" else None
        step_prompt = self.workflow.render_role_prompt(
            f"explorer/{step}.j2",
            context,
            exploration_id=pinned_node_id,
        )
        prompt = (
            merge_prompts(
                [
                    self.workflow.render_role_prompt(
                        "common/user.j2",
                        {
                            "viewer_workgroup": self.workgroup.workgroup_name,
                            "viewer_member": self.get_full_name(),
                        },
                        exploration_id=pinned_node_id,
                    ),
                    step_prompt,
                ]
            )
            if step in ("prepare_baseline", "select_direction", "exploration")
            else step_prompt
        )
        if self.consume_compaction_notice():
            reanchor_paths = [
                f"`{path}`"
                for path in (
                    self.workflow.frontier_brief_path,
                    self.workflow.target_profile_path,
                    self.workflow.runbook_path,
                    record_draft_path if record_draft_path.is_file() else None,
                )
                if path is not None and path.is_file()
            ]
            if reanchor_paths:
                prompt = merge_prompts(
                    [
                        "Context compaction detected in your active conversation. Re-read primary "
                        "state directly before acting: " + ", ".join(reanchor_paths) + ".",
                        prompt,
                    ]
                )
        choices = [name, *(alternative.__name__ for alternative in alternatives)]
        expected = ExpectedToolCalls(step=step, tools=frozenset(choices), require_all=False)
        self.record_draft_path = record_draft_path
        self.spec_draft_path = spec_draft_path
        submitted = False
        retry_note: str
        if not alternatives:
            retry_note = (
                f"Ensure `{record_draft_path}`"
                + (f" (and `{spec_draft_path}` if needed)" if spec_draft_path is not None else "")
                + f" is written and call `{name}` with valid arguments."
            )
        elif step == "select_direction":
            retry_note = (
                f"Ensure `{record_draft_path}` is written and call `{name}` (then implement and call "
                f"`{submit_exploration_update.__name__}` in this same turn), or call "
                f"`{report_no_viable_direction.__name__}` if no viable direction remains."
            )
        else:
            choice_list = ", ".join(f"`{choice}`" for choice in choices)
            retry_note = (
                f"Ensure the required Markdown draft file is written (when registering `#0`) "
                f"and call one of: {choice_list}."
            )
        try:
            submitted = await self.request_submission(
                prompt,
                expected,
                retry_prompt=retry_note,
                is_step_complete=is_step_complete,
            )
            return submitted
        finally:
            active_record_draft = self.record_draft_path
            active_spec_draft = self.spec_draft_path
            self.record_draft_path = None
            self.spec_draft_path = None
            if submitted:
                record_draft_path.unlink(missing_ok=True)
                if spec_draft_path is not None:
                    spec_draft_path.unlink(missing_ok=True)
                if active_record_draft is not None and active_record_draft != record_draft_path:
                    active_record_draft.unlink(missing_ok=True)
                if active_spec_draft is not None and active_spec_draft != spec_draft_path:
                    active_spec_draft.unlink(missing_ok=True)

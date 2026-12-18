# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Experimenter role designing, estimating, and executing measurements under shared-pool leases.

When `shared/experiment_runbook.md` does not yet exist on disk, the first resident
`ExperimenterAgent` audits the task's evaluation pipeline and prepares shared native host
environments/caches and `experiment_runbook.md` once; resident Experimenters start from clean
zero-context conversations, consult `experiment_runbook.md` on demand, estimate runtime
(`estimated_seconds`) before running, construct concrete `experiment_commands` on their leased
units while keeping candidate checkouts untouched, reuse warm state, and publish
`experiment_report.md` + `experiment_report.json`.
"""

from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import (
    BaseAgent,
    ExpectedToolCalls,
)
from forersi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
    ExperimentReport,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.workgroup import Workgroup

from .tools import (
    assess_queued_experiment,
    claim_experiment,
    confirm_experiment_cleanup,
    list_experiments,
    return_queued_experiment,
    set_experiment_capacity,
    set_experiment_resources,
    submit_experiment_report,
    track_experiment,
)

if TYPE_CHECKING:
    from ...checkpoint import ExperimentQueueHint
    from ...workflow import TaskDefaultWorkflow

__all__ = ["ExperimenterAgent"]


class ExperimenterAgent(BaseAgent):
    """Execute assigned measurements under dynamic per-experiment leases and report outcomes.

    Session lifecycle managed by `ExperimentSubflow`:
        [runbook absent]        `study_framework` (`shared/experiment_runbook.md`) --> joins resident pool
        [resident Experimenter] [loop: `run_experiments` | `check_experiments`]
    """

    role_name = "Experimenter"
    settlement_tool_names = frozenset(
        {
            track_experiment.__name__,
            submit_experiment_report.__name__,
            return_queued_experiment.__name__,
        }
    )
    dispatch_tools = ExpectedToolCalls(
        step="run_experiment",
        tools=settlement_tool_names,
        require_all=False,
    )
    triage_tools = ExpectedToolCalls(
        step="triage_queue",
        tools=frozenset(
            {
                assess_queued_experiment.__name__,
                return_queued_experiment.__name__,
            }
        ),
        require_all=False,
    )
    check_tools = ExpectedToolCalls(
        step="check_experiments",
        tools=settlement_tool_names,
        require_all=False,
    )
    settle_tools = ExpectedToolCalls(
        step="settle_experiments",
        tools=settlement_tool_names,
        require_all=False,
    )
    cleanup_tools = ExpectedToolCalls(
        step="confirm_cleanup",
        tools=frozenset({confirm_experiment_cleanup.__name__}),
        require_all=False,
    )

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: "TaskDefaultWorkflow",
    ) -> None:
        """Bind menu-claim, queue-return, lease, tracking, cleanup, query, and report MCP tools to `self`."""
        self.workflow = workflow
        self.turn_settled_ids: set[str] = set()
        self.turn_claimed_ids: set[str] = set()
        self.turn_assessed_ids: set[str] = set()
        self.triage_only_turn: bool = False
        self.current_usage_node_ids: tuple[str, ...] = ()
        tools = [
            register_agent_tool(tool, experimenter=self)
            for tool in (
                assess_queued_experiment,
                claim_experiment,
                return_queued_experiment,
                set_experiment_resources,
                set_experiment_capacity,
                track_experiment,
                list_experiments,
                confirm_experiment_cleanup,
                submit_experiment_report,
            )
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2"),
                workflow.render_role_prompt("experimenter/system.j2"),
            ]
        )

    # ------------------------------------------------------------------
    # Seed study, menu selection / launch, and status-check turns
    # ------------------------------------------------------------------

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute Experimenter turns to the exploration item(s) being claimed, dispatched, or checked."""
        return self.current_usage_node_ids

    def record_turn_node_id(self, exploration_id: str) -> None:
        """Append `exploration_id` onto `current_usage_node_ids` when claimed or settled mid-turn."""
        if exploration_id and exploration_id not in self.current_usage_node_ids:
            self.current_usage_node_ids = (*self.current_usage_node_ids, exploration_id)

    async def study_framework(self, task_file: Path) -> None:
        """Audit the evaluation setup, prepare shared host caches/environments, and write `experiment_runbook.md`.

        Called once by `ExperimentSubflow.start_experimenter` when `shared/experiment_runbook.md`
        is absent or freshly inherited from an earlier `--reference` session.
        """
        baseline_workspace: str | None = None
        baseline_spec: str | None = None
        baseline_commands: list[str] = []
        with suppress(FileNotFoundError, KeyError):
            base_item = self.workflow.exploration_pool.get(BASELINE_ID)
            baseline_workspace = base_item.code_workspace_path
            baseline_spec = base_item.experiment_spec
            baseline_commands = list(base_item.experiment_commands)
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
                    "experimenter/study_framework.j2",
                    {
                        "task_file": task_file,
                        "runbook_path": self.workflow.runbook_path,
                        "shared_cache": self.workflow.shared_cache,
                        "refresh_existing": self.workflow.has_experiment_runbook(),
                        "baseline_workspace_path": baseline_workspace,
                        "baseline_experiment_spec": baseline_spec,
                        "baseline_experiment_commands": baseline_commands,
                        "resource_units": dict(self.workflow.experiments.resource_units),
                    },
                ),
            ]
        )
        await self.run_unstructured_turn(prompt, step="study_framework")
        if not self.workflow.has_experiment_runbook() and not self.workflow.task.should_stop:
            await self.run_unstructured_turn(
                f"Write the distilled shared experiment runbook directly to `{self.workflow.runbook_path}` "
                "now so resident Experimenters can consult it on demand.",
                step="study_framework",
            )
        self.workflow.request_report_refresh()
        self.workflow.maybe_request_foundation_watchdog_review()

    async def run_experiments(
        self,
        assignments: Sequence[tuple[str, str]] = (),
        *,
        menu_item_ids: Sequence[str] = (),
        wave_index: int = 1,
        wave_size: int = 1,
        wave_peers: Sequence[str] = (),
    ) -> str | None:
        """Execute mandatory `#0`/resumed assignments or self-select candidates from `menu_item_ids`.

        Called by `ExperimentSubflow.measure_exploration_items` (`assignments` non-empty for `#0` or
        interrupted `resume_pin` runs) and `ExperimentSubflow.select_and_measure_menu` (`assignments`
        empty and `menu_item_ids` listing the pending candidate menu).

        Execution and retry safety flow:
            [attempt 1: `run_experiment.j2`]
                +-- menu selection              --> `claim_experiment(...)` + `track_experiment` / `submit_experiment_report`
                +-- duplicate / falsified item  --> `return_queued_experiment(exploration_id=..., reason=..., retire=...)`
                +-- team capacity currently full -> `track_experiment(exploration_id=..., state="waiting_for_capacity", ...)`
                +-- any claimed item unsettled  --> retry prompt settles claimed items ONLY (never reruns!)
        """
        if not assignments and not menu_item_ids:
            return None
        from forersi.workflow_runtimes.workspace_provisioning import (
            frontier_leader_exploration_ids,
        )

        from ...subflows.experiment_leases import (
            describe_member_runs,
            describe_member_warm_state,
            describe_peer_runs,
            describe_warm_units,
            free_units,
            queued_experiment_summaries,
            resource_assignments,
            retired_non_leader_ancestors,
            unit_warm_level,
        )

        team = self.workflow.experiments
        self.turn_settled_ids = set()
        self.turn_claimed_ids = set()
        self.turn_assessed_ids = set()
        # Stage: Wait for any in-flight reactive background-task wakeup on this member before
        # snapshotting free leases, active runs, pending menu, and comparison catalog.
        await self.agent_runtime.wait_for_operator_turn()
        report_tool = submit_experiment_report.__name__
        track_tool = track_experiment.__name__
        claim_tool = claim_experiment.__name__
        return_tool = return_queued_experiment.__name__
        assess_tool = assess_queued_experiment.__name__
        exploration_pool = self.workflow.exploration_pool
        assigned_id_set = {eid for eid, _ in assignments}

        batch_entries: list[dict[str, object]] = []
        for exploration_item_id, resource_grant in assignments:
            exploration_item = exploration_pool.get(exploration_item_id)
            entry = team.entries.get(exploration_item_id)
            report_path = exploration_pool.item_file(
                exploration_item_id,
                EXPERIMENT_REPORT_FILENAME,
                name=exploration_item.name,
            )
            report_markdown_path = exploration_pool.item_file(
                exploration_item_id,
                EXPERIMENT_REPORT_MARKDOWN_FILENAME,
                name=exploration_item.name,
            )
            ancestors = sorted(
                exploration_pool.ancestor_ids(exploration_item_id),
                key=lambda key: (0, int(key)) if key.isdecimal() else (1, key),
            )
            resume_pin = entry.resume_pin if entry is not None else None
            artifacts_directory = (
                exploration_pool.item_directory(exploration_item_id, exploration_item.name)
                / "artifacts"
            ).resolve()
            batch_entries.append(
                {
                    "exploration_item": exploration_item,
                    "ancestor_ids": ancestors,
                    "exploration_record_path": exploration_pool.exploration_record_path(
                        exploration_item_id,
                        name=exploration_item.name,
                    ),
                    "artifacts_directory": artifacts_directory,
                    "report_path": report_path,
                    "report_markdown_path": report_markdown_path,
                    "resource_grant": resource_grant,
                    "leased_units": list(entry.leased_units) if entry is not None else [],
                    "node_spend": self.workflow.node_spend_telemetry(exploration_item_id),
                    "resumed_interrupted": resume_pin is not None,
                    "interrupted_note": (
                        resume_pin.note if resume_pin is not None and resume_pin.note else None
                    ),
                }
            )

        now = monotonic()
        free_now = free_units(team)
        free_set = set(free_now)
        all_items_by_id = (
            {
                it.exploration_id: it
                for it in exploration_pool.list()
                if it.exploration_id is not None
            }
            if menu_item_ids
            else {}
        )
        leader_ids = frontier_leader_exploration_ids(exploration_pool) if menu_item_ids else set()
        calibration_ledger = build_experimenter_calibration_ledger(self.workflow)
        ranked_menu: list[tuple[tuple[int, int, float, int], dict[str, object]]] = []
        for arrival_idx, candidate_id in enumerate(menu_item_ids):
            if candidate_id in assigned_id_set:
                continue
            entry = team.entries.get(candidate_id)
            if entry is None or not entry.is_team_waiting:
                continue
            cand_item = all_items_by_id.get(candidate_id) or exploration_pool.get(candidate_id)
            ancestors = sorted(
                exploration_pool.ancestor_ids(candidate_id),
                key=lambda key: (0, int(key)) if key.isdecimal() else (1, key),
            )
            retired_ancs = retired_non_leader_ancestors(
                exploration_pool,
                candidate_id,
                items_by_id=all_items_by_id,
                leader_ids=leader_ids,
            )
            artifacts_directory = (
                exploration_pool.item_directory(candidate_id, cand_item.name) / "artifacts"
            ).resolve()
            warm_units = sorted(
                (
                    -lvl,
                    unit,
                    st.last_item_id
                    if (st := team.unit_warm_states.get(unit)) is not None
                    else None,
                )
                for unit in free_now
                if (lvl := unit_warm_level(team, cand_item, unit, free_set, now)) >= 1
            )
            is_requested = entry.hint.priority == "high"
            assess_bucket, neg_assessed_gain = experimenter_assessment_sort_key(entry.hint)
            sort_key = (0 if is_requested else 1, assess_bucket, neg_assessed_gain, arrival_idx)
            ranked_menu.append(
                (
                    sort_key,
                    {
                        "exploration_item": cand_item,
                        "ancestor_ids": ancestors,
                        "retired_ancestors": retired_ancs,
                        "exploration_record_path": exploration_pool.exploration_record_path(
                            candidate_id, name=cand_item.name
                        ),
                        "artifacts_directory": artifacts_directory,
                        "report_path": exploration_pool.item_file(
                            candidate_id, EXPERIMENT_REPORT_FILENAME, name=cand_item.name
                        ),
                        "report_markdown_path": exploration_pool.item_file(
                            candidate_id, EXPERIMENT_REPORT_MARKDOWN_FILENAME, name=cand_item.name
                        ),
                        "evaluation_mode": entry.hint.evaluation_mode,
                        "requested_direction": is_requested,
                        "deferred": entry.hint.deferred,
                        "coalescing_capacity": bool(entry.deferred_by),
                        "assessed_gain_pct": entry.hint.assessed_gain_pct,
                        "assessed_rationale": entry.hint.assessed_rationale,
                        "assessed_by": entry.hint.assessed_by,
                        "warm_free_units": [
                            {"unit": u, "warm_level": -neg_lvl, "last_exploration_id": last_id}
                            for neg_lvl, u, last_id in warm_units
                        ],
                        "node_spend": self.workflow.node_spend_telemetry(candidate_id),
                    },
                )
            )
        ranked_menu.sort(key=lambda pair: pair[0])
        menu_entries: list[dict[str, object]] = [item_dict for _, item_dict in ranked_menu]

        menu_mode = not bool(batch_entries)
        triage_only = menu_mode and self.triage_only_turn
        if menu_mode and (
            not menu_entries or (not triage_only and not team.has_actionable_menu_capacity(self))
        ):
            return None
        triage_target_ids = tuple(
            str(item.exploration_id)
            for m in menu_entries
            if isinstance(item := m["exploration_item"], ExplorationItem)
            and item.exploration_id is not None
            and m.get("assessed_gain_pct") is None
            and not m.get("deferred")
        )
        if triage_only and not triage_target_ids:
            return None

        primary = batch_entries[0] if batch_entries else menu_entries[0]
        menu_id_set = {
            str(item.exploration_id)
            for m in menu_entries
            if isinstance(item := m["exploration_item"], ExplorationItem)
        }
        current_prompt = merge_prompts(
            [
                self.workflow.render_role_prompt(
                    "common/user.j2",
                    {
                        "viewer_workgroup": self.workgroup.workgroup_name,
                        "viewer_member": self.get_full_name(),
                    },
                ),
                self.workflow.render_role_prompt(
                    "experimenter/run_experiment.j2",
                    {
                        "task_file": self.workflow.task.current_revision_file,
                        "runbook_path": self.workflow.runbook_path,
                        "shared_cache": self.workflow.shared_cache,
                        "menu_mode": menu_mode,
                        "triage_only": triage_only,
                        "menu_entries": menu_entries,
                        "calibration_ledger": calibration_ledger,
                        "wave_index": wave_index,
                        "wave_size": wave_size,
                        "wave_peers": list(wave_peers),
                        "artifacts_directory": primary["artifacts_directory"],
                        "exploration_item": primary["exploration_item"],
                        "ancestor_ids": primary["ancestor_ids"],
                        "exploration_record_path": primary["exploration_record_path"],
                        "report_path": primary["report_path"],
                        "report_markdown_path": primary["report_markdown_path"],
                        "resource_grant": primary.get("resource_grant", ""),
                        "leased_units": primary.get("leased_units", []),
                        "node_spend": primary.get("node_spend"),
                        "resumed_interrupted": primary.get("resumed_interrupted", False),
                        "interrupted_note": primary.get("interrupted_note"),
                        "batch_assignments": batch_entries if len(batch_entries) > 1 else [],
                        "inventory": team.resource_units,
                        "free_units": list(free_now),
                        "allocations": resource_assignments(team),
                        "warm_context": describe_member_warm_state(team, self),
                        "warm_resources": describe_warm_units(team),
                        "active_experiments": [
                            run
                            for run in describe_member_runs(team, self)
                            if str(run["exploration_id"]) not in assigned_id_set
                        ],
                        "peer_active_experiments": describe_peer_runs(team, self),
                        "queued_experiments": [
                            q
                            for q in queued_experiment_summaries(team, self)
                            if str(q["exploration_id"]) not in (assigned_id_set | menu_id_set)
                        ],
                        "comparison_catalog": exploration_pool.comparison_catalog(),
                        "tool": report_tool,
                        "track_tool": track_tool,
                        "claim_tool": claim_tool,
                        "return_tool": return_tool,
                        "assess_tool": assess_tool,
                    },
                ),
            ]
        )
        if self.consume_compaction_notice():
            reanchor_paths = [
                f"`{path}`"
                for path in (
                    self.workflow.runbook_path,
                    self.workflow.frontier_brief_path,
                    primary.get("exploration_record_path"),
                )
                if isinstance(path, Path) and path.is_file()
            ]
            if reanchor_paths:
                current_prompt = merge_prompts(
                    [
                        "Context compaction detected in your active conversation. Re-read primary "
                        "state directly before acting: " + ", ".join(reanchor_paths) + ".",
                        current_prompt,
                    ]
                )

        def unsettled_ids() -> list[str]:
            owned_targets = [
                *dict.fromkeys((*(eid for eid, _ in assignments), *self.turn_claimed_ids))
            ]
            return [
                eid
                for eid in owned_targets
                if (entry := team.entries.get(eid)) is not None
                and entry.is_active_assignment
                and entry.owner is self
                and eid not in self.turn_settled_ids
            ]

        def pending_triage_ids() -> list[str]:
            return [
                cid
                for cid in triage_target_ids
                if (entry := team.entries.get(cid)) is not None
                and entry.is_team_waiting
                and entry.hint.assessed_gain_pct is None
                and not entry.hint.deferred
            ]

        def is_turn_complete() -> bool:
            if unsettled_ids():
                return False
            if not menu_mode:
                return True
            if triage_only:
                return not pending_triage_ids()
            return bool(self.turn_settled_ids) or not team.has_actionable_menu_capacity(self)

        def build_settle_prompt(remaining_ids: list[str]) -> str:
            if not remaining_ids and triage_only:
                unassessed = pending_triage_ids()
                return (
                    f"Finish pre-experiment queue triage for remaining unassessed candidate(s) {unassessed}: "
                    f"inspect each candidate's workspace diff, `record.md` probe evidence, and bottleneck ceiling "
                    f"(never trusting an Explorer's unverified self-claim blindly), then retire duplicates/low-ceiling ideas via "
                    f"`{return_tool}(exploration_id=..., reason=..., retire=True)`, fast-bounce fixable pre-measurement "
                    f"defects via `{return_tool}(exploration_id=..., reason=..., retire=False)`, or record your "
                    f"independent expected frontier gain via `{assess_tool}(exploration_id=..., expected_gain_pct=..., rationale=...)`."
                )
            if not remaining_ids and menu_mode:
                return (
                    f"Act on the pending experiment menu now: call `{claim_tool}(exploration_id=..., resource_ids=[...], reason=...)` "
                    f"on your chosen high-value candidate(s) and settle each claimed item via `{track_tool}` or `{report_tool}`, "
                    f"return duplicate or already-falsified queued items via `{return_tool}(exploration_id=..., reason=..., retire=...)` "
                    f"(recording pre-run expectations on unlaunched survivors via `{assess_tool}` when helpful), "
                    f"or defer on occupied/multi-unit capacity via `{track_tool}(exploration_id=..., state='waiting_for_capacity', required_units=..., note=...)`."
                )
            return (
                f"Settle remaining claimed/assigned item(s) {remaining_ids} without starting duplicate commands: "
                f"for each unsettled item, if its job is running in the background, register it with "
                f"`{track_tool}(exploration_id=..., state='running', experiment_commands=[...], estimated_seconds=..., note=..., pid=...)`; "
                f"if not started and active team runs occupy the needed capacity, defer it with "
                f"`{track_tool}(exploration_id=..., state='waiting_for_capacity', required_units=..., note=...)`; "
                f"if not started and pre-launch inspection found a duplicate or fixable defect, call `{return_tool}(exploration_id=..., reason=..., retire=...)`; "
                f"otherwise write its `experiment_report.md` and `experiment_report.json` from existing artifacts only and call "
                f"`{report_tool}(exploration_id=...)`. Set resources_released only if reuse is confirmed safe."
            )

        limit = max(1, self.workflow_config.max_attempts)
        attempts_used = 0
        first_turn = True
        self.current_usage_node_ids = tuple(dict.fromkeys(eid for eid, _ in assignments))
        try:
            while attempts_used < limit:
                if is_turn_complete():
                    return None
                remaining = unsettled_ids()
                previous_settled = len(self.turn_settled_ids)
                previous_assessed = len(self.turn_assessed_ids)
                previous_remaining = len(remaining)
                if triage_only and not remaining:
                    expected = self.triage_tools
                elif first_turn or (menu_mode and not remaining):
                    expected = self.dispatch_tools
                else:
                    expected = self.settle_tools
                first_turn = False
                settle_prompt = build_settle_prompt(remaining)
                submitted = await self.request_submission(
                    current_prompt,
                    expected,
                    max_attempts=limit - attempts_used,
                    retry_prompt=settle_prompt,
                    is_step_complete=is_turn_complete,
                )
                if is_turn_complete():
                    return None
                remaining = unsettled_ids()
                made_progress = (
                    len(self.turn_settled_ids) > previous_settled
                    or (triage_only and len(self.turn_assessed_ids) > previous_assessed)
                    or (bool(previous_remaining) and len(remaining) < previous_remaining)
                )
                if made_progress:
                    attempts_used = 0
                else:
                    attempts_used += (
                        self.step_tool_calls.attempt_number if self.step_tool_calls else 1
                    )
                    if not submitted:
                        break
                current_prompt = build_settle_prompt(remaining)
        finally:
            self.current_usage_node_ids = ()
        return "Report or tracking submission attempts exhausted."

    async def check_experiments(self, due_ids: tuple[str, ...]) -> str | None:
        """Inspect due or exited background experiments and settle or refresh each one.

        Called by `ExperimentSubflow.check_member_experiments` when a tracked PID exits or
        `next_check_at` elapses.

        Status-check flow:
            wait for any reactive background wakeup --> skip runs already reported or rescheduled
                +-- no remaining due runs --> return `None` without a redundant LLM poll
                +-- due runs remain       --> `check_experiments.j2` --> `submit_experiment_report` | `track_experiment`
        """
        from ...subflows.experiment_leases import (
            describe_member_runs,
            describe_peer_runs,
            free_units,
            member_leased_units,
            queued_experiment_summaries,
            resource_assignments,
        )

        team = self.workflow.experiments
        self.turn_settled_ids = set()
        # Stage: Let any concurrent reactive wakeup finish first so runs reported or rescheduled
        # out of band are skipped without firing a duplicate `check_experiments` prompt.
        await self.agent_runtime.wait_for_operator_turn()
        now = monotonic()
        for item_id in due_ids:
            entry = team.entries.get(item_id)
            run = entry.running if entry is not None and entry.phase == "running" else None
            if run is None or (not run.pid_exited and now < run.next_check_at):
                self.turn_settled_ids.add(item_id)
        all_runs = describe_member_runs(team, self)
        due_set = {item_id for item_id in due_ids if item_id not in self.turn_settled_ids}
        due_runs = [entry for entry in all_runs if str(entry["exploration_id"]) in due_set]
        if not due_runs:
            return None
        other_active_runs = [
            entry for entry in all_runs if str(entry["exploration_id"]) not in due_set
        ]
        report_tool = submit_experiment_report.__name__
        track_tool = track_experiment.__name__
        return_tool = return_queued_experiment.__name__
        current_prompt = self.workflow.render_role_prompt(
            "experimenter/check_experiments.j2",
            {
                "task_file": self.workflow.task.current_revision_file,
                "due_runs": due_runs,
                "other_active_runs": other_active_runs,
                "peer_active_experiments": describe_peer_runs(team, self),
                "your_resources": list(member_leased_units(team, self)),
                "free_units": list(free_units(team)),
                "allocations": resource_assignments(team),
                "queued_experiments": queued_experiment_summaries(team, self),
                "comparison_catalog": self.workflow.exploration_pool.comparison_catalog(),
                "tool": report_tool,
                "track_tool": track_tool,
                "return_tool": return_tool,
            },
        )
        if self.consume_compaction_notice():
            reanchor_paths = [
                f"`{path}`"
                for path in (
                    self.workflow.runbook_path,
                    self.workflow.frontier_brief_path,
                )
                if path.is_file()
            ]
            if reanchor_paths:
                current_prompt = merge_prompts(
                    [
                        "Context compaction detected in your active conversation. Re-read primary "
                        "state directly before acting: " + ", ".join(reanchor_paths) + ".",
                        current_prompt,
                    ]
                )

        def unsettled_due_ids() -> list[str]:
            return [
                item_id
                for item_id in due_ids
                if (entry := team.entries.get(item_id)) is not None
                and entry.phase == "running"
                and item_id not in self.turn_settled_ids
            ]

        limit = max(1, self.workflow_config.max_attempts)
        attempts_used = 0
        first_turn = True
        self.current_usage_node_ids = tuple(dict.fromkeys(due_ids))
        try:
            while attempts_used < limit:
                remaining = unsettled_due_ids()
                if not remaining:
                    return None
                previous_remaining = len(remaining)
                expected = self.check_tools if first_turn else self.settle_tools
                first_turn = False
                retry_prompt = (
                    f"Account for due experiment(s) {remaining} without starting duplicate jobs: "
                    f"for each item, if it crashed during pre-measurement build/import/startup preflight after processes exited cleanly, "
                    f"fast-bounce it to its Explorer via `{return_tool}(exploration_id=..., reason=..., retire=False, resources_released=True)`; "
                    f"otherwise either write its `experiment_report.md` and `experiment_report.json` after verifying cleanup and call "
                    f"`{report_tool}(exploration_id=...)`, or refresh its live progress and next reminder with "
                    f"`{track_tool}(exploration_id=..., state='running', note=..., pid=..., check_after_seconds=...)`."
                )
                submitted = await self.request_submission(
                    current_prompt,
                    expected,
                    max_attempts=limit - attempts_used,
                    retry_prompt=retry_prompt,
                    is_step_complete=lambda: not unsettled_due_ids(),
                )
                remaining = unsettled_due_ids()
                if not remaining:
                    return None
                if len(remaining) < previous_remaining:
                    attempts_used = 0
                else:
                    attempts_used += (
                        self.step_tool_calls.attempt_number if self.step_tool_calls else 1
                    )
                    if not submitted:
                        break
                current_prompt = (
                    f"Account for the remaining due experiment(s) {remaining} without starting duplicate jobs: "
                    f"for each item, either write its `experiment_report.md` and `experiment_report.json` after verifying cleanup and call "
                    f"`{report_tool}(exploration_id=...)`, or refresh its live progress and next reminder with "
                    f"`{track_tool}(exploration_id=..., state='running', note=..., pid=..., check_after_seconds=...)`."
                )
        finally:
            self.current_usage_node_ids = ()
        return "Experiment status-check attempts exhausted."

    async def reclaim_cleanup_holds(self, cleanup_ids: tuple[str, ...]) -> None:
        """Verify host resource cleanup and call `confirm_experiment_cleanup` for `cleanup_pending` holds."""
        team = self.workflow.experiments
        await self.agent_runtime.wait_for_operator_turn()

        def remaining_holds() -> list[str]:
            return [
                item_id
                for item_id in cleanup_ids
                if (entry := team.entries.get(item_id)) is not None
                and entry.mode == "team"
                and entry.phase == "cleanup_pending"
            ]

        pending = remaining_holds()
        if not pending:
            return
        cleanup_tool = confirm_experiment_cleanup.__name__
        lines = [
            (
                "Re-anchor on whole-session iteration velocity and clean resource hygiene: "
                "interrupted experiment(s) are holding shared resource leases in `cleanup_pending` state. "
                "Do NOT touch active peer runs; for each item below, verify its prior processes/locks "
                "are stopped and cleaned up cleanly, then call "
                f"`{cleanup_tool}(exploration_id=..., evidence=...)` immediately so free capacity returns to the team:"
            ),
            f"Runbook: `{self.workflow.runbook_path}`",
        ]
        for item_id in pending:
            entry = team.entries[item_id]
            item = self.workflow.exploration_pool.get(item_id)
            record_path = self.workflow.exploration_pool.exploration_record_path(
                item_id, name=item.name
            )
            lines.append(
                f"- Item {item_id} ({item.name}): held_units={list(entry.leased_units)}, "
                f"commands={list(item.experiment_commands)}, record=`{record_path}`"
            )
        current_prompt = "\n".join(lines)
        limit = max(1, self.workflow_config.max_attempts)
        attempts_used = 0
        self.current_usage_node_ids = tuple(dict.fromkeys(pending))
        try:
            while attempts_used < limit:
                still_pending = remaining_holds()
                if not still_pending:
                    return
                previous_count = len(still_pending)
                retry_prompt = (
                    f"Call `{cleanup_tool}(exploration_id=..., evidence=...)` for each verified clean item "
                    f"among {still_pending} after confirming its processes and resources are released."
                )
                submitted = await self.request_submission(
                    current_prompt,
                    self.cleanup_tools,
                    max_attempts=limit - attempts_used,
                    retry_prompt=retry_prompt,
                    is_step_complete=lambda: not remaining_holds(),
                )
                after_pending = remaining_holds()
                if not after_pending:
                    return
                if len(after_pending) < previous_count:
                    attempts_used = 0
                else:
                    attempts_used += (
                        self.step_tool_calls.attempt_number if self.step_tool_calls else 1
                    )
                    if not submitted:
                        break
                current_prompt = (
                    f"Call `{cleanup_tool}(exploration_id=..., evidence=...)` for each remaining "
                    f"cleanup-pending item {after_pending} after confirming its processes and resources are released."
                )
        finally:
            self.current_usage_node_ids = ()

    # ------------------------------------------------------------------
    # Unsettled cleanup fallback
    # ------------------------------------------------------------------

    def unsettled_report(self, reason: str) -> ExperimentReport:
        """Return an `ExperimentReport` with `resources_released=False` for an unsettled measurement."""
        return ExperimentReport(
            f"No experiment report was received.\n\n{reason}\nResource cleanup is unconfirmed.",
            "No report",
            resources_released=False,
        )


def experimenter_assessment_sort_key(hint: "ExperimentQueueHint") -> tuple[int, float]:
    """Order candidates strictly by Experimenter `assessed_gain_pct` (never Explorer self-claims).

    Returns `(rank_bucket, neg_assessed_gain_pct)`:
        - bucket `0`: Experimenter-verified positive expected gain (`assessed_gain_pct > 0`, descending)
        - bucket `1`: unassessed new arrivals (`assessed_gain_pct is None`, arrival FIFO preserved)
        - bucket `2`: Experimenter-assessed dominated items (`assessed_gain_pct <= 0`, descending)
        - bucket `3`: explicitly deferred low-priority items (`deferred=True`)
    """
    if hint.deferred:
        return 3, -(hint.assessed_gain_pct or 0.0)
    gain = hint.assessed_gain_pct
    if gain is None:
        return 1, 0.0
    if gain > 0.0:
        return 0, -gain
    return 2, -gain


def build_experimenter_calibration_ledger(
    workflow: "TaskDefaultWorkflow",
    *,
    limit: int = 8,
) -> list[dict[str, object]]:
    """Return recent `(predicted_pct vs actual_pct)` calibration rows to curb estimate inflation."""
    team = workflow.experiments
    history = getattr(team, "calibration_history", ())
    if history:
        return list(history[-limit:])
    return []

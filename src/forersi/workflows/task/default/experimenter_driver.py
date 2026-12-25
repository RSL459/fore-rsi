# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner `ExperimentLeaseTable` and `EXPERIMENTER_STATE_GRAPH` pool driver."""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections import deque
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.reporting import (
    BASELINE_ID,
    comparable_groups,
    comparison_baseline,
    format_improvement_percent,
    format_landmark_number,
    group_measurements,
    resolve_parent_metric_anchors,
)
from forersi.reporting.frontier_lineage import rank_mature_frontier_nodes
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.agent_scheduler import AllocationProfileTuple, ModelSettings
from forersi.workflow_runtimes.base_agent import AgentState
from forersi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
    ExperimentMetricResult,
    ExperimentReport,
    ExperimentReportSubmission,
)
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    map_superseded_parents,
    summarize_execution_efficiency,
)
from forersi.workflow_runtimes.metric_comparisons import compute_ancestors_map
from forersi.workflow_runtimes.task_pool_workflow import operator_intent_file_path
from forersi.workflow_runtimes.turn1_briefing import (
    Turn1Briefing,
    VerifiedFact,
    rebind_pending_turn1_briefing,
    write_pending_turn1_briefing,
)
from forersi.workflow_runtimes.turn_errors import (
    AgentKickedTurnError,
    AgentQuotaExhaustedError,
    AgentTransientTurnError,
    is_closed_runtime_turn_race,
)
from forersi.workflow_runtimes.working_register import should_replenish_full_principles
from forersi.workflow_runtimes.workspace_provisioning import compute_workspace_fingerprint
from forersi.workflows.principles import resolve_principle_paths

from .checkpoint import (
    EXPERIMENTERS_WORKGROUP_NAME,
    EvaluationMode,
    InterruptedRunCheckpoint,
)
from .lease_teardown import is_pid_alive, teardown_owner_experiment_leases
from .state_machine import (
    EXPERIMENTER_STATE_GRAPH,
    ActiveExperimentLease,
    ExperimenterStep,
)
from .tools import ExperimenterAgent

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task import TaskRevision

    from .workflow import TaskDefaultWorkflow

__all__ = [
    "ExperimentLeaseTable",
]

ARTIFACTS_DIR_NAME = "artifacts"


class ExperimentLeaseTable:
    """Single natural owner of assignable hardware units, active leases, and the experiment queue."""

    def __init__(self, workflow: TaskDefaultWorkflow) -> None:
        self.workflow = workflow
        self.resource_units: dict[str, str] = {"default": "Shared execution slot"}
        self.active_leases: dict[str, ActiveExperimentLease] = {}
        self.fifo_queue: deque[str] = deque()
        self.queued_modes: dict[str, EvaluationMode] = {}
        self.queued_since_epoch: dict[str, float] = {}
        self.last_hardware_busy_epoch: float | None = None
        self.deferred_until_queue_change: set[str] = set()
        self.item_events: dict[str, asyncio.Event] = {}
        self.queue_wake: asyncio.Event = asyncio.Event()
        self.runbook_ready: bool = False
        self.study_in_progress: bool = False
        self.reference_adoption_resolved: bool = False
        self.last_infra_frontier_id: str | None = None
        self.proactive_infra_ready: bool = False
        self.proactive_infra_turns_on_frontier: int = 0
        self.saved_agent_names: list[str] = []
        self._worker_tasks: dict[int, asyncio.Task[None]] = {}
        self._live_worker_agents: dict[int, ExperimenterAgent] = {}
        self._pending_handoff_by_worker: dict[int, str] = {}
        self._preferred_worker_settings: dict[
            int, tuple[ModelSettings, AllocationProfileTuple]
        ] = {}
        self._worker_locks: dict[int, asyncio.Lock] = {}
        self._proactive_infra_agent: ExperimenterAgent | None = None
        self._proactive_infra_preempted: bool = False
        self._completed_unreported_runs: dict[str, tuple[str, int | None, int, bool]] = {}
        self._workers_in_run_step: set[int] = set()

    def _worker_lock(self, worker_index: int) -> asyncio.Lock:
        """Return the per-worker agent lifecycle lock so one waiting worker never blocks peer retirements."""
        return self._worker_locks.setdefault(worker_index, asyncio.Lock())

    async def run_experimenter_worker(
        self,
        worker_index: int,
        workspace_id: str,
    ) -> None:
        """Drive one `Experimenter` worker slot across `EXPERIMENTER_STATE_GRAPH`.

        Called by `TaskDefaultWorkflow.run_workflow` for each authorized `Experimenter` slot.
        Releases and requeues held hardware leases on `AgentKickedTurnError`, while preserving
        live background experiment leases across `AgentQuotaExhaustedError` failover and live
        backend switches so running measurements never lose in-flight progress.

        Worker step loop:
            STUDY_ENVIRONMENT (worker 0 writes shared/experiment_runbook.md)
                --> AWAIT_QUEUE (0-token condition wait until free unit + queued item or inbox notice)
                    +-- [active leases owned] --> CHECK_EXPERIMENTS (wait_for_due_leases -> settle/re-track)
                    +-- [inbox maintenance]   --> host_maintenance turn (atomic shared/ repair)
                    +-> [queued item + unit]  --> RUN_EXPERIMENT (direct #0 lease or concurrent #1+ menu)
        """
        state = (
            ExperimenterStep.STUDY_ENVIRONMENT
            if (worker_index == 0 and not self.runbook_ready)
            else ExperimenterStep.AWAIT_QUEUE
        )
        agent: ExperimenterAgent | None = None

        while not self.workflow.should_stop_execution():
            wake_signal = self.queue_wake
            agent = self._live_worker_agents.get(worker_index, agent)
            if agent is not None and (
                agent.agent_runtime.closed or agent.state in (AgentState.RETIRED, AgentState.FAILED)
            ):
                if self._live_worker_agents.get(worker_index) is agent:
                    self._live_worker_agents.pop(worker_index, None)
                agent = None
            max_exp = self.workflow.authorized_experimenter_slots()
            desired_workers = min(max_exp, max(1, len(self.resource_units)))
            my_leases = self.owned_lease_ids_for_worker(
                worker_index,
                agent,
                desired_workers=desired_workers,
            )
            if (
                worker_index >= desired_workers
                and not my_leases
                and state != ExperimenterStep.STUDY_ENVIRONMENT
            ):
                if agent is not None and self.workflow.agent_scheduler.is_agent_over_quota(agent):
                    async with self._worker_lock(worker_index):
                        retired, _, _ = await self._retire_worker_agent_if_over_quota(
                            worker_index,
                            agent,
                            preserve_seat=False,
                        )
                        if retired:
                            while self.saved_agent_names and not self.saved_agent_names[-1]:
                                self.saved_agent_names.pop()
                            self.workflow.save_checkpoint()
                            self.workflow.publish_agent_states()
                            agent = None
                await self.workflow.wait_for_first_signal(
                    wake_signal.wait(),
                    self.workflow.stop_requested.wait(),
                    self.workflow.task.wait_for_stop(),
                )
                continue

            if state == ExperimenterStep.STUDY_ENVIRONMENT:
                if self.workflow.runbook_path.is_file():
                    self.runbook_ready = True
                if self.runbook_ready or self.study_in_progress:
                    state = ExperimenterStep.AWAIT_QUEUE
                    continue
                if (
                    self.workflow.reference_sessions
                    and not self.reference_adoption_resolved
                    and not self.workflow.has_baseline_item()
                ):
                    await self.workflow.wait_for_first_signal(
                        wake_signal.wait(),
                        self.workflow.stop_requested.wait(),
                        self.workflow.task.wait_for_stop(),
                    )
                    continue
                self.study_in_progress = True
                try:
                    agent = await self.ensure_worker_agent(worker_index, workspace_id, agent)
                    rev = self.workflow.task.current_task
                    assert rev is not None
                    baseline_item = (
                        self.workflow.exploration_pool.get(BASELINE_ID)
                        if self.workflow.has_baseline_item()
                        else None
                    )
                    study_prompt = self.render_worker_prompt(
                        agent,
                        "experimenter/study_framework.j2",
                        {
                            "task_file": rev.revision_file_path.resolve(),
                            "workspaces_directory": self.workflow.workspaces_directory,
                            "resource_units": dict(self.resource_units),
                            "free_units": self.free_units(),
                            "allocations": {},
                            "refresh_existing": self.workflow.runbook_path.is_file(),
                            "baseline_registered": baseline_item is not None,
                            "baseline_workspace_path": (
                                baseline_item.code_workspace_path
                                if baseline_item is not None
                                else None
                            ),
                            "baseline_experiment_spec": (
                                baseline_item.experiment_spec if baseline_item is not None else None
                            ),
                            "baseline_experiment_commands": (
                                list(baseline_item.experiment_commands)
                                if baseline_item is not None
                                else []
                            ),
                        },
                    )
                    spec = EXPERIMENTER_STATE_GRAPH.get(ExperimenterStep.STUDY_ENVIRONMENT)
                    if (
                        self._live_worker_agents.get(worker_index) is not agent
                        or agent.agent_runtime.closed
                        or agent.state in (AgentState.RETIRED, AgentState.FAILED)
                    ):
                        if self._live_worker_agents.get(worker_index) is agent:
                            self._live_worker_agents.pop(worker_index, None)
                        agent = None
                        continue
                    await agent.request_submission(
                        study_prompt,
                        spec.expected_tool_calls(),
                        retry_prompt=(
                            f"Your visible analysis is already in context: ensure "
                            f"`{self.workflow.runbook_path}` is saved on disk and call "
                            "`complete_environment_study` directly without repeating your prose."
                        ),
                        is_step_complete=self.workflow.runbook_path.is_file,
                    )
                    self.runbook_ready = self.workflow.runbook_path.is_file()
                    self.workflow.explorers.wake_all()
                    EXPERIMENTER_STATE_GRAPH.validate_transition(
                        state, ExperimenterStep.AWAIT_QUEUE
                    )
                    state = ExperimenterStep.AWAIT_QUEUE
                except (AgentKickedTurnError, AgentTransientTurnError):
                    await asyncio.sleep(0.5)
                except AgentQuotaExhaustedError as quota_err:
                    live_ag = (
                        agent
                        if (agent is not None and self._live_worker_agents.get(worker_index) is agent)
                        else None
                    )
                    agent = await self.handle_experimenter_quota_failover(live_ag, quota_err)
                except RuntimeError as rt_err:
                    if is_closed_runtime_turn_race(
                        rt_err,
                        agent,
                        workflow_stopping=self.workflow.should_stop_execution(),
                    ):
                        if self._live_worker_agents.get(worker_index) is agent:
                            self._live_worker_agents.pop(worker_index, None)
                        agent = None
                    else:
                        raise
                finally:
                    self.study_in_progress = False
                continue

            if state == ExperimenterStep.AWAIT_QUEUE:
                if worker_index > 0 and not self.runbook_ready:
                    await asyncio.sleep(0.2)
                    continue
                if my_leases:
                    EXPERIMENTER_STATE_GRAPH.validate_transition(
                        state, ExperimenterStep.CHECK_EXPERIMENTS
                    )
                    state = ExperimenterStep.CHECK_EXPERIMENTS
                    continue
                while self.fifo_queue:
                    head = self.fifo_queue[0]
                    try:
                        if (
                            self.workflow.exploration_pool.get(head).status
                            == "queued_for_experiment"
                        ):
                            break
                    except FileNotFoundError:
                        pass
                    self.fifo_queue.popleft()

                claimable_count = self.count_claimable_queued_experiments()
                other_runners = len(self._workers_in_run_step - {worker_index})
                has_claimable = claimable_count > other_runners
                has_inbox = bool(agent is not None and agent.inbox)
                if agent is not None and self.workflow.agent_scheduler.is_agent_over_quota(agent):
                    if (
                        worker_index < desired_workers
                        and self.workflow.agent_scheduler.has_healthy_quota((ExperimenterAgent,))
                    ):
                        try:
                            agent = await self.ensure_worker_agent(
                                worker_index,
                                workspace_id,
                                agent,
                                park_idle=True,
                            )
                            has_inbox = bool(agent.inbox)
                        except AgentQuotaExhaustedError as quota_err:
                            live_ag = self._live_worker_agents.get(worker_index)
                            agent = await self.handle_experimenter_quota_failover(
                                live_ag,
                                quota_err,
                            )
                            has_inbox = False
                            continue
                    else:
                        await self._retire_worker_agent_if_over_quota(worker_index, agent)
                        agent = None
                        has_inbox = False
                if not has_claimable and not has_inbox:
                    proactive_frontier = (
                        self.resolve_proactive_infra_frontier_item()
                        if (
                            worker_index < desired_workers
                            and self.runbook_ready
                            and not self.study_in_progress
                            and not self.workflow.has_pending_closeout_request()
                            and bool(self.free_units())
                        )
                        else None
                    )
                    if (
                        proactive_frontier is not None
                        and proactive_frontier.exploration_id is not None
                    ):
                        target_frontier_id = proactive_frontier.exploration_id
                        if target_frontier_id != self.last_infra_frontier_id:
                            self.last_infra_frontier_id = target_frontier_id
                            self.proactive_infra_ready = False
                            self.proactive_infra_turns_on_frontier = 0
                            self.workflow.checkpoint.last_infra_frontier_id = target_frontier_id
                            self.workflow.checkpoint.proactive_infra_ready = False
                    if (
                        proactive_frontier is not None
                        and proactive_frontier.exploration_id is not None
                        and not self.proactive_infra_ready
                    ):
                        target_frontier_id = proactive_frontier.exploration_id
                        EXPERIMENTER_STATE_GRAPH.validate_transition(
                            state, ExperimenterStep.STUDY_ENVIRONMENT
                        )
                        self.study_in_progress = True
                        self._proactive_infra_preempted = False
                        try:
                            agent = await self.ensure_worker_agent(
                                worker_index, workspace_id, agent
                            )
                            if self.has_claimable_queued_experiment() or bool(agent.inbox):
                                continue
                            agent.completed_infra_ready = None
                            self._proactive_infra_agent = agent
                            infra_gaps = await asyncio.to_thread(
                                self.audit_frontier_infra_gaps,
                                proactive_frontier,
                                agent,
                            )
                            rev = self.workflow.task.current_task
                            assert rev is not None
                            frontier_dir = self.workflow.exploration_pool.item_directory(
                                target_frontier_id, proactive_frontier.name
                            )
                            infra_prompt = self.render_worker_prompt(
                                agent,
                                "experimenter/study_framework.j2",
                                {
                                    "maintenance_mode": "proactive_frontier_infra",
                                    "task_file": rev.revision_file_path.resolve(),
                                    "resource_units": dict(self.resource_units),
                                    "free_units": self.free_units(),
                                    "allocations": {
                                        eid: list(lease.units)
                                        for eid, lease in self.active_leases.items()
                                    },
                                    "frontier_exploration_id": target_frontier_id,
                                    "frontier_item": proactive_frontier,
                                    "frontier_workspace_path": proactive_frontier.code_workspace_path,
                                    "frontier_artifacts_directory": frontier_dir
                                    / ARTIFACTS_DIR_NAME,
                                    "comparison_catalog": self.workflow.comparison_catalog_summary(),
                                    "objective_infra_gaps": infra_gaps,
                                    "proactive_infra_turn_index": (
                                        self.proactive_infra_turns_on_frontier + 1
                                    ),
                                },
                            )
                            spec = EXPERIMENTER_STATE_GRAPH.get(ExperimenterStep.STUDY_ENVIRONMENT)
                            if (
                                self._live_worker_agents.get(worker_index) is not agent
                                or agent.agent_runtime.closed
                                or agent.state in (AgentState.RETIRED, AgentState.FAILED)
                            ):
                                if self._live_worker_agents.get(worker_index) is agent:
                                    self._live_worker_agents.pop(worker_index, None)
                                agent = None
                                continue
                            await agent.request_submission(
                                infra_prompt,
                                spec.expected_tool_calls(),
                                retry_prompt=(
                                    f"Your visible infrastructure analysis is already in context: "
                                    f"save `{self.workflow.runbook_path}` and call "
                                    "`complete_environment_study` directly without repeating prose."
                                ),
                            )
                            if self._proactive_infra_preempted:
                                infra_settled = False
                            else:
                                self.proactive_infra_turns_on_frontier += 1
                                remaining_gaps = await asyncio.to_thread(
                                    self.audit_frontier_infra_gaps,
                                    proactive_frontier,
                                    agent,
                                )
                                max_gap_attempts = max(2, len(infra_gaps) + 1)
                                if agent.completed_infra_ready is False:
                                    infra_settled = False
                                elif not remaining_gaps:
                                    infra_settled = True
                                else:
                                    infra_settled = (
                                        bool(agent.completed_infra_ready)
                                        and self.proactive_infra_turns_on_frontier
                                        >= max_gap_attempts
                                    )
                            self.last_infra_frontier_id = target_frontier_id
                            self.proactive_infra_ready = infra_settled
                            self.workflow.checkpoint.last_infra_frontier_id = target_frontier_id
                            self.workflow.checkpoint.proactive_infra_ready = infra_settled
                            self.workflow.save_checkpoint()
                            EXPERIMENTER_STATE_GRAPH.validate_transition(
                                ExperimenterStep.STUDY_ENVIRONMENT,
                                ExperimenterStep.AWAIT_QUEUE,
                            )
                            agent = await self._rotate_worker_agent_if_needed(worker_index, agent)
                        except (AgentKickedTurnError, AgentTransientTurnError):
                            await asyncio.sleep(0.5)
                        except AgentQuotaExhaustedError as quota_err:
                            live_ag = (
                                agent
                                if (
                                    agent is not None
                                    and self._live_worker_agents.get(worker_index) is agent
                                )
                                else None
                            )
                            agent = await self.handle_experimenter_quota_failover(
                                live_ag,
                                quota_err,
                            )
                        except RuntimeError as rt_err:
                            if is_closed_runtime_turn_race(
                                rt_err,
                                agent,
                                workflow_stopping=self.workflow.should_stop_execution(),
                            ):
                                if self._live_worker_agents.get(worker_index) is agent:
                                    self._live_worker_agents.pop(worker_index, None)
                                agent = None
                            else:
                                raise
                        finally:
                            self._proactive_infra_agent = None
                            self._proactive_infra_preempted = False
                            self.study_in_progress = False
                        continue

                    await self.workflow.wait_for_first_signal(
                        wake_signal.wait(),
                        self.workflow.stop_requested.wait(),
                        self.workflow.task.wait_for_stop(),
                    )
                    continue

                if has_inbox and not has_claimable and agent is not None:
                    if (
                        self._live_worker_agents.get(worker_index) is not agent
                        or agent.agent_runtime.closed
                        or agent.state in (AgentState.RETIRED, AgentState.FAILED)
                    ):
                        if self._live_worker_agents.get(worker_index) is agent:
                            self._live_worker_agents.pop(worker_index, None)
                        agent = None
                        continue
                    rev = self.workflow.task.current_task
                    assert rev is not None
                    maint_prompt = self.render_worker_prompt(
                        agent,
                        "experimenter/study_framework.j2",
                        {
                            "maintenance_mode": "inbox_request",
                            "task_file": rev.revision_file_path.resolve(),
                            "resource_units": dict(self.resource_units),
                            "free_units": self.free_units(),
                            "allocations": {
                                eid: list(lease.units) for eid, lease in self.active_leases.items()
                            },
                        },
                    )
                    try:
                        await agent.run_unstructured_turn(
                            maint_prompt,
                            step="host_maintenance",
                        )
                    except (AgentKickedTurnError, AgentTransientTurnError):
                        await asyncio.sleep(0.5)
                    except AgentQuotaExhaustedError as quota_err:
                        agent = await self.handle_experimenter_quota_failover(agent, quota_err)
                    except RuntimeError as rt_err:
                        if is_closed_runtime_turn_race(
                            rt_err,
                            agent,
                            workflow_stopping=self.workflow.should_stop_execution(),
                        ):
                            if self._live_worker_agents.get(worker_index) is agent:
                                self._live_worker_agents.pop(worker_index, None)
                            agent = None
                        else:
                            raise
                    continue

                EXPERIMENTER_STATE_GRAPH.validate_transition(state, ExperimenterStep.RUN_EXPERIMENT)
                state = ExperimenterStep.RUN_EXPERIMENT
                continue

            try:
                agent = await self.ensure_worker_agent(worker_index, workspace_id, agent)
            except AgentQuotaExhaustedError as quota_err:
                live_ag = self._live_worker_agents.get(worker_index)
                agent = await self.handle_experimenter_quota_failover(live_ag, quota_err)
                state = ExperimenterStep.AWAIT_QUEUE
                continue
            for adopted_eid in self.owned_lease_ids_for_worker(
                worker_index,
                agent,
                desired_workers=desired_workers,
            ):
                if (adopted_lease := self.active_leases.get(adopted_eid)) is not None:
                    adopted_lease.owner = agent.agent_name
            rev = self.workflow.task.current_task
            assert rev is not None
            agent.claimed_in_turn.clear()
            agent.settled_in_turn.clear()
            agent.tracked_in_turn.clear()

            try:
                if state == ExperimenterStep.RUN_EXPERIMENT:
                    self._workers_in_run_step.add(worker_index)
                    try:
                        direct_id: str | None = None
                        if (
                            self.fifo_queue
                            and self.fifo_queue[0] == BASELINE_ID
                            and self.free_units()
                        ):
                            with suppress(ValueError):
                                self.claim_units(
                                    BASELINE_ID,
                                    owner=agent.agent_name,
                                    resource_ids=None,
                                    experimenter_model=agent.agent_runtime.agent_config.model,
                                )
                                direct_id = BASELINE_ID
                                agent.claimed_in_turn.add(BASELINE_ID)
                                self.workflow.save_checkpoint()

                        menu_ids = self._ordered_queued_ids(exclude_deferred=True)
                        if direct_id is None and not menu_ids:
                            EXPERIMENTER_STATE_GRAPH.validate_transition(
                                state, ExperimenterStep.AWAIT_QUEUE
                            )
                            state = ExperimenterStep.AWAIT_QUEUE
                            continue

                        pool_snapshot = self.workflow.exploration_pool.list()
                        owned_active = [
                            self.build_item_prompt_entry(eid, pool_items=pool_snapshot)
                            for eid, lease in self.active_leases.items()
                            if lease.owner == agent.agent_name and eid != direct_id
                        ]
                        peer_active_runs = [
                            self.build_item_prompt_entry(eid, pool_items=pool_snapshot)
                            for eid, lease in self.active_leases.items()
                            if lease.owner and lease.owner != agent.agent_name
                        ]
                        rec_batch, ready_peers, _ = self.recommended_batch_claim_limit(
                            owner=agent.agent_name
                        )
                        common_ctx: dict[str, Any] = {
                            "task_file": rev.revision_file_path.resolve(),
                            "inventory": dict(self.resource_units),
                            "free_units": self.free_units(),
                            "allocations": {
                                eid: {"owner": lease.owner, "units": list(lease.units)}
                                for eid, lease in self.active_leases.items()
                            },
                            "active_experiments": owned_active,
                            "peer_active_experiments": peer_active_runs,
                            "queued_experiments": menu_ids,
                            "recommended_batch_limit": max(1, rec_batch),
                            "ready_peer_experimenter_groups": ready_peers,
                            "comparison_catalog": self.workflow.comparison_catalog_summary(),
                            "tool": "submit_experiment_report",
                            "track_tool": "track_experiment",
                            "claim_tool": "claim_experiment",
                            "return_tool": "return_queued_experiment",
                            "release_tool": "release_interrupted_lease",
                        }
                        if direct_id is not None:
                            run_prompt = self.render_worker_prompt(
                                agent,
                                "experimenter/run_experiment.j2",
                                {
                                    **common_ctx,
                                    "menu_mode": False,
                                    "assigned_entries": [
                                        self.build_item_prompt_entry(
                                            direct_id, pool_items=pool_snapshot
                                        )
                                    ],
                                    "node_spend": None,
                                },
                                exploration_id=direct_id,
                            )
                        else:
                            run_prompt = self.render_worker_prompt(
                                agent,
                                "experimenter/run_experiment.j2",
                                {
                                    **common_ctx,
                                    "menu_mode": True,
                                    "menu_entries": self._queued_menu_entries(
                                        menu_ids, pool_items=pool_snapshot
                                    ),
                                    "assigned_entries": [],
                                },
                            )

                        spec = EXPERIMENTER_STATE_GRAPH.get(ExperimenterStep.RUN_EXPERIMENT)
                        if (
                            self._live_worker_agents.get(worker_index) is not agent
                            or agent.agent_runtime.closed
                            or agent.state in (AgentState.RETIRED, AgentState.FAILED)
                        ):
                            if (
                                direct_id is not None
                                and direct_id in self.active_leases
                                and direct_id not in agent.tracked_in_turn
                            ):
                                self.release_item_lease(direct_id, requeue=True)
                            if self._live_worker_agents.get(worker_index) is agent:
                                self._live_worker_agents.pop(worker_index, None)
                            agent = None
                            continue
                        agent.run_turn_started_monotonic = time.monotonic()

                        def _run_turn_all_claims_handled(
                            bound_agent: ExperimenterAgent = agent,
                        ) -> bool:
                            has_progress_or_drained = (
                                bool(bound_agent.claimed_in_turn)
                                or bool(bound_agent.tracked_in_turn)
                                or bool(bound_agent.settled_in_turn)
                                or not self.has_claimable_queued_experiment()
                            )
                            return has_progress_or_drained and all(
                                cid not in self.active_leases
                                or cid in bound_agent.tracked_in_turn
                                or cid in bound_agent.settled_in_turn
                                for cid in bound_agent.claimed_in_turn
                            )

                        try:
                            await agent.request_submission(
                                run_prompt,
                                spec.expected_tool_calls(),
                                retry_prompt=(
                                    "Your visible analysis is already in context: ensure every claimed "
                                    "candidate has called `submit_experiment_report`, `track_experiment`, "
                                    "`return_queued_experiment`, or `release_interrupted_lease` directly "
                                    "now without repeating your prose."
                                ),
                                is_step_complete=_run_turn_all_claims_handled,
                            )
                        finally:
                            agent.run_turn_started_monotonic = None
                            self._requeue_unreported_runs_for_owner(agent.agent_name)
                    finally:
                        self._workers_in_run_step.discard(worker_index)
                        if self.count_claimable_queued_experiments() > len(
                            self._workers_in_run_step
                        ):
                            self.notify_queue()
                else:
                    owned_ids = self.owned_lease_ids_for_worker(
                        worker_index,
                        agent,
                        desired_workers=desired_workers,
                    )
                    if not owned_ids:
                        state = ExperimenterStep.AWAIT_QUEUE
                        continue
                    await self.wait_for_due_leases(owned_ids, agent=agent)
                    if self.workflow.should_stop_execution():
                        return
                    agent = await self.ensure_worker_agent(
                        worker_index,
                        workspace_id,
                        self._live_worker_agents.get(worker_index, agent),
                    )
                    for adopted_eid in self.owned_lease_ids_for_worker(
                        worker_index,
                        agent,
                        desired_workers=desired_workers,
                    ):
                        if (adopted_lease := self.active_leases.get(adopted_eid)) is not None:
                            adopted_lease.owner = agent.agent_name
                    owned_ids = self.owned_lease_ids_for_worker(
                        worker_index,
                        agent,
                        desired_workers=desired_workers,
                    )
                    live_owned_ids = [eid for eid in owned_ids if eid in self.active_leases]
                    if not live_owned_ids:
                        state = ExperimenterStep.AWAIT_QUEUE
                        continue
                    now = time.monotonic()
                    due_ids = [eid for eid in live_owned_ids if self.is_lease_due(eid, now=now)]
                    if not due_ids:
                        if self.has_claimable_queued_experiment():
                            EXPERIMENTER_STATE_GRAPH.validate_transition(
                                state, ExperimenterStep.RUN_EXPERIMENT
                            )
                            state = ExperimenterStep.RUN_EXPERIMENT
                            continue
                        continue
                    pool_snapshot = self.workflow.exploration_pool.list()
                    due_runs = [
                        self.build_item_prompt_entry(eid, pool_items=pool_snapshot)
                        for eid in due_ids
                    ]
                    other_active_runs = [
                        self.build_item_prompt_entry(eid, pool_items=pool_snapshot)
                        for eid in live_owned_ids
                        if eid not in due_ids
                    ]
                    your_resources = {
                        uid: self.active_leases[eid].unit_descriptions.get(
                            uid,
                            self.resource_units.get(uid, "Withdrawn unit (host unknown)"),
                        )
                        for eid in live_owned_ids
                        for uid in self.active_leases[eid].units
                    }
                    peer_active = [
                        self.build_item_prompt_entry(eid, pool_items=pool_snapshot)
                        for eid, lease in self.active_leases.items()
                        if lease.owner and lease.owner != agent.agent_name
                    ]
                    queued_menu_ids = self._ordered_queued_ids(exclude_deferred=True)
                    rec_batch, ready_peers, _ = self.recommended_batch_claim_limit(
                        owner=agent.agent_name
                    )
                    check_prompt = self.render_worker_prompt(
                        agent,
                        "experimenter/check_experiments.j2",
                        {
                            "task_file": rev.revision_file_path.resolve(),
                            "your_resources": your_resources,
                            "free_units": self.free_units(),
                            "allocations": {
                                eid: {"owner": lease.owner, "units": list(lease.units)}
                                for eid, lease in self.active_leases.items()
                            },
                            "due_runs": due_runs,
                            "other_active_runs": other_active_runs,
                            "peer_active_experiments": peer_active,
                            "queued_experiments": self._ordered_queued_ids(),
                            "queued_entries": self._queued_menu_entries(
                                queued_menu_ids, pool_items=pool_snapshot
                            ),
                            "recommended_batch_limit": rec_batch,
                            "ready_peer_experimenter_groups": ready_peers,
                            "comparison_catalog": self.workflow.comparison_catalog_summary(),
                            "tool": "submit_experiment_report",
                            "track_tool": "track_experiment",
                            "claim_tool": "claim_experiment",
                            "return_tool": "return_queued_experiment",
                            "release_tool": "release_interrupted_lease",
                        },
                    )
                    spec = EXPERIMENTER_STATE_GRAPH.get(ExperimenterStep.CHECK_EXPERIMENTS)
                    if (
                        self._live_worker_agents.get(worker_index) is not agent
                        or agent.agent_runtime.closed
                        or agent.state in (AgentState.RETIRED, AgentState.FAILED)
                    ):
                        if self._live_worker_agents.get(worker_index) is agent:
                            self._live_worker_agents.pop(worker_index, None)
                        agent = None
                        continue
                    agent.run_turn_started_monotonic = time.monotonic()

                    def _check_turn_all_due_and_claimed_handled(
                        bound_agent: ExperimenterAgent = agent,
                        bound_due: tuple[str, ...] = tuple(due_ids),
                    ) -> bool:
                        required_ids = {*bound_due, *bound_agent.claimed_in_turn}
                        return all(
                            cid not in self.active_leases
                            or cid in bound_agent.tracked_in_turn
                            or cid in bound_agent.settled_in_turn
                            for cid in required_ids
                        )

                    try:
                        await agent.request_submission(
                            check_prompt,
                            spec.expected_tool_calls(),
                            retry_prompt=(
                                "Your visible analysis is already in context: call "
                                "`submit_experiment_report`, `track_experiment`, "
                                "`return_queued_experiment`, or `release_interrupted_lease` for "
                                "every due and newly claimed run directly now without repeating prose."
                            ),
                            is_step_complete=_check_turn_all_due_and_claimed_handled,
                        )
                    finally:
                        agent.run_turn_started_monotonic = None
                        self._requeue_unreported_runs_for_owner(agent.agent_name)

                self._requeue_unreported_runs_for_owner(agent.agent_name)
                still_owned = [
                    eid
                    for eid, lease in self.active_leases.items()
                    if lease.owner == agent.agent_name
                ]
                next_state = (
                    ExperimenterStep.CHECK_EXPERIMENTS
                    if still_owned
                    else ExperimenterStep.AWAIT_QUEUE
                )
                EXPERIMENTER_STATE_GRAPH.validate_transition(state, next_state)
                state = next_state
                if still_owned:
                    self.workflow.save_checkpoint()
                agent = await self._rotate_worker_agent_if_needed(worker_index, agent)
            except AgentKickedTurnError:
                self._requeue_unreported_runs_for_owner(agent.agent_name)
                await teardown_owner_experiment_leases(
                    self,
                    agent.agent_name,
                    reason=f"Experimenter {agent.agent_name} kicked and respawned",
                    requeue=True,
                )
                state = ExperimenterStep.AWAIT_QUEUE
            except AgentTransientTurnError:
                self._requeue_unreported_runs_for_owner(agent.agent_name)
                await asyncio.sleep(1.0)
            except AgentQuotaExhaustedError as quota_err:
                self._requeue_unreported_runs_for_owner(agent.agent_name)
                agent = await self.handle_experimenter_quota_failover(agent, quota_err)
                state = ExperimenterStep.AWAIT_QUEUE
            except RuntimeError as rt_err:
                if is_closed_runtime_turn_race(
                    rt_err,
                    agent,
                    workflow_stopping=self.workflow.should_stop_execution(),
                ):
                    self._requeue_unreported_runs_for_owner(agent.agent_name)
                    if (
                        state == ExperimenterStep.RUN_EXPERIMENT
                        and BASELINE_ID in agent.claimed_in_turn
                        and BASELINE_ID in self.active_leases
                        and BASELINE_ID not in agent.tracked_in_turn
                    ):
                        self.release_item_lease(BASELINE_ID, requeue=True)
                    if self._live_worker_agents.get(worker_index) is agent:
                        self._live_worker_agents.pop(worker_index, None)
                    agent = None
                    continue
                raise

    # ------------------------------------------------------------------
    # Read-only unit, queue, checkpoint, and prompt queries
    # ------------------------------------------------------------------

    def owned_lease_ids_for_worker(
        self,
        worker_index: int,
        agent: ExperimenterAgent | None,
        *,
        desired_workers: int,
    ) -> list[str]:
        """Return active or interrupted lease IDs belonging to `worker_index` (even before `agent` spawns).

        Matches `agent.agent_name` or `self.saved_agent_names[worker_index]` so `forersi resume`
        wakes directly into `CHECK_EXPERIMENTS` without waiting on `Coordinator`, while letting
        `worker_index == 0` adopt unowned or scaled-down orphaned leases.
        """
        slot_owner = (
            agent.agent_name
            if agent is not None
            else (
                self.saved_agent_names[worker_index]
                if worker_index < len(self.saved_agent_names)
                else ""
            )
        )
        known_slot_owners: set[str] = set(self.saved_agent_names[: max(1, desired_workers)])
        group = self.workflow.workgroups.workgroups_by_name.get(EXPERIMENTERS_WORKGROUP_NAME)
        if group is not None:
            for member in group.members_of_role(ExperimenterAgent):
                if member.state not in (AgentState.RETIRED, AgentState.FAILED):
                    known_slot_owners.add(member.agent_name)

        matched: list[str] = []
        for eid, lease in self.active_leases.items():
            is_direct_owner = bool(slot_owner and lease.owner == slot_owner)
            is_adopted_orphan = worker_index == 0 and (
                not lease.owner or lease.owner not in known_slot_owners
            )
            if is_direct_owner or is_adopted_orphan:
                matched.append(eid)
        return matched

    def free_units(self) -> list[str]:
        """Return currently unleased unit IDs in deterministic configuration order."""
        leased = {u for lease in self.active_leases.values() for u in lease.units}
        return [u for u in self.resource_units if u not in leased]

    def resolve_proactive_infra_frontier_item(self) -> Any:
        """Return the latest measured `#0` baseline or `mature` frontier node eligible for idle infra polish."""
        items = self.workflow.exploration_pool.list()
        if not items:
            return None
        measured_mature = [
            it
            for it in items
            if it.exploration_id
            and it.status == "mature"
            and any(m.status == "valid" and m.value is not None for m in it.measurements)
        ]
        if measured_mature:
            non_base_ranked = rank_mature_frontier_nodes(measured_mature)
            if non_base_ranked and measured_mature[-1].exploration_id == BASELINE_ID:
                return non_base_ranked[0]
            return measured_mature[-1]
        with suppress(FileNotFoundError):
            base_item = self.workflow.exploration_pool.get(BASELINE_ID)
            if any(m.status == "valid" and m.value is not None for m in base_item.measurements):
                return base_item
        return None

    def is_lease_due(self, exploration_id: str, *, now: float | None = None) -> bool:
        """Return `True` when `exploration_id`'s tracked PID exited or its check timer elapsed."""
        lease = self.active_leases.get(exploration_id)
        if lease is None:
            return False
        if lease.pid is not None and not is_pid_alive(lease.pid):
            return True
        current = time.monotonic() if now is None else now
        return lease.due_at_monotonic <= current

    def count_claimable_queued_experiments(self) -> int:
        """Count distinct non-deferred `queued_for_experiment` items fitting within `free_units()`."""
        free_count = len(self.free_units())
        if free_count <= 0 or not self.fifo_queue:
            return 0
        total_units = max(1, len(self.resource_units))
        count = 0
        seen: set[str] = set()
        for eid in list(self.fifo_queue):
            if eid in seen or eid in self.deferred_until_queue_change:
                continue
            seen.add(eid)
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(eid)
                if item.status == "queued_for_experiment":
                    needed = max(1, min(int(item.required_units or 1), total_units))
                    if free_count >= needed:
                        count += 1
        return count

    def has_claimable_queued_experiment(self) -> bool:
        """Return `True` when a non-deferred `queued_for_experiment` item fits in `self.free_units()`."""
        return self.count_claimable_queued_experiments() > 0

    def recommended_batch_claim_limit(
        self,
        *,
        owner: str | None = None,
        first_item_units: int = 1,
    ) -> tuple[int, int, int]:
        """Compute `(new_claim_allowance, ready_peer_groups, claimable_queue_len)` across parallel groups.

        When unleased peer `Experimenter` worker slots and spare free hardware units can run in
        parallel (`ready_peer_groups > 0`), caps default (`resource_ids=None`) batch claims to the
        fair parallel share `min(5, ceil((owner_active + claimable_queue_len) / (1 + ready_peer_groups)))`
        so multi-unit hardware saturates concurrently before surplus candidates co-lease onto one group.
        """
        max_exp = self.workflow.authorized_experimenter_slots()
        total_units = max(1, len(self.resource_units))
        desired_workers = min(max(1, max_exp), total_units)
        queued_ids = self._ordered_queued_ids(exclude_deferred=True)
        claimable_q = len(queued_ids)

        owner_clean = (owner or "").strip()
        active_owners = {
            lease.owner
            for lease in self.active_leases.values()
            if lease.owner and not lease.interrupted
        }
        owner_active_count = sum(
            1
            for lease in self.active_leases.values()
            if owner_clean and lease.owner == owner_clean and not lease.interrupted
        )
        other_leased_owners = len(active_owners - ({owner_clean} if owner_clean else set()))
        unleased_peer_slots = max(0, desired_workers - other_leased_owners - 1)

        free_u = len(self.free_units())
        min_peer_unit = 1
        if queued_ids:
            req_list: list[int] = []
            for qid in queued_ids:
                with suppress(FileNotFoundError):
                    q_it = self.workflow.exploration_pool.get(qid)
                    req_list.append(max(1, min(int(q_it.required_units or 1), total_units)))
            if req_list:
                min_peer_unit = min(req_list)

        units_for_peers = (
            free_u if owner_active_count > 0 else max(0, free_u - max(1, int(first_item_units)))
        )
        ready_peer_groups = (
            min(unleased_peer_slots, units_for_peers // max(1, min_peer_unit))
            if unleased_peer_slots > 0
            else 0
        )
        if claimable_q == 0:
            return 0, ready_peer_groups, 0
        if ready_peer_groups <= 0:
            allowance = min(claimable_q, max(1, 5 - owner_active_count))
            return allowance, 0, claimable_q

        total_work = owner_active_count + claimable_q
        fair_total = min(5, max(1, math.ceil(total_work / (1 + ready_peer_groups))))
        allowance = max(0, min(claimable_q, fair_total - owner_active_count))
        return allowance, ready_peer_groups, claimable_q

    def snapshot_queue(self) -> list[tuple[str, EvaluationMode]]:
        """Keep FIFO order and requested workload, including runs awaiting their report."""
        return [
            (eid, self.queued_modes.get(eid, "full"))
            for eid in (*self._completed_unreported_runs, *self.fifo_queue)
        ]

    def snapshot_interrupted_runs(self) -> dict[str, InterruptedRunCheckpoint]:
        """Serialize active hardware leases for `checkpoint.json` and `Work progress` TUI."""
        return {
            eid: InterruptedRunCheckpoint(
                owner=lease.owner or None,
                units=list(lease.units),
                unit_descriptions=dict(lease.unit_descriptions),
                pid=lease.pid,
                note=lease.note,
                cleanup_command=lease.cleanup_command,
                interrupted=lease.interrupted,
                last_cleanup_status=lease.last_cleanup_status,
                evaluation_mode=lease.evaluation_mode,
                started_at_epoch=lease.started_at_epoch,
                experiment_commands=list(lease.experiment_commands),
                estimated_seconds=lease.estimated_seconds,
                shared_pipeline=lease.shared_pipeline,
            )
            for eid, lease in self.active_leases.items()
        }

    def snapshot_agent_names(self) -> list[str]:
        """Return active/saved `Experimenter` member names for `checkpoint.json`."""
        group = self.workflow.workgroups.workgroups_by_name.get(EXPERIMENTERS_WORKGROUP_NAME)
        if group is None:
            return list(self.saved_agent_names)
        names = [m.agent_name for m in group.members_of_role(ExperimenterAgent)]
        return names or list(self.saved_agent_names)

    def audit_frontier_infra_gaps(
        self,
        frontier_item: ExplorationItem,
        agent: ExperimenterAgent | None,
    ) -> list[str]:
        """Audit missing on-disk frontier evaluation, diagnostic, and warm-server acceleration artifacts."""
        fid = frontier_item.exploration_id or BASELINE_ID
        items = self.workflow.exploration_pool.list()
        gaps: list[str] = []

        # 1. Missing `#0` fast-screen `status='reference'` baselines for screen conditions used in pool.
        base_item = next((it for it in items if it.exploration_id == BASELINE_ID), None)
        if base_item is not None:
            base_covered = {
                (m.condition, m.metric)
                for m in base_item.measurements
                if m.status in ("valid", "reference") and m.value is not None
            }
            missing_screen_pairs: list[str] = []
            seen_screen: set[tuple[str, str]] = set()
            for cand in items:
                if cand.exploration_id == BASELINE_ID or cand.status == "rejected":
                    continue
                all_rows = [
                    *cand.measurements,
                    *(m for st in cand.prior_stage_evaluations for m in st.measurements),
                ]
                for row in all_rows:
                    pair = (row.condition, row.metric)
                    if (
                        row.status == "reference"
                        and row.value is not None
                        and pair not in base_covered
                        and pair not in seen_screen
                    ):
                        seen_screen.add(pair)
                        missing_screen_pairs.append(f"`{row.condition} / {row.metric}`")
            if missing_screen_pairs:
                shown = ", ".join(missing_screen_pairs[:5])
                more = (
                    f" (+{len(missing_screen_pairs) - 5} more)"
                    if len(missing_screen_pairs) > 5
                    else ""
                )
                gaps.append(
                    f"Missing `#0` fast-screen `status='reference'` baseline(s) for active screen "
                    f"condition(s) {shown}{more}: measure on unedited `#0` and commit via "
                    "`record_baseline_reference_measurements`."
                )

        # 2. Mounted skill diagnostic & acceleration artifacts on disk (`findings.json`, hot-reload, replay).
        mounted = (
            agent.mounted_skills() if agent is not None else tuple(self.workflow.session_skills)
        )
        if not mounted:
            return gaps

        shared_dir = self.workflow.shared_directory
        frontier_dir = self.workflow.exploration_pool.item_directory(fid, frontier_item.name)
        frontier_artifacts = frontier_dir / ARTIFACTS_DIR_NAME
        shared_names: list[str] = []
        if shared_dir.is_dir():
            with suppress(OSError):
                shared_names = [
                    p.relative_to(shared_dir).as_posix().lower()
                    for p in shared_dir.rglob("*")
                    if p.is_file() and not p.name.startswith(".")
                ]
        artifact_names: list[str] = []
        if frontier_artifacts.is_dir():
            with suppress(OSError):
                artifact_names = [
                    p.relative_to(frontier_artifacts).as_posix().lower()
                    for p in frontier_artifacts.rglob("*")
                    if p.is_file() and not p.name.startswith(".")
                ]
        all_names = (*shared_names, *artifact_names)

        findings_skills: list[str] = []
        profile_skills: list[str] = []
        hot_skills: list[str] = []
        replay_skills: list[str] = []
        for sk in mounted:
            slug_low = sk.slug.lower()
            body_low = sk.description.lower()
            with suppress(OSError):
                body_low = sk.skill_file.read_text(encoding="utf-8", errors="replace").lower()
            if "findings.json" in body_low:
                findings_skills.append(f"`{sk.slug}`")
            elif "profile" in slug_low or "stage_trace_inventory" in body_low:
                profile_skills.append(f"`{sk.slug}`")
            if (
                "hot-reload" in slug_low
                or "hot_hook" in body_low
                or "hot_rebind" in body_low
                or "vllm_hot_extension" in body_low
            ):
                hot_skills.append(f"`{sk.slug}`")
            if "replay-layer" in slug_low or "layer_capture_replay" in body_low:
                replay_skills.append(f"`{sk.slug}`")

        if findings_skills and not any(name.endswith("findings.json") for name in all_names):
            gaps.append(
                f"Mounted diagnostic skill(s) {', '.join(findings_skills)} declare `findings.json`, "
                f"but `{shared_dir / 'findings.json'}` has not been produced on disk yet for "
                f"frontier `#{fid}`."
            )
        elif profile_skills and not any(
            any(tok in name for tok in ("findings", "inventory", "profile", "trace", "bottleneck"))
            and name.endswith((".json", ".csv", ".txt", ".md"))
            and name
            not in {
                "target_profile.md",
                "experiment_runbook.md",
                "operator_intent.md",
                "decision_ledger.md",
                "research_corpus.md",
                "reference_landmarks.json",
            }
            for name in all_names
        ):
            gaps.append(
                f"Mounted profiling skill(s) {', '.join(profile_skills)} have no stage/kernel "
                f"profile output staged in `{shared_dir}/` for frontier `#{fid}` yet."
            )

        exec_eff = summarize_execution_efficiency(items)
        has_hot_harness = any(
            any(tok in name for tok in ("hot_hook", "hot_rebind", "hot_extension", "hot_reload"))
            for name in shared_names
        )
        if hot_skills and (
            not has_hot_harness
            or (exec_eff.cold_start_runs >= 1 and exec_eff.warm_or_hot_runs == 0)
        ):
            gaps.append(
                f"Mounted live hot-reload skill(s) {', '.join(hot_skills)} have "
                f"{exec_eff.warm_or_hot_runs}/{max(1, exec_eff.classified_runs)} warm/hot runs "
                f"and hot_harness_staged={has_hot_harness}; stage and end-to-end verify a live "
                f"multi-rank hot-reload or resident warm-reuse harness in `{shared_dir}/` against "
                f"frontier `#{fid}`."
            )

        if replay_skills:
            has_replay = any(
                any(tok in name for tok in ("capture", "replay")) for name in shared_names
            )
            if not has_replay and self.workflow.shared_cache.root.is_dir():
                with suppress(OSError):
                    has_replay = any(
                        "capture" in p.name.lower()
                        for p in self.workflow.shared_cache.root.rglob("*")
                        if p.is_dir()
                    )
            if not has_replay:
                gaps.append(
                    f"Mounted sublayer replay skill(s) {', '.join(replay_skills)} have no staged "
                    f"`<5s` capture/replay script or tensor snapshot in `{shared_dir}/` or "
                    f"`{self.workflow.shared_cache.root}/` yet."
                )

        return gaps

    def _summarize_declared_expected_metrics(
        self,
        item: ExplorationItem,
        *,
        evaluation_mode: EvaluationMode,
        pool_items: Sequence[ExplorationItem] | None = None,
    ) -> str:
        """Format a single objective pre-run `expected_value` summary line for queue triage."""
        if item.exploration_id == BASELINE_ID:
            return ""
        all_items = (
            list(pool_items) if pool_items is not None else self.workflow.exploration_pool.list()
        )
        targets_with_exp = [tm for tm in item.target_metrics if tm.expected_value is not None]
        if not targets_with_exp:
            return f"none declared in `target_metrics` (requested `evaluation_mode='{evaluation_mode}'`)"

        items_by_id = {it.exploration_id: it for it in all_items if it.exploration_id is not None}
        base_idx, m_groups = group_measurements(all_items)
        comp_groups = comparable_groups(all_items, m_groups)
        baselines_by_key = {k: comparison_baseline(obs, base_idx) for k, obs in comp_groups.items()}
        known_ref_conditions = {
            m.condition.strip().lower()
            for it in all_items
            for m in it.measurements
            if m.status == "reference" and m.value is not None
        }
        known_valid_conditions = {
            m.condition.strip().lower()
            for it in all_items
            for m in it.measurements
            if m.status == "valid" and m.value is not None
        }
        allow_ref = evaluation_mode == "screen"
        clauses: list[str] = []
        for tm in targets_with_exp[:4]:
            t_key = tm.comparison_key()
            usuf = f" {tm.unit}" if tm.unit else ""
            assert tm.expected_value is not None
            exp_val = float(tm.expected_value)
            p_sum = resolve_parent_metric_anchors(
                item,
                t_key,
                items_by_id,
                allow_reference=allow_ref,
                candidate_is_reference=allow_ref,
            )
            sp = p_sum.strongest_parent
            base = baselines_by_key.get(t_key)
            if sp is not None:
                anchor_val: float | None = sp.value
                anchor_lbl = (
                    f"strongest parent #{sp.resolved_id}"
                    if len(p_sum.anchors) > 1
                    else f"parent #{sp.resolved_id}"
                )
            elif base is not None:
                anchor_val = base.value
                anchor_lbl = f"#{base.source.exploration_id}"
            else:
                anchor_val = None
                anchor_lbl = ""
            if anchor_val is not None and anchor_val != 0:
                change = (
                    (exp_val - anchor_val) if tm.direction == "higher" else (anchor_val - exp_val)
                )
                pct = change / abs(anchor_val) * 100.0
                delta_txt = (
                    f" ({format_improvement_percent(pct)} vs {anchor_lbl}="
                    f"{format_landmark_number(anchor_val)}{usuf})"
                )
            else:
                delta_txt = " (no measured baseline on this condition yet)"
            clauses.append(
                f"`{tm.condition}/{tm.metric}`={format_landmark_number(exp_val)}{usuf}{delta_txt}"
            )
        if len(targets_with_exp) > 4:
            clauses.append(f"+{len(targets_with_exp) - 4} more")

        declared_conds = {tm.condition.strip().lower() for tm in targets_with_exp}
        mismatch_note = ""
        if (
            evaluation_mode == "screen"
            and known_ref_conditions
            and declared_conds
            and declared_conds <= (known_valid_conditions - known_ref_conditions)
        ):
            mismatch_note = (
                " [condition mismatch: `evaluation_mode='screen'` requested, "
                "but `expected_value` only covers canonical `full` condition(s)]"
            )
        elif (
            evaluation_mode == "full"
            and known_valid_conditions
            and declared_conds
            and declared_conds <= (known_ref_conditions - known_valid_conditions)
        ):
            mismatch_note = (
                " [condition mismatch: `evaluation_mode='full'` requested, "
                "but `expected_value` only covers fast-screen `reference` condition(s)]"
            )
        return "; ".join(clauses) + mismatch_note

    def build_item_prompt_entry(
        self,
        eid: str,
        *,
        pool_items: Sequence[ExplorationItem] | None = None,
    ) -> dict[str, Any]:
        """Build template dictionary for one queued or leased experiment item."""
        item = self.workflow.exploration_pool.get(eid)
        item_dir = self.workflow.exploration_pool.item_directory(eid, item.name)
        lease = self.active_leases.get(eid)
        eval_mode = (
            lease.evaluation_mode if lease is not None else self.queued_modes.get(eid, "full")
        )
        prior_screen = self._has_prior_screen_evidence(item)
        tier_num = self._queue_priority_tier(eid, item, evaluation_mode=eval_mode)
        tier_labels = {
            0: "baseline",
            1: "screen_verified_full",
            2: "screen",
            3: "unscreened_full",
        }
        return {
            "exploration_id": eid,
            "name": item.name,
            "exploration_item": item,
            "item_directory": item_dir,
            "ancestor_ids": list(item.parent_exploration_ids),
            "code_workspace_path": item.code_workspace_path,
            "exploration_record_path": item_dir / item.exploration_record_path,
            "artifacts_directory": item_dir / ARTIFACTS_DIR_NAME,
            "report_path": item_dir / EXPERIMENT_REPORT_FILENAME,
            "report_markdown_path": item_dir / EXPERIMENT_REPORT_MARKDOWN_FILENAME,
            "leased_units": list(lease.units) if lease is not None else [],
            "units": list(lease.units) if lease is not None else [],
            "resource_grant": ", ".join(lease.units) if lease is not None else "menu_claim",
            "evaluation_mode": eval_mode,
            "has_prior_screen_evidence": prior_screen,
            "queue_priority_tier": tier_labels.get(tier_num, "unscreened_full"),
            "declared_expected_summary": self._summarize_declared_expected_metrics(
                item,
                evaluation_mode=eval_mode,
                pool_items=pool_items,
            ),
            "explorer_model": item.explorer_model,
            "mechanism_family": item.mechanism_family,
            "resumed_interrupted": bool(lease and lease.interrupted),
            "interrupted": bool(lease and lease.interrupted),
            "interrupted_note": lease.note if (lease and lease.interrupted) else "",
            "cleanup_command": lease.cleanup_command if lease else "",
            "last_cleanup_status": lease.last_cleanup_status if lease else "",
            "elapsed_seconds": lease.elapsed_seconds() if lease is not None else 0,
            "pid": lease.pid if lease else None,
            "pid_running": is_pid_alive(lease.pid) if lease else False,
            "note": lease.note if lease else "",
            "experiment_commands": list(lease.experiment_commands) if lease else [],
            "estimated_seconds": lease.estimated_seconds if lease else None,
        }

    def _queued_menu_entries(
        self,
        queued_ids: Sequence[str],
        *,
        pool_items: Sequence[ExplorationItem] | None = None,
    ) -> list[dict[str, Any]]:
        """Build queued-candidate entries carrying `declared_expected_summary` and `superseded parent` lineage notes."""
        if not queued_ids:
            return []
        resolved_pool = (
            list(pool_items) if pool_items is not None else self.workflow.exploration_pool.list()
        )
        superseded = map_superseded_parents(resolved_pool)
        return [
            {
                **self.build_item_prompt_entry(eid, pool_items=resolved_pool),
                "superseded_parents": superseded.get(eid, ""),
            }
            for eid in queued_ids
        ]

    @staticmethod
    def _has_prior_screen_evidence(item: ExplorationItem) -> bool:
        """Return `True` when `item` already completed at least one non-failed prior evaluation stage."""
        return any(
            any(m.status != "failed" and m.value is not None for m in stage.measurements)
            for stage in item.prior_stage_evaluations
        )

    def _queue_priority_tier(
        self,
        eid: str,
        item: ExplorationItem,
        *,
        evaluation_mode: EvaluationMode | None = None,
    ) -> int:
        """Return objective 4-tier queue priority (`0: #0`, `1: screen->full`, `2: screen`, `3: bare full`)."""
        if eid == BASELINE_ID:
            return 0
        mode = (
            evaluation_mode if evaluation_mode is not None else self.queued_modes.get(eid, "full")
        )
        if mode == "full" and self._has_prior_screen_evidence(item):
            return 1
        if mode == "screen":
            return 2
        return 3

    def _ordered_queued_ids(self, *, exclude_deferred: bool = False) -> list[str]:
        """Return `queued_for_experiment` IDs ordered strictly by objective evaluation tier (`#0 -> screen-verified full -> screen -> bare full`)."""
        eligible: list[tuple[str, ExplorationItem]] = []
        for eid in list(self.fifo_queue):
            if exclude_deferred and eid in self.deferred_until_queue_change:
                continue
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(eid)
                if item.status == "queued_for_experiment":
                    eligible.append((eid, item))
        ordered = sorted(
            eligible,
            key=lambda pair: self._queue_priority_tier(pair[0], pair[1]),
        )
        return [eid for eid, _ in ordered]

    def snapshot_status_for_agent(self, agent_name: str) -> dict[str, object]:
        """Return structured status for `list_experiments` MCP tool calls."""
        pool_snapshot = self.workflow.exploration_pool.list()
        rec_batch, ready_peers, _ = self.recommended_batch_claim_limit(owner=agent_name)
        queued_entries = [
            {
                "exploration_id": entry["exploration_id"],
                "name": entry["name"],
                "required_units": entry["exploration_item"].required_units,
                "code_workspace_path": str(entry["code_workspace_path"] or ""),
                "exploration_record_path": str(entry["exploration_record_path"]),
                "evaluation_mode": entry["evaluation_mode"],
                "queue_priority_tier": entry["queue_priority_tier"],
                "has_prior_screen_evidence": entry["has_prior_screen_evidence"],
                "declared_expected_summary": entry["declared_expected_summary"],
                "superseded_parents": entry["superseded_parents"],
            }
            for entry in self._queued_menu_entries(
                self._ordered_queued_ids(), pool_items=pool_snapshot
            )
        ]
        active_entries = []
        for eid, lease in list(self.active_leases.items()):
            if lease.owner == agent_name or not lease.owner:
                with suppress(FileNotFoundError):
                    entry = self.build_item_prompt_entry(eid, pool_items=pool_snapshot)
                    active_entries.append(
                        {
                            "exploration_id": eid,
                            "name": entry["name"],
                            "leased_units": list(lease.units),
                            "pid": lease.pid,
                            "pid_running": entry["pid_running"],
                            "cleanup_command": lease.cleanup_command,
                            "interrupted": lease.interrupted,
                            "last_cleanup_status": lease.last_cleanup_status,
                            "code_workspace_path": str(entry["code_workspace_path"] or ""),
                            "artifacts_directory": str(entry["artifacts_directory"]),
                            "exploration_record_path": str(entry["exploration_record_path"]),
                            "report_path": str(entry["report_path"]),
                            "report_markdown_path": str(entry["report_markdown_path"]),
                        }
                    )
        return {
            "free_resources": self.free_units(),
            "resource_inventory": dict(self.resource_units),
            "recommended_batch_limit": rec_batch,
            "ready_peer_experimenter_groups": ready_peers,
            "queued_items": queued_entries,
            "active_runs": active_entries,
        }

    def render_worker_prompt(
        self,
        agent: ExperimenterAgent,
        template: str,
        context: dict[str, Any],
        *,
        exploration_id: str | None = None,
    ) -> str:
        """Render `common/user.j2` + `template` for `agent`."""
        compacted_now = agent.reanchor_due
        enriched = dict(context)
        enriched.setdefault("member_specialty", agent.specialty)
        enriched.setdefault("mounted_skills", agent.mounted_skills())
        for kb_key, kb_val in agent.seat_prompt_knowledge_context(
            self.workflow.knowledge_base
        ).items():
            enriched.setdefault(kb_key, kb_val)
        enriched.setdefault("compaction_reanchor_due", compacted_now)
        enriched.setdefault(
            "principle_reanchor_paths",
            [
                str(operator_intent_file_path(self.workflow.session_directory)),
                *(str(p) for p in resolve_principle_paths(("eval", "oversight", "code_style"))),
            ],
        )
        enriched.setdefault(
            "replenish_full_principles",
            should_replenish_full_principles(
                turn_index=len(self.workflow.exploration_pool.list()) + 1,
                compacted=compacted_now,
            ),
        )
        user_hdr = self.workflow.render_role_prompt(
            "common/user.j2",
            {
                "viewer_workgroup": agent.workgroup.workgroup_name,
                "viewer_member": agent.get_full_name(),
            },
            exploration_id=exploration_id,
        )
        body = self.workflow.render_role_prompt(
            template,
            enriched,
            exploration_id=exploration_id,
        )
        return merge_prompts([user_hdr, body])

    # ------------------------------------------------------------------
    # Hardware unit leases, queue mutations, report commits, and failover
    # ------------------------------------------------------------------

    def sync_units_from_revision(
        self,
        *,
        previous: TaskRevision | None = None,
        current: TaskRevision | None = None,
    ) -> None:
        """Sync `resource_units` from `TaskRevision`, keeping dynamic units unless the revision explicitly edited `experiment_resources.units`."""
        rev = current or self.workflow.task.current_task
        if rev is None:
            return
        configured_now = self._configured_units_for_revision(rev)
        saved_dynamic = {
            str(k).strip(): str(v).strip()
            for k, v in self.workflow.checkpoint.experiment_resource_units.items()
            if str(k).strip()
        }
        explicitly_changed = False
        if previous is not None:
            explicitly_changed = self._configured_units_for_revision(previous) != configured_now
        elif (
            saved_dynamic
            and self.workflow.checkpoint.experiment_resource_units_revision > 0
            and rev.revision_number != self.workflow.checkpoint.experiment_resource_units_revision
        ):
            recorded_rev = next(
                (
                    r
                    for r in self.workflow.task.task_revisions
                    if r.revision_number
                    == self.workflow.checkpoint.experiment_resource_units_revision
                ),
                None,
            )
            if recorded_rev is not None:
                explicitly_changed = (
                    self._configured_units_for_revision(recorded_rev) != configured_now
                )

        # Only the current inventory grants capacity. Active leases independently
        # reserve their IDs in free_units(), even if a unit is registered again.
        self.resource_units = configured_now
        if explicitly_changed:
            self.workflow.checkpoint.experiment_resource_units = {}
            self.workflow.checkpoint.experiment_resource_units_revision = 0
        elif saved_dynamic:
            self.resource_units = saved_dynamic
            self.workflow.checkpoint.experiment_resource_units = dict(saved_dynamic)
            self.workflow.checkpoint.experiment_resource_units_revision = rev.revision_number

    @staticmethod
    def normalize_resource_units(units: Mapping[str, str]) -> dict[str, str]:
        """Validate and trim a non-empty `{unit_id: description}` capacity mapping."""
        if not units:
            raise ValueError("`resource_units` must contain at least one unit ID and description.")
        cleaned: dict[str, str] = {}
        for raw_id, raw_desc in units.items():
            unit_id = str(raw_id).strip()
            description = str(raw_desc).strip()
            if not unit_id or not description:
                raise ValueError(
                    "`resource_units` keys and descriptions must all be non-empty strings."
                )
            if unit_id in cleaned:
                raise ValueError(
                    f"`resource_units` contains duplicate unit ID {unit_id!r} after trimming whitespace."
                )
            cleaned[unit_id] = description
        return cleaned

    def update_resource_units(self, units: Mapping[str, str]) -> None:
        """Persist dynamically registered `resource_units`, grow authorized workers, and wake `Experimenter` + `Explorer` pools."""
        cleaned = self.normalize_resource_units(units)
        self.resource_units = cleaned
        rev = self.workflow.task.current_task
        self.workflow.checkpoint.experiment_resource_units = dict(cleaned)
        self.workflow.checkpoint.experiment_resource_units_revision = (
            rev.revision_number if rev is not None else 1
        )
        self.deferred_until_queue_change.clear()
        self.workflow.ensure_worker_pool_capacity()
        self.notify_queue()
        self.workflow.explorers.wake_all()
        self.workflow.save_checkpoint()

    def ensure_worker_capacity(self, max_workers: int) -> None:
        """Spawn any missing `run_experimenter_worker` coroutines up to `max_workers` when the pool is running."""
        workspace_id = self.workflow.active_pool_workspace_id
        if workspace_id is None or self.workflow.should_stop_execution():
            return
        for worker_idx in range(max(0, int(max_workers))):
            existing = self._worker_tasks.get(worker_idx)
            if existing is None or existing.done():
                self._worker_tasks[worker_idx] = self.workflow.spawn_pool_worker_task(
                    self.run_experimenter_worker(worker_idx, workspace_id)
                )

    def clear_worker_tasks(self) -> None:
        """Clear tracked `run_experimenter_worker` handles when `run_workflow` tears down."""
        self._worker_tasks.clear()
        self._live_worker_agents.clear()
        self._pending_handoff_by_worker.clear()
        self._preferred_worker_settings.clear()
        self._workers_in_run_step.clear()

    def mark_proactive_infra_dirty(self) -> None:
        """Re-allow idle `proactive_frontier_infra` iteration after new messages, steers, or revisions."""
        if self.proactive_infra_ready or self.workflow.checkpoint.proactive_infra_ready:
            self.proactive_infra_ready = False
            self.workflow.checkpoint.proactive_infra_ready = False
        self.proactive_infra_turns_on_frontier = 0
        self.notify_queue()

    def restore_from_checkpoint(self) -> None:
        """Reconstruct `fifo_queue`, `active_leases`, `resource_units`, and `runbook_ready` on resume."""
        self.runbook_ready = self.workflow.runbook_path.is_file()
        self.reference_adoption_resolved = self.workflow.has_baseline_item()
        self.last_infra_frontier_id = self.workflow.checkpoint.last_infra_frontier_id
        self.proactive_infra_ready = bool(
            self.last_infra_frontier_id and self.workflow.checkpoint.proactive_infra_ready
        )
        self.saved_agent_names = list(self.workflow.checkpoint.experimenter_pool_agents)
        self.sync_units_from_revision()
        for eid, saved in self.workflow.checkpoint.interrupted_runs.items():
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(eid)
                if item.status == "experimenting" or saved.interrupted:
                    restored_epoch = (
                        float(saved.started_at_epoch)
                        if saved.started_at_epoch is not None and saved.started_at_epoch > 0.0
                        else None
                    )
                    restored_mono = (
                        time.monotonic() - max(0.0, time.time() - restored_epoch)
                        if restored_epoch is not None
                        else None
                    )
                    self.queued_modes[eid] = saved.evaluation_mode or "full"
                    self.active_leases[eid] = ActiveExperimentLease(
                        item_id=eid,
                        owner=saved.owner or "",
                        units=tuple(saved.units),
                        unit_descriptions={
                            uid: (
                                saved.unit_descriptions[uid]
                                if uid in saved.unit_descriptions
                                else self.resource_units[uid]
                            )
                            for uid in saved.units
                            if uid in saved.unit_descriptions or uid in self.resource_units
                        },
                        evaluation_mode=self.queued_modes[eid],
                        pid=saved.pid,
                        note=saved.note,
                        cleanup_command=saved.cleanup_command,
                        interrupted=bool(saved.interrupted),
                        last_cleanup_status=saved.last_cleanup_status,
                        due_at_monotonic=0.0,
                        started_at_monotonic=restored_mono,
                        started_at_epoch=restored_epoch,
                        experiment_commands=tuple(saved.experiment_commands),
                        estimated_seconds=saved.estimated_seconds,
                        shared_pipeline=bool(saved.shared_pipeline),
                    )
        now_epoch = time.time()
        if self.active_leases:
            self.last_hardware_busy_epoch = now_epoch
        # The pool owns eligibility. Older checkpoints and newly queued rows may lack a mode.
        pending = {
            item.exploration_id: item.status
            for item in self.workflow.exploration_pool.list()
            if item.exploration_id
            and item.status in ("queued_for_experiment", "experimenting")
            and item.exploration_id not in self.active_leases
        }
        saved_modes = dict(self.workflow.checkpoint.queued_experiments)
        for eid in pending:
            saved_modes.setdefault(eid, "full")
        for eid, mode in saved_modes.items():
            if eid not in pending or eid in self.fifo_queue:
                continue
            orphaned = pending[eid] == "experimenting"
            if orphaned:
                self.workflow.exploration_pool.update(eid, status="queued_for_experiment")
            self.queued_modes[eid] = mode
            self.queued_since_epoch.setdefault(eid, now_epoch)
            if eid == BASELINE_ID or orphaned:
                self.fifo_queue.appendleft(eid)
            else:
                self.fifo_queue.append(eid)

    @staticmethod
    def _configured_units_for_revision(revision: TaskRevision | None) -> dict[str, str]:
        """Normalize `experiment_resources.units` declared on `revision`."""
        if revision is None:
            return {"default": "Shared execution slot"}
        configured = dict(revision.task_submission.constraints.resources.experiment_resources.units)
        cleaned = {str(k).strip(): str(v).strip() for k, v in configured.items() if str(k).strip()}
        return cleaned or {"default": "Shared execution slot"}

    def notify_queue(self) -> None:
        """Wake sleeping `Experimenter` workers immediately when queue, unit, or inbox state changes."""
        prior = self.queue_wake
        self.queue_wake = asyncio.Event()
        prior.set()

    def _should_preempt_proactive_infra(self, infra_agent: ExperimenterAgent) -> bool:
        """Return `True` only when idle peer workers and spare free units cannot absorb queued candidates."""
        max_exp = self.workflow.authorized_experimenter_slots()
        total_units = max(1, len(self.resource_units))
        desired_workers = min(max(0, max_exp), total_units)
        leased_peer_owners = {
            lease.owner
            for lease in self.active_leases.values()
            if lease.owner and lease.owner != infra_agent.agent_name
        }
        idle_peer_workers = max(0, desired_workers - len(leased_peer_owners) - 1)
        if idle_peer_workers <= 0:
            return True

        non_deferred_units: list[int] = []
        seen: set[str] = set()
        for qid in list(self.fifo_queue):
            if qid in seen or qid in self.deferred_until_queue_change:
                continue
            seen.add(qid)
            with suppress(FileNotFoundError):
                q_item = self.workflow.exploration_pool.get(qid)
                if q_item.status == "queued_for_experiment":
                    non_deferred_units.append(
                        max(1, min(int(q_item.required_units or 1), total_units))
                    )
        if not non_deferred_units:
            return False
        spare_free_units = max(0, len(self.free_units()) - 1)
        return (
            len(non_deferred_units) > idle_peer_workers
            or sum(non_deferred_units) > spare_free_units
        )

    def enqueue_experiment(
        self,
        exploration_id: str,
        *,
        evaluation_mode: EvaluationMode = "full",
    ) -> None:
        """Add `exploration_id` to the measurement queue (`#0` and `screen` probes prioritized)."""
        eid = exploration_id.strip()
        self.deferred_until_queue_change.discard(eid)
        self.queued_modes[eid] = evaluation_mode
        self.queued_since_epoch.setdefault(eid, time.time())
        event = self.item_events.setdefault(eid, asyncio.Event())
        event.clear()
        if eid not in self.fifo_queue and eid not in self.active_leases:
            if eid == BASELINE_ID:
                self.fifo_queue.appendleft(eid)
            else:
                self.fifo_queue.append(eid)
        self.workflow.publish_agent_states()
        self.notify_queue()
        infra_agent = self._proactive_infra_agent
        if (
            infra_agent is not None
            and not self._proactive_infra_preempted
            and not self.workflow.should_stop_execution()
            and self._should_preempt_proactive_infra(infra_agent)
        ):
            self._proactive_infra_preempted = True
            with suppress(RuntimeError):
                asyncio.get_running_loop()
                self.workflow.subflow_tasks.create_task(
                    self._preempt_proactive_infra_for_queued_candidate(infra_agent, eid)
                )

    async def _preempt_proactive_infra_for_queued_candidate(
        self,
        agent: ExperimenterAgent,
        exploration_id: str,
    ) -> None:
        """Steer an in-flight `proactive_frontier_infra` turn to release locks and evaluate `exploration_id`."""
        await agent.preempt_and_steer(
            f"Formal experiment candidate `#{exploration_id}` just entered the measurement queue. "
            f"Wrap up your current atomic `shared/` write immediately, release any temporary "
            f"hardware lock or diagnostic probe, update `{self.workflow.runbook_path}`, and call "
            "`complete_environment_study` right away so candidate evaluation starts without delay.",
            sender="workflow",
        )

    async def wait_until_measured(self, exploration_id: str) -> None:
        """Sleep at 0 LLM tokens until `exploration_id` leaves `queued_for_experiment`/`experimenting`."""
        eid = exploration_id.strip()
        while not self.workflow.should_stop_execution():
            item = self.workflow.exploration_pool.get(eid)
            if item.status not in ("queued_for_experiment", "experimenting"):
                return
            event = self.item_events.setdefault(eid, asyncio.Event())
            await self.workflow.wait_for_first_signal(
                event.wait(),
                self.workflow.stop_requested.wait(),
                self.workflow.task.wait_for_stop(),
            )
            event.clear()

    def claim_units(
        self,
        exploration_id: str,
        *,
        owner: str,
        resource_ids: list[str] | None,
        note: str = "",
        experimenter_model: str | None = None,
    ) -> ActiveExperimentLease:
        """Atomically lease free or same-owner co-leased hardware units onto `exploration_id` for `owner`."""
        eid = exploration_id.strip()
        requested: list[str] = []
        if resource_ids:
            requested = [str(u).strip() for u in resource_ids]
            if any(not u for u in requested) or len(set(requested)) != len(requested):
                raise ValueError("Explicit `resource_ids` must be non-empty and distinct.")

        available = self.free_units()
        other_owner_units = {
            u
            for other_eid, other_lease in self.active_leases.items()
            if other_eid != eid and other_lease.owner != owner
            for u in other_lease.units
        }
        dirty_interrupted_units = {
            u
            for other_eid, other_lease in self.active_leases.items()
            if other_eid != eid and other_lease.interrupted
            for u in other_lease.units
        }
        same_owner_units = [
            u
            for u in self.resource_units
            if u not in available
            and u not in other_owner_units
            and u not in dirty_interrupted_units
        ]
        if existing := self.active_leases.get(eid):
            if existing.owner != owner:
                raise ValueError(f"Item `#{eid}` is already leased by `{existing.owner}`.")
            if not requested or tuple(requested) == existing.units:
                return existing
            unknown = [
                u for u in requested if u not in self.resource_units and u not in existing.units
            ]
            if unknown:
                raise ValueError(
                    f"Unknown resource unit ID(s) {unknown} "
                    f"(configured units: {list(self.resource_units)})."
                )
            extra_units = [u for u in requested if u not in existing.units]
            busy_other = [u for u in extra_units if u in other_owner_units]
            if busy_other:
                raise ValueError(
                    f"Requested unit(s) {busy_other} are leased by another Experimenter "
                    f"(free: {available}, held by `{owner}`: {same_owner_units})."
                )
            dirty = [u for u in extra_units if u in dirty_interrupted_units]
            if dirty:
                raise ValueError(
                    f"Requested unit(s) {dirty} have an interrupted lease awaiting cleanup "
                    "verification; call `release_interrupted_lease` first."
                )
            if extra_units:
                existing.units = (*existing.units, *extra_units)
                for uid in extra_units:
                    existing.unit_descriptions[uid] = self.resource_units[uid]
                for other_eid, other_lease in self.active_leases.items():
                    if other_eid != eid and (set(other_lease.units) & set(existing.units)):
                        other_lease.shared_pipeline = True
                        existing.shared_pipeline = True
                self.workflow.publish_agent_states()
            return existing

        item = self.workflow.exploration_pool.get(eid)
        if item.status not in ("queued_for_experiment", "experimenting"):
            raise ValueError(f"Item `#{eid}` is `{item.status}`, not `queued_for_experiment`.")

        needed = max(1, min(int(item.required_units or 1), len(self.resource_units)))
        if requested:
            unknown = [u for u in requested if u not in self.resource_units]
            if unknown:
                raise ValueError(
                    f"Unknown resource unit ID(s) {unknown} "
                    f"(configured units: {list(self.resource_units)})."
                )
            busy_other = [u for u in requested if u in other_owner_units]
            if busy_other:
                raise ValueError(
                    f"Requested unit(s) {busy_other} are currently leased by another Experimenter "
                    f"(free: {available}, held by `{owner}`: {same_owner_units})."
                )
            dirty = [u for u in requested if u in dirty_interrupted_units]
            if dirty:
                raise ValueError(
                    f"Requested unit(s) {dirty} have an interrupted lease awaiting cleanup "
                    "verification; call `release_interrupted_lease` first."
                )
            chosen_units = tuple(requested)
        else:
            if len(same_owner_units) >= needed:
                chosen_units = tuple(same_owner_units[:needed])
            elif not same_owner_units and len(available) >= needed:
                chosen_units = tuple(available[:needed])
            elif len(same_owner_units) + len(available) >= needed:
                combined = [
                    *same_owner_units,
                    *(u for u in available if u not in same_owner_units),
                ]
                chosen_units = tuple(combined[:needed])
            else:
                raise ValueError(
                    f"Need {needed} unit(s) for `#{eid}`, only {len(available)} free and "
                    f"{len(same_owner_units)} co-leasable on `{owner}`."
                )

        if eid in self.fifo_queue:
            self.fifo_queue.remove(eid)
        self.queued_since_epoch.pop(eid, None)
        self.deferred_until_queue_change.discard(eid)
        mode = self.queued_modes.get(eid, "full")
        now_mono = time.monotonic()
        now_epoch = time.time()
        self.last_hardware_busy_epoch = now_epoch
        is_co_leased = False
        for other_lease in self.active_leases.values():
            if set(other_lease.units) & set(chosen_units):
                other_lease.shared_pipeline = True
                is_co_leased = True
        lease = ActiveExperimentLease(
            item_id=eid,
            owner=owner,
            units=chosen_units,
            unit_descriptions={uid: self.resource_units[uid] for uid in chosen_units},
            evaluation_mode=mode,
            note=note,
            due_at_monotonic=now_mono + 15.0,
            started_at_monotonic=now_mono,
            started_at_epoch=now_epoch,
            shared_pipeline=is_co_leased,
        )
        self.active_leases[eid] = lease
        self.workflow.exploration_pool.update(
            eid,
            status="experimenting",
            experimenter_name=owner,
            experimenter_model=experimenter_model,
        )
        self.workflow.publish_agent_states()
        return lease

    def finish_hardware_run_and_release_units(
        self,
        exploration_id: str,
        *,
        owner: str,
    ) -> list[str]:
        """Free `exploration_id`'s leased hardware units immediately after benchmark exit while preserving measured runtime for `submit_experiment_report`."""
        eid = exploration_id.strip()
        lease = self.active_leases.get(eid)
        if lease is None:
            if eid in self._completed_unreported_runs:
                return []
            raise ValueError(f"Item `#{eid}` does not hold an active hardware lease.")
        if lease.owner and lease.owner != owner:
            raise ValueError(f"Item `#{eid}` is leased by `{lease.owner}`, not `{owner}`.")
        sibling_pids = {
            other.pid
            for other_eid, other in self.active_leases.items()
            if other_eid != eid and other.pid is not None
        }
        if lease.pid is not None and lease.pid not in sibling_pids and is_pid_alive(lease.pid):
            raise ValueError(
                f"Tracked detached PID {lease.pid} on `#{eid}` is still alive; wait for benchmark "
                "completion (or terminate leftover child processes) before releasing hardware units."
            )
        still_leased = {
            u
            for other_eid, other in self.active_leases.items()
            if other_eid != eid
            for u in other.units
        }
        freed_units = [u for u in lease.units if u not in still_leased]
        duration_seconds = lease.measured_duration_seconds()
        unit_count = max(1, len(lease.units))
        self._completed_unreported_runs[eid] = (
            owner,
            duration_seconds,
            unit_count,
            lease.shared_pipeline,
        )
        self.active_leases.pop(eid, None)
        self.last_hardware_busy_epoch = time.time()
        self.deferred_until_queue_change.clear()
        self.workflow.publish_agent_states()
        self.notify_queue()
        return freed_units

    def _requeue_unreported_runs_for_owner(self, owner: str) -> None:
        """Re-queue any run whose units were released mid-turn if the turn exited before `submit_experiment_report`."""
        requeued_any = False
        for eid, (run_owner, _, _, _) in list(self._completed_unreported_runs.items()):
            if run_owner and run_owner != owner:
                continue
            self._completed_unreported_runs.pop(eid, None)
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(eid)
                if item.status == "experimenting" and eid not in self.active_leases:
                    self.workflow.exploration_pool.update(eid, status="queued_for_experiment")
                    self.queued_since_epoch.setdefault(eid, time.time())
                    if eid not in self.fifo_queue:
                        self.fifo_queue.appendleft(eid)
                    requeued_any = True
        if requeued_any:
            self.workflow.publish_agent_states()
            self.notify_queue()

    def release_item_lease(
        self,
        exploration_id: str,
        *,
        requeue: bool = False,
        deferred: bool = False,
    ) -> None:
        """Release any hardware units held by `exploration_id`."""
        eid = exploration_id.strip()
        had_lease = self.active_leases.pop(eid, None) is not None
        if had_lease:
            self.last_hardware_busy_epoch = time.time()
            self.deferred_until_queue_change.clear()
        if deferred:
            self.deferred_until_queue_change.add(eid)
        if requeue:
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(eid)
                if item.status == "experimenting":
                    self.workflow.exploration_pool.update(eid, status="queued_for_experiment")
                self.queued_since_epoch.setdefault(eid, time.time())
                if eid not in self.fifo_queue:
                    self.fifo_queue.append(eid)
        self.workflow.publish_agent_states()
        self.notify_queue()

    def return_queued_item(
        self,
        exploration_id: str,
        *,
        reason: str,
        retire: bool = False,
    ) -> None:
        """Return a queued/active item back to `exploring` (or `retired`) and wake its Explorer."""
        eid = exploration_id.strip()
        if self.active_leases.pop(eid, None) is not None:
            self.last_hardware_busy_epoch = time.time()
        self._completed_unreported_runs.pop(eid, None)
        if eid in self.fifo_queue:
            self.fifo_queue.remove(eid)
        self.queued_modes.pop(eid, None)
        self.queued_since_epoch.pop(eid, None)
        self.deferred_until_queue_change.clear()
        if retire:
            self.workflow.exploration_pool.update(
                eid,
                status="retired",
                branch_stop_reason=reason,
            )
        else:
            self.workflow.exploration_pool.update(
                eid,
                status="exploring",
                experiment_summary=f"Bounced before measurement: {reason}",
            )
        if ev := self.item_events.get(eid):
            ev.set()
        self.workflow.publish_agent_states()
        self.notify_queue()

    def publish_report_from_disk(
        self,
        exploration_id: str,
        *,
        experimenter_name: str,
        experimenter_model: str | None,
        verified_workspace_fingerprint: str | None = None,
        settled_at_monotonic: float | None = None,
        settled_at_epoch: float | None = None,
        fallback_started_monotonic: float | None = None,
    ) -> ExperimentReportSubmission:
        """Validate `<item_dir>/experiment_report.json` (plus optional `.md`), update `ExplorationPool`, and free lease."""
        eid = exploration_id.strip()
        item = self.workflow.exploration_pool.get(eid)
        item_dir = self.workflow.exploration_pool.item_directory(eid, item.name)
        report_json = item_dir / EXPERIMENT_REPORT_FILENAME
        report_md = item_dir / EXPERIMENT_REPORT_MARKDOWN_FILENAME
        if not report_json.is_file():
            raise ValueError(f"Write `{report_json}` before calling `submit_experiment_report`.")

        raw_payload = json.loads(report_json.read_text(encoding="utf-8"))
        submission = ExperimentReportSubmission.model_validate(raw_payload)
        if submission.exploration_id.strip() != eid:
            raise ValueError(
                f"`experiment_report.json` exploration_id {submission.exploration_id!r} mismatches {eid!r}."
            )
        report = submission.report_for(eid, report_markdown_path=report_md)
        ancestors_map = compute_ancestors_map(self.workflow.exploration_pool.list())
        local_roots = [item_dir, self.workflow.session_directory]
        if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
            local_roots.append(Path(item.code_workspace_path).resolve())
        report.validate_measurements(
            ancestor_ids=ancestors_map.get(eid, frozenset()),
            local_roots=tuple(local_roots),
            relative_base=item_dir,
        )
        self.workflow.validate_experiment_report(item, report)

        if verified_workspace_fingerprint is not None:
            verified_fp: str | None = verified_workspace_fingerprint
        elif item.code_workspace_path and Path(item.code_workspace_path).is_dir():
            verified_fp = compute_workspace_fingerprint(Path(item.code_workspace_path))
        else:
            verified_fp = item.submitted_workspace_fingerprint

        end_mono = time.monotonic() if settled_at_monotonic is None else settled_at_monotonic
        end_epoch = time.time() if settled_at_epoch is None else settled_at_epoch
        lease = self.active_leases.pop(eid, None)
        if lease is not None:
            self.last_hardware_busy_epoch = end_epoch
        if eid in self.fifo_queue:
            self.fifo_queue.remove(eid)
        self.queued_modes.pop(eid, None)
        self.queued_since_epoch.pop(eid, None)
        self.deferred_until_queue_change.clear()

        resolved_commands = (
            list(submission.experiment_commands)
            or (
                list(lease.experiment_commands)
                if lease is not None and lease.experiment_commands
                else []
            )
            or list(item.experiment_commands)
        )
        resolved_estimate = (
            submission.estimated_seconds
            if submission.estimated_seconds is not None
            else (
                lease.estimated_seconds
                if lease is not None and lease.estimated_seconds is not None
                else item.estimated_seconds
            )
        )
        duration_seconds: int | None = None
        leased_unit_count = max(1, int(item.required_units or 1))
        pre_released = self._completed_unreported_runs.pop(eid, None)
        reported_eval_span = (
            float(submission.startup_load_seconds) + float(submission.active_eval_seconds)
            if (
                submission.startup_load_seconds is not None
                and submission.active_eval_seconds is not None
            )
            else 0.0
        )
        is_shared_pipeline = bool(
            (lease is not None and lease.shared_pipeline)
            or (pre_released is not None and pre_released[3])
        )
        if lease is not None:
            duration_seconds = lease.measured_duration_seconds(
                now_monotonic=end_mono,
                now_epoch=end_epoch,
            )
            if lease.units:
                leased_unit_count = max(1, len(lease.units))
        elif pre_released is not None:
            _, duration_seconds, leased_unit_count, _ = pre_released
            self.last_hardware_busy_epoch = end_epoch
        elif fallback_started_monotonic is not None:
            raw_span = max(0.0, end_mono - fallback_started_monotonic)
            duration_seconds = max(1, round(raw_span)) if raw_span > 0.0 else 0
            leased_unit_count = max(
                1,
                min(int(item.required_units or 1), max(1, len(self.resource_units))),
            )
        if is_shared_pipeline and reported_eval_span > 0.0:
            duration_seconds = max(1, round(reported_eval_span))

        pool_updates: dict[str, object] = {
            "status": "exploring",
            "experiment_result": report.text,
            "experiment_summary": submission.experiment_summary,
            "measurements": list(submission.measurements),
            "experiment_commands": resolved_commands,
            "estimated_seconds": resolved_estimate,
            "execution_mode": submission.execution_mode,
            "startup_load_seconds": submission.startup_load_seconds,
            "active_eval_seconds": submission.active_eval_seconds,
            "profile_paths": list(submission.profile_paths),
            "experimenter_name": experimenter_name,
            "experimenter_model": experimenter_model,
            "verified_workspace_fingerprint": verified_fp,
        }
        if duration_seconds is not None:
            pool_updates["experiment_duration_seconds"] = duration_seconds
            pool_updates["experiment_unit_seconds"] = duration_seconds * leased_unit_count

        self.workflow.exploration_pool.update(
            eid,
            pool_updates,
            parent_entries=report.parent_record_entries(),
        )
        if eid == BASELINE_ID and any(
            m.status != "failed" and m.value is not None for m in submission.measurements
        ):
            self.workflow.record_baseline_measured_profile_digest()
        if ev := self.item_events.get(eid):
            ev.set()
        self.workflow.publish_agent_states()
        self.notify_queue()
        return submission

    async def publish_report_from_disk_async(
        self,
        exploration_id: str,
        *,
        experimenter_name: str,
        experimenter_model: str | None,
        fallback_started_monotonic: float | None = None,
    ) -> ExperimentReportSubmission:
        """Compute workspace fingerprint off the event loop before committing `publish_report_from_disk`."""
        settled_mono = time.monotonic()
        settled_epoch = time.time()
        eid = exploration_id.strip()
        item = self.workflow.exploration_pool.get(eid)
        verified_fp = (
            await asyncio.to_thread(compute_workspace_fingerprint, Path(item.code_workspace_path))
            if item.code_workspace_path and Path(item.code_workspace_path).is_dir()
            else item.submitted_workspace_fingerprint
        )
        return self.publish_report_from_disk(
            eid,
            experimenter_name=experimenter_name,
            experimenter_model=experimenter_model,
            verified_workspace_fingerprint=verified_fp,
            settled_at_monotonic=settled_mono,
            settled_at_epoch=settled_epoch,
            fallback_started_monotonic=fallback_started_monotonic,
        )

    def record_baseline_reference_measurements(
        self,
        measurements: Sequence[ExperimentMetricResult],
        *,
        summary: str = "",
        experiment_commands: Sequence[str] = (),
        experimenter_name: str,
        experimenter_model: str | None = None,
    ) -> tuple[int, list[str]]:
        """Append or update `status='reference'` fast-screen baselines on `#0` without altering `#0.status` or `valid` metrics."""
        if not self.workflow.has_baseline_item():
            raise ValueError(
                "Baseline `#0` is not registered yet; wait until `#0` exists before recording reference baselines."
            )
        if not measurements:
            raise ValueError(
                "Pass at least one `status='reference'` measurement for baseline `#0`."
            )
        incoming = list(measurements)
        for row in incoming:
            if row.status != "reference" or row.value is None:
                raise ValueError(
                    f"Every measurement in `record_baseline_reference_measurements` must have "
                    f"`status='reference'` and a finite numeric `value` (got condition={row.condition!r}, "
                    f"metric={row.metric!r}, status={row.status!r}, value={row.value!r})."
                )

        item = self.workflow.exploration_pool.get(BASELINE_ID)
        item_dir = self.workflow.exploration_pool.item_directory(BASELINE_ID, item.name)
        local_roots = [item_dir, self.workflow.session_directory]
        if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
            local_roots.append(Path(item.code_workspace_path).resolve())

        clean_commands = [cmd.strip() for cmd in experiment_commands if str(cmd).strip()]
        validation_report = ExperimentReport(
            text=summary.strip() or "Baseline #0 reference calibration",
            summary=summary.strip() or None,
            resources_released=True,
            measurements=incoming,
            experiment_commands=clean_commands,
        )
        validation_report.validate_measurements(
            ancestor_ids=frozenset(),
            local_roots=tuple(local_roots),
            relative_base=item_dir,
        )

        valid_conditions = {m.condition for m in item.measurements if m.status == "valid"}
        merged = list(item.measurements)
        index_by_pair = {(m.condition, m.metric): idx for idx, m in enumerate(merged)}
        touched_conditions: list[str] = []
        for row in incoming:
            pair = (row.condition, row.metric)
            if pair in index_by_pair and merged[index_by_pair[pair]].status == "valid":
                raise ValueError(
                    f"Baseline `#0` already has a canonical `status='valid'` measurement for "
                    f"`{row.condition} / {row.metric}`; `record_baseline_reference_measurements` "
                    "never overwrites `valid` baselines."
                )
            if row.condition in valid_conditions and item.status not in ("mature", "retired"):
                raise ValueError(
                    f"Condition {row.condition!r} carries pending `status='valid'` measurements on "
                    "unsettled `#0`; promote `#0` first or use a distinct `<condition>_screen` name."
                )
            if pair in index_by_pair:
                merged[index_by_pair[pair]] = row
            else:
                index_by_pair[pair] = len(merged)
                merged.append(row)
            if row.condition not in touched_conditions:
                touched_conditions.append(row.condition)

        merged_commands = list(item.experiment_commands)
        for cmd in clean_commands:
            if cmd not in merged_commands:
                merged_commands.append(cmd)

        updates: dict[str, object] = {
            "measurements": merged,
            "experiment_commands": merged_commands,
        }
        if item.measured_at_seconds is not None:
            updates["measured_at_seconds"] = item.measured_at_seconds
        if not item.experimenter_name:
            updates["experimenter_name"] = experimenter_name
            updates["experimenter_model"] = experimenter_model
        if not item.experiment_summary and summary.strip():
            updates["experiment_summary"] = " ".join(summary.split())

        note_lines = [
            f"### Reference Baseline Calibration ({', '.join(f'`{c}`' for c in touched_conditions)})"
        ]
        if summary.strip():
            note_lines.append(summary.strip())
        for row in incoming:
            note_lines.append(
                f"- `{row.condition} / {row.metric}`: {row.value} {row.unit} "
                f"({row.direction} is better; `reference`) — `{row.evidence}`"
            )
        self.workflow.exploration_pool.update(
            BASELINE_ID,
            updates,
            record_entry="\n".join(note_lines),
        )

        report_json = item_dir / EXPERIMENT_REPORT_FILENAME
        if report_json.is_file():
            with suppress(OSError, ValueError):
                payload = json.loads(report_json.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    payload["measurements"] = [m.model_dump(mode="json") for m in merged]
                    if merged_commands:
                        payload["experiment_commands"] = merged_commands
                    write_private_text(report_json, json.dumps(payload, indent=2) + "\n")

        self.workflow.request_report_refresh()
        self.workflow.save_checkpoint()
        return len(incoming), touched_conditions

    async def wait_for_due_leases(
        self,
        owned_ids: list[str],
        *,
        agent: ExperimenterAgent | None = None,
    ) -> None:
        """Sleep at 0 LLM tokens until a tracked lease is due/exited, quota retires `agent`, or free units can run queued items."""
        while not self.workflow.should_stop_execution():
            wake_signal = self.queue_wake
            now = time.monotonic()
            live_leases = [
                self.active_leases[eid] for eid in owned_ids if eid in self.active_leases
            ]
            if not live_leases:
                return
            if any(self.is_lease_due(lease.item_id, now=now) for lease in live_leases):
                return
            if agent is not None and (
                agent.state in (AgentState.RETIRED, AgentState.FAILED)
                or self.workflow.agent_scheduler.is_agent_over_quota(agent)
            ):
                return
            if self.has_claimable_queued_experiment():
                return

            earliest_due = min(
                (
                    lease.due_at_monotonic
                    if lease.due_at_monotonic > 0.0
                    else (now + max(1.0, lease.check_after_seconds))
                )
                for lease in live_leases
            )
            remaining = earliest_due - now
            if remaining <= 0:
                return
            sleep_window = min(0.5, remaining)
            with suppress(TimeoutError):
                await asyncio.wait_for(
                    self.workflow.wait_for_first_signal(
                        wake_signal.wait(),
                        self.workflow.stop_requested.wait(),
                        self.workflow.task.wait_for_stop(),
                    ),
                    timeout=sleep_window,
                )

    def _build_lease_handoff_briefing(self, prior_agent: ExperimenterAgent) -> Turn1Briefing:
        """Build a `Turn1Briefing` preserving in-flight background hardware leases across backend hot-switch."""
        facts = [
            VerifiedFact(
                source=str(self.workflow.runbook_path),
                fact=line.lstrip("- ").strip(),
            )
            for line in prior_agent.handoff_state_lines()
            if line.strip()
        ]
        return Turn1Briefing(
            kind="boundary",
            clarified_stage_goal=(
                "Continue monitoring and settling preserved in-flight hardware leases and queued "
                "experiments on the newly configured Experimenter backend without disturbing live "
                "background processes."
            ),
            verified_code_and_env_facts=tuple(facts),
        )

    async def _retire_worker_agent_if_over_quota(
        self,
        worker_index: int,
        agent: ExperimenterAgent,
        *,
        preserve_seat: bool = True,
    ) -> tuple[bool, str | None, str | None]:
        """Retire idle over-quota `agent` while keeping its running `active_leases` untouched."""
        has_owned = any(lease.owner == agent.agent_name for lease in self.active_leases.values())
        briefing = self._build_lease_handoff_briefing(agent) if has_owned else None
        prior_full = agent.get_full_name()
        prior_short = agent.agent_name
        if not await agent.retire_if_over_quota():
            return False, None, None
        if self._live_worker_agents.get(worker_index) is agent:
            self._live_worker_agents.pop(worker_index, None)
        if (
            worker_index < len(self.saved_agent_names)
            and self.saved_agent_names[worker_index] == prior_short
        ):
            self.saved_agent_names[worker_index] = (
                agent.workgroup.allocate_successor_member_name(prior_short) if preserve_seat else ""
            )
        for lease in self.active_leases.values():
            if lease.owner == prior_short:
                lease.owner = ""
        handoff_member: str | None = None
        if briefing is not None:
            write_pending_turn1_briefing(
                self.workflow.workflow_runtime_directory,
                prior_full,
                kind="boundary",
                reason=f"Live backend/model switch from {prior_full}",
                role=agent.role_name,
                slot_reserved=True,
                briefing=briefing,
            )
            handoff_member = prior_full
            self._pending_handoff_by_worker[worker_index] = prior_full
        return True, prior_short, handoff_member

    async def _rotate_worker_agent_if_needed(
        self,
        worker_index: int,
        agent: ExperimenterAgent,
    ) -> ExperimenterAgent | None:
        """Retire a watermark-degraded `ExperimenterAgent` into `RETIRED` and advance its seat (`experimenter-N-2`)."""
        from forersi.workflow_runtimes.turn1_briefing import (
            check_boundary_rotation_due,
            retire_agent_onto_successor_seat,
        )

        reason = check_boundary_rotation_due(agent)
        if reason is None:
            return agent
        async with self._worker_lock(worker_index):
            if agent.state in (AgentState.RETIRED, AgentState.FAILED):
                return None
            prior_short = agent.agent_name
            cfg = agent.agent_runtime.agent_config
            prior_slot = self.workflow.agent_scheduler.active_agents.get(agent)
            prior_settings: ModelSettings = (
                prior_slot[1]
                if prior_slot is not None
                else (canonical_harness_name(cfg.harness), cfg.model, cfg.effort)
            )
            self._preferred_worker_settings[worker_index] = (
                prior_settings,
                (agent.specialty, cfg.skills, cfg.knowledge_bases),
            )
            has_owned = any(lease.owner == prior_short for lease in self.active_leases.values())
            briefing = self._build_lease_handoff_briefing(agent) if has_owned else None
            successor_name = await retire_agent_onto_successor_seat(
                agent,
                reason=reason,
                briefing=briefing,
            )
            if self._live_worker_agents.get(worker_index) is agent:
                self._live_worker_agents.pop(worker_index, None)
            if worker_index < len(self.saved_agent_names):
                self.saved_agent_names[worker_index] = successor_name
            else:
                while len(self.saved_agent_names) < worker_index:
                    self.saved_agent_names.append("")
                self.saved_agent_names.append(successor_name)
            for lease in self.active_leases.values():
                if lease.owner == prior_short:
                    lease.owner = successor_name
            self.workflow.save_checkpoint()
            self.workflow.publish_agent_states()
            return None

    async def ensure_worker_agent(
        self,
        worker_index: int,
        workspace_id: str,
        current: ExperimenterAgent | None,
        *,
        park_idle: bool = False,
    ) -> ExperimenterAgent:
        """Return a live quota-eligible `ExperimenterAgent` for `worker_index`, preserving active leases.

        Serialized per-worker via `self._worker_lock(worker_index)` so a worker awaiting
        `agent_scheduler.create_agent()` after a downward quota revision never blocks peer workers
        from retiring over-quota agents and freeing scheduler capacity.
        """
        async with self._worker_lock(worker_index):
            group = self.workflow.workgroups.ensure(EXPERIMENTERS_WORKGROUP_NAME)
            await group.reactivate_members(self.workflow)
            active = self._live_worker_agents.get(worker_index, current)
            handoff_from: str | None = None
            if (
                active is not None
                and not active.agent_runtime.closed
                and active.state not in (AgentState.RETIRED, AgentState.FAILED)
            ):
                retired, _, handoff_from = await self._retire_worker_agent_if_over_quota(
                    worker_index,
                    active,
                )
                if not retired:
                    self._live_worker_agents[worker_index] = active
                    return active
            elif active is not None and self._live_worker_agents.get(worker_index) is active:
                self._live_worker_agents.pop(worker_index, None)
            pending_handoff = self._pending_handoff_by_worker.get(worker_index)
            if handoff_from is None:
                handoff_from = pending_handoff
            elif handoff_from:
                self._pending_handoff_by_worker[worker_index] = handoff_from
            saved_name = (
                self.saved_agent_names[worker_index]
                if (
                    worker_index < len(self.saved_agent_names)
                    and self.saved_agent_names[worker_index]
                )
                else None
            )
            max_exp = self.workflow.authorized_experimenter_slots()
            desired_workers = min(max_exp, max(1, len(self.resource_units))) if max_exp > 0 else 1
            has_pending_wait = bool(
                self.owned_lease_ids_for_worker(
                    worker_index,
                    None,
                    desired_workers=desired_workers,
                )
            ) or bool(self.fifo_queue and self.active_leases)
            initial_state = (
                AgentState.WAITING
                if has_pending_wait
                else (AgentState.SLEEPING if park_idle else None)
            )
            pref_entry = self._preferred_worker_settings.get(worker_index)
            created = await self.workflow.agent_scheduler.create_agent(
                agent_class=ExperimenterAgent,
                workgroup=group,
                workflow=self.workflow,
                workspace_id=workspace_id,
                is_entry_agent=False,
                initial_state=initial_state,
                saved_agent_name=saved_name,
                preferred_settings=pref_entry[0] if pref_entry is not None else None,
                preferred_profile=pref_entry[1] if pref_entry is not None else None,
            )
            self._live_worker_agents[worker_index] = created
            if worker_index < len(self.saved_agent_names):
                self.saved_agent_names[worker_index] = created.agent_name
            else:
                while len(self.saved_agent_names) < worker_index:
                    self.saved_agent_names.append("")
                self.saved_agent_names.append(created.agent_name)
            for adopted_eid in self.owned_lease_ids_for_worker(
                worker_index,
                created,
                desired_workers=desired_workers,
            ):
                if (adopted_lease := self.active_leases.get(adopted_eid)) is not None:
                    adopted_lease.owner = created.agent_name
            self._pending_handoff_by_worker.pop(worker_index, None)
            if handoff_from:
                rebind_pending_turn1_briefing(
                    self.workflow.workflow_runtime_directory,
                    handoff_from,
                    created.get_full_name(),
                )
            self.workflow.save_checkpoint()
            self.workflow.publish_agent_states()
            return created

    async def rotate_over_quota_idle_agents(self) -> None:
        """Retire all idle over-quota `Experimenter` workers first, then spawn eligible replacements.

        Two-pass ordering retires excess workers (`worker_index >= desired_workers`) before
        highest-index eligible workers so downward quota cuts release scheduler slots without
        needlessly cycling kept workers or blocking before excess workers retire.
        """
        max_exp = self.workflow.authorized_experimenter_slots()
        desired_workers = min(max_exp, max(1, len(self.resource_units))) if max_exp > 0 else 0
        workspace_id = self.workflow.active_pool_workspace_id
        workers_to_replace: list[int] = []
        retired_any = False

        # Pass 1: retire excess workers first, then highest-index eligible over-quota workers.
        ordered_workers = sorted(
            tuple(self._live_worker_agents.items()),
            key=lambda pair: (pair[0] < desired_workers, -pair[0]),
        )
        for w_idx, current_agent in ordered_workers:
            if current_agent.agent_runtime.closed or current_agent.state in (
                AgentState.RETIRED,
                AgentState.FAILED,
            ):
                self._live_worker_agents.pop(w_idx, None)
                continue
            if not self.workflow.agent_scheduler.is_agent_over_quota(current_agent):
                continue
            if (
                current_agent.foreground_turn_lock.locked()
                or current_agent.agent_runtime.turn_active
            ):
                continue
            async with self._worker_lock(w_idx):
                if self._live_worker_agents.get(w_idx) is not current_agent:
                    continue
                preserve_seat = w_idx < desired_workers
                retired, _, _ = await self._retire_worker_agent_if_over_quota(
                    w_idx,
                    current_agent,
                    preserve_seat=preserve_seat,
                )
                if retired:
                    retired_any = True
                    if workspace_id is not None and preserve_seat:
                        workers_to_replace.append(w_idx)
        if retired_any:
            while self.saved_agent_names and not self.saved_agent_names[-1]:
                self.saved_agent_names.pop()
            self.workflow.save_checkpoint()
            self.workflow.publish_agent_states()

        # Pass 2: spawn replacements only for eligible workers once all over-quota slots are freed.
        if workspace_id is not None:
            for w_idx in sorted(workers_to_replace):
                if not self.workflow.agent_scheduler.has_healthy_quota((ExperimenterAgent,)):
                    break
                try:
                    await self.ensure_worker_agent(
                        w_idx,
                        workspace_id,
                        None,
                        park_idle=True,
                    )
                except AgentQuotaExhaustedError as quota_err:
                    logger.warning(
                        "Deferred idle Experimenter replacement on worker #{} until quota recovers: {}",
                        w_idx,
                        quota_err,
                    )
                    break
        self.notify_queue()

    async def handle_experimenter_quota_failover(
        self,
        agent: ExperimenterAgent | None,
        error: AgentQuotaExhaustedError,
    ) -> None:
        """Fail over onto backup quota when available, or pause `agent` in place with its leases intact."""

        def handoff_leases_before_replace() -> None:
            if agent is None:
                return
            prior_full = agent.get_full_name()
            prior_short = agent.agent_name
            cfg = agent.agent_runtime.agent_config
            prior_slot = self.workflow.agent_scheduler.active_agents.get(agent)
            prior_settings: ModelSettings = (
                prior_slot[1]
                if prior_slot is not None
                else (canonical_harness_name(cfg.harness), cfg.model, cfg.effort)
            )
            has_owned = any(lease.owner == prior_short for lease in self.active_leases.values())
            briefing = self._build_lease_handoff_briefing(agent) if has_owned else None
            matched_worker_idx: int | None = None
            for w_idx, live in list(self._live_worker_agents.items()):
                if live is agent:
                    matched_worker_idx = w_idx
                    self._live_worker_agents.pop(w_idx, None)
                    if (
                        w_idx < len(self.saved_agent_names)
                        and self.saved_agent_names[w_idx] == prior_short
                    ):
                        self.saved_agent_names[w_idx] = (
                            agent.workgroup.allocate_successor_member_name(prior_short)
                        )
            target_w_idx = 0 if matched_worker_idx is None else matched_worker_idx
            self._preferred_worker_settings[target_w_idx] = (
                prior_settings,
                (agent.specialty, cfg.skills, cfg.knowledge_bases),
            )
            for lease in self.active_leases.values():
                if lease.owner == prior_short:
                    lease.owner = ""
            if briefing is not None:
                write_pending_turn1_briefing(
                    self.workflow.workflow_runtime_directory,
                    prior_full,
                    kind="boundary",
                    reason=f"Quota failover from {prior_full}: {error}",
                    role=agent.role_name,
                    slot_reserved=True,
                    briefing=briefing,
                )
                self._pending_handoff_by_worker[
                    0 if matched_worker_idx is None else matched_worker_idx
                ] = prior_full

        if not await self.workflow.resolve_quota_exhaustion(
            agent,
            error,
            required_roles=(ExperimenterAgent,),
            before_replace=handoff_leases_before_replace,
        ):
            raise error
        if agent is not None:
            self.notify_queue()
        return None

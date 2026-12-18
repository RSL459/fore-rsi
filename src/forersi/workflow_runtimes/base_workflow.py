# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Base workflow runtime and reusable cache layout shared by built-in and custom workflows."""

from __future__ import annotations

import asyncio
import json
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal, TypeVar

from loguru import logger

from forersi.agent_runtimes.usage import (
    MemberUsage,
    SessionUsageSummary,
    TokenUsage,
    build_session_usage_summary,
    collect_session_usage,
    collect_single_member_usage,
    latest_member_prompt_tokens,
    normalize_short_harness,
    read_saved_session_usage,
    save_session_usage,
)
from forersi.config import AgentConfig, ReasoningEffort, WorkflowConfig
from forersi.utils.paths import (
    prune_covered_directories,
    resolve_project_path,
    write_private_text,
)
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.shared_docs import SharedDocs, SharedVisibilityScope
from forersi.workflow_runtimes.workspace_provisioning import (
    prune_git_common_dir,
    prune_git_worktrees,
)

if TYPE_CHECKING:
    from forersi.agent_runtimes.tool_mcp import AgentTool, ToolMcpHost
    from forersi.workflow_runtimes.agent_scheduler import AgentScheduler
    from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem
    from forersi.workflow_runtimes.subworkflows import SubworkflowResult
    from forersi.workflow_runtimes.task import TaskSubmission
    from forersi.workflow_runtimes.workgroup import Workgroup, Workgroups

__all__ = [
    "AgentT",
    "BaseWorkflow",
    "ReferenceSession",
    "SharedCache",
]

AgentT = TypeVar("AgentT", bound="BaseAgent")


@dataclass(frozen=True)
class ReferenceSession:
    """Read-only prior session directory exposed to a new workflow run via `--reference`."""

    name: str
    directory: Path

    @property
    def report_path(self) -> Path | None:
        """Return `<directory>/report.md` when present, else `None`."""
        candidate = self.directory / "report.md"
        return candidate if candidate.is_file() else None

    @property
    def explorations_dir(self) -> Path | None:
        """Return `<directory>/explorations` when present, else `None`."""
        candidate = self.directory / "explorations"
        return candidate if candidate.is_dir() else None

    @property
    def workspaces_dir(self) -> Path | None:
        """Return `<directory>/workspaces` when present, else `None`."""
        candidate = self.directory / "workspaces"
        return candidate if candidate.is_dir() else None

    @property
    def knowledge_base_dir(self) -> Path | None:
        """Return `<directory>/knowledge_base` when present, else `None`."""
        candidate = self.directory / "knowledge_base"
        return candidate if candidate.is_dir() else None

    @property
    def shared_dir(self) -> Path | None:
        """Return `<directory>/shared` when present, else `None`."""
        candidate = self.directory / "shared"
        return candidate if candidate.is_dir() else None


@dataclass(frozen=True)
class SharedCache:
    """Cross-branch and cross-session reusable cache layout (`--cache-dir`).

    Owned by `BaseWorkflow.shared_cache` and preserved across `forersi delete` so source
    repositories, compiler/JIT artifacts, prepared virtual environments, and workflow-scoped
    caches are reused across branches and future sessions instead of duplicated per run.

    Directory namespaces (created lazily by their consumers):
        `<root>/repos/`              — shared base Git clones/mirrors backing candidate worktrees
        `<root>/build/`              — compiler, kernel, JIT, and package caches
        `<root>/envs/`               — reusable native virtual environments and toolchains
        `<root>/workflows/<name>/`   — isolated cross-session cache owned by workflow `<name>`
    """

    root: Path

    @property
    def repos_dir(self) -> Path:
        """Return `<cache-dir>/repos` for shared Git repositories and worktree bases."""
        return self.root / "repos"

    @property
    def build_dir(self) -> Path:
        """Return `<cache-dir>/build` for persistent compiler, JIT, and package caches."""
        return self.root / "build"

    @property
    def envs_dir(self) -> Path:
        """Return `<cache-dir>/envs` for reusable host virtual environments and tools."""
        return self.root / "envs"

    def workflow_dir(self, workflow_name: str) -> Path:
        """Return `<cache-dir>/workflows/<workflow_name>` for workflow-specific reusable assets."""
        slug = "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in workflow_name).strip(
            "-"
        )
        if not slug:
            raise ValueError(f"Invalid workflow cache namespace: {workflow_name!r}")
        return self.root / "workflows" / slug

    def prune_worktrees(self) -> None:
        """Prune stale Git worktree entries across cached repositories after session deletion."""
        if not self.repos_dir.is_dir():
            return
        for entry in self.repos_dir.iterdir():
            if not entry.is_dir():
                continue
            if (entry / ".git").exists():
                prune_git_worktrees(entry)
            elif (entry / "HEAD").is_file():
                prune_git_common_dir(entry)


class BaseWorkflow(ABC):
    """Lifecycle, storage, and scheduling base class for ForeRSI workflows.

    Subclasses declare `workflow_name` and `agent_roles`, then implement
    `run_workflow(workspace_id)` to create agents in workgroups and coordinate
    their turns. `WorkflowRunner` wraps `run()` with the local MCP HTTP server
    and persistent `runtime/workflow.json` state tracking.

    Storage layout exposed to every workflow:
        `self.session_directory`          — `<output-dir>/<session>/` (user-facing deliverables root)
        `self.runtime_directory`          — `<session>/runtime/` (host, harness, and task state)
        `self.workflow_runtime_directory` — `<session>/runtime/workflow/` (workflow checkpoints & drafts)
        `self.cache_directory`            — `<cache-dir>/` (cross-session reusable cache root)
        `self.shared_cache`               — typed `SharedCache` view over `self.cache_directory`

    Execution lifecycle:
        WorkflowRunner.run()
            --> enter subflow_tasks TaskGroup
                --> run_workflow(workspace_id)
                --> finally: close_workflow()
            --> await remaining subflow_tasks
            --> finally: close_members() on every registered Workgroup
            --> return WorkflowState.STOPPED or WorkflowState.COMPLETED
    """

    workflow_name: ClassVar[str]
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {}
    companion_role_names: ClassVar[frozenset[str]] = frozenset()
    workflow_package_dir: ClassVar[Path | None] = None
    prompts_dirs: ClassVar[tuple[Path, ...]] = ()
    knowledge_base_dirs: ClassVar[tuple[Path, ...]] = ()
    # Opening a saved session runs `run_workflow` in standby only when the workflow keeps its
    # team idle until `self.standby` clears; other workflows open the read-only viewer instead.
    supports_standby: ClassVar[bool] = False

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        """Initialize workflow settings, storage paths, MCP hosting, role scheduling, and workgroups."""
        self.config = config
        self.default_agent_config = AgentConfig(harness=config.harness_or_default)
        self.session_directory = session_directory.resolve()
        self.runtime_directory = self.session_directory / WorkflowConfig.RUNTIME_DIR_NAME
        self.workflow_runtime_directory = (
            self.runtime_directory / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        )
        self.cache_directory = (
            cache_directory.resolve()
            if cache_directory is not None
            else resolve_project_path(Path("./cache"))
        )
        self.shared_cache = SharedCache(self.cache_directory)
        self.shared_docs = SharedDocs(self.session_directory)
        self.shared_directory = self.shared_docs.directory.resolve()
        self.reference_sessions: tuple[ReferenceSession, ...] = ()
        from forersi.agent_runtimes.tool_mcp import ToolMcpHost
        from forersi.workflow_runtimes.agent_scheduler import AgentScheduler
        from forersi.workflow_runtimes.workgroup import Workgroups

        self.subflow_tasks = asyncio.TaskGroup()
        self.tool_mcp_host: ToolMcpHost = ToolMcpHost()
        self.agent_scheduler: AgentScheduler = AgentScheduler(
            role_classes=self.agent_roles,
            default_harness=self.default_agent_config.harness,
            companion_role_names=self.companion_role_names,
            default_elastic_slots=config.elastic_slots,
        )
        self.workgroups: Workgroups = Workgroups(self)
        self.resume = False
        self.standby = False
        self.prior_state: WorkflowState | None = None
        self.on_resumed: Callable[[], None] | None = None
        self.shutting_down = False
        self.storage_abandoned = False
        self.stop_reason: str | None = None
        self.node_usage_loaded = False
        self.by_node_usage: dict[str, TokenUsage] = {}
        self.member_usage_watermarks: dict[str, TokenUsage] = {}
        self.cached_member_usages: dict[tuple[str, str, str], MemberUsage] = {}
        self.cached_usage_summary: SessionUsageSummary | None = None
        self.pending_usage_summary: SessionUsageSummary | None = None
        self.pending_usage_handle: asyncio.TimerHandle | None = None
        self.last_usage_written_at: float = 0.0
        self.last_published_states_entry: tuple[tuple[int, int] | None, str] | None = None
        self.standby_started_at: float = time.monotonic()
        self.standby_last_client_check: float = 0.0
        self.standby_saw_terminal_server: bool = False
        self.standby_saw_attached_client: bool = False
        self.standby_unattached_since: float | None = None
        self.parent_usage_listener: Callable[[], None] | None = None
        self.parent_auth_listener: Callable[[str, bool], None] | None = None
        self.auth_required_harnesses: set[str] = set()
        self.auth_badge_sync_tasks: set[asyncio.Task[None]] = set()

    def bind_reference_sessions(self, reference_sessions: Sequence[ReferenceSession]) -> None:
        """Bind read-only prior sessions supplied via `--reference` onto this workflow."""
        self.reference_sessions = tuple(reference_sessions)

    def save_checkpoint(self) -> None:
        """Persist workflow-specific checkpoint state to disk (overridden by stateful subclasses)."""

    def extra_role_tools(self, agent: BaseAgent) -> Sequence[AgentTool]:
        """Return additional workflow-bound MCP tools registered on `agent` alongside its core tools."""
        _ = agent
        return ()

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        """Return deduplicated host directories all roles in this workflow may access outside `Path.cwd()`."""
        # Break import cycle with session_monitor -> base_workflow.
        from forersi.workflow_runtimes.session_monitor import collect_target_accessible_directories

        pool = getattr(self, "exploration_pool", None)
        candidates: list[Path] = [
            *collect_target_accessible_directories(self.session_directory, pool=pool),
            self.cache_directory.expanduser().resolve(),
        ]
        for reference in self.reference_sessions:
            candidates.extend(collect_target_accessible_directories(reference.directory))
        return prune_covered_directories(candidates)

    def team_graph_metadata(self) -> dict[str, object]:
        """Return optional workflow-neutral pool queues and cross-pool links for `AgentTeamGraph`.

        Custom workflows and meta-workflows may return `{"pool_queues": {workgroup: [label, ...]},
        "active_links": [{"from_workgroup": src, "to_workgroup": dst}, ...]}` so `Work progress`
        renders arbitrary pool topologies and live collaboration wires without hardcoded role names.
        """
        return {}

    @classmethod
    def validate_saved_session(cls, session_directory: Path) -> None:
        """Verify persisted session stores in `session_directory` before reopening or resuming."""
        import sqlite3

        from forersi.workflow_runtimes.exploration_pool import ExplorationPool
        from forersi.workflow_runtimes.task import Task
        from forersi.workflow_runtimes.watchdog_reports import WatchdogReports

        try:
            ExplorationPool(session_directory, read_only=True).read_progress()
            Task(session_directory, auto_start_clock=False)
            WatchdogReports(session_directory).list()
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError) as error:
            raise ValueError(
                f"Session {session_directory.name!r} uses an incompatible or corrupted saved format "
                f"and cannot be opened ({error}); delete it with "
                f"'forersi delete --session {session_directory.name}' or choose a new session name."
            ) from error

    def saved_standby_role_configs(self) -> dict[str, AgentConfig]:
        """Resolve one default `AgentConfig` per team role from the saved `TaskRevision` for standby viewing."""
        configs: dict[str, AgentConfig] = {}
        task_store = getattr(self, "task", None)
        existing_revision = (
            getattr(task_store, "current_task", None) if task_store is not None else None
        )
        if existing_revision is None:
            return configs
        default_harness = self.config.harness_or_default
        saved_team = existing_revision.task_submission.agent_team
        eff_fn = getattr(self, "effective_team_roles", None)
        role_map = eff_fn(saved_team.roles) if callable(eff_fn) else saved_team.roles
        for role_name, allocations in role_map.items():
            if not allocations:
                continue
            chosen = next((a for a in allocations if a.quota != 0), allocations[0])
            configs[role_name] = AgentConfig(
                harness=chosen.harness or default_harness,
                model=chosen.model,
                effort=chosen.effort,
                max_subagents=chosen.max_subagents,
                context_window_tokens=saved_team.effective_context_window_tokens,
                auto_compact_percent=saved_team.effective_auto_compact_percent,
            )
        return configs

    async def should_exit_unattached_standby(self, *, is_active: bool) -> bool:
        """Return `True` when an unactivated standby host loses all attached terminal clients."""
        if not self.standby or is_active:
            return False
        now = time.monotonic()
        if now - self.standby_last_client_check < 0.5:
            return False
        self.standby_last_client_check = now
        from forersi.utils.terminal import terminal_attached_clients

        attached = await terminal_attached_clients(self.session_directory.name)
        if attached is None:
            return self.standby_saw_terminal_server
        self.standby_saw_terminal_server = True
        if attached > 0:
            self.standby_saw_attached_client = True
            self.standby_unattached_since = None
            return False
        if self.standby_saw_attached_client:
            if self.standby_unattached_since is None:
                self.standby_unattached_since = now
                return False
            return now - self.standby_unattached_since >= 1.5
        return now - self.standby_started_at >= 15.0

    @classmethod
    def finalize_paused_session_stop(cls, session_directory: Path, reason: str) -> None:
        """Finalize an already-paused session offline when the user terminates it from the UI."""
        from forersi.reporting import BASELINE_ID
        from forersi.reporting.task_report import write_task_report
        from forersi.workflow_runtimes.exploration_pool import (
            ACTIVE_EXPLORATION_STATUSES,
            ExplorationPool,
        )
        from forersi.workflow_runtimes.knowledge_base import KnowledgeBase
        from forersi.workflow_runtimes.task import Task
        from forersi.workflow_runtimes.workflow_runner import WorkflowRunner
        from forersi.workflow_runtimes.workspace_patches import (
            reclaim_retired_workspaces,
        )

        task = Task(session_directory, auto_start_clock=False)
        if task.current_task is None:
            return
        stop = task.record_operator_stop(reason.strip())
        pool = ExplorationPool(session_directory)
        for item in pool.list():
            if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                baseline_ok = not item.experiment_spec or any(
                    m.status == "valid" for m in item.measurements
                )
                status = (
                    "mature" if item.exploration_id == BASELINE_ID and baseline_ok else "retired"
                )
                pool.update(item.exploration_id, status=status, branch_stop_reason=stop.reason)
        reclaim_retired_workspaces(
            pool,
            session_directory / WorkflowConfig.WORKSPACES_DIR_NAME,
        )
        record_path = (
            WorkflowRunner.runtime_directory(session_directory) / WorkflowConfig.SESSION_RECORD_NAME
        )
        if record_path.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                record = json.loads(record_path.read_text(encoding="utf-8"))
                record["state"] = WorkflowState.STOPPED.value
                record["stop_reason"] = stop.reason
                write_private_text(record_path, json.dumps(record, indent=2) + "\n")
        builtin_roots = tuple(getattr(cls, "knowledge_base_dirs", ()))
        write_task_report(
            pool,
            task.current_task.task_submission.goal,
            outcome=stop.reason,
            knowledge_base=KnowledgeBase(session_directory, builtin_roots=builtin_roots),
        )

    def collect_usage(
        self,
        *,
        active_seconds: float | None = None,
        items: Sequence[ExplorationItem] | None = None,
    ) -> SessionUsageSummary:
        """Collect deduplicated LLM token usage, USD cost, and runtime metrics for this session."""
        summary = collect_session_usage(
            self.session_directory,
            role_names=self.agent_roles.keys(),
            active_seconds=active_seconds,
            items=items,
            by_node=self.by_node_usage if self.node_usage_loaded else None,
            member_watermarks=self.member_usage_watermarks if self.node_usage_loaded else None,
        )
        self.cached_member_usages = {(m.workgroup, m.agent, m.harness): m for m in summary.members}
        if self.node_usage_loaded:
            self.by_node_usage = dict(summary.by_node)
            self.member_usage_watermarks = dict(summary.member_watermarks)
        self.cached_usage_summary = summary
        return summary

    def ensure_node_usage_loaded(self) -> None:
        """Seed in-memory per-node usage and member watermarks from saved `runtime/usage.json` once."""
        if self.node_usage_loaded:
            return
        self.node_usage_loaded = True
        saved = read_saved_session_usage(self.session_directory)
        if saved is not None:
            self.by_node_usage = dict(saved.by_node)
            self.member_usage_watermarks = dict(saved.member_watermarks)
            self.cached_member_usages = {
                (m.workgroup, m.agent, m.harness): m for m in saved.members
            }
            self.cached_usage_summary = saved
        if self.resume:
            # Snapshot any pre-existing member transcripts lacking or exceeding a saved watermark
            # before the first resumed turn executes, preventing pre-crash spend from bleeding onto new nodes.
            live_baseline = self.collect_usage()
            for member in live_baseline.members:
                wm_key = f"{member.workgroup}/{member.agent}/{member.harness}"
                existing_wm = self.member_usage_watermarks.get(wm_key)
                if (
                    existing_wm is None
                    or member.usage.total_tokens > existing_wm.total_tokens
                    or member.usage.cost_usd > existing_wm.cost_usd
                ):
                    self.member_usage_watermarks[wm_key] = (
                        member.usage
                        if existing_wm is None
                        else TokenUsage(
                            turns=max(existing_wm.turns, member.usage.turns),
                            input_tokens=max(existing_wm.input_tokens, member.usage.input_tokens),
                            cache_read_tokens=max(
                                existing_wm.cache_read_tokens, member.usage.cache_read_tokens
                            ),
                            cache_write_tokens=max(
                                existing_wm.cache_write_tokens, member.usage.cache_write_tokens
                            ),
                            output_tokens=max(
                                existing_wm.output_tokens, member.usage.output_tokens
                            ),
                            cost_usd=round(max(existing_wm.cost_usd, member.usage.cost_usd), 6),
                            priced_tokens=max(
                                existing_wm.priced_tokens, member.usage.priced_tokens
                            ),
                            unpriced_tokens=max(
                                existing_wm.unpriced_tokens, member.usage.unpriced_tokens
                            ),
                        )
                    )

    def record_member_turn_usage(
        self,
        agent: BaseAgent,
        *,
        node_ids: Sequence[str] = (),
    ) -> None:
        """Attribute a member's newly consumed tokens/cost since its last turn watermark to `node_ids`.

        Called from `BaseAgent` at the end of every settled or interrupted workflow turn. Reads
        only the finishing member's transcript(s) in O(1) (`collect_single_member_usage`) and
        coalesces burst `runtime/usage.json` writes so large agent fleets avoid O(N^2) disk scans.
        """
        with suppress(OSError, ValueError):
            self.ensure_node_usage_loaded()
            if self.cached_usage_summary is None and not self.cached_member_usages:
                self.collect_usage()
            short_harness = normalize_short_harness(agent.agent_runtime.harness_name)
            workgroup_name = agent.workgroup.workgroup_name
            agent_name = agent.agent_name
            member_key = (workgroup_name, agent_name, short_harness)

            live_member = collect_single_member_usage(
                self.session_directory,
                workgroup=workgroup_name,
                agent=agent_name,
                harness=short_harness,
                role_names=self.agent_roles.keys(),
            )
            prior_member = self.cached_member_usages.get(member_key)
            matched = (
                live_member
                if live_member is not None
                and (
                    prior_member is None
                    or live_member.usage.total_tokens >= prior_member.usage.total_tokens
                )
                else prior_member
            )
            if matched is None:
                if self.cached_usage_summary is not None:
                    self.notify_usage_listeners(self.cached_usage_summary)
                return

            self.cached_member_usages[member_key] = matched
            wm_key = f"{matched.workgroup}/{matched.agent}/{matched.harness}"
            previous = self.member_usage_watermarks.get(wm_key, TokenUsage())
            delta = matched.usage.subtract(previous)
            task_store = getattr(self, "task", None)
            live_active = int(task_store.elapsed_seconds) if task_store is not None else 0
            resolved_active = (
                live_active
                if live_active > 0
                else (
                    self.cached_usage_summary.active_seconds
                    if self.cached_usage_summary is not None
                    else None
                )
            )
            if delta.total_tokens <= 0 and delta.cost_usd <= 0.0:
                if wm_key not in self.member_usage_watermarks:
                    self.member_usage_watermarks[wm_key] = matched.usage
                updated_idle = build_session_usage_summary(
                    tuple(self.cached_member_usages.values()),
                    by_node=self.by_node_usage,
                    member_watermarks=self.member_usage_watermarks,
                    active_seconds=resolved_active,
                    experiment_seconds=(
                        self.cached_usage_summary.experiment_seconds
                        if self.cached_usage_summary is not None
                        else 0
                    ),
                    experiment_unit_seconds=(
                        self.cached_usage_summary.experiment_unit_seconds
                        if self.cached_usage_summary is not None
                        else 0
                    ),
                )
                self.cached_usage_summary = updated_idle
                self.notify_usage_listeners(updated_idle)
                return

            self.member_usage_watermarks[wm_key] = matched.usage
            observe_prompt = getattr(agent, "observe_turn_prompt_tokens", None)
            if callable(observe_prompt):
                prompt_tokens = latest_member_prompt_tokens(
                    self.session_directory,
                    workgroup_name,
                    agent_name,
                    short_harness,
                )
                if prompt_tokens > 0:
                    observe_prompt(prompt_tokens)
            clean_ids = tuple(dict.fromkeys(nid for nid in node_ids if nid))
            if clean_ids:
                for node_id, share in zip(clean_ids, delta.split(len(clean_ids)), strict=True):
                    self.by_node_usage[node_id] = self.by_node_usage.get(node_id, TokenUsage()).add(
                        share
                    )
            updated = build_session_usage_summary(
                tuple(self.cached_member_usages.values()),
                by_node=self.by_node_usage,
                member_watermarks=self.member_usage_watermarks,
                active_seconds=resolved_active,
                experiment_seconds=(
                    self.cached_usage_summary.experiment_seconds
                    if self.cached_usage_summary is not None
                    else 0
                ),
                experiment_unit_seconds=(
                    self.cached_usage_summary.experiment_unit_seconds
                    if self.cached_usage_summary is not None
                    else 0
                ),
            )
            self.cached_usage_summary = updated
            if not updated.is_empty:
                self.persist_usage_coalesced(updated)
            self.notify_usage_listeners(updated)

    def record_ephemeral_member_usage(
        self,
        agent: BaseAgent,
        *,
        harness: str,
        model_label: str,
        call_usage: TokenUsage,
        node_ids: Sequence[str] = (),
    ) -> None:
        """Fold one headless `delegate_subagent` call into cached and persisted session usage."""
        if self.storage_abandoned:
            return
        with suppress(OSError, ValueError):
            self.ensure_node_usage_loaded()
            if self.cached_usage_summary is None and not self.cached_member_usages:
                self.collect_usage()
            clean_ids = tuple(dict.fromkeys(nid for nid in node_ids if nid))
            if clean_ids:
                for node_id, share in zip(clean_ids, call_usage.split(len(clean_ids)), strict=True):
                    self.by_node_usage[node_id] = self.by_node_usage.get(node_id, TokenUsage()).add(
                        share
                    )

            eph_harness = f"ephemeral:{harness}"
            workgroup_name = agent.workgroup.workgroup_name
            agent_name = agent.agent_name
            member_key = (workgroup_name, agent_name, eph_harness)
            prior = self.cached_member_usages.get(member_key)
            if prior is None:
                self.cached_member_usages[member_key] = MemberUsage(
                    workgroup=workgroup_name,
                    agent=agent_name,
                    role=agent.role_name,
                    harness=eph_harness,
                    models=(model_label,),
                    usage=call_usage,
                    by_model={model_label: call_usage},
                )
            else:
                merged_by_model = dict(prior.by_model)
                merged_by_model[model_label] = merged_by_model.get(model_label, TokenUsage()).add(
                    call_usage
                )
                merged_models = (
                    prior.models if model_label in prior.models else (*prior.models, model_label)
                )
                self.cached_member_usages[member_key] = replace(
                    prior,
                    role=agent.role_name,
                    models=merged_models,
                    usage=prior.usage.add(call_usage),
                    by_model=merged_by_model,
                )

            task_store = getattr(self, "task", None)
            live_active = int(task_store.elapsed_seconds) if task_store is not None else 0
            updated = build_session_usage_summary(
                tuple(self.cached_member_usages.values()),
                by_node=self.by_node_usage,
                member_watermarks=self.member_usage_watermarks,
                active_seconds=(
                    live_active
                    if live_active > 0
                    else (
                        self.cached_usage_summary.active_seconds
                        if self.cached_usage_summary is not None
                        else None
                    )
                ),
                experiment_seconds=(
                    self.cached_usage_summary.experiment_seconds
                    if self.cached_usage_summary is not None
                    else 0
                ),
                experiment_unit_seconds=(
                    self.cached_usage_summary.experiment_unit_seconds
                    if self.cached_usage_summary is not None
                    else 0
                ),
            )
            self.cached_usage_summary = updated
            if self.pending_usage_handle is not None:
                self.pending_usage_handle.cancel()
                self.pending_usage_handle = None
            self.pending_usage_summary = None
            if not updated.is_empty:
                save_session_usage(self.session_directory, updated)
                self.last_usage_written_at = time.monotonic()
            self.notify_usage_listeners(updated)

    def list_team_members(
        self,
        *,
        caller: BaseAgent | None = None,
        role: str | None = None,
        workgroup: str | None = None,
        node_id: str | None = None,
        include_retired: bool = False,
    ) -> list[dict[str, object]]:
        """Return live team member identities, active steps/nodes, harnesses, and native session IDs."""
        from forersi.workflow_runtimes.base_agent import AgentState

        role_filter = role.strip().lower() if role and role.strip() else None
        workgroup_filter = workgroup.strip() if workgroup and workgroup.strip() else None
        node_filter = node_id.strip() if node_id and node_id.strip() else None
        members: list[dict[str, object]] = []
        for group in self.workgroups.values():
            if workgroup_filter is not None and group.workgroup_name != workgroup_filter:
                continue
            for agent in group.agents.values():
                if not include_retired and agent.state == AgentState.RETIRED:
                    continue
                if role_filter is not None and agent.role_name.lower() != role_filter:
                    continue
                active_nodes = list(agent.active_usage_node_ids())
                if node_filter is not None and node_filter not in active_nodes:
                    continue
                runtime = agent.agent_runtime
                cfg = runtime.agent_config
                files = runtime.conversation_files()
                entry: dict[str, object] = {
                    "member": f"{group.workgroup_name}/{agent.agent_name}",
                    "workgroup": group.workgroup_name,
                    "agent": agent.agent_name,
                    "role": agent.role_name,
                    "harness": runtime.harness_name,
                    "model": cfg.model,
                    "state": agent.state.value,
                    "active_step": agent.active_step_name,
                    "active_node_ids": active_nodes,
                    "active_subagents": agent.active_subagent_count(),
                    "max_subagents": agent.effective_max_subagents(),
                    "native_session_id": runtime.native_session_id(),
                    "transcript_path": str(files[-1]) if files else None,
                }
                if caller is not None:
                    entry["is_self"] = agent is caller
                members.append(entry)
        return members

    async def deliver_agent_notice(
        self,
        agent: BaseAgent,
        message: str,
        *,
        sender: BaseAgent | str | None = None,
        steer: bool = True,
    ) -> bool:
        """Deliver `message` via bounded mid-turn `steer` when `agent` is `RUNNING`, else via `inbox`."""
        from forersi.workflow_runtimes.base_agent import (
            TURN_RUNTIME_EXCEPTIONS,
            AgentState,
        )

        if steer and agent.state == AgentState.RUNNING:
            try:
                async with asyncio.timeout(5.0):
                    if await agent.send_message(message, mode="steer", sender=sender):
                        return True
            except (TimeoutError, *TURN_RUNTIME_EXCEPTIONS) as error:
                logger.warning(
                    "Could not steer {} immediately; queued notice for next turn: {}",
                    agent.get_full_name(),
                    error,
                )
        can_queue = (
            agent.state != AgentState.FAILED
            and not agent.agent_runtime.closed
            and (agent.state != AgentState.RETIRED or agent in self.agent_scheduler.dormant_agents)
        )
        if can_queue:
            agent.add_to_inbox(message, sender=sender)
            self.save_checkpoint()
            return True
        return False

    async def send_team_message(
        self,
        *,
        sender: BaseAgent,
        scope: SharedVisibilityScope,
        message: str,
        target: str | None = None,
        urgent: bool = False,
    ) -> dict[str, object]:
        """Persist a scoped message (`global`, `workgroup`, or `member`) and notify matching teammates.

        Visibility and delivery contract:
            - `scope="global"`    --> writes `shared/messages/global.md` and notifies all internal
              working teammates across workgroups (excluding the operator `Coordinator` entry pane
              and independent blind `Checker` reviewers).
            - `scope="workgroup"` --> writes `shared/messages/workgroups/<wg>.md` and notifies
              teammates in `target` (defaulting to `sender.workgroup.workgroup_name`).
            - `scope="member"`    --> writes `shared/messages/direct/<wg>--<agent>.md` and notifies
              the single addressed teammate (`<workgroup>/<agent>` or unambiguous `<agent>`).
        """
        if scope not in ("global", "workgroup", "member"):
            raise ValueError("scope must be one of: 'global', 'workgroup', 'member'.")
        clean_msg = message.strip()
        if not clean_msg:
            raise ValueError("message must be non-empty.")
        if len(clean_msg) > 4000:
            raise ValueError(
                "message exceeds 4000 characters; write detailed artifacts under `<session>/shared/` "
                "and reference the file path in your message."
            )

        sender_id = sender.get_full_name()
        delivered_to: list[str] = []

        def is_entry_or_coordinator(candidate: BaseAgent) -> bool:
            return (
                candidate.agent_runtime.is_entry_pane
                or candidate.role_name == "Coordinator"
                or type(candidate) in self.agent_scheduler.entry_roles
            )

        def is_eligible_recipient(candidate: BaseAgent) -> bool:
            return (
                candidate is not sender
                and not is_entry_or_coordinator(candidate)
                and candidate.role_name != "Checker"
            )

        if scope == "global":
            if target is not None and target.strip() and target.strip().lower() != "global":
                raise ValueError("Omit `target` (or pass 'global') when scope='global'.")
            resolved_audience = "global"
            channel_path = self.shared_docs.append_message(
                sender=sender_id,
                scope="global",
                audience="global",
                message=clean_msg,
            )
            notice = f"[Team message · global from {sender_id} (`{channel_path}`)]\n{clean_msg}"
            for group in self.workgroups.values():
                if group.workgroup_name == "checkers":
                    continue
                for member in tuple(group.agents.values()):
                    if is_eligible_recipient(member) and await self.deliver_agent_notice(
                        member, notice, sender=sender, steer=urgent
                    ):
                        delivered_to.append(member.get_full_name())
                if group.workgroup_name != self.config.GLOBAL_WORKGROUP_NAME:
                    for saved_name in tuple(group.saved_member_names):
                        if saved_name not in group.agents:
                            group.stash_saved_inbox(
                                saved_name, [{"sender": sender_id, "message": notice}]
                            )
                            self.save_checkpoint()
                            delivered_to.append(f"{group.workgroup_name}/{saved_name}")
            return {
                "scope": scope,
                "audience": resolved_audience,
                "delivered_to": delivered_to,
                "channel_path": str(channel_path),
            }

        if scope == "workgroup":
            raw_workgroup = (
                target.strip() if target and target.strip() else sender.workgroup.workgroup_name
            )
            matched_group = self.workgroups.workgroups_by_name.get(raw_workgroup)
            if matched_group is None:
                lowered = raw_workgroup.lower()
                matched_workgroups = [
                    candidate_group
                    for candidate_group in self.workgroups.values()
                    if candidate_group.workgroup_name.lower() == lowered
                    or any(a.role_name.lower() == lowered for a in candidate_group.agents.values())
                ]
                if len(matched_workgroups) == 1:
                    matched_group = matched_workgroups[0]
            if matched_group is None:
                known = sorted(
                    name
                    for name in self.workgroups
                    if name not in (self.config.GLOBAL_WORKGROUP_NAME, "checkers")
                )
                raise ValueError(
                    f"Unknown workgroup {raw_workgroup!r} (available workgroups: {known or list(self.workgroups)})."
                )
            if matched_group.workgroup_name == "checkers" or any(
                a.role_name == "Checker" for a in matched_group.agents.values()
            ):
                raise ValueError("Independent Checker workgroups do not accept team messages.")
            if (
                matched_group.workgroup_name == self.config.GLOBAL_WORKGROUP_NAME
                and all(is_entry_or_coordinator(a) for a in matched_group.agents.values())
                and not matched_group.saved_member_names
            ):
                raise ValueError(
                    "Use scope='global' to broadcast across all working roles rather than targeting the Coordinator workgroup."
                )
            resolved_audience = matched_group.workgroup_name
            channel_path = self.shared_docs.append_message(
                sender=sender_id,
                scope="workgroup",
                audience=resolved_audience,
                message=clean_msg,
            )
            notice = (
                f"[Team message · workgroup:{resolved_audience} from {sender_id} (`{channel_path}`)]\n"
                f"{clean_msg}"
            )
            for member in tuple(matched_group.agents.values()):
                if is_eligible_recipient(member) and await self.deliver_agent_notice(
                    member, notice, sender=sender, steer=urgent
                ):
                    delivered_to.append(member.get_full_name())
            for saved_name in tuple(matched_group.saved_member_names):
                if saved_name not in matched_group.agents:
                    matched_group.stash_saved_inbox(
                        saved_name, [{"sender": sender_id, "message": notice}]
                    )
                    self.save_checkpoint()
                    delivered_to.append(f"{matched_group.workgroup_name}/{saved_name}")
            return {
                "scope": scope,
                "audience": resolved_audience,
                "delivered_to": delivered_to,
                "channel_path": str(channel_path),
            }

        raw_member = target.strip() if target and target.strip() else ""
        if not raw_member:
            raise ValueError(
                "Pass `target='<workgroup>/<agent>'` (or unambiguous `'<agent>'`) when scope='member'."
            )
        target_agent: BaseAgent | None = None
        saved_target: tuple[Workgroup, str] | None = None
        if "/" in raw_member:
            workgroup_part, agent_part = raw_member.split("/", 1)
            matched_group = self.workgroups.workgroups_by_name.get(workgroup_part.strip())
            if matched_group is not None:
                target_agent = matched_group.agents.get(agent_part.strip())
                if target_agent is None and agent_part.strip() in matched_group.saved_member_names:
                    saved_target = (matched_group, agent_part.strip())
        else:
            matches = [
                member
                for candidate_group in self.workgroups.values()
                for member in candidate_group.agents.values()
                if member.agent_name == raw_member
            ]
            if len(matches) > 1:
                options = [m.get_full_name() for m in matches]
                raise ValueError(
                    f"Ambiguous member name {raw_member!r}; qualify as `<workgroup>/<agent>` ({options})."
                )
            if len(matches) == 1:
                target_agent = matches[0]
            else:
                saved_matches = [
                    (candidate_group, raw_member)
                    for candidate_group in self.workgroups.values()
                    if raw_member in candidate_group.saved_member_names
                ]
                if len(saved_matches) == 1:
                    saved_target = saved_matches[0]

        if target_agent is not None:
            if target_agent is sender:
                raise ValueError("Cannot send a direct message to yourself.")
            if is_entry_or_coordinator(target_agent):
                raise ValueError(
                    "The operator-facing entry pane does not accept peer team messages."
                )
            if target_agent.role_name == "Checker":
                raise ValueError("Independent Checker agents do not accept team messages.")
            resolved_audience = target_agent.get_full_name()
            channel_path = self.shared_docs.append_message(
                sender=sender_id,
                scope="member",
                audience=resolved_audience,
                message=clean_msg,
            )
            notice = f"[Team message · direct from {sender_id} (`{channel_path}`)]\n{clean_msg}"
            if await self.deliver_agent_notice(target_agent, notice, sender=sender, steer=urgent):
                delivered_to.append(resolved_audience)
            return {
                "scope": scope,
                "audience": resolved_audience,
                "delivered_to": delivered_to,
                "channel_path": str(channel_path),
            }

        if saved_target is not None:
            saved_workgroup, saved_name = saved_target
            if saved_workgroup.workgroup_name == "checkers":
                raise ValueError("Independent Checker agents do not accept team messages.")
            resolved_audience = f"{saved_workgroup.workgroup_name}/{saved_name}"
            if resolved_audience == sender_id:
                raise ValueError("Cannot send a direct message to yourself.")
            channel_path = self.shared_docs.append_message(
                sender=sender_id,
                scope="member",
                audience=resolved_audience,
                message=clean_msg,
            )
            notice = f"[Team message · direct from {sender_id} (`{channel_path}`)]\n{clean_msg}"
            saved_workgroup.stash_saved_inbox(
                saved_name, [{"sender": sender_id, "message": notice}]
            )
            self.save_checkpoint()
            delivered_to.append(resolved_audience)
            return {
                "scope": scope,
                "audience": resolved_audience,
                "delivered_to": delivered_to,
                "channel_path": str(channel_path),
            }

        known_members = [
            m["member"]
            for m in self.list_team_members(caller=sender, include_retired=True)
            if not m.get("is_self") and m.get("role") not in ("Coordinator", "Checker")
        ]
        raise ValueError(f"Unknown team member {raw_member!r} (eligible members: {known_members}).")

    def effective_sidebar_state(self, agent: BaseAgent) -> str:
        """Return `agent`'s published state, surfacing `'auth_required'` on entry/Coordinator and affected backends."""
        raw = agent.state.value
        if self.shutting_down or raw in ("retired", "failed"):
            return raw
        if self.auth_required_harnesses and (
            agent.agent_runtime.is_entry_pane or agent.role_name == "Coordinator"
        ):
            return "auth_required"
        if raw == "paused":
            return raw
        if raw == "sleeping" and (
            agent.agent_runtime.is_entry_pane or agent.role_name == "Coordinator"
        ):
            return "ready"
        if (
            raw == "ready"
            and not agent.agent_runtime.is_entry_pane
            and agent.role_name != "Coordinator"
            and agent.active_step_name is not None
        ):
            return "running"
        return raw

    def set_harness_auth_required(self, harness_name: str, required: bool) -> None:
        """Update live sign-in-required status for `harness_name` and refresh Coordinator/sidebar badges."""
        key = normalize_short_harness(harness_name)
        if not key:
            return
        changed = False
        if required:
            if key not in self.auth_required_harnesses:
                self.auth_required_harnesses.add(key)
                changed = True
        elif key in self.auth_required_harnesses:
            self.auth_required_harnesses.discard(key)
            changed = True
        if self.parent_auth_listener is not None:
            self.parent_auth_listener(key, required)
        if not changed:
            return
        self.publish_agent_states()
        if self.shutting_down:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self.sync_sidebar_auth_badges())
        self.auth_badge_sync_tasks.add(task)
        task.add_done_callback(self.auth_badge_sync_tasks.discard)

    async def sync_sidebar_auth_badges(self) -> None:
        """Push `effective_sidebar_state` to every mounted terminal pane (including `Coordinator`)."""
        for group in self.workgroups.values():
            for agent in list(group.agents.values()):
                if agent.agent_runtime.pane_id is None or self.shutting_down:
                    continue
                await agent.agent_runtime.publish_agent_state_to_pane(
                    self.effective_sidebar_state(agent)
                )

    def publish_agent_states(self, *, paused_all: bool = False) -> None:
        """Persist `<session>/runtime/agent_states.json` for real-time `Agent team` visualization."""
        if self.storage_abandoned or (self.shutting_down and not paused_all):
            return
        states_file = self.runtime_directory / "agent_states.json"
        members: list[dict[str, object]] = []
        for group in self.workgroups.values():
            for agent in group.agents.values():
                runtime = agent.agent_runtime
                model, effort = runtime.model_selection()
                files = runtime.conversation_files()
                active_nodes = (
                    () if paused_all else tuple(nid for nid in agent.active_usage_node_ids() if nid)
                )
                state_val = (
                    "paused"
                    if (paused_all and agent.state.value != "failed")
                    else self.effective_sidebar_state(agent)
                )
                members.append(
                    {
                        "workgroup": group.workgroup_name,
                        "agent": agent.agent_name,
                        "role": agent.role_name,
                        "harness": runtime.harness_name,
                        "state": state_val,
                        "step": None if paused_all else agent.active_step_name,
                        "item_ids": list(active_nodes),
                        "model": model,
                        "effort": effort,
                        "active_subagents": 0 if paused_all else agent.active_subagent_count(),
                        "max_subagents": agent.effective_max_subagents(),
                        "native_session_id": runtime.native_session_id(),
                        "transcript_path": str(files[-1]) if files else None,
                    }
                )
        if self.standby and states_file.is_file():
            live_keys = {(m["workgroup"], m["agent"]) for m in members}
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                existing = json.loads(states_file.read_text(encoding="utf-8"))
                raw_members = existing.get("members") if isinstance(existing, dict) else None
                if isinstance(raw_members, list):
                    for entry in raw_members:
                        if (
                            isinstance(entry, dict)
                            and (entry.get("workgroup"), entry.get("agent")) not in live_keys
                        ):
                            if paused_all and entry.get("state") != "failed":
                                entry["state"] = "paused"
                            members.append(entry)
        if paused_all and not members:
            if not states_file.is_file():
                return
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                existing = json.loads(states_file.read_text(encoding="utf-8"))
                raw_members = existing.get("members") if isinstance(existing, dict) else None
                if isinstance(raw_members, list) and raw_members:
                    for entry in raw_members:
                        if isinstance(entry, dict):
                            if entry.get("state") != "failed":
                                entry["state"] = "paused"
                            entry["step"] = None
                            entry["item_ids"] = []
                            entry["active_subagents"] = 0
                    paused_payload = json.dumps({"members": raw_members}, ensure_ascii=False) + "\n"
                    write_private_text(states_file, paused_payload)
                    st = states_file.stat()
                    self.last_published_states_entry = (
                        (st.st_mtime_ns, st.st_size),
                        paused_payload,
                    )
            return

        payload_obj: dict[str, object] = {"members": members}
        if not paused_all:
            if self.auth_required_harnesses:
                payload_obj["auth_required_harnesses"] = sorted(self.auth_required_harnesses)
            if quota_notices := self.agent_scheduler.quota_notices_snapshot():
                payload_obj["quota_notices"] = quota_notices
            with suppress(Exception):
                for key, val in self.team_graph_metadata().items():
                    if key != "members" and val:
                        payload_obj[key] = val
        payload = json.dumps(payload_obj, ensure_ascii=False) + "\n"
        try:
            current_stat = states_file.stat()
            current_signature: tuple[int, int] | None = (
                current_stat.st_mtime_ns,
                current_stat.st_size,
            )
        except OSError:
            current_signature = None
        if (
            not paused_all
            and self.last_published_states_entry is not None
            and current_signature is not None
            and self.last_published_states_entry == (current_signature, payload)
        ):
            return
        with suppress(OSError):
            self.runtime_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            write_private_text(states_file, payload)
            new_st = states_file.stat()
            self.last_published_states_entry = ((new_st.st_mtime_ns, new_st.st_size), payload)

    def persist_usage_coalesced(self, summary: SessionUsageSummary) -> None:
        """Write `runtime/usage.json` immediately on idle or coalesce rapid multi-agent bursts."""
        if self.storage_abandoned or summary.is_empty:
            return
        self.pending_usage_summary = summary
        now = time.monotonic()
        if (now - self.last_usage_written_at) < 0.15:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None:
                if self.pending_usage_handle is None:
                    self.pending_usage_handle = loop.call_later(0.15, self.flush_pending_usage)
                return
        self.flush_pending_usage()

    def flush_pending_usage(self) -> None:
        """Write any pending coalesced `SessionUsageSummary` snapshot to `runtime/usage.json`."""
        if self.pending_usage_handle is not None:
            self.pending_usage_handle.cancel()
            self.pending_usage_handle = None
        summary = self.pending_usage_summary
        self.pending_usage_summary = None
        if summary is None or self.storage_abandoned or summary.is_empty:
            return
        with suppress(OSError):
            save_session_usage(self.session_directory, summary)
            self.last_usage_written_at = time.monotonic()
            # Break import cycle with session_snapshots -> agent_runtimes.
            from forersi.workflow_runtimes.session_snapshots import (
                snapshot_portable_harness_storage,
            )

            snapshot_portable_harness_storage(self.session_directory)

    def flush_usage(
        self,
        *,
        active_seconds: float | None = None,
        items: Sequence[ExplorationItem] | None = None,
    ) -> SessionUsageSummary:
        """Collect session usage and persist `<session>/runtime/usage.json` when non-empty."""
        if self.pending_usage_handle is not None:
            self.pending_usage_handle.cancel()
            self.pending_usage_handle = None
        self.pending_usage_summary = None
        if self.storage_abandoned:
            return SessionUsageSummary()
        with suppress(OSError):
            # Break import cycle with session_snapshots -> agent_runtimes.
            from forersi.workflow_runtimes.session_snapshots import (
                snapshot_portable_harness_storage,
            )

            snapshot_portable_harness_storage(self.session_directory)
        summary = self.collect_usage(active_seconds=active_seconds, items=items)
        if not summary.is_empty:
            save_session_usage(self.session_directory, summary)
            self.last_usage_written_at = time.monotonic()
        return summary

    def notify_usage_listeners(self, summary: SessionUsageSummary) -> None:
        """Invoke `on_usage_updated` and propagate nested subworkflow spend to any parent workflow."""
        self.on_usage_updated(summary)
        if self.parent_usage_listener is not None:
            self.parent_usage_listener()

    def refresh_from_subworkflow_usage(self) -> None:
        """Fold live nested subworkflow usage deltas into this parent session's summary and budgets."""
        if self.storage_abandoned:
            return
        with suppress(OSError, ValueError):
            self.ensure_node_usage_loaded()
            task_store = getattr(self, "task", None)
            live_active = int(task_store.elapsed_seconds) if task_store is not None else 0
            resolved_active = (
                live_active
                if live_active > 0
                else (
                    self.cached_usage_summary.active_seconds
                    if self.cached_usage_summary is not None
                    else None
                )
            )
            updated = self.collect_usage(active_seconds=resolved_active)
            if not updated.is_empty:
                self.persist_usage_coalesced(updated)
            self.notify_usage_listeners(updated)

    def on_usage_updated(self, summary: SessionUsageSummary) -> None:
        """Optional event-loop hook invoked when turn or report usage snapshots are refreshed."""

    async def run_subworkflow(
        self,
        workflow: str | Path | type[BaseWorkflow],
        *,
        task: str | Path | TaskSubmission,
        name: str | None = None,
        node_id: str | None = None,
        references: Sequence[str | Path] = (),
        harness: str | None = None,
        model: str | None = None,
        effort: ReasoningEffort | None = None,
        max_attempts: int | None = None,
        resume: bool | None = None,
        configure_workflow: Callable[[BaseWorkflow], None] | None = None,
    ) -> SubworkflowResult:
        """Execute or resume a subordinate workflow headless under `<session>/subworkflows/<name>/`.

        Shares this session's loopback `ToolMcpHost` and `SharedCache`, rolls token/USD spend up
        into this session (and `node_id` when supplied) for unified cost accounting and budget
        enforcement, and publishes `<session>/runtime/subworkflows.json` so `Work progress`
        displays the run directly with 1-click drill-down.
        """
        from forersi.workflow_runtimes.subworkflows import (
            SubworkflowBinding,
            build_subworkflow_result,
            materialize_subworkflow_task,
            resolve_resumable_subworkflow_name,
            resolve_subworkflow_target,
            subworkflows_directory,
            summarize_subworkflow_outcome,
            upsert_subworkflow_binding,
        )
        from forersi.workflow_runtimes.task import Task, TaskSubmission
        from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

        workflow_cls, workflow_spec = resolve_subworkflow_target(workflow)
        clean_node_id = node_id.strip() if node_id and node_id.strip() else None
        sub_root = subworkflows_directory(self.session_directory)
        sub_name, should_resume = resolve_resumable_subworkflow_name(
            self.session_directory,
            workflow_name=workflow_cls.workflow_name,
            requested_name=name,
            node_id=clean_node_id,
            resume=resume,
        )
        sub_dir = (sub_root / sub_name).resolve()
        if isinstance(task, TaskSubmission):
            pre_submission: TaskSubmission | None = task
            task_path: Path | None = None
        else:
            pre_submission = None
            task_path = materialize_subworkflow_task(task, subworkflow_directory=sub_dir)

        child_config = WorkflowConfig(
            workflow_name=workflow_spec,
            task=task_path,
            references=tuple(str(ref) for ref in references if str(ref).strip()),
            harness=harness or self.default_agent_config.harness,
            entry_model=model if model is not None else self.config.entry_model,
            entry_effort=effort if effort is not None else self.config.entry_effort,
            max_attempts=max_attempts if max_attempts is not None else self.config.max_attempts,
            elastic_slots=self.config.elastic_slots,
            auto_resume_on_quota_reset=self.config.auto_resume_on_quota_reset,
        )
        runner = WorkflowRunner(
            workflow_class=workflow_cls,
            workflow_config=child_config,
            session_name=sub_name,
            output_dir=sub_root,
            cache_dir=self.cache_directory,
            resume=should_resume,
            workflow_spec=workflow_spec,
            shared_tool_mcp_host=self.tool_mcp_host,
            parent_node_id=clean_node_id,
        )
        child_task_store = getattr(runner.workflow, "task", None)
        if pre_submission is not None and isinstance(child_task_store, Task):
            current_rev = child_task_store.current_task
            if current_rev is None or current_rev.task_submission != pre_submission:
                child_task_store.publish_task(pre_submission, allow_clear_stop=True)
        if configure_workflow is not None:
            configure_workflow(runner.workflow)
        runner.workflow.parent_usage_listener = self.refresh_from_subworkflow_usage
        runner.workflow.parent_auth_listener = self.set_harness_auth_required
        if not self.storage_abandoned:
            upsert_subworkflow_binding(
                self.session_directory,
                SubworkflowBinding(
                    name=sub_name,
                    workflow_name=workflow_cls.workflow_name,
                    directory=sub_dir,
                    node_id=clean_node_id,
                    state=WorkflowState.RUNNING.value,
                ),
            )

        final_state = WorkflowState.FAILED
        summary = ""
        try:
            final_state = await runner.run("")
        except asyncio.CancelledError:
            if self.storage_abandoned:
                runner.workflow.storage_abandoned = True
            final_state = WorkflowState.STOPPED
            raise
        finally:
            if self.storage_abandoned:
                runner.workflow.storage_abandoned = True
            runner.workflow.parent_usage_listener = None
            runner.workflow.parent_auth_listener = None
            summary = summarize_subworkflow_outcome(
                sub_dir,
                fallback_reason=runner.workflow.stop_reason or "",
            )
            if not self.storage_abandoned:
                upsert_subworkflow_binding(
                    self.session_directory,
                    SubworkflowBinding(
                        name=sub_name,
                        workflow_name=workflow_cls.workflow_name,
                        directory=sub_dir,
                        node_id=clean_node_id,
                        state=final_state.value,
                        summary=summary,
                    ),
                )
                self.refresh_from_subworkflow_usage()

        return build_subworkflow_result(
            name=sub_name,
            workflow_name=workflow_cls.workflow_name,
            state=final_state,
            subworkflow_directory=sub_dir,
            node_id=clean_node_id,
            summary=summary,
            usage=runner.workflow.collect_usage(),
        )

    async def run(self, workspace_id: str) -> WorkflowState:
        """Execute `run_workflow`, drain `subflow_tasks`, and close all agent sessions concurrently.

        Called by `WorkflowRunner.run` while `self.tool_mcp_host` is serving role tools.
        """
        outcome: WorkflowState | None = None
        failed = False
        if not self.standby:
            with suppress(OSError):
                self.cache_directory.mkdir(parents=True, exist_ok=True)
        if self.resume:
            self.ensure_node_usage_loaded()
        try:
            async with self.subflow_tasks:
                try:
                    outcome = await self.run_workflow(workspace_id)
                except BaseException as error:
                    failed = True
                    self.shutting_down = True
                    if not self.stop_reason and not isinstance(error, asyncio.CancelledError):
                        self.stop_reason = self.describe_unhandled_failure(error)
                    raise
                finally:
                    self.shutting_down = True
                    if failed or outcome == WorkflowState.STOPPED or bool(self.stop_reason):
                        self.publish_agent_states(paused_all=True)
                    await self.close_workflow()
        except BaseException as error:
            failed = True
            self.shutting_down = True
            if not self.stop_reason and not isinstance(error, asyncio.CancelledError):
                self.stop_reason = self.describe_unhandled_failure(error)
            raise
        finally:
            self.shutting_down = True
            self.flush_pending_usage()
            final_paused = failed or outcome == WorkflowState.STOPPED or bool(self.stop_reason)
            if final_paused:
                self.publish_agent_states(paused_all=True)
            if self.workgroups:
                results = await asyncio.gather(
                    *(workgroup.close_members() for workgroup in self.workgroups.values()),
                    return_exceptions=True,
                )
                for result in results:
                    if isinstance(result, asyncio.CancelledError):
                        raise result
                    if isinstance(result, BaseException):
                        logger.warning(
                            "Workgroup member cleanup failed during shutdown: {}", result
                        )
            if not self.standby and not self.storage_abandoned:
                await self.mount_post_run_transcript_panes(workspace_id, paused=final_paused)
        return outcome or WorkflowState.COMPLETED

    def describe_unhandled_failure(self, error: BaseException) -> str:
        """Unwrap `BaseExceptionGroup` leaves and append any unexpected MCP tool crash detail."""
        leaf: BaseException = error
        while isinstance(leaf, BaseExceptionGroup) and leaf.exceptions:
            leaf = leaf.exceptions[0]
        headline = str(leaf).strip() or type(leaf).__name__
        tool_errors = [
            agent.last_unexpected_tool_error
            for group in self.workgroups.values()
            for agent in group.agents.values()
            if agent.last_unexpected_tool_error
        ]
        if tool_errors and tool_errors[-1] not in headline:
            return f"{headline} ({tool_errors[-1]})"
        return headline

    async def mount_post_run_transcript_panes(self, workspace_id: str, *, paused: bool) -> None:
        """Keep agent entries visible in the left sidebar as read-only transcripts after live panes close."""
        if not workspace_id:
            return
        session_name = self.session_directory.name
        try:
            from forersi.agent_runtimes.saved_transcript import (
                discover_saved_members,
                mount_saved_member_panes,
            )
            from forersi.utils.terminal import run_terminal

            info_res = await run_terminal(
                ["session", "info", "--json"], session_name, capture_output=True
            )
            info = json.loads(info_res.stdout)
            if not info.get("running"):
                return
            ws_res = await run_terminal(["workspace", "list"], session_name, capture_output=True)
            workspaces = json.loads(ws_res.stdout).get("result", {}).get("workspaces", ())
            if not any(ws.get("workspace_id") == workspace_id for ws in workspaces):
                return
            paused_set = discover_saved_members(self.session_directory) if paused else set()
            await mount_saved_member_panes(
                session_name,
                self.session_directory,
                workspace_id,
                paused_members=paused_set,
                role_configs=self.saved_standby_role_configs(),
            )
        except Exception as exc:
            logger.warning("Skipping post-run transcript pane mount for {}: {}", session_name, exc)

    async def start_entry_agent(
        self,
        agent_class: type[AgentT],
        workspace_id: str,
        *,
        workgroup: Workgroup | None = None,
        focus_pane: bool = True,
        dormant: bool = False,
        initial_state: AgentState | None = None,
    ) -> AgentT:
        """Start the primary user-facing agent with CLI `--model` and `--effort` overrides.

        Called by workflow subclasses inside `run_workflow` (e.g. `CoordinatorAgent` in
        `TaskDefaultWorkflow`). Focuses the agent's pane in `workspace_id` when `focus_pane=True`,
        or mounts it as a zero-PTY dormant pane in standby when `dormant=True`.
        """
        target_group = workgroup if workgroup is not None else self.workgroups.global_workgroup
        has_cli_override = (
            self.config.entry_model is not None or self.config.entry_effort is not None
        )
        entry_config = (
            replace(
                self.default_agent_config,
                model=self.config.entry_model,
                effort=self.config.entry_effort,
            )
            if has_cli_override
            else None
        )
        headless_only = not workspace_id
        return await self.agent_scheduler.create_agent(
            agent_class=agent_class,
            workgroup=target_group,
            agent_config=entry_config,
            workflow=self,
            workspace_id=workspace_id,
            is_entry_agent=True,
            focus_pane=focus_pane and not headless_only,
            dormant=dormant or headless_only,
            initial_state=initial_state,
        )

    @abstractmethod
    async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
        """Run workflow orchestration in `workspace_id`.

        Return `WorkflowState.STOPPED` when halted by a deadline, stop condition, or
        exhausted step budget, or `None` when the workflow finishes normally.
        """
        ...

    async def close_workflow(self) -> None:
        """Optional hook invoked as `run_workflow` exits, before awaiting `subflow_tasks`."""

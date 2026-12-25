# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Base workflow runtime and reusable cache layout shared by built-in and custom workflows."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import sqlite3
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from subprocess import CalledProcessError
from typing import TYPE_CHECKING, ClassVar, Literal, TypeVar

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.base_runtime import AgentRuntime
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
from forersi.agent_runtimes.usage_store import stat_sig
from forersi.config import AgentConfig, ReasoningEffort, WorkflowConfig
from forersi.utils.paths import (
    prune_covered_directories,
    resolve_project_path,
    write_private_text,
)
from forersi.workflow_runtimes.activity_log import ActivityRecord, append_activity_record
from forersi.workflow_runtimes.base_agent import AgentState
from forersi.workflow_runtimes.knowledge import (
    ResolvedKnowledgeBase,
    SnapshottedKnowledgeBase,
    discover_available_knowledge_bases,
    is_knowledge_tree_leaf_dir,
    load_snapshotted_session_knowledge_bases,
    resolve_builtin_knowledge_base_dir,
    resolve_knowledge_base_specs,
    session_knowledge_bases_root,
    snapshot_session_knowledge_bases,
)
from forersi.workflow_runtimes.member_state_snapshot import (
    list_workflow_team_members,
    publish_workflow_agent_states,
    resolve_effective_member_state,
    sync_workflow_sidebar_panes,
)
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.session_location import (
    read_session_workflow_record,
    resolve_session_agent_working_directory,
)
from forersi.workflow_runtimes.shared_docs import (
    SharedDocs,
    SharedVisibilityScope,
    normalize_team_message_newlines,
)
from forersi.workflow_runtimes.skills import (
    ResolvedSkill,
    SnapshottedSkill,
    discover_available_skills,
    load_snapshotted_session_skills,
    resolve_skill_specs,
    session_skills_root,
    snapshot_session_skills,
)
from forersi.workflow_runtimes.turn1_briefing import HandoffSection
from forersi.workflow_runtimes.types import BASELINE_ID, RoleActivityKind
from forersi.workflow_runtimes.workspace_provisioning import (
    prune_git_common_dir,
    prune_git_worktrees,
)

if TYPE_CHECKING:
    from forersi.agent_runtimes.tool_mcp import AgentTool, ToolMcpHost
    from forersi.agent_runtimes.usage_store import PromptTokenTrace
    from forersi.workflow_runtimes.agent_scheduler import AgentScheduler
    from forersi.workflow_runtimes.base_agent import BaseAgent
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
    from forersi.workflow_runtimes.knowledge_base import KnowledgeBase
    from forersi.workflow_runtimes.subworkflows import SubworkflowResult
    from forersi.workflow_runtimes.task import TaskSubmission
    from forersi.workflow_runtimes.turn_errors import AgentQuotaExhaustedError
    from forersi.workflow_runtimes.workgroup import Workgroup, Workgroups

__all__ = [
    "AgentT",
    "BaseWorkflow",
    "ReferenceSession",
    "SharedCache",
    "monotonic_max_token_usage",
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
        `<root>/repos/`              — shared base Git clones/mirrors backing candidate worktrees & external baselines
        `<root>/literature/`         — shared unpacked full-text papers (LaTeX/HTML/PDF) and primary specs
        `<root>/envs/`               — reusable native virtual environments and toolchains
        `<root>/workflows/<name>/`   — isolated cross-session cache owned by workflow `<name>`
    """

    root: Path

    @property
    def repos_dir(self) -> Path:
        """Return `<cache-dir>/repos` for shared Git repositories and worktree bases."""
        return self.root / "repos"

    @property
    def literature_dir(self) -> Path:
        """Return `<cache-dir>/literature` for reusable unpacked full-text papers and specs."""
        return self.root / "literature"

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
    companion_role_activity_kinds: ClassVar[Mapping[str, RoleActivityKind]] = {}
    # Role names eligible for inbound `sidecar-watchdog` `preempt_and_steer` and
    # `kick_and_respawn` actions. Read by `execute_watchdog_steers`, `execute_watchdog_kick`,
    # `sidecar-watchdog` target validation, and `forersi check` orchestration IR extraction.
    watchdog_preemptable_role_names: ClassVar[frozenset[str]] = frozenset()
    workflow_package_dir: ClassVar[Path | None] = None
    prompts_dirs: ClassVar[tuple[Path, ...]] = ()
    knowledge_bases: ClassVar[tuple[str | Path, ...]] = ()
    knowledge_base_dirs: ClassVar[tuple[Path, ...]] = ()
    skills: ClassVar[tuple[str | Path, ...]] = ()
    # Opening a saved session runs `run_workflow` in standby only when the workflow keeps its
    # team idle until `self.standby` clears; other workflows open the read-only viewer instead.
    supports_standby: ClassVar[bool] = False
    supports_progress_charts: ClassVar[bool] = False
    uses_resident_coordinator: ClassVar[bool] = False
    # Only workflows that operate directly on the launch repository checkout (such as
    # `ForersiMaintainWorkflow`) bind `agent_working_directory` to that checkout root; all other
    # workflows isolate CLI agents under `<user_state_dir>/session-cwds/<session_uuid>/`.
    binds_launch_repository_cwd: ClassVar[bool] = False
    PORTABLE_SNAPSHOT_MIN_INTERVAL_SECONDS: ClassVar[float] = 180.0
    COORDINATOR_ROTATE_REQUEST_NAME: ClassVar[str] = "coordinator_rotate.request"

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
        saved_record = read_session_workflow_record(self.session_directory)
        raw_saved_wd = saved_record.get("working_directory") if saved_record is not None else None
        self.working_directory: Path = (
            Path(raw_saved_wd).expanduser().resolve()
            if isinstance(raw_saved_wd, str)
            and raw_saved_wd.strip()
            and Path(raw_saved_wd).expanduser().is_dir()
            else Path.cwd().resolve()
        )
        (
            self.session_uuid,
            self.agent_working_directory,
            self.context_scope_root,
        ) = resolve_session_agent_working_directory(
            self.session_directory,
            binds_launch_repository_cwd=self.binds_launch_repository_cwd,
            launch_working_directory=self.working_directory,
            record=saved_record,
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
        self.session_skills_root: Path = session_skills_root(self.session_directory)
        self.session_skills: tuple[SnapshottedSkill, ...] = ()
        self.session_knowledge_bases_root: Path = session_knowledge_bases_root(
            self.session_directory
        )
        self.session_knowledge_bases: tuple[SnapshottedKnowledgeBase, ...] = ()
        self.custom_knowledge_base_dirs: tuple[Path, ...] = ()
        self._unsnapshotted_custom_kb_dirs: tuple[Path, ...] = ()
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
        self._initialize_session_skills()
        self._initialize_session_knowledge_bases()
        self.workgroups: Workgroups = Workgroups(self)
        self.terminal_session_name: str = self.session_directory.name
        self.subworkflow_pane_prefix: str | None = None
        self.active_workspace_id: str = ""
        self.resume = False
        self.subworkflow_reparse_task = False
        self.standby = False
        self.prior_state: WorkflowState | None = None
        self.on_resumed: Callable[[], None] | None = None
        self.operator_transcript_sigs: dict[str, tuple[tuple[str, int, int], ...]] = {}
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
        self.last_portable_snapshot_at: float | None = None
        self.portable_snapshot_task: asyncio.Task[None] | None = None
        self.last_published_states_entry: tuple[tuple[int, int] | None, str] | None = None
        self.standby_started_at: float = time.monotonic()
        self.workflow_started_monotonic: float = self.standby_started_at
        self.standby_last_client_check: float = 0.0
        self.standby_saw_terminal_server: bool = False
        self.standby_saw_attached_client: bool = False
        self.standby_unattached_since: float | None = None
        self.parent_usage_listener: Callable[[], None] | None = None
        self.parent_auth_listener: Callable[[str, bool], None] | None = None
        self.parent_active_work_target: tuple[BaseWorkflow, str] | None = None
        self.enclosing_parent_workflow: BaseWorkflow | None = None
        self.active_subworkflows: dict[str, BaseWorkflow] = {}
        self.auth_required_harnesses: set[str] = set()
        self.auth_badge_sync_tasks: set[asyncio.Task[None]] = set()

    def _workflow_skill_base_dir(self) -> Path:
        """Return the base directory used to resolve relative paths in `cls.skills`."""
        if self.workflow_package_dir is not None:
            return Path(self.workflow_package_dir).expanduser().resolve()
        with suppress(OSError, TypeError):
            return Path(inspect.getfile(type(self))).resolve().parent
        return Path.cwd().resolve()

    def _initialize_session_skills(self) -> None:
        """Resolve `cls.skills` + `config.skills` and materialize `<session>/runtime/skills/`."""
        has_existing = (self.session_skills_root / "skills").is_dir()
        resolved_list = []
        if self.skills:
            resolved_list.extend(
                resolve_skill_specs(self.skills, working_directory=self._workflow_skill_base_dir())
            )
        if self.config.skills:
            resolved_list.extend(
                resolve_skill_specs(self.config.skills, working_directory=Path.cwd().resolve())
            )
        if resolved_list:
            self.session_skills = snapshot_session_skills(
                self.session_directory,
                resolved_list,
                additive=has_existing,
            )
        elif has_existing:
            self.session_skills = load_snapshotted_session_skills(self.session_directory)
        else:
            self.session_skills = ()
        self._sync_scheduler_available_skills()

    def refresh_session_skills(
        self,
        extra_specs: Sequence[str | Path] = (),
        *,
        working_directory: Path | None = None,
    ) -> tuple[SnapshottedSkill, ...]:
        """Additively snapshot `extra_specs` into `<session>/runtime/skills/` (used by hot-switch overlays)."""
        if extra_specs:
            resolved_extra = resolve_skill_specs(
                extra_specs,
                working_directory=working_directory or self._workflow_skill_base_dir(),
            )
            self.session_skills = snapshot_session_skills(
                self.session_directory,
                resolved_extra,
                additive=True,
            )
            self._sync_scheduler_available_skills()
        return self.session_skills

    def _sync_scheduler_available_skills(self) -> None:
        """Publish active session skill slugs and names to `self.agent_scheduler` for allocation checks."""
        self.agent_scheduler.available_session_skill_names = frozenset(
            {
                *(skill.slug for skill in self.session_skills),
                *(skill.name for skill in self.session_skills),
            }
        )

    def discoverable_optional_skills(self) -> tuple[ResolvedSkill, ...]:
        """Return valid optional skills in `local/skills/` and `skills/` not yet snapshotted onto this session."""
        mounted_keys = {
            *(skill.slug.lower() for skill in self.session_skills),
            *(skill.name.lower() for skill in self.session_skills),
            *(str(Path(skill.source_directory).resolve()) for skill in self.session_skills),
        }
        discovered = discover_available_skills(self.working_directory)
        return tuple(
            item
            for item in discovered
            if item.slug.lower() not in mounted_keys
            and item.name.lower() not in mounted_keys
            and str(item.source_directory.resolve()) not in mounted_keys
        )

    def _initialize_session_knowledge_bases(self) -> None:
        """Resolve `cls.knowledge_bases`, custom `cls.knowledge_base_dirs`, and `config.knowledge_bases` into `<session>/runtime/knowledge/`."""
        has_existing = self.session_knowledge_bases_root.is_dir() and any(
            self.session_knowledge_bases_root.iterdir()
        )
        declared_specs_resolved: list[ResolvedKnowledgeBase] = []
        if self.knowledge_bases:
            declared_specs_resolved.extend(
                resolve_knowledge_base_specs(
                    self.knowledge_bases,
                    working_directory=self._workflow_skill_base_dir(),
                )
            )
        default_builtin_dirs = {
            resolve_builtin_knowledge_base_dir(item.name).resolve()
            for item in declared_specs_resolved
        } | {item.source_directory.resolve() for item in declared_specs_resolved}

        custom_dirs: list[Path] = []
        custom_resolved: list[ResolvedKnowledgeBase] = []
        unsnapshotted_custom: list[Path] = []
        for raw_dir in self.knowledge_base_dirs:
            resolved_dir = Path(raw_dir).expanduser().resolve()
            if resolved_dir in default_builtin_dirs or resolved_dir in custom_dirs:
                continue
            custom_dirs.append(resolved_dir)
            if is_knowledge_tree_leaf_dir(resolved_dir):
                try:
                    custom_resolved.extend(
                        resolve_knowledge_base_specs(
                            (resolved_dir,),
                            working_directory=self._workflow_skill_base_dir(),
                        )
                    )
                except ValueError:
                    unsnapshotted_custom.append(resolved_dir)
            elif resolved_dir.is_dir():
                unsnapshotted_custom.append(resolved_dir)
        self.custom_knowledge_base_dirs = tuple(custom_dirs)
        self._unsnapshotted_custom_kb_dirs = tuple(unsnapshotted_custom)

        cli_resolved: list[ResolvedKnowledgeBase] = []
        if self.config.knowledge_bases:
            cli_resolved.extend(
                resolve_knowledge_base_specs(
                    self.config.knowledge_bases,
                    working_directory=Path.cwd().resolve(),
                )
            )

        resolved_list = [*custom_resolved, *declared_specs_resolved, *cli_resolved]
        if resolved_list:
            self.session_knowledge_bases = snapshot_session_knowledge_bases(
                self.session_directory,
                resolved_list,
                additive=has_existing,
            )
            self.session_knowledge_bases_root = session_knowledge_bases_root(self.session_directory)
        elif has_existing:
            self.session_knowledge_bases = load_snapshotted_session_knowledge_bases(
                self.session_directory
            )
        else:
            self.session_knowledge_bases = ()
        self._sync_scheduler_available_knowledge_bases()

    def effective_knowledge_base_roots(self) -> tuple[Path, ...]:
        """Return ordered read-only `KnowledgeBase.builtin_roots` backed by session snapshots and custom overlays."""
        return tuple(
            dict.fromkeys(
                (
                    *(kb.directory for kb in self.session_knowledge_bases),
                    *self._unsnapshotted_custom_kb_dirs,
                )
            )
        )

    def refresh_session_knowledge_bases(
        self,
        extra_specs: Sequence[str | Path] = (),
        *,
        working_directory: Path | None = None,
    ) -> tuple[SnapshottedKnowledgeBase, ...]:
        """Additively snapshot `extra_specs` into `<session>/runtime/knowledge/` and refresh live views."""
        if extra_specs:
            resolved_extra = resolve_knowledge_base_specs(
                extra_specs,
                working_directory=working_directory or self._workflow_skill_base_dir(),
            )
            self.session_knowledge_bases = snapshot_session_knowledge_bases(
                self.session_directory,
                resolved_extra,
                additive=True,
            )
            self.session_knowledge_bases_root = session_knowledge_bases_root(self.session_directory)
            self._sync_scheduler_available_knowledge_bases()
            self.on_session_knowledge_bases_refreshed()
        return self.session_knowledge_bases

    def on_session_knowledge_bases_refreshed(self) -> None:
        """Optional hook invoked after `refresh_session_knowledge_bases` updates session snapshots."""

    def _sync_scheduler_available_knowledge_bases(self) -> None:
        """Publish active session knowledge package slugs and names to `self.agent_scheduler`."""
        self.agent_scheduler.available_session_knowledge_base_names = frozenset(
            {
                *(kb.slug for kb in self.session_knowledge_bases),
                *(kb.name for kb in self.session_knowledge_bases),
            }
        )

    def discoverable_optional_knowledge_bases(self) -> tuple[ResolvedKnowledgeBase, ...]:
        """Return valid optional knowledge packages in `local/knowledge/` and `knowledge/` not yet snapshotted onto this session."""
        mounted_keys = {
            *(kb.slug.lower() for kb in self.session_knowledge_bases),
            *(kb.name.lower() for kb in self.session_knowledge_bases),
            *(
                str(Path(kb.source_directory).resolve())
                for kb in self.session_knowledge_bases
                if kb.source_directory
            ),
        }
        layer_dedicated_builtins = frozenset({"rsi-default", "forersi-maintain"})
        discovered = discover_available_knowledge_bases(working_directory=self.working_directory)
        return tuple(
            item
            for item in discovered
            if not (item.origin == "builtin" and item.slug.lower() in layer_dedicated_builtins)
            and item.slug.lower() not in mounted_keys
            and item.name.lower() not in mounted_keys
            and str(item.source_directory.resolve()) not in mounted_keys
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

    async def run(self, workspace_id: str) -> WorkflowState:
        """Execute `run_workflow`, drain `subflow_tasks`, and close all agent sessions concurrently.

        Called by `WorkflowRunner.run` while `self.tool_mcp_host` is serving role tools.
        """
        outcome: WorkflowState | None = None
        failed = False
        self.active_workspace_id = workspace_id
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
                        self.mark_session_stopping_mode("pause")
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
                self.mark_session_stopping_mode("pause")
                self.publish_agent_states(paused_all=True)
            if self.workgroups:
                results = await asyncio.gather(
                    *(workgroup.close_members() for workgroup in tuple(self.workgroups.values())),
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
                if (
                    self.portable_snapshot_task is not None
                    and not self.portable_snapshot_task.done()
                ):
                    with suppress(OSError, sqlite3.Error, asyncio.CancelledError):
                        await self.portable_snapshot_task
                with suppress(OSError, sqlite3.Error):
                    from forersi.workflow_runtimes.session_snapshots import (
                        snapshot_portable_harness_storage,
                    )

                    await asyncio.to_thread(
                        snapshot_portable_harness_storage, self.session_directory
                    )
                    self.last_portable_snapshot_at = time.monotonic()
                await self.mount_post_run_transcript_panes(workspace_id, paused=final_paused)
        return outcome or WorkflowState.COMPLETED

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

    def bind_reference_sessions(self, reference_sessions: Sequence[ReferenceSession]) -> None:
        """Bind read-only prior sessions supplied via `--reference` and inherit their snapshotted skills and knowledge bases."""
        self.reference_sessions = tuple(reference_sessions)
        existing_keys = {
            *(skill.slug.lower() for skill in self.session_skills),
            *(skill.name.lower() for skill in self.session_skills),
            *(str(Path(skill.source_directory).resolve()) for skill in self.session_skills),
        }
        inherited_dirs: list[Path] = []
        for ref in self.reference_sessions:
            for snap in load_snapshotted_session_skills(ref.directory):
                if (
                    snap.skill_file.is_file()
                    and snap.slug.lower() not in existing_keys
                    and snap.name.lower() not in existing_keys
                    and snap.directory not in inherited_dirs
                ):
                    inherited_dirs.append(snap.directory)
        if inherited_dirs:
            with suppress(OSError, ValueError):
                self.refresh_session_skills(inherited_dirs)

        existing_kb_keys = {
            *(kb.slug.lower() for kb in self.session_knowledge_bases),
            *(kb.name.lower() for kb in self.session_knowledge_bases),
            *(
                str(Path(kb.source_directory).resolve())
                for kb in self.session_knowledge_bases
                if kb.source_directory
            ),
        }
        inherited_kbs: list[ResolvedKnowledgeBase] = []
        for ref in self.reference_sessions:
            for snap_kb in load_snapshotted_session_knowledge_bases(ref.directory):
                if (
                    is_knowledge_tree_leaf_dir(snap_kb.directory)
                    and snap_kb.slug.lower() not in existing_kb_keys
                    and snap_kb.name.lower() not in existing_kb_keys
                ):
                    existing_kb_keys.add(snap_kb.slug.lower())
                    existing_kb_keys.add(snap_kb.name.lower())
                    inherited_kbs.append(
                        ResolvedKnowledgeBase(
                            slug=snap_kb.slug,
                            name=snap_kb.name,
                            description=snap_kb.description,
                            domain_count=snap_kb.domain_count,
                            meta_count=snap_kb.meta_count,
                            source_directory=snap_kb.directory,
                            origin=snap_kb.origin,
                        )
                    )
        if inherited_kbs:
            with suppress(OSError, ValueError):
                self.session_knowledge_bases = snapshot_session_knowledge_bases(
                    self.session_directory,
                    inherited_kbs,
                    additive=True,
                )
                self.session_knowledge_bases_root = session_knowledge_bases_root(
                    self.session_directory
                )
                self._sync_scheduler_available_knowledge_bases()
                self.on_session_knowledge_bases_refreshed()

    def has_progress_charts(self) -> bool:
        """Return whether this workflow produces or proxies numeric benchmark progress charts."""
        return self.supports_progress_charts

    def save_checkpoint(self) -> None:
        """Persist workflow-specific checkpoint state to disk (overridden by stateful subclasses)."""

    def paused_checkpoint_members(self) -> set[tuple[str, str]]:
        """Return `(workgroup_name, agent_name)` pairs active at pause when not `COMPLETED`."""
        return set()

    def saved_live_member_states(self) -> dict[tuple[str, str], str]:
        """Return `(workgroup_name, agent_name) -> state` for active checkpointed members on resume."""
        return {}

    def uninstantiated_member_state_entries(
        self,
        *,
        paused_all: bool = False,
    ) -> Sequence[dict[str, object]]:
        """Return `agent_states.json` member entries for active checkpointed members not yet instantiated."""
        _ = paused_all
        return ()

    def saved_workgroup_member_names(self, workgroup_name: str) -> tuple[str, ...]:
        """Return saved member names belonging to `workgroup_name` awaiting lazy re-instantiation."""
        group = self.workgroups.workgroups_by_name.get(workgroup_name)
        if group is None:
            return ()
        return tuple(
            dict.fromkeys(
                name
                for name in (*group.saved_member_names, *group.saved_agent_names.values())
                if name
            )
        )

    def team_root_workflow(self) -> BaseWorkflow:
        """Return the enclosing root workflow owning shared team messaging across attached sidecars."""
        root: BaseWorkflow = self
        seen: set[int] = {id(root)}
        while (
            root.enclosing_parent_workflow is not None
            and id(root.enclosing_parent_workflow) not in seen
        ):
            root = root.enclosing_parent_workflow
            seen.add(id(root))
        return root

    def iter_team_workflows(self) -> tuple[BaseWorkflow, ...]:
        """Return `(root, *attached_subworkflows)` participating in shared team roster and messaging."""
        root = self.team_root_workflow()
        ordered: list[BaseWorkflow] = [root]
        queue: list[BaseWorkflow] = [root]
        seen: set[int] = {id(root)}
        while queue:
            current = queue.pop(0)
            for child in tuple(current.active_subworkflows.values()):
                if child.shutting_down or child.storage_abandoned or id(child) in seen:
                    continue
                seen.add(id(child))
                ordered.append(child)
                queue.append(child)
        return tuple(ordered)

    def notify_team_message_received(self, *, direct: bool, urgent: bool) -> None:
        """Optional hook waking an event-driven attached subworkflow when addressed by teammates."""
        _ = direct, urgent

    def extra_role_tools(self, agent: BaseAgent) -> Sequence[AgentTool]:
        """Return additional workflow-bound MCP tools registered on `agent` alongside its core tools."""
        _ = agent
        return ()

    def compaction_reanchor_paths(self, agent: BaseAgent) -> tuple[Path, ...]:
        """Return optional workflow reference files to re-read after compaction or context rotation."""
        _ = agent
        return ()

    def handoff_sections(self, agent: BaseAgent) -> tuple[HandoffSection, ...]:
        """Return optional `(heading, lines)` sections included in `agent`'s rotation handoff card."""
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

    @classmethod
    def declared_role_activity_kinds(cls) -> dict[str, RoleActivityKind]:
        """Return `{role_name: RoleActivityKind}` declared by `agent_roles` and companion sidecars."""
        kinds: dict[str, RoleActivityKind] = {
            role_name: role_cls.activity_kind for role_name, role_cls in cls.agent_roles.items()
        }
        for comp_name in sorted(cls.companion_role_names):
            if comp_name in kinds:
                continue
            if comp_name in cls.companion_role_activity_kinds:
                kinds[comp_name] = cls.companion_role_activity_kinds[comp_name]
                continue
            with suppress(Exception):
                from forersi.workflow_runtimes.loader import load_workflow_class

                sidecar_cls = load_workflow_class(f"sidecar-{comp_name.lower()}")
                comp_role_cls = sidecar_cls.agent_roles.get(comp_name)
                if comp_role_cls is not None:
                    kinds[comp_name] = comp_role_cls.activity_kind
        return kinds

    def team_graph_metadata(self) -> dict[str, object]:
        """Return optional workflow-neutral pool queues and cross-pool links for `AgentTeamGraph`.

        Custom workflows and meta-workflows may return `{"pool_queues": {workgroup: [label, ...]},
        "active_links": [{"from_workgroup": src, "to_workgroup": dst}, ...]}` so `Work progress`
        renders arbitrary pool topologies and live collaboration wires without hardcoded role names.
        """
        return {}

    @classmethod
    def resolve_coupled_inner_workflow_spec(
        cls,
        *,
        task_text: str = "",
        reference_workflow_specs: Sequence[str] = (),
    ) -> str | None:
        """Return the inner workflow spec supervised by an outer meta-workflow, or `None`."""
        _ = task_text, reference_workflow_specs
        return None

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
                auto_compact_tokens=saved_team.effective_auto_compact_tokens,
                specialty=chosen.specialty,
                skills=chosen.skills,
                knowledge_bases=chosen.knowledge_bases,
            )
        return configs

    def resolve_saved_member_agent_config(
        self,
        role_name: str,
        agent_name: str,
        *,
        preferred_harness: str | None = None,
    ) -> AgentConfig | None:
        """Resolve slice-accurate `AgentConfig` (with atomic `(harness, model, effort)`, `specialty`, `skills`, and `knowledge_bases`) for a saved member."""
        task_store = getattr(self, "task", None)
        existing_revision = (
            getattr(task_store, "current_task", None) if task_store is not None else None
        )
        if existing_revision is None:
            return None
        default_harness = self.config.harness_or_default
        canonical_default = canonical_harness_name(default_harness)
        target_canonical = (
            canonical_harness_name(preferred_harness)
            if preferred_harness and preferred_harness.strip()
            else None
        )
        saved_team = existing_revision.task_submission.agent_team
        eff_fn = getattr(self, "effective_team_roles", None)
        role_map = eff_fn(saved_team.roles) if callable(eff_fn) else saved_team.roles
        raw_role_allocs = list(role_map.get(role_name, ()))
        allocations = [a for a in raw_role_allocs if a.quota != 0]
        if target_canonical is not None:
            matching_nonzero = [
                a
                for a in allocations
                if canonical_harness_name(a.harness or canonical_default) == target_canonical
            ]
            if matching_nonzero:
                allocations = matching_nonzero
            else:
                matching_any_role = [
                    a
                    for a in raw_role_allocs
                    if canonical_harness_name(a.harness or canonical_default) == target_canonical
                ]
                if matching_any_role:
                    allocations = matching_any_role
                else:
                    donor_match = next(
                        (
                            a
                            for donor_allocs in role_map.values()
                            for a in donor_allocs
                            if canonical_harness_name(a.harness or canonical_default)
                            == target_canonical
                        ),
                        None,
                    )
                    if donor_match is not None:
                        return AgentConfig(
                            harness=donor_match.harness or target_canonical,
                            model=donor_match.model,
                            effort=donor_match.effort,
                            max_subagents=donor_match.max_subagents,
                            auto_compact_tokens=saved_team.effective_auto_compact_tokens,
                        )
                    return None
        if not allocations:
            fallback_cfg = self.saved_standby_role_configs().get(role_name)
            if (
                fallback_cfg is not None
                and target_canonical is not None
                and canonical_harness_name(fallback_cfg.harness) != target_canonical
            ):
                return None
            return fallback_cfg
        from forersi.agent_runtimes.usage_store import parse_member_seat_and_generation

        _, seat_num, _ = parse_member_seat_and_generation(agent_name)
        slot_number: int | None = seat_num if seat_num >= 1 else None
        chosen = allocations[0]
        if slot_number is not None and len(allocations) > 1:
            running = 0
            for alloc in allocations:
                if alloc.quota == "unlimited":
                    chosen = alloc
                    break
                running += int(alloc.quota)
                if slot_number <= running:
                    chosen = alloc
                    break
            else:
                chosen = allocations[-1]
        return AgentConfig(
            harness=chosen.harness or default_harness,
            model=chosen.model,
            effort=chosen.effort,
            max_subagents=chosen.max_subagents,
            auto_compact_tokens=saved_team.effective_auto_compact_tokens,
            specialty=chosen.specialty,
            skills=chosen.skills,
            knowledge_bases=chosen.knowledge_bases,
        )

    async def should_exit_unattached_standby(self, *, is_active: bool) -> bool:
        """Return `True` when an unactivated standby host loses all attached terminal clients."""
        if not self.standby or is_active:
            return False
        now = time.monotonic()
        check_interval = (
            2.0
            if (self.standby_saw_attached_client and self.standby_unattached_since is None)
            else 0.5
        )
        if now - self.standby_last_client_check < check_interval:
            return False
        self.standby_last_client_check = now
        from forersi.utils.terminal import terminal_attached_clients

        attached = await terminal_attached_clients(self.terminal_session_name)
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
    def render_session_report(
        cls,
        pool: ExplorationPool,
        goal: str,
        *,
        outcome: str | None = None,
        usage: SessionUsageSummary | None = None,
        knowledge_base: KnowledgeBase | None = None,
        selecting_focuses: Sequence[str] = (),
        write_brief: bool = True,
    ) -> None:
        """Render `<session>/report.md` (and optional `frontier_brief.md`) via the default report publisher."""
        from forersi.reporting.task_report import write_task_report

        write_task_report(
            pool,
            goal,
            outcome=outcome,
            usage=usage,
            knowledge_base=knowledge_base,
            selecting_focuses=selecting_focuses,
            write_brief=write_brief,
        )

    @classmethod
    def render_session_frontier_brief(
        cls,
        pool: ExplorationPool,
        goal: str,
        *,
        outcome: str | None = None,
        usage: SessionUsageSummary | None = None,
        knowledge_base: KnowledgeBase | None = None,
        selecting_focuses: Sequence[str] = (),
    ) -> None:
        """Render `<session>/explorations/frontier_brief.md` via the default brief publisher."""
        from forersi.reporting.frontier_brief import write_frontier_brief

        write_frontier_brief(
            pool,
            goal,
            outcome=outcome,
            usage=usage,
            knowledge_base=knowledge_base,
            selecting_focuses=selecting_focuses,
        )

    @classmethod
    async def cleanup_stopped_session_resources(
        cls,
        session_directory: Path,
        *,
        reason: str,
        retire: bool = False,
    ) -> None:
        """Release persisted background or external session resources on explicit stop or delete."""
        from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

        sub_root = session_directory / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
        if not sub_root.is_dir():
            return
        resolved_self = (
            session_directory.resolve() if session_directory.exists() else session_directory
        )
        with suppress(OSError):
            child_dirs = [
                entry
                for entry in sorted(sub_root.iterdir())
                if entry.is_dir() and not entry.is_symlink()
            ]
        for child_dir in child_dirs:
            if child_dir.resolve() == resolved_self:
                continue
            child_cls = WorkflowRunner.resolve_saved_workflow_class(child_dir)
            await child_cls.cleanup_stopped_session_resources(
                child_dir,
                reason=reason,
                retire=retire,
            )

    @classmethod
    async def finalize_paused_session_stop(cls, session_directory: Path, reason: str) -> None:
        """Finalize an already-paused session offline when the user terminates it from the UI."""
        from forersi.workflow_runtimes.exploration_pool import (
            ACTIVE_EXPLORATION_STATUSES,
            ExplorationPool,
        )
        from forersi.workflow_runtimes.knowledge_base import (
            KnowledgeBase,
            discover_persisted_session_knowledge_roots,
        )
        from forersi.workflow_runtimes.task import Task
        from forersi.workflow_runtimes.workflow_runner import WorkflowRunner
        from forersi.workflow_runtimes.workspace_reclamation import (
            reclaim_retired_workspaces,
        )

        task = Task(session_directory, auto_start_clock=False)
        if task.current_task is None:
            return
        stop = task.record_operator_stop(reason.strip())
        pool = ExplorationPool(
            session_directory,
            elapsed_clock=lambda: task.elapsed_seconds,
        )
        pool.clear_open_active_work_spans()
        for item in pool.list():
            if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                baseline_ok = not item.experiment_spec or any(
                    m.status == "valid" for m in item.measurements
                )
                status = (
                    "mature" if item.exploration_id == BASELINE_ID and baseline_ok else "retired"
                )
                pool.update(item.exploration_id, status=status, branch_stop_reason=stop.reason)
        await cls.cleanup_stopped_session_resources(
            session_directory,
            reason=f"Workflow finalized (operator): {stop.reason}",
            retire=True,
        )

        def _finalize_on_disk() -> None:
            reclaim_retired_workspaces(
                pool,
                session_directory / WorkflowConfig.WORKSPACES_DIR_NAME,
            )
            record_path = (
                WorkflowRunner.runtime_directory(session_directory)
                / WorkflowConfig.SESSION_RECORD_NAME
            )
            if record_path.is_file():
                with suppress(OSError, UnicodeError, json.JSONDecodeError):
                    record = json.loads(record_path.read_text(encoding="utf-8"))
                    record["state"] = WorkflowState.STOPPED.value
                    record["stop_reason"] = stop.reason
                    write_private_text(record_path, json.dumps(record, indent=2) + "\n")
            persisted_roots = discover_persisted_session_knowledge_roots(session_directory)
            builtin_roots = persisted_roots or tuple(getattr(cls, "knowledge_base_dirs", ()))
            assert task.current_task is not None
            cls.render_session_report(
                pool,
                task.current_task.task_submission.goal,
                outcome=stop.reason,
                knowledge_base=KnowledgeBase(session_directory, builtin_roots=builtin_roots),
            )

        await asyncio.to_thread(_finalize_on_disk)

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
                        else monotonic_max_token_usage(existing_wm, member.usage)
                    )

    def active_work_pool(self) -> ExplorationPool | None:
        """Return the owning `ExplorationPool` for per-node active work tracking, if any."""
        if self.storage_abandoned:
            return None
        attached_parent = getattr(self, "attached_parent", None)
        if isinstance(attached_parent, BaseWorkflow) and attached_parent is not self:
            return None if attached_parent.storage_abandoned else attached_parent.active_work_pool()
        if not getattr(self, "owns_exploration_pool", True):
            return None
        return getattr(self, "exploration_pool", None)

    def sample_active_work_clock(self) -> float:
        """Return pause-excluded active session seconds, delegating attached sidecars to their parent."""
        attached_parent = getattr(self, "attached_parent", None)
        if isinstance(attached_parent, BaseWorkflow) and attached_parent is not self:
            return attached_parent.sample_active_work_clock()
        task_elapsed = getattr(getattr(self, "task", None), "elapsed_seconds", None)
        if isinstance(task_elapsed, int | float) and not isinstance(task_elapsed, bool):
            return max(0.0, float(task_elapsed))
        pool = self.active_work_pool()
        if pool is not None and (elapsed := pool.sample_elapsed_seconds()) is not None:
            return elapsed
        return max(0.0, time.monotonic() - self.workflow_started_monotonic)

    def begin_member_active_work(
        self,
        node_ids: Sequence[str],
        *,
        started_at_elapsed: float | None = None,
    ) -> tuple[str, ...]:
        """Open a live 1D active-work span when a turn segment is bound to a single node."""
        pool = self.active_work_pool()
        clean_ids = tuple(dict.fromkeys(nid for nid in node_ids if nid))
        if pool is None or self.storage_abandoned or not clean_ids:
            return ()
        if len(clean_ids) == 1:
            pool.begin_active_work_span(clean_ids[0], started_at_elapsed=started_at_elapsed)
        return clean_ids

    def end_member_active_work_span(
        self,
        node_id: str,
        *,
        ended_at_elapsed: float | None = None,
    ) -> None:
        """Close one live 1D turn active-work span reference on `node_id`."""
        pool = self.active_work_pool()
        if pool is None or self.storage_abandoned or not node_id:
            return
        pool.end_active_work_span(node_id, ended_at_elapsed=ended_at_elapsed)

    def begin_parent_subworkflow_active_work(self) -> bool:
        """Open one 1D active-work span reference on any bound parent-workflow exploration node."""
        target = self.parent_active_work_target
        if target is None or self.storage_abandoned:
            return False
        parent_workflow, parent_node_id = target
        if parent_workflow.storage_abandoned:
            return False
        parent_pool = parent_workflow.active_work_pool()
        if parent_pool is None:
            return False
        parent_pool.begin_active_work_span(parent_node_id)
        return True

    def end_parent_subworkflow_active_work(self) -> None:
        """Close one 1D active-work span reference on any bound parent-workflow exploration node."""
        target = self.parent_active_work_target
        if target is None or self.storage_abandoned:
            return
        parent_workflow, parent_node_id = target
        if parent_workflow.storage_abandoned:
            return
        parent_pool = parent_workflow.active_work_pool()
        if parent_pool is None:
            return
        parent_pool.end_active_work_span(parent_node_id)

    def credit_multi_node_segment(
        self,
        node_ids: Sequence[str],
        *,
        started_clock: float,
        ended_clock: float,
        earliest_started_at: float | None = None,
    ) -> dict[str, float]:
        """Credit a multi-node (or one-shot) turn segment `[started_clock, ended_clock]` without 1D span overlap."""
        pool = self.active_work_pool()
        clean_ids = tuple(dict.fromkeys(nid for nid in node_ids if nid))
        elapsed = max(0.0, float(ended_clock) - float(started_clock))
        if pool is None or self.storage_abandoned or not clean_ids or elapsed <= 0.0:
            return {}
        share = elapsed / len(clean_ids)
        credited: dict[str, float] = {}
        for node_id in clean_ids:
            claimed = pool.claim_active_work_segment(
                node_id,
                float(started_clock),
                float(ended_clock),
                max_seconds=share,
                earliest_started_at=earliest_started_at,
            )
            if claimed > 0.0:
                credited[node_id] = claimed
        return credited

    def activity_log_runtime_directory(self) -> Path | None:
        """Return the runtime directory owning `activity.jsonl` (delegating attached sidecars to parent)."""
        attached_parent = getattr(self, "attached_parent", None)
        if isinstance(attached_parent, BaseWorkflow) and attached_parent is not self:
            if attached_parent.storage_abandoned:
                return None
            return attached_parent.activity_log_runtime_directory()
        if self.storage_abandoned:
            return None
        return self.runtime_directory

    def record_member_activity_span(
        self,
        agent: BaseAgent,
        *,
        step: str,
        node_ids: Sequence[str],
        started_clock: float,
        ended_clock: float,
        is_intervention: bool = False,
    ) -> None:
        """Persist one completed `[started_clock, ended_clock]` turn/segment interval to `activity.jsonl`."""
        target_runtime = self.activity_log_runtime_directory()
        if target_runtime is None or ended_clock <= started_clock:
            return
        append_activity_record(
            target_runtime,
            ActivityRecord(
                workgroup=agent.workgroup.workgroup_name,
                agent=agent.agent_name,
                role=agent.role_name,
                kind=agent.activity_kind,
                step=step,
                node_ids=tuple(dict.fromkeys(nid for nid in node_ids if nid)),
                start_seconds=started_clock,
                end_seconds=ended_clock,
                is_intervention=is_intervention,
            ),
        )

    def on_member_turn_attempt_started(self, agent: BaseAgent | None = None) -> None:
        """Run workflow-level pre-attempt accounting hooks when an agent turn attempt begins."""
        _ = agent

    def on_member_step_active_work_finished(
        self,
        agent: BaseAgent | None = None,
        *,
        unsynced_credited_by_node: Mapping[str, float] | None = None,
    ) -> None:
        """Run workflow-level cleanup hooks when an agent step or cycle scope exits."""
        _ = agent, unsynced_credited_by_node

    def on_member_turn_attempt_finished(
        self,
        agent: BaseAgent | None = None,
        *,
        credited_by_node: Mapping[str, float],
        started_clock: float,
        ended_clock: float,
    ) -> None:
        """Run workflow-level post-attempt hooks when an agent turn attempt settles."""
        _ = agent, credited_by_node, started_clock, ended_clock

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
            self.seed_runtime_model_from_usage(agent, matched.active_prompt_trace)
            observe_prompt = getattr(agent, "observe_turn_prompt_tokens", None)
            if callable(observe_prompt):
                trace = matched.active_prompt_trace
                if trace is not None and (
                    trace.latest_prompt_tokens > 0
                    or trace.compaction_events > 0
                    or trace.call_count > 0
                ):
                    observe_prompt(
                        trace.latest_prompt_tokens,
                        compaction_events=trace.compaction_events,
                        call_count=trace.call_count,
                        conversation_key=trace.conversation_key,
                    )
                elif trace is None:
                    latest_prompt = latest_member_prompt_tokens(
                        self.session_directory,
                        workgroup_name,
                        agent_name,
                        short_harness,
                    )
                    if latest_prompt > 0:
                        observe_prompt(latest_prompt)
            wm_key = f"{matched.workgroup}/{matched.agent}/{matched.harness}"
            previous = self.member_usage_watermarks.get(wm_key, TokenUsage())
            delta = matched.usage.subtract(previous)
            if delta.total_tokens <= 0 and delta.cost_usd <= 0.0:
                if wm_key not in self.member_usage_watermarks:
                    self.member_usage_watermarks[wm_key] = matched.usage
                updated_idle = self.build_cached_usage_summary()
                self.cached_usage_summary = updated_idle
                self.notify_usage_listeners(updated_idle)
                return

            self.member_usage_watermarks[wm_key] = matched.usage
            clean_ids = tuple(dict.fromkeys(nid for nid in node_ids if nid))
            if clean_ids:
                for node_id, share in zip(clean_ids, delta.split(len(clean_ids)), strict=True):
                    self.by_node_usage[node_id] = self.by_node_usage.get(node_id, TokenUsage()).add(
                        share
                    )
            updated = self.build_cached_usage_summary()
            self.cached_usage_summary = updated
            if not updated.is_empty:
                self.persist_usage_coalesced(updated)
            self.notify_usage_listeners(updated)

    def resolved_live_active_seconds(self) -> float | None:
        """Return active `Task` elapsed seconds when positive, else cached `active_seconds`."""
        task_store = getattr(self, "task", None)
        live_active = int(task_store.elapsed_seconds) if task_store is not None else 0
        if live_active > 0:
            return live_active
        return (
            self.cached_usage_summary.active_seconds
            if self.cached_usage_summary is not None
            else None
        )

    def build_cached_usage_summary(self) -> SessionUsageSummary:
        """Assemble a `SessionUsageSummary` from in-memory cached members, nodes, and watermarks."""
        return build_session_usage_summary(
            tuple(self.cached_member_usages.values()),
            by_node=self.by_node_usage,
            member_watermarks=self.member_usage_watermarks,
            active_seconds=self.resolved_live_active_seconds(),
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

    @staticmethod
    def seed_runtime_model_from_usage(agent: BaseAgent, trace: PromptTokenTrace | None) -> None:
        """Seed `live_model_selection` from the root transcript model while preserving `--effort`."""
        runtime = agent.agent_runtime
        if (
            trace is None
            or not trace.root_model
            or not isinstance(runtime, AgentRuntime)
            or runtime.live_model_selection is not None
        ):
            return
        runtime.record_model_selection(trace.root_model, runtime.agent_config.effort)

    @staticmethod
    def _configured_model_verified_in_history(
        configured_model: str | None,
        recorded_models: Sequence[str],
    ) -> bool:
        """Return whether `configured_model` already completed historical calls in `recorded_models`."""
        if not recorded_models:
            return False
        if not configured_model or not configured_model.strip():
            return True
        from forersi.agent_runtimes.account_profiles import models_match_quota_key
        from forersi.agent_runtimes.pricing import pricing_slug_candidates

        configured_slugs = set(pricing_slug_candidates(configured_model))
        for recorded in recorded_models:
            if not recorded:
                continue
            if models_match_quota_key(configured_model, recorded):
                return True
            if configured_slugs and not configured_slugs.isdisjoint(
                pricing_slug_candidates(recorded)
            ):
                return True
        return False

    def hydrate_member_prompt_trace(self, agent: BaseAgent) -> None:
        """Seed `agent`'s active conversation prompt metrics and model verification from disk on resume."""
        if self.storage_abandoned:
            return
        with suppress(OSError, ValueError):
            matched = collect_single_member_usage(
                self.session_directory,
                workgroup=agent.workgroup.workgroup_name,
                agent=agent.agent_name,
                harness=normalize_short_harness(agent.agent_runtime.harness_name),
                role_names=self.agent_roles.keys(),
            )
            trace = matched.active_prompt_trace if matched is not None else None
            self.seed_runtime_model_from_usage(agent, trace)
            if (
                matched is not None
                and matched.usage.total_tokens > 0
                and self._configured_model_verified_in_history(
                    agent.agent_runtime.agent_config.model,
                    matched.models,
                )
            ):
                agent.model_verified = True
            if trace is not None and (
                trace.latest_prompt_tokens > 0
                or trace.compaction_events > 0
                or trace.call_count > 0
            ):
                agent.seed_active_prompt_trace(
                    latest_prompt_tokens=trace.latest_prompt_tokens,
                    peak_prompt_tokens=trace.peak_prompt_tokens,
                    compaction_events=trace.compaction_events,
                    call_count=trace.call_count,
                    conversation_key=trace.conversation_key,
                )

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

            updated = self.build_cached_usage_summary()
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
        return list_workflow_team_members(
            self,
            caller=caller,
            role=role,
            workgroup=workgroup,
            node_id=node_id,
            include_retired=include_retired,
        )

    async def deliver_agent_notice(
        self,
        agent: BaseAgent,
        message: str,
        *,
        sender: BaseAgent | str | None = None,
        steer: bool = False,
        coalesce_key: str | None = None,
        recipient: str | None = None,
    ) -> bool:
        """Queue `message` into `agent`'s inbox by default, or steer mid-turn only when `steer=True`."""
        from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
        from forersi.workflow_runtimes.step_tools import format_direct_speaker_note
        from forersi.workflow_runtimes.turn_errors import TURN_RUNTIME_EXCEPTIONS

        sender_label = BaseAgent.sender_label(sender)
        if steer and agent.state == AgentState.RUNNING:
            steered_msg = format_direct_speaker_note(sender_label, message, multi_speaker=False)
            try:
                async with asyncio.timeout(5.0):
                    if await agent.send_message(steered_msg, mode="steer", sender=sender):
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
            agent.add_to_inbox(
                message,
                sender=sender,
                coalesce_key=coalesce_key,
                recipient=recipient,
            )
            self.save_checkpoint()
            return True
        return False

    async def send_team_message(
        self,
        *,
        sender: BaseAgent,
        scope: SharedVisibilityScope = "member",
        message: str,
        target: str | None = None,
        urgent: bool = False,
    ) -> dict[str, object]:
        """Persist a scoped message and deliver point-to-point `scope="member"` notices.

        Visibility and delivery contract:
            - Worker execution roles (`Explorer`, `Experimenter`, `Maintainer`, `Curator`, and any
              non-orchestration/non-oversight role) are restricted strictly to 1-to-1
              `scope="member"` when a specific teammate's immediate action is required; calls with
              `scope="global"` or `"workgroup"` are declined without writing broadcast files so
              shared findings stay in `record.md`, `target_profile.md`, and `experiment_runbook.md`.
            - `scope="member"` writes `shared/messages/direct/<wg>--<agent>.md` and delivers into
              the single addressed teammate's inbox (`<workgroup>/<agent>` or unambiguous `<agent>`).
            - `scope="global"` / `"workgroup"` (orchestration and oversight roles only) write
              statically to `shared/messages/` without fanning out into worker inboxes.
        """
        if scope not in ("global", "workgroup", "member"):
            raise ValueError("scope must be one of: 'global', 'workgroup', 'member'.")
        clean_msg = normalize_team_message_newlines(message).strip()
        if not clean_msg:
            raise ValueError("message must be non-empty.")
        if len(clean_msg) > 4000:
            raise ValueError(
                "message exceeds 4000 characters; write detailed artifacts under `<session>/shared/` "
                "and reference the file path in your message."
            )

        sender_id = sender.get_full_name()
        delivered_to: list[str] = []
        team_workflows = self.iter_team_workflows()
        root_wf = team_workflows[0]

        def is_entry_or_coordinator(candidate: BaseAgent) -> bool:
            return (
                candidate.agent_runtime.operator_chat_owned or candidate.role_name == "Coordinator"
            )

        def is_orchestration_or_oversight(candidate: BaseAgent) -> bool:
            return is_entry_or_coordinator(candidate) or candidate.activity_kind in (
                "coordinating",
                "supervising",
                "oversight",
            )

        if scope != "member" and not is_orchestration_or_oversight(sender):
            return {
                "delivered": False,
                "scope": scope,
                "delivered_to": [],
                "guidance": (
                    "Execution roles only use 1-to-1 `scope='member'` with a specific "
                    "`target='<workgroup>/<member>'` when that single teammate must take concrete "
                    "action. Record shared findings, falsifications, and harness updates on disk "
                    "in `record.md`, `shared/target_profile.md`, or `shared/experiment_runbook.md`."
                ),
            }

        def iter_searchable_groups() -> list[tuple[BaseWorkflow, Workgroup]]:
            pairs: list[tuple[BaseWorkflow, Workgroup]] = []
            for owner_wf in team_workflows:
                for candidate_group in tuple(owner_wf.workgroups.values()):
                    if (
                        owner_wf is not root_wf
                        and candidate_group.workgroup_name == owner_wf.config.GLOBAL_WORKGROUP_NAME
                    ):
                        continue
                    pairs.append((owner_wf, candidate_group))
                if owner_wf is not root_wf:
                    lead_wg = getattr(owner_wf, "lead_workgroup_name", None)
                    if (
                        isinstance(lead_wg, str)
                        and lead_wg
                        and lead_wg != "checkers"
                        and lead_wg not in owner_wf.workgroups.workgroups_by_name
                        and owner_wf.saved_workgroup_member_names(lead_wg)
                    ):
                        pairs.append((owner_wf, owner_wf.workgroups.ensure(lead_wg)))
            return pairs

        if scope == "global":
            if target is not None and target.strip() and target.strip().lower() != "global":
                raise ValueError("Omit `target` (or pass 'global') when scope='global'.")
            resolved_audience = "global"
            channel_path = root_wf.shared_docs.append_message(
                sender=sender_id,
                scope="global",
                audience="global",
                message=clean_msg,
            )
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
            searchable_groups = iter_searchable_groups()
            matched_pair: tuple[BaseWorkflow, Workgroup] | None = next(
                (
                    (owner_wf, candidate_group)
                    for owner_wf, candidate_group in searchable_groups
                    if candidate_group.workgroup_name == raw_workgroup
                ),
                None,
            )
            if matched_pair is None:
                lowered = raw_workgroup.lower()
                matched_workgroups = [
                    (owner_wf, candidate_group)
                    for owner_wf, candidate_group in searchable_groups
                    if candidate_group.workgroup_name.lower() == lowered
                    or any(
                        a.role_name.lower() == lowered
                        for a in tuple(candidate_group.agents.values())
                    )
                ]
                if len(matched_workgroups) == 1:
                    matched_pair = matched_workgroups[0]
            if matched_pair is None:
                known = sorted(
                    {
                        candidate_group.workgroup_name
                        for owner_wf, candidate_group in searchable_groups
                        if candidate_group.workgroup_name
                        not in (owner_wf.config.GLOBAL_WORKGROUP_NAME, "checkers")
                    }
                )
                raise ValueError(
                    f"Unknown workgroup {raw_workgroup!r} (available workgroups: {known or list(self.workgroups)})."
                )
            matched_wf, matched_group = matched_pair
            if matched_group.workgroup_name == "checkers" or any(
                a.role_name == "Checker" for a in tuple(matched_group.agents.values())
            ):
                raise ValueError("Independent Checker workgroups do not accept team messages.")
            if (
                matched_group.workgroup_name == matched_wf.config.GLOBAL_WORKGROUP_NAME
                and all(is_entry_or_coordinator(a) for a in tuple(matched_group.agents.values()))
                and not matched_wf.saved_workgroup_member_names(matched_group.workgroup_name)
            ):
                raise ValueError(
                    "Use scope='global' to log a session-wide note rather than targeting the Coordinator workgroup."
                )
            resolved_audience = matched_group.workgroup_name
            channel_path = root_wf.shared_docs.append_message(
                sender=sender_id,
                scope="workgroup",
                audience=resolved_audience,
                message=clean_msg,
            )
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
        searchable_groups = iter_searchable_groups()
        target_pair: tuple[BaseWorkflow, BaseAgent] | None = None
        saved_target: tuple[BaseWorkflow, Workgroup, str] | None = None
        if "/" in raw_member:
            workgroup_part, agent_part = raw_member.split("/", 1)
            wg_clean, ag_clean = workgroup_part.strip(), agent_part.strip()
            for owner_wf, matched_group in searchable_groups:
                if matched_group.workgroup_name != wg_clean:
                    continue
                found_agent = matched_group.agents.get(ag_clean)
                if found_agent is not None:
                    target_pair = (owner_wf, found_agent)
                    break
                if ag_clean in owner_wf.saved_workgroup_member_names(matched_group.workgroup_name):
                    saved_target = (owner_wf, matched_group, ag_clean)
                    break
        else:
            matches = [
                (owner_wf, member)
                for owner_wf, candidate_group in searchable_groups
                for member in tuple(candidate_group.agents.values())
                if member.agent_name == raw_member
            ]
            if len(matches) > 1:
                options = [m.get_full_name() for _, m in matches]
                raise ValueError(
                    f"Ambiguous member name {raw_member!r}; qualify as `<workgroup>/<agent>` ({options})."
                )
            if len(matches) == 1:
                target_pair = matches[0]
            else:
                saved_matches = [
                    (owner_wf, candidate_group, raw_member)
                    for owner_wf, candidate_group in searchable_groups
                    if raw_member
                    in owner_wf.saved_workgroup_member_names(candidate_group.workgroup_name)
                ]
                if len(saved_matches) == 1:
                    saved_target = saved_matches[0]

        if target_pair is not None:
            target_wf, target_agent = target_pair
            if target_agent is sender:
                raise ValueError("Cannot send a direct message to yourself.")
            if is_entry_or_coordinator(target_agent):
                raise ValueError("The user-facing entry pane does not accept peer team messages.")
            if target_agent.role_name == "Checker":
                raise ValueError("Independent Checker agents do not accept team messages.")
            effective_urgent = bool(urgent) and is_orchestration_or_oversight(sender)
            resolved_audience = target_agent.get_full_name()
            channel_path = root_wf.shared_docs.append_message(
                sender=sender_id,
                scope="member",
                audience=resolved_audience,
                message=clean_msg,
            )
            if await target_wf.deliver_agent_notice(
                target_agent,
                clean_msg,
                sender=sender,
                steer=effective_urgent,
                recipient=resolved_audience,
            ):
                delivered_to.append(resolved_audience)
                if target_wf is not self:
                    target_wf.notify_team_message_received(
                        direct=True,
                        urgent=effective_urgent,
                    )
            return {
                "scope": scope,
                "audience": resolved_audience,
                "delivered_to": delivered_to,
                "channel_path": str(channel_path),
            }

        if saved_target is not None:
            saved_wf, saved_workgroup, saved_name = saved_target
            if saved_workgroup.workgroup_name == "checkers":
                raise ValueError("Independent Checker agents do not accept team messages.")
            resolved_audience = f"{saved_workgroup.workgroup_name}/{saved_name}"
            if resolved_audience == sender_id:
                raise ValueError("Cannot send a direct message to yourself.")
            channel_path = root_wf.shared_docs.append_message(
                sender=sender_id,
                scope="member",
                audience=resolved_audience,
                message=clean_msg,
            )
            saved_workgroup.stash_saved_inbox(
                saved_name,
                [{"sender": sender_id, "message": clean_msg, "recipient": resolved_audience}],
            )
            saved_wf.save_checkpoint()
            delivered_to.append(resolved_audience)
            if saved_wf is not self:
                saved_wf.notify_team_message_received(direct=True, urgent=urgent)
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
        """Return `agent`'s published state, surfacing `'auth_required'` on entry/Coordinator and resting waits."""
        return resolve_effective_member_state(self, agent)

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
        task = loop.create_task(sync_workflow_sidebar_panes(self, include_live_panes=True))
        self.auth_badge_sync_tasks.add(task)
        task.add_done_callback(self.auth_badge_sync_tasks.discard)

    def publish_agent_states(self, *, paused_all: bool = False) -> None:
        """Persist `<session>/runtime/agent_states.json` for real-time `Agent team` visualization."""
        publish_workflow_agent_states(self, paused_all=paused_all)

    def mark_session_stopping_mode(self, mode: Literal["pause", "finish"]) -> None:
        """Mark an active `RUNNING` `runtime/workflow.json` as shutting down (`pause` or `finish`).

        Bridges the cleanup/snapshot window between `publish_agent_states(paused_all=True)` and
        `WorkflowRunner.write_session_record(WorkflowState.STOPPED)` so UI sidebars show
        `Pausing…` / `Stopping…` instead of reverting to `Status: Running` + `[|| Pause]`.
        """
        if self.standby or self.storage_abandoned:
            return
        record_path = (
            self.session_directory
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.SESSION_RECORD_NAME
        )
        if not record_path.is_file():
            return
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            record = json.loads(record_path.read_text(encoding="utf-8"))
            if (
                isinstance(record, dict)
                and record.get("state") == WorkflowState.RUNNING.value
                and record.get("stopping_mode") != mode
            ):
                if mode == "pause" and record.get("stopping_mode") == "finish":
                    return
                record["stopping_mode"] = mode
                write_private_text(record_path, json.dumps(record, indent=2) + "\n")

    async def resolve_quota_exhaustion(
        self,
        agent: BaseAgent | None,
        error: AgentQuotaExhaustedError,
        *,
        required_roles: Sequence[type[BaseAgent]],
        required_family: str | None = None,
        sync_target_scheduler: AgentScheduler | None = None,
        on_pause: Callable[[], None] | None = None,
        before_replace: Callable[[], Awaitable[None] | None] | None = None,
    ) -> bool:
        """Single-owner quota-exhaustion decision: replace onto healthy backup (`True`) or pause in place (`False`).

        Resolution flow:
            report_quota_exhausted(agent) (+ optional parent scheduler sync)
                --> has_healthy_quota(required_roles, required_family=required_family)?
                    +-- False --> run `on_pause()`, keep `agent` & saved member name in place,
                    |             save checkpoint, publish states, return `False`
                    +-- True  --> run `before_replace()`, `discard_member(..., forget_saved_name=True)`,
                                  save checkpoint, publish states, return `True`
        """
        reported_agent = error.agent or agent
        if reported_agent is not None:
            await self.agent_scheduler.report_quota_exhausted(reported_agent, reason=str(error))
        if sync_target_scheduler is not None:
            await sync_target_scheduler.sync_exhaustion_from(self.agent_scheduler)
        if not self.agent_scheduler.has_healthy_quota(
            required_roles,
            required_family=required_family,
        ):
            if on_pause is not None:
                on_pause()
            self.save_checkpoint()
            self.publish_agent_states()
            return False
        if before_replace is not None:
            maybe_coro = before_replace()
            if inspect.isawaitable(maybe_coro):
                await maybe_coro
        if agent is not None:
            await agent.workgroup.discard_member(agent, forget_saved_name=True)
        self.save_checkpoint()
        self.publish_agent_states()
        return True

    async def reconcile_live_quota_recovery(self) -> bool:
        """Restore recovered primary model quotas, reload switched entry credentials, and clear `QUOTA_EXHAUSTED` badges."""
        if self.standby or self.shutting_down:
            return False
        workgroups_snapshot = tuple(self.workgroups.values())
        live_agents = tuple(
            agent
            for group in workgroups_snapshot
            for agent in tuple(group.agents.values())
            if not agent.agent_runtime.closed
        )
        has_exhausted_member = any(
            agent.state == AgentState.QUOTA_EXHAUSTED for agent in live_agents
        )
        has_pending_cred_reload = any(
            agent.agent_runtime.sync_profile_reload_if_needed() for agent in live_agents
        )
        has_subworkflow_work = any(
            not child.shutting_down
            and not child.storage_abandoned
            and (
                child.agent_scheduler.has_depleted_quota_shift
                or any(
                    a.state == AgentState.QUOTA_EXHAUSTED
                    for g in tuple(child.workgroups.values())
                    for a in tuple(g.agents.values())
                )
            )
            for child in tuple(self.active_subworkflows.values())
        )
        if (
            not self.agent_scheduler.has_depleted_quota_shift
            and not has_exhausted_member
            and not has_pending_cred_reload
            and not has_subworkflow_work
        ):
            return False

        scheduler_recovered = await self.agent_scheduler.reconcile_quota_recovery()
        badge_recovered = False
        reloaded_idle_pane = False
        for group in tuple(self.workgroups.values()):
            for agent in tuple(group.agents.values()):
                runtime = agent.agent_runtime
                if runtime.closed:
                    continue
                cfg = runtime.agent_config
                pair_healthy = not self.agent_scheduler.is_pair_exhausted(
                    canonical_harness_name(cfg.harness),
                    cfg.model,
                )
                reload_needed = runtime.sync_profile_reload_if_needed()
                is_entry_or_coord = runtime.is_entry_pane or agent.role_name == "Coordinator"
                if agent.state == AgentState.QUOTA_EXHAUSTED and pair_healthy:
                    await agent.set_state(
                        AgentState.READY if is_entry_or_coord else agent.idle_state
                    )
                    badge_recovered = True
                if (
                    reload_needed
                    and pair_healthy
                    and is_entry_or_coord
                    and not runtime.dormant
                    and not runtime.headless_active
                    and not runtime.is_operator_turn_busy()
                    and not agent.foreground_turn_lock.locked()
                ):
                    latest_in = await runtime.latest_operator_input_unix_ms()
                    recently_typing = (
                        latest_in is not None and (time.time() * 1000.0 - float(latest_in)) < 5000.0
                    )
                    if not recently_typing:
                        with suppress(OSError, RuntimeError, ValueError):
                            if await runtime.reconnect(
                                initial_state=self.effective_sidebar_state(agent)
                            ):
                                reloaded_idle_pane = True

        subworkflow_recovered = False
        for child in tuple(self.active_subworkflows.values()):
            if child.shutting_down or child.storage_abandoned:
                continue
            synced = await child.agent_scheduler.sync_exhaustion_from(self.agent_scheduler)
            child_rec = await child.reconcile_live_quota_recovery()
            if synced or child_rec:
                subworkflow_recovered = True

        if scheduler_recovered or badge_recovered or reloaded_idle_pane or subworkflow_recovered:
            self.publish_agent_states()
            await sync_workflow_sidebar_panes(self, include_live_panes=True)
            return True
        return False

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
        self.schedule_portable_harness_snapshot()

    def schedule_portable_harness_snapshot(
        self, *, force: bool = False
    ) -> asyncio.Task[None] | None:
        """Offload throttled portable harness transcript mirroring to a background worker thread."""
        if self.storage_abandoned or self.standby or self.shutting_down:
            return None
        existing = self.portable_snapshot_task
        if existing is not None and not existing.done():
            return existing
        now = time.monotonic()
        if (
            not force
            and self.last_portable_snapshot_at is not None
            and (now - self.last_portable_snapshot_at) < self.PORTABLE_SNAPSHOT_MIN_INTERVAL_SECONDS
        ):
            return None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None
        self.last_portable_snapshot_at = now

        async def run_snapshot() -> None:
            try:
                # Break import cycle with session_snapshots -> agent_runtimes.
                from forersi.workflow_runtimes.session_snapshots import (
                    snapshot_portable_harness_storage,
                )

                await asyncio.to_thread(snapshot_portable_harness_storage, self.session_directory)
                self.last_portable_snapshot_at = time.monotonic()
            except (OSError, sqlite3.Error):
                pass
            finally:
                if self.portable_snapshot_task is task:
                    self.portable_snapshot_task = None

        task = loop.create_task(run_snapshot())
        self.portable_snapshot_task = task
        return task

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
            self.last_portable_snapshot_at = time.monotonic()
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
            updated = self.collect_usage(active_seconds=self.resolved_live_active_seconds())
            if not updated.is_empty:
                self.persist_usage_coalesced(updated)
            self.notify_usage_listeners(updated)

    @staticmethod
    def coordinator_rotate_request_path(session_directory: Path) -> Path:
        """Return `<session>/runtime/workflow/coordinator_rotate.request` written by TUI refresh."""
        return (
            session_directory
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
            / BaseWorkflow.COORDINATOR_ROTATE_REQUEST_NAME
        )

    async def poll_operator_chat_lifecycle(self) -> None:
        """Sync `operator_chat_owned` transcript watermarks (<5ms) and fulfill confirmed rotations."""
        if self.storage_abandoned or self.standby or self.shutting_down:
            return
        rotate_req = self.coordinator_rotate_request_path(self.session_directory)
        ui_requested = rotate_req.is_file()
        states_dirty = False
        for group in tuple(self.workgroups.values()):
            for agent in tuple(group.agents.values()):
                if not agent.agent_runtime.operator_chat_owned or agent.agent_runtime.closed:
                    continue
                if (
                    agent.agent_runtime.sync_profile_reload_if_needed()
                    and not agent.foreground_turn_lock.locked()
                    and not agent.agent_runtime.is_operator_turn_busy()
                ):
                    with suppress(OSError, ValueError, RuntimeError):
                        await agent.refresh_tools_if_needed()
                        states_dirty = True
                files = agent.agent_runtime.conversation_files()
                sig = tuple(
                    (str(path), st[0], st[1])
                    for path in files
                    if (st := stat_sig(path)) is not None
                )
                member_key = agent.get_full_name()
                if sig and sig != self.operator_transcript_sigs.get(member_key):
                    self.operator_transcript_sigs[member_key] = sig
                    prior_compactions = agent.observed_compaction_events
                    prior_tokens = agent.last_observed_prompt_tokens
                    prior_calls = agent.observed_call_count
                    with suppress(OSError, ValueError, sqlite3.Error):
                        self.record_member_turn_usage(agent)
                    if (
                        agent.observed_compaction_events != prior_compactions
                        or agent.last_observed_prompt_tokens != prior_tokens
                        or agent.observed_call_count != prior_calls
                    ):
                        states_dirty = True
                execute_rot = getattr(agent, "poll_operator_confirmed_rotation", None)
                if callable(execute_rot):
                    if ui_requested:
                        request_fn = getattr(agent, "request_operator_confirmed_rotation", None)
                        if callable(request_fn):
                            request_fn(from_ui=True)
                        with suppress(OSError):
                            rotate_req.unlink(missing_ok=True)
                        ui_requested = False
                    await execute_rot()
        if states_dirty:
            self.publish_agent_states()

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
        """Execute or resume a subordinate workflow under `<session>/subworkflows/<name>/`.

        Shares this session's loopback `ToolMcpHost` and `SharedCache` (plus the active terminal
        workspace under `forersi.inner.<name>.*` for 1st-level subworkflows), rolls token/USD spend
        up into this session (and `node_id` when supplied) for unified cost accounting and budget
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
        digest_file = sub_dir / WorkflowConfig.RUNTIME_DIR_NAME / "subworkflow_task.sha256"
        previous_task_digest = (
            digest_file.read_text(encoding="utf-8").strip() if digest_file.is_file() else None
        )
        current_task_digest: str | None = None
        if isinstance(task, TaskSubmission):
            pre_submission: TaskSubmission | None = task
            task_path: Path | None = None
        else:
            pre_submission = None
            task_path = materialize_subworkflow_task(task, subworkflow_directory=sub_dir)
            current_task_digest = hashlib.sha256(task_path.read_bytes()).hexdigest()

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
        if not self.storage_abandoned:
            self.runtime_directory.mkdir(parents=True, exist_ok=True)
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
            override_references=bool(child_config.references),
        )
        child_task_store = getattr(runner.workflow, "task", None)
        if should_resume:
            if isinstance(child_task_store, Task) and child_task_store.recorded_stop is not None:
                child_task_store.clear_stop()
            if runner.prior_state == WorkflowState.COMPLETED:
                runner.prior_state = WorkflowState.STOPPED
                runner.workflow.prior_state = WorkflowState.STOPPED
        if pre_submission is not None and isinstance(child_task_store, Task):
            current_rev = child_task_store.current_task
            if current_rev is None or current_rev.task_submission != pre_submission:
                child_task_store.publish_task(pre_submission, allow_clear_stop=True)
            with suppress(OSError):
                digest_file.unlink(missing_ok=True)
        elif (
            should_resume
            and current_task_digest is not None
            and isinstance(child_task_store, Task)
            and child_task_store.current_task is not None
            and previous_task_digest != current_task_digest
        ):
            runner.workflow.subworkflow_reparse_task = True
        runner.workflow.enclosing_parent_workflow = self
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
        runner.workflow.parent_active_work_target = (
            (self, clean_node_id)
            if clean_node_id is not None
            and not self.storage_abandoned
            and self.active_work_pool() is not None
            else self.parent_active_work_target
        )
        self.active_subworkflows[sub_name] = runner.workflow
        try:
            child_workspace_id = (
                self.active_workspace_id if self.subworkflow_pane_prefix is None else ""
            )
            if child_workspace_id:
                runner.workflow.terminal_session_name = self.terminal_session_name
                runner.workflow.subworkflow_pane_prefix = sub_name
            final_state = await runner.run(child_workspace_id)
        except asyncio.CancelledError:
            if self.storage_abandoned:
                runner.workflow.storage_abandoned = True
            final_state = WorkflowState.STOPPED
            raise
        finally:
            self.active_subworkflows.pop(sub_name, None)
            runner.workflow.enclosing_parent_workflow = None
            runner.workflow.parent_active_work_target = None
            if self.storage_abandoned:
                runner.workflow.storage_abandoned = True
            if (
                current_task_digest is not None
                and not runner.workflow.storage_abandoned
                and isinstance(child_task_store, Task)
                and child_task_store.current_task is not None
                and not runner.workflow.subworkflow_reparse_task
            ):
                with suppress(OSError):
                    write_private_text(digest_file, f"{current_task_digest}\n")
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

    def describe_unhandled_failure(self, error: BaseException) -> str:
        """Unwrap `BaseExceptionGroup` leaves and append any unexpected MCP tool crash detail."""
        leaf: BaseException = error
        while isinstance(leaf, BaseExceptionGroup) and leaf.exceptions:
            leaf = leaf.exceptions[0]
        headline = str(leaf).strip() or type(leaf).__name__
        tool_errors = [
            agent.last_unexpected_tool_error
            for group in tuple(self.workgroups.values())
            for agent in tuple(group.agents.values())
            if agent.last_unexpected_tool_error
        ]
        if tool_errors and tool_errors[-1] not in headline:
            return f"{headline} ({tool_errors[-1]})"
        return headline

    async def mount_post_run_transcript_panes(self, workspace_id: str, *, paused: bool) -> None:
        """Keep agent entries visible in the left sidebar as read-only transcripts after live panes close."""
        if not workspace_id:
            return
        session_name = self.terminal_session_name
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
            paused_set = (
                (self.paused_checkpoint_members() or discover_saved_members(self.session_directory))
                if paused
                else set()
            )
            preserved_states: dict[tuple[str, str], str] = {}
            states_file = self.runtime_directory / "agent_states.json"
            if states_file.is_file():
                with suppress(OSError, UnicodeError, json.JSONDecodeError):
                    raw_states = json.loads(states_file.read_text(encoding="utf-8"))
                    entries = raw_states.get("members") if isinstance(raw_states, dict) else None
                    if isinstance(entries, list):
                        for entry in entries:
                            if not isinstance(entry, dict):
                                continue
                            wg = str(entry.get("workgroup") or "").strip()
                            ag = str(entry.get("agent") or "").strip()
                            st = str(entry.get("state") or "").strip()
                            if wg and ag and st in ("quota_exhausted", "failed", "retired"):
                                preserved_states[wg, ag] = st
            await mount_saved_member_panes(
                session_name,
                self.session_directory,
                workspace_id,
                paused_members=paused_set,
                member_states=preserved_states or None,
                role_configs=self.saved_standby_role_configs(),
                inner_session_name=self.subworkflow_pane_prefix,
            )
        except (OSError, ValueError, RuntimeError, CalledProcessError) as exc:
            logger.warning("Skipping post-run transcript pane mount for {}: {}", session_name, exc)


def monotonic_max_token_usage(left: TokenUsage, right: TokenUsage) -> TokenUsage:
    """Return element-wise monotonic maximum across two `TokenUsage` snapshots."""
    return TokenUsage(
        turns=max(left.turns, right.turns),
        input_tokens=max(left.input_tokens, right.input_tokens),
        cache_read_tokens=max(left.cache_read_tokens, right.cache_read_tokens),
        cache_write_tokens=max(left.cache_write_tokens, right.cache_write_tokens),
        output_tokens=max(left.output_tokens, right.output_tokens),
        cost_usd=round(max(left.cost_usd, right.cost_usd), 6),
        priced_tokens=max(left.priced_tokens, right.priced_tokens),
        unpriced_tokens=max(left.unpriced_tokens, right.unpriced_tokens),
    )

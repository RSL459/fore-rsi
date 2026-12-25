# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Supervise one workflow session's host process, MCP server, and `runtime/workflow.json` state."""

import asyncio
import json
import math
import os
import sqlite3
import sys
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, cast

import psutil
from loguru import logger

from forersi.config import (
    AgentConfig,
    Config,
    ReasoningEffort,
    WorkflowConfig,
    user_state_dir,
)
from forersi.utils.paths import (
    remove_directory_tree,
    resolve_project_path,
    write_private_text,
)
from forersi.utils.process import process_create_time
from forersi.workflow_runtimes.base_workflow import ReferenceSession
from forersi.workflow_runtimes.loader import (
    archive_prior_session_workflow,
    canonicalize_workflow_spec,
)
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.session_location import (
    cleanup_session_agent_working_directories,
    is_directory_usable_for_cache,
    is_foreign_os_path,
    is_inside,
    is_relocated_session_directory,
    read_session_workflow_record,
    rebase_session_internal_path,
    rebase_task_file_path,
    rebase_workflow_spec,
    resolve_session_agent_working_directory,
)
from forersi.workflow_runtimes.session_portability import (
    rebase_relocated_session_directory,
    resolve_cli_session_target,
)
from forersi.workflow_runtimes.session_snapshots import (
    snapshot_portable_session_assets,
)
from forersi.workflow_runtimes.subworkflows import (
    resolve_enclosing_parent_session_dir,
    resolve_session_sibling_root,
)

if TYPE_CHECKING:
    from forersi.agent_runtimes.tool_mcp import ToolMcpHost
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow

__all__ = [
    "WorkflowRunner",
]


class WorkflowRunner:
    """Supervise startup, execution, cooperative stop, and state persistence for one workflow.

    Owned by the detached host (`forersi.sessions.host`); static inspection and stop/delete
    methods are called by `forersi.sessions.manager` and `WorkProgressApp`.
    """

    def __init__(
        self,
        workflow_class: type["BaseWorkflow"],
        workflow_config: WorkflowConfig,
        session_name: str | None,
        output_dir: Path,
        *,
        cache_dir: Path | None = None,
        resume: bool = False,
        standby: bool = False,
        workflow_spec: str | None = None,
        shared_tool_mcp_host: "ToolMcpHost | None" = None,
        parent_node_id: str | None = None,
        override_references: bool = False,
        auto_resume_configured: bool = False,
        elastic_slots_configured: bool = False,
    ) -> None:
        """Bind `<output_dir>/<session_name>/runtime/workflow.json` and instantiate `workflow_class`."""
        self.session_name = (
            session_name if session_name is not None else Config.DEFAULT_SESSION_NAME
        )
        self.session_dir = self.session_directory(output_dir, self.session_name).resolve()
        self.record_path = self.session_record_path(output_dir, self.session_name).resolve()
        self.resume = resume
        self.prior_state: WorkflowState | None = None
        self.workflow_spec = workflow_spec or workflow_config.workflow_name
        self.auto_resume_configured = auto_resume_configured or bool(
            workflow_config.auto_resume_on_quota_reset
        )
        self.initial_record_written = False
        self.owns_mcp_host = shared_tool_mcp_host is None
        self.parent_node_id = (
            parent_node_id.strip() if parent_node_id and parent_node_id.strip() else None
        )
        self.working_directory = Path.cwd().resolve()
        resolved_cache = (
            cache_dir.resolve() if cache_dir is not None else resolve_project_path(Path("./cache"))
        )
        saved_reason: object = None
        if not resume:
            if self.record_path.exists():
                raise ValueError(
                    f"Session {self.session_name!r} already exists; use 'forersi resume' or choose a new session name."
                )
            self.reference_sessions = self.resolve_reference_sessions(
                workflow_config.references,
                output_dir,
                cache_dir=resolved_cache,
            )
        else:
            if not self.record_path.is_file():
                raise FileNotFoundError(f"Session {self.session_name!r} does not exist.")
            enclosing_parent = resolve_enclosing_parent_session_dir(self.session_dir)
            sibling_output_dir = (
                enclosing_parent.parent.resolve()
                if enclosing_parent is not None
                else output_dir.resolve()
            )
            rebase_relocated_session_directory(
                self.session_dir,
                output_dir=sibling_output_dir,
                cache_dir=cache_dir,
            )
            record = json.loads(self.record_path.read_text(encoding="utf-8"))
            if bool(record.get("auto_resume_configured")):
                self.auto_resume_configured = True
            if not auto_resume_configured and isinstance(
                record.get("auto_resume_on_quota_reset"), bool
            ):
                workflow_config.auto_resume_on_quota_reset = bool(
                    record["auto_resume_on_quota_reset"]
                )
            if not elastic_slots_configured and isinstance(record.get("elastic_slots"), bool):
                workflow_config.elastic_slots = bool(record["elastic_slots"])
            if override_references and workflow_config.references:
                self.reference_sessions = self.resolve_reference_sessions(
                    workflow_config.references,
                    output_dir,
                    cache_dir=resolved_cache,
                )
            else:
                self.reference_sessions = parse_saved_reference_sessions(
                    record.get("references"),
                    output_dir=sibling_output_dir,
                    session_root=self.session_dir.resolve(),
                )
            if (
                isinstance(saved_working_dir := record.get("working_directory"), str)
                and saved_working_dir
            ):
                candidate_working_dir = Path(saved_working_dir)
                if candidate_working_dir.is_dir():
                    self.working_directory = candidate_working_dir.resolve()
            if (
                cache_dir is None
                and isinstance(saved_cache := record.get("cache_dir"), str)
                and saved_cache
            ):
                resolved_cache = Path(saved_cache).expanduser().resolve()
            observed = self.observe_workflow_state(
                WorkflowState(record.get("state", WorkflowState.UNKNOWN)),
                record.get("pid"),
                record.get("process_created_at"),
            )
            if observed == WorkflowState.RUNNING:
                raise ValueError(f"Session {self.session_name!r} is already running.")
            if observed == WorkflowState.UNKNOWN:
                raise ValueError(f"Session {self.session_name!r} has no known execution state.")
            self.prior_state = observed
            saved_reason = record.get("stop_reason")
            saved_spec = str(
                record.get("workflow_spec") or record.get("workflow_name") or ""
            ).strip()
            if not standby and saved_spec:
                with suppress(OSError, ValueError):
                    if canonicalize_workflow_spec(self.workflow_spec) != canonicalize_workflow_spec(
                        saved_spec
                    ):
                        archive_prior_session_workflow(
                            self.session_dir,
                            self.workflow_spec,
                            action="resume_reload",
                        )

        self.workflow = workflow_class(
            workflow_config,
            session_directory=self.session_dir,
            cache_directory=resolved_cache,
        )
        (
            self.workflow.session_uuid,
            self.workflow.agent_working_directory,
            self.workflow.context_scope_root,
        ) = resolve_session_agent_working_directory(
            self.session_dir,
            binds_launch_repository_cwd=self.workflow.binds_launch_repository_cwd,
            launch_working_directory=self.working_directory,
            record=read_session_workflow_record(self.session_dir) if resume else None,
        )
        if shared_tool_mcp_host is not None:
            self.workflow.tool_mcp_host = shared_tool_mcp_host
        self.workflow.bind_reference_sessions(self.reference_sessions)
        self.workflow.resume = resume
        self.workflow.standby = standby
        if resume and not standby:
            # Break import cycle with workflow_runtimes.task.
            from forersi.workflow_runtimes.task import Task

            task_store = getattr(self.workflow, "task", None)
            if isinstance(task_store, Task) and task_store.current_task is not None:
                sync_auto = (
                    workflow_config.auto_resume_on_quota_reset
                    if (
                        auto_resume_configured
                        or record.get("auto_resume_on_quota_reset")
                        != workflow_config.auto_resume_on_quota_reset
                    )
                    else None
                )
                sync_elastic = (
                    workflow_config.elastic_slots
                    if (
                        elastic_slots_configured
                        or record.get("elastic_slots") != workflow_config.elastic_slots
                    )
                    else None
                )
                if sync_auto is not None or sync_elastic is not None:
                    task_store.update_runtime_preferences(
                        auto_resume_on_quota_reset=sync_auto,
                        elastic_slots=sync_elastic,
                    )
        self.workflow.prior_state = self.prior_state
        if standby and isinstance(saved_reason, str) and saved_reason:
            self.workflow.stop_reason = saved_reason
        self.workflow.on_resumed = self.activate_running_state
        self.host_process: psutil.Process | None = None
        self.host_cancelled = False

    def activate_running_state(self) -> None:
        """Transition a standby host to active `RUNNING` in `runtime/workflow.json` once resumed."""
        self.workflow.standby = False
        self.workflow.stop_reason = None
        with suppress(OSError):
            self.workflow.cache_directory.mkdir(parents=True, exist_ok=True)
        if self.host_process is not None:
            self.write_session_record(WorkflowState.RUNNING, self.host_process)

    async def run(
        self,
        workspace_id: str,
        *,
        on_started: Callable[[], None] | None = None,
    ) -> WorkflowState:
        """Serve MCP endpoints, run the workflow, and persist the terminal `WorkflowState`.

        Runner lifecycle:
            clear stale .resume-request --> write runtime/workflow.json (RUNNING or standby prior_state)
                --> start tool_mcp_host loopback server
                --> workflow.run(workspace_id)
                    +-- returns outcome    --> write COMPLETED or STOPPED
                    +-- still standby      --> restore prior_state on any exit (return, cancel, or error)
                    +-- CancelledError     --> write STOPPED
                    +-- unhandled error    --> write FAILED  --> re-raise
        """
        process = psutil.Process()
        self.host_process = process
        stop_request = self.record_path.with_name(f".stop-{process.pid}")
        if os.name == "nt":
            stop_request.unlink(missing_ok=True)

        # Stage: drop resume/stop requests addressed to an earlier host before publishing this
        # host's identity, so a request written after publication is never discarded.
        self.resume_request_path(self.session_dir).unlink(missing_ok=True)
        self.stop_request_path(self.session_dir).unlink(missing_ok=True)
        self.workflow.coordinator_rotate_request_path(self.session_dir).unlink(missing_ok=True)
        if self.workflow.standby and self.prior_state is not None:
            self.write_session_record(self.prior_state, process, standby=True)
        else:
            self.write_session_record(WorkflowState.RUNNING, process)
        try:
            if self.owns_mcp_host:
                async with self.workflow.tool_mcp_host.serve():
                    if on_started is not None:
                        on_started()
                    outcome = await self.run_supervised_workflow(
                        workspace_id, process, stop_request
                    )
            else:
                if on_started is not None:
                    on_started()
                outcome = await self.run_supervised_workflow(workspace_id, process, stop_request)
        except BaseException as error:
            if isinstance(error, asyncio.CancelledError):
                self.host_cancelled = True
            # Invariant: never recreate `runtime/workflow.json` if the session directory was deleted
            # or superseded by another host while this process was shutting down.
            if not self.workflow.storage_abandoned and self.record_path.is_file():
                if self.workflow.standby and self.prior_state is not None:
                    self.write_session_record(self.prior_state, None)
                elif isinstance(error, asyncio.CancelledError):
                    self.write_session_record(WorkflowState.STOPPED, process)
                else:
                    self.write_session_record(WorkflowState.FAILED, process)
            raise
        else:
            can_persist = not self.workflow.storage_abandoned and self.record_path.is_file()
            if self.workflow.standby and self.prior_state is not None:
                if can_persist:
                    self.write_session_record(self.prior_state, None)
                return self.prior_state
            if can_persist:
                self.write_session_record(outcome, process)
            return outcome
        finally:
            if (
                not self.workflow.standby
                and not self.workflow.storage_abandoned
                and self.record_path.is_file()
            ):
                with suppress(OSError, ValueError):
                    self.workflow.flush_usage()
            self.host_process = None
            if os.name == "nt":
                stop_request.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # Canonical session directory, process identity, and read-only queries
    # ------------------------------------------------------------------

    @staticmethod
    def session_directory(output_dir: Path, session_name: str) -> Path:
        """Validate `session_name` as a single path component and return `<output_dir>/<session_name>`."""
        if session_name in {"", ".", ".."} or Path(session_name).name != session_name:
            raise ValueError("Workflow session name must be a single directory name.")
        return output_dir / session_name

    @staticmethod
    def runtime_directory(session_directory: Path) -> Path:
        """Return `<session_directory>/runtime` holding host, harness, task, and workflow internals."""
        return session_directory / WorkflowConfig.RUNTIME_DIR_NAME

    @staticmethod
    def harnesses_directory(session_directory: Path) -> Path:
        """Return `<session_directory>/runtime/harnesses` holding per-CLI adapter bindings."""
        return (
            WorkflowRunner.runtime_directory(session_directory) / WorkflowConfig.HARNESSES_DIR_NAME
        )

    @staticmethod
    def session_record_path(output_dir: Path, session_name: str) -> Path:
        """Validate `session_name` and return `<output_dir>/<session_name>/runtime/workflow.json`."""
        return (
            WorkflowRunner.runtime_directory(
                WorkflowRunner.session_directory(output_dir, session_name)
            )
            / WorkflowConfig.SESSION_RECORD_NAME
        )

    @staticmethod
    def host_log_path(session_directory: Path) -> Path:
        """Return `<session_directory>/runtime/workflow.log` for detached host diagnostics."""
        return WorkflowRunner.runtime_directory(session_directory) / WorkflowConfig.HOST_LOG_NAME

    @staticmethod
    def resume_request_path(session_directory: Path) -> Path:
        """Return `<session_directory>/runtime/.resume-request` for standby wakeups."""
        return (
            WorkflowRunner.runtime_directory(session_directory) / WorkflowConfig.RESUME_REQUEST_NAME
        )

    @staticmethod
    def stop_request_path(session_directory: Path) -> Path:
        """Return `<session_directory>/runtime/.stop-request` for UI pause/terminate requests."""
        return (
            WorkflowRunner.runtime_directory(session_directory) / WorkflowConfig.STOP_REQUEST_NAME
        )

    @staticmethod
    def has_valid_process_identity(pid: object, process_created_at: object) -> bool:
        """Return whether `(pid, process_created_at)` holds a positive integer PID and finite timestamp."""
        if type(pid) is not int or pid <= 0 or type(process_created_at) not in (int, float):
            return False
        assert isinstance(process_created_at, int | float)
        return math.isfinite(process_created_at)

    @staticmethod
    def observe_workflow_state(
        state: WorkflowState,
        pid: object,
        process_created_at: object,
    ) -> WorkflowState:
        """Resolve a recorded `RUNNING` state to `RUNNING`, `INTERRUPTED`, or `UNKNOWN` via PID check."""
        if state != WorkflowState.RUNNING:
            return state
        if not WorkflowRunner.has_valid_process_identity(pid, process_created_at):
            return WorkflowState.UNKNOWN
        try:
            process = WorkflowRunner.matching_workflow_process(
                cast(int, pid), cast(float, process_created_at)
            )
        except psutil.AccessDenied:
            return WorkflowState.UNKNOWN
        return WorkflowState.RUNNING if process is not None else WorkflowState.INTERRUPTED

    @staticmethod
    def matching_workflow_process(pid: int, process_created_at: float) -> psutil.Process | None:
        """Return the live non-zombie `psutil.Process` matching `(pid, process_created_at)`, or `None`."""
        try:
            process = psutil.Process(pid)
            if (
                process_create_time(process) == process_created_at
                and process.is_running()
                and process.status() not in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD)
            ):
                return process
        except psutil.NoSuchProcess:
            pass
        return None

    @staticmethod
    def list_workflow_sessions(output_dir: Path) -> list[dict[str, object]]:
        """Return readable session summaries under `output_dir` and warn about skipped records."""
        try:
            session_directories = sorted(output_dir.iterdir())
        except FileNotFoundError:
            return []

        sessions = []
        for session_directory in session_directories:
            if not session_directory.is_dir():
                continue
            record_path = WorkflowRunner.session_record_path(output_dir, session_directory.name)
            try:
                session = WorkflowRunner.read_workflow_session(session_directory)
            except (OSError, ValueError, TypeError, KeyError) as error:
                with suppress(OSError, ValueError):
                    raw = json.loads(record_path.read_text(encoding="utf-8"))
                    if (
                        isinstance(raw, dict)
                        and isinstance(raw.get("session_name"), str)
                        and isinstance(raw.get("workflow_name"), str)
                    ):
                        sessions.append(
                            {
                                "session_name": session_directory.name,
                                "workflow_name": raw["workflow_name"],
                                "state": "incompatible",
                            }
                        )
                        continue
                logger.warning("Skipping unreadable workflow record {}: {}", record_path, error)
                continue
            if session is not None:
                if session.get(
                    "state"
                ) != WorkflowState.RUNNING.value and not WorkflowRunner.is_saved_session_compatible(
                    session_directory
                ):
                    session["state"] = "incompatible"
                sessions.append(session)
        return sessions

    @staticmethod
    def is_saved_session_compatible(session_directory: Path) -> bool:
        """Return whether `session_directory`'s persisted record, harness, and stores match current schemas."""
        try:
            WorkflowRunner.validate_saved_session_directory(session_directory)
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, IndexError):
            return False
        return True

    @staticmethod
    def validate_reference_session_directory(session_directory: Path) -> dict[str, object]:
        """Validate `runtime/workflow.json`, harness name, and cross-workflow stores in `session_directory`.

        Called by `resolve_reference_sessions` (`--reference`, which reads session stores,
        `workspaces/`, `shared/`, and `knowledge_base/` read-only without loading `checkpoint.json`)
        and by `validate_saved_session_directory` ahead of workflow-specific checkpoint validation.
        """
        # Break import cycle with agent_runtimes and workflow_runtimes.base_workflow.
        from forersi.agent_runtimes import canonical_harness_name
        from forersi.workflow_runtimes.base_workflow import BaseWorkflow

        record_file = (
            WorkflowRunner.runtime_directory(session_directory) / WorkflowConfig.SESSION_RECORD_NAME
        )
        record = json.loads(record_file.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise TypeError("Workflow record must contain a JSON object.")
        canonical_harness_name(str(record.get("harness") or AgentConfig.harness))
        BaseWorkflow.validate_saved_session(session_directory)
        return record

    @classmethod
    def infer_saved_workflow_name(
        cls,
        session_directory: Path | None,
        record: Mapping[str, object] | None = None,
    ) -> str:
        """Infer saved `workflow_name` from `record` or legacy `checkpoint.json` keys.

        Preserves 100% compatibility across existing sessions and minimal fixtures created before
        `WorkflowConfig.DEFAULT_WORKFLOW_NAME` switched to `'rsi-default'`.
        """
        effective_record = record
        if effective_record is None and session_directory is not None:
            record_file = (
                cls.runtime_directory(session_directory) / WorkflowConfig.SESSION_RECORD_NAME
            )
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                if record_file.is_file():
                    parsed = json.loads(record_file.read_text(encoding="utf-8"))
                    if isinstance(parsed, dict):
                        effective_record = parsed
        if isinstance(effective_record, Mapping):
            saved_name = effective_record.get("workflow_name")
            if isinstance(saved_name, str) and saved_name.strip():
                return saved_name.strip()
        if session_directory is not None:
            checkpoint_file = (
                cls.runtime_directory(session_directory)
                / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
                / "checkpoint.json"
            )
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                if checkpoint_file.is_file():
                    checkpoint = json.loads(checkpoint_file.read_text(encoding="utf-8"))
                    if isinstance(checkpoint, dict):
                        if (
                            "active_inner_session" in checkpoint
                            or "managed_inner_sessions" in checkpoint
                        ):
                            return "rsi-default"
                        if "curator_name" in checkpoint or "sync_target_dir" in checkpoint:
                            return "sidecar-knowledge"
                        if "active_candidate_id" in checkpoint:
                            return "forersi-maintain"
                        if "verification_number" in checkpoint:
                            return "sidecar-checker"
                        if "target_session" in checkpoint:
                            return "sidecar-watchdog"
        return WorkflowConfig.LEGACY_SAVED_WORKFLOW_FALLBACK

    @classmethod
    def resolve_saved_workflow_class(
        cls,
        session_directory: Path,
        record: Mapping[str, object] | None = None,
    ) -> type["BaseWorkflow"]:
        """Resolve the concrete `BaseWorkflow` subclass recorded for `session_directory`."""
        from forersi.workflow_runtimes.base_workflow import BaseWorkflow
        from forersi.workflow_runtimes.loader import load_workflow_class

        effective_record = record
        if effective_record is None:
            with suppress(OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
                effective_record = cls.read_workflow_session(session_directory)
        workflow_name = cls.infer_saved_workflow_name(session_directory, effective_record)
        raw_spec = str(
            (effective_record.get("workflow_spec") if isinstance(effective_record, Mapping) else "")
            or workflow_name
        ).strip()
        session_root = (
            session_directory.resolve() if session_directory.exists() else session_directory
        )
        spec = rebase_workflow_spec(
            raw_spec,
            fallback_workflow_name=workflow_name,
            session_root=session_root,
            output_root=resolve_session_sibling_root(session_root),
        )
        for candidate_spec in dict.fromkeys((spec, workflow_name)):
            if not candidate_spec:
                continue
            with suppress(
                ImportError,
                AttributeError,
                OSError,
                ValueError,
                TypeError,
                RuntimeError,
                SyntaxError,
            ):
                return load_workflow_class(candidate_spec)
        return BaseWorkflow

    @staticmethod
    def validate_saved_session_directory(session_directory: Path) -> None:
        """Validate `runtime/workflow.json`, harness name, stores, and resumable workflow checkpoint."""
        # Break import cycle with workflow_runtimes.loader.
        from forersi.workflow_runtimes.loader import validate_saved_workflow_session

        record = WorkflowRunner.validate_reference_session_directory(session_directory)
        workflow_name = WorkflowRunner.infer_saved_workflow_name(session_directory, record)
        raw_spec = str(record.get("workflow_spec") or workflow_name).strip()
        session_root = session_directory.resolve()
        spec = rebase_workflow_spec(
            raw_spec,
            fallback_workflow_name=workflow_name,
            session_root=session_root,
            output_root=resolve_session_sibling_root(session_root),
        )
        if spec:
            with suppress(ImportError, AttributeError):
                validate_saved_workflow_session(spec, session_directory)

    @staticmethod
    def display_session_name(session_directory: Path) -> str:
        """Return user-facing session name (`remote_session_name` on `--ssh` mirrors, else directory name)."""
        record_file = (
            WorkflowRunner.runtime_directory(session_directory) / WorkflowConfig.SESSION_RECORD_NAME
        )
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            if record_file.is_file():
                record = json.loads(record_file.read_text(encoding="utf-8"))
                if isinstance(record, dict):
                    remote_name = record.get("remote_session_name")
                    if isinstance(remote_name, str) and remote_name.strip():
                        return remote_name.strip()
        return session_directory.name

    @staticmethod
    def read_workflow_session(session_directory: Path) -> dict[str, object] | None:
        """Read `runtime/workflow.json` in `session_directory` and reconcile `running` against the host PID."""
        record_file = (
            WorkflowRunner.runtime_directory(session_directory) / WorkflowConfig.SESSION_RECORD_NAME
        )
        try:
            content = record_file.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        record = json.loads(content)
        if not isinstance(record, dict):
            raise TypeError("Workflow record must contain a JSON object.")
        is_ssh_mirror = bool(
            isinstance(record.get("remote_ssh_target"), str) and record["remote_ssh_target"]
        )
        relocated = is_relocated_session_directory(session_directory, record)
        effective_session_name = (
            session_directory.name
            if relocated and not is_ssh_mirror and session_directory.name
            else record["session_name"]
        )
        session: dict[str, object] = {
            "session_name": effective_session_name,
            "workflow_name": WorkflowRunner.infer_saved_workflow_name(session_directory, record),
        }
        if isinstance(workflow_spec := record.get("workflow_spec"), str) and workflow_spec:
            session["workflow_spec"] = workflow_spec
        if "state" in record:
            recorded_state = WorkflowState(record["state"])
            if is_ssh_mirror:
                session["state"] = recorded_state.value
            elif relocated:
                session["state"] = (
                    WorkflowState.STOPPED.value
                    if recorded_state == WorkflowState.RUNNING
                    else recorded_state.value
                )
            else:
                session["state"] = WorkflowRunner.observe_workflow_state(
                    recorded_state,
                    record.get("pid"),
                    record.get("process_created_at"),
                ).value
        if isinstance(stop_reason := record.get("stop_reason"), str) and stop_reason:
            session["stop_reason"] = stop_reason
        if isinstance(working_dir := record.get("working_directory"), str) and working_dir:
            session["working_directory"] = working_dir
        if isinstance(session_uuid := record.get("session_uuid"), str) and session_uuid:
            session["session_uuid"] = session_uuid
        if isinstance(agent_cwd := record.get("agent_working_directory"), str) and agent_cwd:
            session["agent_working_directory"] = agent_cwd
        if isinstance(scope_root := record.get("context_scope_root"), str) and scope_root:
            session["context_scope_root"] = scope_root
        if isinstance(binds_repo := record.get("binds_launch_repository_cwd"), bool):
            session["binds_launch_repository_cwd"] = binds_repo
        if isinstance(saved_cache := record.get("cache_dir"), str) and saved_cache:
            session["cache_dir"] = saved_cache
        if is_ssh_mirror:
            session["remote_ssh_target"] = record["remote_ssh_target"]
            if (
                isinstance(remote_session_name := record.get("remote_session_name"), str)
                and remote_session_name
            ):
                session["remote_session_name"] = remote_session_name
            session["standby_live"] = bool(record.get("standby_live"))
            return session
        if relocated:
            session["standby_live"] = False
            return session
        standby_pid = record.get("standby_pid")
        standby_created_at = record.get("standby_created_at")
        standby_live = False
        if WorkflowRunner.has_valid_process_identity(standby_pid, standby_created_at):
            try:
                standby_live = (
                    WorkflowRunner.matching_workflow_process(
                        cast(int, standby_pid), cast(float, standby_created_at)
                    )
                    is not None
                )
            except psutil.AccessDenied:
                standby_live = False
        session["standby_live"] = standby_live
        return session

    @staticmethod
    def conflicting_new_session_options(
        record_path: Path,
        requested: WorkflowConfig,
        supplied_options: Collection[str],
        *,
        reference_output_dir: Path | None = None,
        explicit_output_dir: bool = False,
    ) -> list[str]:
        """Return sorted creation-only flags (`--harness`, `--task`, `--workflow`, `--reference`) that conflict with `record_path`."""
        # Break import cycle with agent_runtimes and session_portability.
        from forersi.agent_runtimes import canonical_harness_name
        from forersi.workflow_runtimes.session_portability import inspect_cli_session_target

        record = json.loads(record_path.read_text(encoding="utf-8"))
        session_root = record_path.parent.parent.resolve()
        output_root = resolve_session_sibling_root(session_root)
        relocated_copy = is_relocated_session_directory(session_root, record)
        prior_session_name = str(record.get("session_name") or "").strip() or None
        conflicts: list[str] = []
        if "--workflow" in supplied_options:
            workflow_name = WorkflowRunner.infer_saved_workflow_name(session_root, record)
            raw_saved_spec = str(record.get("workflow_spec") or workflow_name)
            saved_specs = {raw_saved_spec, workflow_name}
            if raw_saved_spec:
                saved_specs.add(
                    rebase_workflow_spec(
                        raw_saved_spec,
                        fallback_workflow_name=workflow_name,
                        session_root=session_root,
                        output_root=output_root,
                        prefer_portable=relocated_copy,
                        prior_session_name=prior_session_name,
                    )
                )
            if requested.workflow_name not in saved_specs:
                conflicts.append("--workflow")
        if "--harness" in supplied_options:
            saved_harness = canonical_harness_name(
                str(record.get("harness") or AgentConfig.harness)
            )
            if canonical_harness_name(requested.harness_or_default) != saved_harness:
                conflicts.append("--harness")
        if "--task" in supplied_options:
            from forersi.workflow_runtimes.session_location import PORTABLE_TASK_FILENAME
            from forersi.workflow_runtimes.starter_tasks import (
                builtin_task_name_for_path,
                resolve_task_path,
            )

            saved_task = record.get("task")
            saved_resolved: Path | None = None
            saved_builtin: str | None = None
            if isinstance(saved_task, str) and saved_task:
                rebased_internal_task = rebase_session_internal_path(saved_task, session_root)
                candidate_task = Path(rebased_internal_task).expanduser()
                if candidate_task.is_file() and (
                    not relocated_copy or is_inside(candidate_task, session_root)
                ):
                    saved_resolved = candidate_task.resolve()
                else:
                    saved_resolved = rebase_task_file_path(
                        saved_task,
                        session_root=session_root,
                        prefer_portable=relocated_copy,
                    )
                saved_builtin = builtin_task_name_for_path(
                    saved_resolved if saved_resolved is not None else saved_task
                )
            requested_resolved = (
                resolve_task_path(requested.task) or requested.task.expanduser().resolve()
                if requested.task is not None
                else None
            )
            requested_builtin = (
                builtin_task_name_for_path(requested_resolved)
                if requested_resolved is not None
                else None
            )
            same_builtin = saved_builtin is not None and saved_builtin == requested_builtin
            portable_task = (
                session_root / WorkflowConfig.RUNTIME_DIR_NAME / "task" / PORTABLE_TASK_FILENAME
            ).resolve()
            same_portable_content = False
            if (
                saved_resolved is not None
                and requested_resolved is not None
                and saved_resolved == portable_task
                and saved_resolved.is_file()
                and requested_resolved.is_file()
            ):
                with suppress(OSError, UnicodeError):
                    saved_text = (
                        saved_resolved.read_text(encoding="utf-8")
                        .replace("\r\n", "\n")
                        .replace("\r", "\n")
                    )
                    requested_text = (
                        requested_resolved.read_text(encoding="utf-8")
                        .replace("\r\n", "\n")
                        .replace("\r", "\n")
                    )
                    same_portable_content = saved_text == requested_text
            if (
                requested_resolved != saved_resolved
                and not same_builtin
                and not same_portable_content
            ):
                conflicts.append("--task")
        if "--reference" in supplied_options:
            effective_reference_output = (
                reference_output_dir.resolve()
                if reference_output_dir is not None
                else output_root.resolve()
            )
            saved_references = tuple(
                reference.directory.resolve()
                for reference in parse_saved_reference_sessions(
                    record.get("references"),
                    output_dir=output_root,
                    prefer_sibling=relocated_copy,
                    session_root=session_root,
                )
            )
            requested_dirs: list[Path] = []
            seen_requested: set[Path] = set()
            reference_failed = False
            for reference_name in requested.references:
                try:
                    inspected_reference = inspect_cli_session_target(
                        reference_name,
                        effective_reference_output,
                        explicit_output_dir=explicit_output_dir,
                        allow_new_directory=False,
                        bind_storage=False,
                        allow_bound_fallback=True,
                    )
                    if (
                        not inspected_reference.saved_record_exists
                        and not explicit_output_dir
                        and output_root.resolve() != effective_reference_output
                    ):
                        inspected_reference = inspect_cli_session_target(
                            reference_name,
                            output_root.resolve(),
                            explicit_output_dir=False,
                            allow_new_directory=False,
                            bind_storage=False,
                            allow_bound_fallback=True,
                        )
                except (OSError, ValueError):
                    reference_failed = True
                    break
                if not inspected_reference.saved_record_exists:
                    reference_failed = True
                    break
                resolved_reference_dir = inspected_reference.session_directory.resolve()
                if resolved_reference_dir not in seen_requested:
                    seen_requested.add(resolved_reference_dir)
                    requested_dirs.append(resolved_reference_dir)
            if reference_failed or tuple(requested_dirs) != saved_references:
                conflicts.append("--reference")
        if "--skill" in supplied_options:
            from forersi.workflow_runtimes.skills import (
                load_snapshotted_session_skills,
                resolve_skill_specs,
            )

            saved_skill_slugs = tuple(
                skill.slug for skill in load_snapshotted_session_skills(session_root)
            )
            if not saved_skill_slugs and isinstance(record.get("skills"), list):
                saved_skill_slugs = tuple(
                    str(entry).strip() for entry in record["skills"] if str(entry).strip()
                )
            try:
                requested_skill_slugs = tuple(
                    skill.slug
                    for skill in resolve_skill_specs(
                        requested.skills,
                        working_directory=Path.cwd(),
                    )
                )
            except (OSError, ValueError):
                conflicts.append("--skill")
            else:
                if requested_skill_slugs != saved_skill_slugs:
                    conflicts.append("--skill")
        if "--knowledge" in supplied_options:
            from forersi.workflow_runtimes.knowledge import (
                load_snapshotted_session_knowledge_bases,
                resolve_knowledge_base_specs,
            )

            saved_kb_slugs = tuple(
                kb.slug for kb in load_snapshotted_session_knowledge_bases(session_root)
            )
            if not saved_kb_slugs and isinstance(record.get("knowledge_bases"), list):
                saved_kb_slugs = tuple(
                    str(entry).strip() for entry in record["knowledge_bases"] if str(entry).strip()
                )
            try:
                requested_kb_slugs = tuple(
                    kb.slug
                    for kb in resolve_knowledge_base_specs(
                        requested.knowledge_bases,
                        working_directory=Path.cwd(),
                    )
                )
            except (OSError, ValueError):
                conflicts.append("--knowledge")
            else:
                if not set(requested_kb_slugs).issubset(set(saved_kb_slugs)):
                    conflicts.append("--knowledge")
        return conflicts

    @staticmethod
    def resolve_reference_sessions(
        names: Sequence[str],
        output_dir: Path,
        *,
        cache_dir: Path | None = None,
        explicit_output_dir: bool = False,
    ) -> tuple[ReferenceSession, ...]:
        """Resolve `--reference` session names or directories to verified `ReferenceSession`s."""
        if not names:
            return ()

        resolved: list[ReferenceSession] = []
        seen_directories: set[Path] = set()
        seen_names: set[str] = set()
        resolved_output = output_dir.resolve()
        parent_output = (
            resolved_output.parent.parent
            if resolved_output.name == WorkflowConfig.SUBWORKFLOWS_DIR_NAME
            else None
        )
        for name in names:
            try:
                reference_label, reference_parent = resolve_cli_session_target(
                    name,
                    resolved_output,
                    cache_dir=cache_dir,
                    explicit_output_dir=explicit_output_dir,
                    allow_new_directory=False,
                    bind_storage=False,
                    allow_bound_fallback=True,
                )
            except (OSError, ValueError, RuntimeError) as error:
                raise ValueError(
                    f"Referenced session {name!r} does not exist ({error})."
                ) from error
            reference_dir = WorkflowRunner.session_directory(
                reference_parent, reference_label
            ).resolve()
            reference_record = (
                WorkflowRunner.runtime_directory(reference_dir) / WorkflowConfig.SESSION_RECORD_NAME
            )
            if not reference_record.is_file() and parent_output is not None:
                try:
                    fallback_label, fallback_parent = resolve_cli_session_target(
                        name,
                        parent_output,
                        cache_dir=cache_dir,
                        allow_new_directory=False,
                        bind_storage=False,
                        allow_bound_fallback=True,
                    )
                except (OSError, ValueError, RuntimeError):
                    pass
                else:
                    fallback_dir = WorkflowRunner.session_directory(
                        fallback_parent, fallback_label
                    ).resolve()
                    fallback_record = (
                        WorkflowRunner.runtime_directory(fallback_dir)
                        / WorkflowConfig.SESSION_RECORD_NAME
                    )
                    if fallback_record.is_file():
                        reference_label = fallback_label
                        reference_dir = fallback_dir
                        reference_record = fallback_record
            if not reference_record.is_file():
                raise ValueError(f"Referenced session {name!r} does not exist.")
            if reference_dir in seen_directories:
                continue
            seen_directories.add(reference_dir)
            unique_label = reference_label
            if unique_label in seen_names:
                parent_stem = reference_dir.parent.name.strip("._-")
                if parent_stem and f"{parent_stem}-{reference_label}" not in seen_names:
                    unique_label = f"{parent_stem}-{reference_label}"
                else:
                    suffix_index = 2
                    while f"{reference_label}-{suffix_index}" in seen_names:
                        suffix_index += 1
                    unique_label = f"{reference_label}-{suffix_index}"
            seen_names.add(unique_label)
            rebase_relocated_session_directory(
                reference_dir,
                output_dir=reference_dir.parent,
                cache_dir=cache_dir,
            )
            try:
                WorkflowRunner.validate_reference_session_directory(reference_dir)
            except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                raise ValueError(
                    f"Referenced session {name!r} uses an incompatible or corrupted format ({error}); "
                    f"delete it with 'forersi delete --session {reference_label}' or omit '--reference {name}'."
                ) from error
            resolved.append(ReferenceSession(name=unique_label, directory=reference_dir))
        return tuple(resolved)

    @staticmethod
    def resolve_saved_config(
        record_path: Path,
        overrides: WorkflowConfig,
        supplied_options: Collection[str] = (),
        *,
        default_cache_dir: Path | None = None,
    ) -> tuple[WorkflowState, str, WorkflowConfig, Path]:
        """Merge persisted `runtime/workflow.json` settings with explicit CLI `overrides`.

        Returns `(observed_state, workflow_spec, merged_workflow_config, resolved_cache_dir)`.
        """
        session_root = record_path.parent.parent.resolve()
        rebase_relocated_session_directory(
            record_path.parent.parent,
            cache_dir=default_cache_dir,
        )
        record = json.loads(record_path.read_text(encoding="utf-8"))
        state = WorkflowRunner.observe_workflow_state(
            WorkflowState(record.get("state", WorkflowState.UNKNOWN)),
            record.get("pid"),
            record.get("process_created_at"),
        )
        sibling_output_dir = resolve_session_sibling_root(session_root)
        workflow_name = WorkflowRunner.infer_saved_workflow_name(session_root, record)
        raw_saved_spec = str(record.get("workflow_spec") or workflow_name)
        workflow_spec = (
            overrides.workflow_name
            if "--workflow" in supplied_options
            else rebase_workflow_spec(
                raw_saved_spec,
                fallback_workflow_name=workflow_name,
                session_root=session_root,
                output_root=sibling_output_dir,
            )
        )
        saved_task = record.get("task")
        resolved_task: Path | None = None
        if isinstance(saved_task, str) and saved_task:
            rebased_internal_task = rebase_session_internal_path(saved_task, session_root)
            candidate_task = Path(rebased_internal_task).expanduser()
            resolved_task = (
                candidate_task.resolve()
                if candidate_task.is_file()
                else rebase_task_file_path(saved_task, session_root=session_root)
            )
        sibling_cache = (sibling_output_dir.parent / "cache").resolve()
        fallback_cache = (
            default_cache_dir.resolve()
            if default_cache_dir is not None
            else (
                sibling_cache
                if is_directory_usable_for_cache(str(sibling_cache))
                else resolve_project_path(Path("./cache"))
            )
        )
        saved_cache = record.get("cache_dir")
        resolved_cache = fallback_cache
        if (
            "--cache-dir" not in supplied_options
            and isinstance(saved_cache, str)
            and saved_cache
            and is_directory_usable_for_cache(saved_cache)
        ):
            resolved_cache = Path(saved_cache).expanduser().resolve()
        saved_refs = tuple(
            ref.name
            if ref.directory.parent == sibling_output_dir and ref.directory.name == ref.name
            else str(ref.directory)
            for ref in parse_saved_reference_sessions(
                record.get("references"),
                output_dir=sibling_output_dir,
                session_root=session_root,
            )
        )
        merged = WorkflowConfig(
            workflow_name=workflow_spec,
            task=resolved_task,
            references=saved_refs,
            skills=overrides.skills if "--skill" in supplied_options else (),
            knowledge_bases=(
                overrides.knowledge_bases if "--knowledge" in supplied_options else ()
            ),
            harness=str(record.get("harness") or AgentConfig.harness),
            entry_model=(
                overrides.entry_model
                if "--model" in supplied_options
                else cast(str | None, record.get("entry_model"))
            ),
            entry_effort=(
                overrides.entry_effort
                if "--effort" in supplied_options
                else cast(ReasoningEffort | None, record.get("entry_effort"))
            ),
            max_attempts=(
                overrides.max_attempts
                if "--max-attempts" in supplied_options
                else int(record.get("max_attempts", overrides.max_attempts))
            ),
            elastic_slots=(
                overrides.elastic_slots
                if (
                    "--elastic-slots" in supplied_options
                    or "--no-elastic-slots" in supplied_options
                )
                else bool(
                    record.get(
                        "elastic_slots",
                        overrides.elastic_slots,
                    )
                )
            ),
            auto_resume_on_quota_reset=(
                overrides.auto_resume_on_quota_reset
                if (
                    "--auto-resume-on-quota-reset" in supplied_options
                    or "--no-auto-resume-on-quota-reset" in supplied_options
                )
                else bool(
                    record.get(
                        "auto_resume_on_quota_reset",
                        overrides.auto_resume_on_quota_reset,
                    )
                )
            ),
        )
        return state, workflow_spec, merged, resolved_cache

    @staticmethod
    async def stop_workflow_session(
        session_name: str,
        output_dir: Path,
        *,
        best_effort: bool = False,
        allow_relocated_record: bool = False,
        teardown_leases: bool = True,
    ) -> WorkflowState | None:
        """Signal a running or standby workflow host to stop and wait until its cleanup finishes.

        Called by `sessions.manager` (`stop` / `delete`).

        Stop flow:
            read runtime/workflow.json (missing -> return None)
                --> already terminal & no standby_pid --> return recorded state
                --> match live host process by (pid, created_at)
                    +-- live process found --> terminate (or write `.stop-<pid>` on Windows)
                                           --> poll until process exits
                                           +-- STOP_TIMEOUT elapsed --> kill descendants, then the host
                --> re-read runtime/workflow.json --> verify clean terminal state --> return final_state
        """
        session_dir = WorkflowRunner.session_directory(output_dir, session_name)
        record_path = WorkflowRunner.session_record_path(output_dir, session_name)
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, UnicodeError, json.JSONDecodeError):
            if best_effort:
                return None
            raise
        if not isinstance(record, dict):
            if best_effort:
                return None
            raise ValueError(f"Workflow record for session {session_name!r} is malformed.")
        relocated = is_relocated_session_directory(session_dir, record)
        if (
            not allow_relocated_record
            and not relocated
            and record.get("session_name") != session_name
        ):
            if not best_effort:
                raise ValueError(f"Workflow record does not belong to session {session_name!r}.")
            return None

        try:
            state = WorkflowState(record.get("state", WorkflowState.UNKNOWN))
        except ValueError:
            if not best_effort:
                raise
            state = WorkflowState.UNKNOWN
        if state == WorkflowState.UNKNOWN and not best_effort:
            raise ValueError(f"Workflow session {session_name!r} has no known execution state.")

        if relocated:
            if best_effort:
                return WorkflowState.STOPPED
            settled_state = WorkflowState.STOPPED if state == WorkflowState.RUNNING else state
            record_mutated = False
            if record.get("session_name") != session_name:
                record["session_name"] = session_name
                record_mutated = True
            if state == WorkflowState.RUNNING:
                record["state"] = WorkflowState.STOPPED.value
                record_mutated = True
            for field_name in ("pid", "process_created_at", "standby_pid", "standby_created_at"):
                if field_name in record:
                    record.pop(field_name, None)
                    record_mutated = True
            if record_mutated:
                write_private_text(record_path, json.dumps(record, indent=2) + "\n")
            return settled_state

        from forersi.workflow_runtimes.quota_recovery import stop_detached_recovery_helpers

        stop_detached_recovery_helpers(session_dir)

        standby_pid = record.get("standby_pid")
        standby_created_at = record.get("standby_created_at")
        has_standby = WorkflowRunner.has_valid_process_identity(standby_pid, standby_created_at)
        if state not in (WorkflowState.RUNNING, WorkflowState.UNKNOWN) and not has_standby:
            if not best_effort and teardown_leases:
                workflow_cls = WorkflowRunner.resolve_saved_workflow_class(session_dir, record)
                await workflow_cls.cleanup_stopped_session_resources(
                    session_dir,
                    reason=f"Explicit stop on paused session {session_name!r}",
                )
            return state

        targets: list[tuple[int, float]] = []
        for raw_pid, raw_created_at in (
            (record.get("pid"), record.get("process_created_at")),
            (standby_pid, standby_created_at),
        ):
            if WorkflowRunner.has_valid_process_identity(raw_pid, raw_created_at):
                pair = (cast(int, raw_pid), cast(float, raw_created_at))
                if pair not in targets:
                    targets.append(pair)
        if not targets:
            if state == WorkflowState.RUNNING and not best_effort:
                raise ValueError(f"Workflow session {session_name!r} has no valid host identity.")
            return None if state == WorkflowState.UNKNOWN else state

        if any(pid == os.getpid() for pid, _ in targets):
            raise RuntimeError("Cancel the local runner task instead of stopping its own host.")

        stop_markers: list[Path] = []
        for pid, _ in targets:
            stop_marker = record_path.with_name(f".stop-{pid}")
            with suppress(OSError):
                write_private_text(stop_marker, "stop\n")
                stop_markers.append(stop_marker)

        for pid, created_at in targets:
            try:
                process = WorkflowRunner.matching_workflow_process(pid, created_at)
            except psutil.AccessDenied as error:
                raise RuntimeError(
                    f"Cannot inspect workflow host process {pid} for session {session_name!r}."
                ) from error
            if process is None:
                continue
            if os.name != "nt":
                try:
                    process.terminate()
                except psutil.NoSuchProcess:
                    pass
                except psutil.AccessDenied as error:
                    raise RuntimeError(
                        f"Cannot stop workflow host process {pid} for session {session_name!r}."
                    ) from error
            deadline = monotonic() + WorkflowConfig.STOP_TIMEOUT_SECONDS
            killed = False
            poll_interval = 0.015
            while True:
                try:
                    current = WorkflowRunner.matching_workflow_process(pid, created_at)
                except psutil.AccessDenied:
                    current = None
                if current is None:
                    break
                if not killed and monotonic() >= deadline:
                    logger.warning(
                        "Workflow host {} for session {!r} did not exit within {:.0f}s; killing its process tree.",
                        pid,
                        session_name,
                        WorkflowConfig.STOP_TIMEOUT_SECONDS,
                    )
                    # Kill descendants first: once the host dies they are re-parented and can no
                    # longer be found, leaving tool commands from app-server style runtimes behind.
                    try:
                        descendants = current.children(recursive=True)
                    except psutil.Error:
                        descendants = []
                    for descendant in descendants:
                        with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                            descendant.kill()
                    try:
                        current.kill()
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        break
                    killed = True
                    deadline = monotonic() + 5.0
                elif killed and monotonic() >= deadline:
                    break
                await asyncio.sleep(poll_interval)
                poll_interval = min(WorkflowConfig.STOP_POLL_INTERVAL_SECONDS, poll_interval * 1.8)

        stop_detached_recovery_helpers(session_dir)

        if best_effort:
            with suppress(OSError, UnicodeError, json.JSONDecodeError, ValueError):
                if record_path.is_file():
                    settled_record = json.loads(record_path.read_text(encoding="utf-8"))
                    if isinstance(settled_record, dict) and (
                        settled_record.get("state") == WorkflowState.RUNNING.value
                        or "pid" in settled_record
                        or "standby_pid" in settled_record
                    ):
                        if settled_record.get("state") == WorkflowState.RUNNING.value:
                            settled_record["state"] = WorkflowState.STOPPED.value
                        for field_name in (
                            "pid",
                            "process_created_at",
                            "standby_pid",
                            "standby_created_at",
                        ):
                            settled_record.pop(field_name, None)
                        write_private_text(record_path, json.dumps(settled_record, indent=2) + "\n")
            return WorkflowState.STOPPED

        final_record = json.loads(record_path.read_text(encoding="utf-8"))
        if not allow_relocated_record and final_record["session_name"] != session_name:
            raise RuntimeError(f"Workflow session {session_name!r} changed while stopping.")
        final_state = WorkflowRunner.observe_workflow_state(
            WorkflowState(final_record["state"]),
            final_record.get("pid"),
            final_record.get("process_created_at"),
        )
        stale_standby = "standby_pid" in final_record or "standby_created_at" in final_record
        if final_state == WorkflowState.INTERRUPTED or stale_standby:
            if final_state == WorkflowState.INTERRUPTED:
                final_record["state"] = WorkflowState.STOPPED
                final_state = WorkflowState.STOPPED
                for field_name in ("pid", "process_created_at"):
                    final_record.pop(field_name, None)
            for field_name in ("standby_pid", "standby_created_at"):
                final_record.pop(field_name, None)
            write_private_text(record_path, json.dumps(final_record, indent=2) + "\n")
        for stop_marker in stop_markers:
            with suppress(OSError):
                stop_marker.unlink(missing_ok=True)
        if not best_effort and teardown_leases:
            workflow_cls = WorkflowRunner.resolve_saved_workflow_class(session_dir, final_record)
            await workflow_cls.cleanup_stopped_session_resources(
                session_dir,
                reason=f"Session {session_name!r} stopped via CLI",
            )
        return final_state

    @staticmethod
    async def delete_workflow_session(session_name: str, output_dir: Path) -> None:
        """Stop `session_name`, release external harness threads, and remove `<output_dir>/<session_name>`.

        Deletion flow:
            stop_workflow_session(best_effort=True)
                --> remove_workflow_storage() on recorded and discovered harness adapters
                --> shutil.rmtree(<output_dir>/<session_name>)
                --> prune stale git worktree entries in `<cache_dir>/repos/` (preserving shared caches)
        """
        await WorkflowRunner.stop_workflow_session(session_name, output_dir, best_effort=True)
        session_dir = WorkflowRunner.session_directory(output_dir, session_name)
        record_path = WorkflowRunner.session_record_path(output_dir, session_name)
        recorded_harness: object = None
        saved_cache_dir: object = None
        if record_path.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                record = json.loads(record_path.read_text(encoding="utf-8"))
                if isinstance(record, dict):
                    recorded_harness = record.get("harness", AgentConfig.harness)
                    saved_cache_dir = record.get("cache_dir")

        # Break import cycle with agent_runtimes and workflow_runtimes.base_workflow.
        from forersi.agent_runtimes import (
            HARNESS_STORAGE_DIRS,
            get_agent_runtime_class,
        )
        from forersi.workflow_runtimes.base_workflow import SharedCache

        runtime_classes = {get_agent_runtime_class("codex")}
        if isinstance(recorded_harness, str) and recorded_harness:
            with suppress(ValueError):
                runtime_classes.add(get_agent_runtime_class(recorded_harness))
        cleanup_targets: list[Path] = []
        pending_dirs = [session_dir]
        seen_dirs: set[Path] = set()
        while pending_dirs:
            current_dir = pending_dirs.pop(0)
            resolved_current_dir = current_dir.resolve() if current_dir.exists() else current_dir
            if resolved_current_dir in seen_dirs:
                continue
            seen_dirs.add(resolved_current_dir)
            cleanup_targets.append(current_dir)
            sub_root = current_dir / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
            if sub_root.is_dir():
                with suppress(OSError):
                    pending_dirs.extend(
                        p for p in sorted(sub_root.iterdir()) if p.is_dir() and not p.is_symlink()
                    )
        # Break import cycle with exploration_pool and workspace_provisioning.
        from forersi.workflow_runtimes.exploration_pool import (
            EXPLORATION_DB_FILENAME,
            EXPLORATIONS_DIR_NAME,
            ExplorationPool,
        )
        from forersi.workflow_runtimes.git_lineage import cleanup_deleted_session_git_refs
        from forersi.workflow_runtimes.session_location import owns_native_harness_storage
        from forersi.workflow_runtimes.workspace_provisioning import (
            prune_git_common_dir,
            resolve_git_common_dir,
        )

        owned_cleanup_targets: list[Path] = []
        external_git_common_dirs: set[Path] = set()
        for target_dir in cleanup_targets:
            harnesses_root = WorkflowRunner.harnesses_directory(target_dir)
            if harnesses_root.is_dir():
                for harness_key, storage_dir in HARNESS_STORAGE_DIRS.items():
                    if (harnesses_root / storage_dir).is_dir():
                        runtime_classes.add(get_agent_runtime_class(harness_key))
            if not owns_native_harness_storage(target_dir):
                continue
            owned_cleanup_targets.append(target_dir)
            if (target_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file():
                with suppress(OSError, sqlite3.Error, ValueError):
                    for item in ExplorationPool(target_dir, read_only=True).list():
                        if item.code_workspace_path:
                            common = resolve_git_common_dir(Path(item.code_workspace_path))
                            if common is not None and not common.is_relative_to(
                                session_dir.resolve()
                            ):
                                external_git_common_dirs.add(common)
        cache_root = (
            Path(saved_cache_dir).expanduser().resolve()
            if isinstance(saved_cache_dir, str)
            and saved_cache_dir
            and is_directory_usable_for_cache(saved_cache_dir)
            else resolve_project_path(Path("./cache"))
        )
        if owned_cleanup_targets:
            cleanup_deleted_session_git_refs(
                owned_cleanup_targets,
                external_common_dirs=external_git_common_dirs,
                cache_root=cache_root,
            )
        for target_dir in cleanup_targets:
            target_cls = WorkflowRunner.resolve_saved_workflow_class(target_dir)
            await target_cls.cleanup_stopped_session_resources(
                target_dir,
                reason=f"Session {session_name!r} deleted",
                retire=True,
            )
            for runtime_class in runtime_classes:
                await runtime_class.remove_workflow_storage(target_dir)
        cleanup_session_agent_working_directories(session_dir)
        remove_directory_tree(session_dir)
        for common_dir in external_git_common_dirs:
            prune_git_common_dir(common_dir)
        if owned_cleanup_targets:
            SharedCache(cache_root).prune_worktrees()

    # ------------------------------------------------------------------
    # Session record mutations and host lifecycle supervision
    # ------------------------------------------------------------------

    @staticmethod
    def update_session_record_fields(
        session_directory: Path,
        updates: Mapping[str, object],
        *,
        output_dir: Path | None = None,
        preserve_mtime_when_not_running: bool = True,
    ) -> None:
        """Atomically update fields in `runtime/workflow.json` while preserving paused countdown `mtime`."""
        if not updates:
            return
        candidates = [
            WorkflowRunner.runtime_directory(session_directory) / WorkflowConfig.SESSION_RECORD_NAME
        ]
        if output_dir is not None:
            with suppress(ValueError):
                candidates.append(
                    WorkflowRunner.session_record_path(output_dir, session_directory.name)
                )
        seen_paths: set[Path] = set()
        for candidate in candidates:
            if not candidate.is_file():
                continue
            resolved_path = candidate.resolve()
            if resolved_path in seen_paths:
                continue
            seen_paths.add(resolved_path)
            try:
                original_stat = resolved_path.stat()
                payload = json.loads(resolved_path.read_text(encoding="utf-8"))
                if not isinstance(payload, dict):
                    continue
                if all(payload.get(key) == value for key, value in updates.items()):
                    continue
                preserve_mtime = preserve_mtime_when_not_running and (
                    str(payload.get("state") or "") != WorkflowState.RUNNING.value
                )
                payload.update(updates)
                write_private_text(
                    resolved_path,
                    json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                )
                if preserve_mtime:
                    os.utime(
                        resolved_path,
                        ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
                    )
            except (OSError, ValueError):
                continue

    async def run_supervised_workflow(
        self,
        workspace_id: str,
        process: psutil.Process,
        stop_request: Path,
    ) -> WorkflowState:
        """Run `self.workflow.run` while monitoring cooperative stops, record ownership, and terminal liveness."""
        terminal_socket = (
            user_state_dir() / "sessions" / self.workflow.terminal_session_name / "herdr.sock"
        )
        had_terminal_socket = bool(workspace_id) and terminal_socket.exists()
        host_pid = process.pid

        async with asyncio.TaskGroup() as tasks:
            workflow = tasks.create_task(self.workflow.run(workspace_id))

            async def watch_host_lifecycle() -> None:
                ownership_deadline = monotonic() + 2.0
                while True:
                    await asyncio.sleep(WorkflowConfig.STOP_POLL_INTERVAL_SECONDS)
                    if os.name == "nt" and stop_request.exists():
                        if not workflow.cancelling():
                            workflow.cancel()
                        return
                    now = monotonic()
                    if now < ownership_deadline:
                        continue
                    ownership_deadline = now + 2.0
                    if not self.owns_session_record(host_pid):
                        logger.warning(
                            "Session record {} disappeared or was superseded; stopping orphaned host {}.",
                            self.record_path,
                            host_pid,
                        )
                        self.workflow.storage_abandoned = True
                        self.workflow.shutting_down = True
                        if not workflow.cancelling():
                            workflow.cancel()
                        return
                    if had_terminal_socket and not terminal_socket.exists():
                        logger.warning(
                            "Terminal socket {} disappeared; stopping workflow host {} for session {!r}.",
                            terminal_socket,
                            host_pid,
                            self.session_name,
                        )
                        self.workflow.shutting_down = True
                        if not workflow.cancelling():
                            workflow.cancel()
                        return
                    with suppress(OSError, sqlite3.Error, ValueError, RuntimeError):
                        await self.workflow.poll_operator_chat_lifecycle()

            watcher = tasks.create_task(watch_host_lifecycle())
            try:
                await asyncio.wait((workflow,))
            finally:
                watcher.cancel()
        if workflow.cancelled():
            self.host_cancelled = True
            return WorkflowState.STOPPED
        return workflow.result()

    def owns_session_record(self, host_pid: int) -> bool:
        """Return False if `self.record_path` was deleted or replaced by a different host PID."""
        if not self.record_path.is_file():
            return False
        try:
            data = json.loads(self.record_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return False
        except (OSError, UnicodeError, json.JSONDecodeError):
            return True
        if not isinstance(data, dict):
            return False
        return data.get("pid") == host_pid or data.get("standby_pid") == host_pid

    def write_session_record(
        self,
        state: WorkflowState,
        process: psutil.Process | None,
        *,
        standby: bool = False,
    ) -> None:
        """Atomically write `runtime/workflow.json` with session identity, paths, config, and host PID."""
        # Break import cycle with workflow_runtimes.task.
        from forersi.workflow_runtimes.task import Task

        workflow_config = self.workflow.config
        task_store = getattr(self.workflow, "task", None)
        has_revision_auto_resume = False
        if isinstance(task_store, Task):
            task_store.reload_external_revisions()
            if (current_revision := task_store.current_task) is not None:
                revision_auto_resume = (
                    current_revision.task_submission.constraints.auto_resume_on_quota_reset
                )
                if revision_auto_resume is not None:
                    workflow_config.auto_resume_on_quota_reset = bool(revision_auto_resume)
                    has_revision_auto_resume = True
                revision_elastic = current_revision.task_submission.agent_team.elastic_slots
                if revision_elastic is not None:
                    workflow_config.elastic_slots = bool(revision_elastic)

        if has_revision_auto_resume or workflow_config.auto_resume_on_quota_reset:
            self.auto_resume_configured = True

        prior_paused_at: float | None = None
        if self.record_path.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                prior_stat = self.record_path.stat()
                prior_raw = json.loads(self.record_path.read_text(encoding="utf-8"))
                if isinstance(prior_raw, dict):
                    prior_configured = bool(prior_raw.get("auto_resume_configured"))
                    if prior_configured:
                        self.auto_resume_configured = True
                    if not has_revision_auto_resume and (
                        standby
                        or process is None
                        or self.workflow.standby
                        or (self.initial_record_written and prior_configured)
                        or (state != WorkflowState.RUNNING and prior_configured)
                    ):
                        saved_auto_resume = prior_raw.get("auto_resume_on_quota_reset")
                        if isinstance(saved_auto_resume, bool):
                            workflow_config.auto_resume_on_quota_reset = saved_auto_resume
                    if (
                        state != WorkflowState.RUNNING
                        and str(prior_raw.get("state") or "") != WorkflowState.RUNNING.value
                    ):
                        saved_paused_at = prior_raw.get("paused_at")
                        if (
                            isinstance(saved_paused_at, int | float)
                            and not isinstance(saved_paused_at, bool)
                            and math.isfinite(float(saved_paused_at))
                            and float(saved_paused_at) > 0.0
                        ):
                            prior_paused_at = float(saved_paused_at)
                        else:
                            prior_paused_at = prior_stat.st_mtime_ns / 1_000_000_000.0

        record: dict[str, object] = {
            "session_name": self.session_name,
            "workflow_name": self.workflow.workflow_name,
            "workflow_spec": self.workflow_spec,
            "harness": self.workflow.default_agent_config.harness,
            "entry_model": workflow_config.entry_model,
            "entry_effort": workflow_config.entry_effort,
            "max_attempts": workflow_config.max_attempts,
            "elastic_slots": workflow_config.elastic_slots,
            "auto_resume_on_quota_reset": workflow_config.auto_resume_on_quota_reset,
            "supports_progress_charts": self.workflow.has_progress_charts(),
            "task": str(workflow_config.task) if workflow_config.task is not None else None,
            "session_uuid": self.workflow.session_uuid,
            "cache_dir": str(self.workflow.cache_directory),
            "working_directory": str(self.working_directory),
            "agent_working_directory": str(self.workflow.agent_working_directory),
            "context_scope_root": str(self.workflow.context_scope_root),
            "binds_launch_repository_cwd": self.workflow.binds_launch_repository_cwd,
            "python_executable": sys.executable,
            "state": state,
        }
        if self.auto_resume_configured:
            record["auto_resume_configured"] = True
        if self.parent_node_id is not None:
            record["parent_node_id"] = self.parent_node_id
        if self.reference_sessions:
            record["references"] = [
                {"name": reference.name, "directory": str(reference.directory)}
                for reference in self.reference_sessions
            ]
        if self.workflow.session_skills:
            record["skills"] = [skill.slug for skill in self.workflow.session_skills]
        if self.workflow.session_knowledge_bases:
            record["knowledge_bases"] = [kb.slug for kb in self.workflow.session_knowledge_bases]
        custom_kb_dirs = [
            str(Path(p).resolve()) for p in getattr(self.workflow, "custom_knowledge_base_dirs", ())
        ]
        if custom_kb_dirs:
            record["knowledge_base_dirs"] = custom_kb_dirs
        if state != WorkflowState.RUNNING:
            if self.workflow.stop_reason:
                record["stop_reason"] = self.workflow.stop_reason
            record["paused_at"] = (
                prior_paused_at
                if (
                    prior_paused_at is not None
                    and (standby or process is None or self.workflow.standby)
                )
                else time.time()
            )
        if standby and process is not None:
            record["standby_pid"] = process.pid
            record["standby_created_at"] = process_create_time(process)
        elif process is not None:
            record["pid"] = process.pid
            record["process_created_at"] = process_create_time(process)
        write_private_text(self.record_path, json.dumps(record, indent=2) + "\n")
        self.initial_record_written = True
        snapshot_portable_session_assets(
            self.session_dir,
            task_path=workflow_config.task,
            workflow_spec=self.workflow_spec,
        )
        if state == WorkflowState.RUNNING and not standby and process is not None:
            # Break import cycle with quota_recovery -> workflow_runtimes.
            from forersi.workflow_runtimes.quota_recovery import (
                spawn_detached_host_guardian,
                stop_detached_recovery_helpers,
            )

            if workflow_config.auto_resume_on_quota_reset:
                spawn_detached_host_guardian(self.session_name, self.session_dir)
            else:
                stop_detached_recovery_helpers(self.session_dir)


def parse_saved_reference_sessions(
    raw: object,
    *,
    output_dir: Path | None = None,
    prefer_sibling: bool = False,
    session_root: Path | None = None,
) -> tuple[ReferenceSession, ...]:
    """Parse persisted `references` entries from `runtime/workflow.json` into live `ReferenceSession`s."""
    if not isinstance(raw, list):
        return ()
    resolved_session_root = session_root.resolve() if session_root is not None else None
    parsed: list[ReferenceSession] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        directory = entry.get("directory")
        if isinstance(name, str) and name and isinstance(directory, str) and directory:
            sibling_dir = (output_dir / name).resolve() if output_dir is not None else None
            resolved_dir = (
                None if is_foreign_os_path(directory) else Path(directory).expanduser().resolve()
            )
            if (
                prefer_sibling
                and sibling_dir is not None
                and sibling_dir.is_dir()
                and sibling_dir != resolved_session_root
            ):
                parsed.append(ReferenceSession(name=name, directory=sibling_dir))
            elif (
                resolved_dir is not None
                and resolved_dir.is_dir()
                and resolved_dir != resolved_session_root
            ):
                parsed.append(ReferenceSession(name=name, directory=resolved_dir))
            elif (
                sibling_dir is not None
                and sibling_dir.is_dir()
                and sibling_dir != resolved_session_root
            ):
                parsed.append(ReferenceSession(name=name, directory=sibling_dir))
            else:
                # Break import cycle with sessions.manager -> workflow_runner.
                from forersi.sessions.manager import resolve_session_storage

                fallback_root = (
                    output_dir
                    if output_dir is not None
                    else (resolved_dir.parent if resolved_dir is not None else Path.cwd())
                )
                with suppress(OSError, sqlite3.Error):
                    bound_root = resolve_session_storage(name, fallback_root).resolve()
                    bound_dir = (bound_root / name).resolve()
                    if bound_dir.is_dir() and bound_dir != resolved_session_root:
                        parsed.append(ReferenceSession(name=name, directory=bound_dir))
    return tuple(parsed)

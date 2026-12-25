# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Location-independent session relocation detection and internal path-rebasing helpers.

Cycle-free leaf module shared across `workflow_runtimes/`, `sessions/`, `cli/`, and
`agent_runtimes/` so terminal-ownership guards, native harness storage guards, and CLI/record
rebasing all consult one canonical relocation detector without cross-layer import cycles.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from collections.abc import Collection, Mapping
from contextlib import closing, suppress
from pathlib import Path
from uuid import uuid4

from forersi.config import WorkflowConfig, user_state_dir
from forersi.utils.paths import remove_directory_tree, write_private_text

__all__ = [
    "CONTEXT_SCOPE_ROOT_ENV",
    "HOST_LOCATION_MARKER_NAME",
    "PORTABLE_ACTIVE_WORKFLOW_DIR_NAME",
    "PORTABLE_BASELINE_META_NAME",
    "PORTABLE_BASELINE_WORKSPACE_NAME",
    "PORTABLE_TASK_FILENAME",
    "PORTABLE_WORKFLOW_DIR_NAME",
    "SESSION_CWDS_DIR_NAME",
    "STARTER_CWD_DIR_NAME",
    "cleanup_session_agent_working_directories",
    "current_host_name",
    "detect_unmarked_session_relocation",
    "discover_managed_inner_session_dirs",
    "ensure_isolated_session_cwd",
    "ensure_saved_session_agent_working_directory",
    "is_directory_usable_for_cache",
    "is_foreign_os_path",
    "is_inside",
    "is_isolated_session_cwd",
    "is_relocated_session_directory",
    "is_remote_ssh_mirror_directory",
    "is_valid_terminal_session_name",
    "looks_like_workflow_path_spec",
    "match_session_workspace_node_id",
    "owns_native_harness_storage",
    "read_session_workflow_record",
    "rebase_session_internal_path",
    "rebase_task_file_path",
    "rebase_workflow_spec",
    "rebase_workspace_path_string",
    "resolve_archived_workflow_source",
    "resolve_enclosing_git_root",
    "resolve_local_workflow_spec_dir",
    "resolve_remote_ssh_mirror",
    "resolve_session_agent_working_directory",
    "resolve_session_workspace_subpath",
    "resolve_sibling_or_subworkflow_session_dir",
    "session_logical_name",
    "split_workflow_spec_class_suffix",
]

CONTEXT_SCOPE_ROOT_ENV = "FORERSI_CONTEXT_SCOPE_ROOT"
HOST_LOCATION_MARKER_NAME = ".host-location.json"
PORTABLE_TASK_FILENAME = "source_task.md"
PORTABLE_WORKFLOW_DIR_NAME = "portable_workflow"
PORTABLE_ACTIVE_WORKFLOW_DIR_NAME = "portable_active_workflow"
PORTABLE_BASELINE_WORKSPACE_NAME = "0-portable"
PORTABLE_BASELINE_META_NAME = ".portable-baseline.json"
SESSION_CWDS_DIR_NAME = "session-cwds"
STARTER_CWD_DIR_NAME = "starter_cwd"
SAFE_SESSION_UUID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
WORKSPACES_SEGMENT_RE = re.compile(r"(?:^|[/\\])workspaces[/\\]([^/\\]+)$")


def is_relocated_session_directory(
    session_directory: Path,
    record: Mapping[str, object] | None = None,
) -> bool:
    """Return whether `session_directory` is an unrebased copy or relocated folder rather than its original host path.

    Detection flow:
        resolve `session_directory` (plus enclosing root when inside `subworkflows/`)
            +-- `remote_ssh_target` set on session/root record --> `False` (managed local SSH mirror)
            +-- `.host-location.json` present and != `<hostname>:<root>` --> `True`
            +-- root `session_name` != `<root>.name` --> `True`
            +-- root `.host-location.json` matched --> `False`
            +-- pre-marker legacy session --> `detect_unmarked_session_relocation`
    """
    resolved = session_directory.expanduser().resolve()
    is_subworkflow = resolved.parent.name == WorkflowConfig.SUBWORKFLOWS_DIR_NAME
    root_session = resolved.parent.parent if is_subworkflow else resolved
    root_record: Mapping[str, object] = (
        record
        if (record is not None and not is_subworkflow)
        else (read_session_workflow_record(root_session) or {})
    )
    effective_record: Mapping[str, object] = (
        record if record is not None else (read_session_workflow_record(resolved) or {})
    )
    if is_remote_ssh_mirror_directory(resolved, effective_record) or is_remote_ssh_mirror_directory(
        root_session, root_record
    ):
        return False

    current_hostname = current_host_name()
    probe_roots = (resolved, root_session) if is_subworkflow else (resolved,)
    has_root_marker = False
    for root in probe_roots:
        marker_file = root / WorkflowConfig.RUNTIME_DIR_NAME / HOST_LOCATION_MARKER_NAME
        if marker_file.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                parsed = json.loads(marker_file.read_text(encoding="utf-8"))
                if isinstance(parsed, dict) and isinstance(parsed.get("host_location"), str):
                    if root == root_session:
                        has_root_marker = True
                    if parsed["host_location"] != f"{current_hostname}:{root}":
                        return True

    saved_name = root_record.get("session_name")
    if isinstance(saved_name, str) and saved_name and saved_name != root_session.name:
        return True
    if has_root_marker:
        return False
    if detect_unmarked_session_relocation(root_session, root_record):
        return True
    if is_subworkflow:
        return detect_unmarked_session_relocation(resolved, effective_record)
    return False


def owns_native_harness_storage(session_directory: Path) -> bool:
    """Return whether `session_directory` owns host-local native CLI stores (`~/.gemini`, `~/.claude`)."""
    resolved = session_directory.expanduser().resolve()
    is_subworkflow = resolved.parent.name == WorkflowConfig.SUBWORKFLOWS_DIR_NAME
    root_session = resolved.parent.parent if is_subworkflow else resolved
    if is_remote_ssh_mirror_directory(resolved) or is_remote_ssh_mirror_directory(root_session):
        return False
    return not is_relocated_session_directory(resolved)


def is_valid_terminal_session_name(name: str) -> bool:
    """Return whether `name` satisfies `forersi-terminal`'s `1..64` ASCII `[A-Za-z0-9._-]` contract."""
    if not name or len(name.encode("utf-8")) > 64:
        return False
    if name in {".", "..", "help", "-h", "--help"}:
        return False
    return all(char.isascii() and (char.isalnum() or char in "._-") for char in name)


def current_host_name() -> str:
    """Return the current host's stable machine name across POSIX and Windows."""
    return os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME", "")


def is_foreign_os_path(raw_path: str) -> bool:
    """Return whether `raw_path` uses another OS family's path syntax (`C:\\...` on POSIX or `/...` on Windows)."""
    if os.name != "nt":
        return "\\" in raw_path or (
            len(raw_path) >= 2 and raw_path[0].isalpha() and raw_path[1] == ":"
        )
    return raw_path.startswith("/") and not raw_path.startswith("//")


def is_directory_usable_for_cache(candidate: Path | str) -> bool:
    """Return whether `candidate` is a native-OS absolute path under an existing writable directory."""
    raw_value = str(candidate).strip()
    if not raw_value or is_foreign_os_path(raw_value):
        return False
    try:
        expanded = Path(raw_value).expanduser()
        if not expanded.is_absolute():
            return False
        if expanded.is_dir():
            return os.access(expanded, os.W_OK)
        parent = expanded.parent
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        return parent.is_dir() and os.access(parent, os.W_OK)
    except OSError:
        return False


def is_inside(path: Path, root: Path) -> bool:
    """Return whether `path` resolves under `root`."""
    try:
        return path.resolve().is_relative_to(root.resolve())
    except OSError:
        return False


def rebase_workspace_path_string(
    raw_path: str | None,
    session_directory: Path,
    *,
    exploration_id: str | None = None,
    prefer_portable_baseline: bool = False,
) -> str | None:
    """Rebase `<any_prefix>/workspaces/<leaf>` (or `#0` portable snapshot) onto `<session>/workspaces/`."""
    if not raw_path:
        return raw_path
    candidate = Path(raw_path)
    session_root = session_directory.resolve()
    local_workspaces = session_root / WorkflowConfig.WORKSPACES_DIR_NAME
    if candidate.is_absolute() and candidate.exists():
        try:
            resolved = candidate.resolve()
            if resolved.is_relative_to(session_root):
                return str(resolved)
        except OSError:
            pass
    segment_match = WORKSPACES_SEGMENT_RE.search(raw_path.rstrip("/\\"))
    if segment_match is None:
        if exploration_id == "0":
            portable_baseline = (local_workspaces / PORTABLE_BASELINE_WORKSPACE_NAME).resolve()
            if portable_baseline.is_dir() and (prefer_portable_baseline or not candidate.exists()):
                return str(portable_baseline)
        return raw_path
    leaf_name = segment_match.group(1)
    rebased_path = (local_workspaces / leaf_name).resolve()
    if rebased_path.exists():
        return str(rebased_path)
    if not prefer_portable_baseline and candidate.exists():
        return raw_path
    if exploration_id == "0":
        portable_baseline = (local_workspaces / PORTABLE_BASELINE_WORKSPACE_NAME).resolve()
        if portable_baseline.is_dir():
            return str(portable_baseline)
    if not candidate.exists():
        return str(rebased_path)
    return raw_path


def rebase_session_internal_path(
    raw_path: str,
    session_directory: Path,
    *,
    include_watchdog_reports: bool = False,
) -> str:
    """Rebase an absolute path targeting a session-internal runtime subtree onto `session_directory`."""
    cleaned = raw_path.strip()
    if not cleaned or "\n" in cleaned or "\r" in cleaned:
        return raw_path
    normalized = cleaned.replace("\\", "/")
    is_absolute_path = normalized.startswith("/") or (
        len(normalized) >= 2 and normalized[0].isalpha() and normalized[1] == ":"
    )
    if not is_absolute_path:
        return raw_path
    session_root = session_directory.resolve()
    if (
        session_root.parent.name != WorkflowConfig.SUBWORKFLOWS_DIR_NAME
        and f"/{WorkflowConfig.SUBWORKFLOWS_DIR_NAME}/" in normalized
    ):
        subworkflow_tail = normalized.rsplit(f"/{WorkflowConfig.SUBWORKFLOWS_DIR_NAME}/", 1)[1]
        if subworkflow_tail:
            return str(
                (session_root / WorkflowConfig.SUBWORKFLOWS_DIR_NAME / subworkflow_tail).resolve()
            )
    markers: list[tuple[str, Path]] = [
        (
            f"/{WorkflowConfig.RUNTIME_DIR_NAME}/{WorkflowConfig.HARNESSES_DIR_NAME}/",
            Path(WorkflowConfig.RUNTIME_DIR_NAME) / WorkflowConfig.HARNESSES_DIR_NAME,
        ),
        (
            f"/{WorkflowConfig.RUNTIME_DIR_NAME}/workflow_archive/",
            Path(WorkflowConfig.RUNTIME_DIR_NAME) / "workflow_archive",
        ),
        (
            f"/{WorkflowConfig.RUNTIME_DIR_NAME}/task/",
            Path(WorkflowConfig.RUNTIME_DIR_NAME) / "task",
        ),
        (
            f"/{WorkflowConfig.RUNTIME_DIR_NAME}/skills/",
            Path(WorkflowConfig.RUNTIME_DIR_NAME) / "skills",
        ),
        (
            f"/{WorkflowConfig.RUNTIME_DIR_NAME}/knowledge/",
            Path(WorkflowConfig.RUNTIME_DIR_NAME) / "knowledge",
        ),
        (
            f"/{WorkflowConfig.RUNTIME_DIR_NAME}/knowledge_bases/",
            Path(WorkflowConfig.RUNTIME_DIR_NAME) / "knowledge_bases",
        ),
    ]
    if include_watchdog_reports:
        markers.append(("/watchdog/", Path("watchdog")))
    for marker, relative_prefix in markers:
        if marker in normalized:
            tail = normalized.rsplit(marker, 1)[1]
            if tail:
                return str((session_root / relative_prefix / tail).resolve())
    for portable_dir in (
        PORTABLE_ACTIVE_WORKFLOW_DIR_NAME,
        PORTABLE_WORKFLOW_DIR_NAME,
        STARTER_CWD_DIR_NAME,
        "skills",
        "knowledge",
        "knowledge_bases",
    ):
        exact_marker = f"/{WorkflowConfig.RUNTIME_DIR_NAME}/{portable_dir}"
        if normalized.endswith(exact_marker):
            return str((session_root / WorkflowConfig.RUNTIME_DIR_NAME / portable_dir).resolve())
        prefix_marker = f"{exact_marker}/"
        if prefix_marker in normalized:
            tail = normalized.rsplit(prefix_marker, 1)[1]
            return str(
                (session_root / WorkflowConfig.RUNTIME_DIR_NAME / portable_dir / tail).resolve()
            )
    return raw_path


def resolve_local_workflow_spec_dir(workflow_spec: str) -> Path | None:
    """Return the workflow package directory when `workflow_spec` points to a local directory or `workflow.py`."""
    raw_value = workflow_spec.strip()
    if not raw_value:
        return None
    path_portion, _ = split_workflow_spec_class_suffix(raw_value)
    candidate_path = Path(path_portion).expanduser()
    if candidate_path.is_file() and candidate_path.name == "workflow.py":
        return candidate_path.parent.resolve()
    if candidate_path.is_dir() and (candidate_path / "workflow.py").is_file():
        return candidate_path.resolve()
    return None


def resolve_archived_workflow_source(session_directory: Path, raw_source: str) -> Path | None:
    """Resolve a relocated or archived `ExplorationItem.workflow_source` inside `session_directory`."""
    cleaned = raw_source.strip()
    if not cleaned:
        return None
    cleaned_path, _ = split_workflow_spec_class_suffix(cleaned)
    session_root = session_directory.resolve()
    rebased_internal = rebase_session_internal_path(cleaned_path, session_root)
    if (resolved_internal := resolve_local_workflow_spec_dir(rebased_internal)) is not None:
        return resolved_internal
    normalized_target = cleaned_path.replace("\\", "/").rstrip("/")
    target_leaf = normalized_target.rsplit("/", 1)[-1]
    if target_leaf.endswith(".py"):
        target_leaf = normalized_target.rsplit("/", 2)[-2] if "/" in normalized_target else ""
    history_path = (
        session_root / WorkflowConfig.RUNTIME_DIR_NAME / "workflow_archive" / "history.jsonl"
    )
    if history_path.is_file():
        with suppress(OSError, UnicodeError):
            lines = history_path.read_text(encoding="utf-8").splitlines()
            for raw_line in reversed(lines):
                if not raw_line.strip():
                    continue
                with suppress(json.JSONDecodeError):
                    entry = json.loads(raw_line)
                    if not isinstance(entry, dict):
                        continue
                    previous_spec_path, _ = split_workflow_spec_class_suffix(
                        str(entry.get("previous_workflow_spec") or "")
                    )
                    previous_spec = previous_spec_path.replace("\\", "/").rstrip("/")
                    archived_raw = str(entry.get("archived_workflow_dir") or "").strip()
                    if not archived_raw:
                        continue
                    rebased_archived = rebase_session_internal_path(archived_raw, session_root)
                    resolved_archived = resolve_local_workflow_spec_dir(rebased_archived)
                    if resolved_archived is None:
                        continue
                    if previous_spec == normalized_target or (
                        previous_spec.endswith("/workflow.py")
                        and previous_spec[: -len("/workflow.py")] == normalized_target
                    ):
                        return resolved_archived
    archive_root = session_root / WorkflowConfig.RUNTIME_DIR_NAME / "workflow_archive"
    if target_leaf and archive_root.is_dir():
        with suppress(OSError):
            for candidate_entry in sorted(archive_root.iterdir(), reverse=True):
                if (
                    candidate_entry.is_dir()
                    and (candidate_entry / "workflow.py").is_file()
                    and (
                        candidate_entry.name == target_leaf
                        or candidate_entry.name.split("-", 1)[-1] == target_leaf
                    )
                ):
                    return candidate_entry.resolve()
    return None


def rebase_task_file_path(
    raw_task: str,
    *,
    session_root: Path,
    prefer_portable: bool = False,
) -> Path | None:
    """Resolve a relocated task Markdown file from `<session>/runtime/task/source_task.md` or `./tasks/...`."""
    rebased_internal = rebase_session_internal_path(raw_task, session_root)
    if rebased_internal != raw_task and Path(rebased_internal).is_file():
        return Path(rebased_internal).resolve()
    portable_task = session_root / WorkflowConfig.RUNTIME_DIR_NAME / "task" / PORTABLE_TASK_FILENAME
    if prefer_portable and portable_task.is_file():
        return portable_task.resolve()
    normalized_task = raw_task.replace("\\", "/")
    if "/tasks/" in normalized_task:
        relative_tail = normalized_task.split("/tasks/", 1)[1]
        working_candidate = (Path.cwd() / "tasks" / relative_tail).resolve()
        if working_candidate.is_file():
            return working_candidate
    from forersi.workflow_runtimes.starter_tasks import (
        builtin_task_name_for_path,
        discover_builtin_tasks,
    )

    if (builtin_name := builtin_task_name_for_path(raw_task)) is not None and (
        builtin_path := discover_builtin_tasks().get(builtin_name)
    ) is not None:
        return builtin_path
    if portable_task.is_file():
        return portable_task.resolve()
    return None


def match_session_workspace_node_id(
    raw_workflow_path: str | None,
    *,
    session_directory: Path,
    workspaces_directory: Path,
    node_ids: Collection[str],
    workspace_path_to_id: Mapping[Path, str],
    allow_unregistered_numeric_prefix: bool = False,
) -> str | None:
    """Return the exploration `#ID` owned by `session_directory` whose `workspaces/<id>-*` matches `raw_workflow_path`.

    Called by `ui.tui.work_progress.subworkflow_sessions` and `workflows.rsi.default.inner_sessions`
    to attribute inner task sessions and `.workflow-switch` transitions onto their owning outer
    exploration node without claiming sibling `outputs/<other-session>/workspaces/<id>-*` trees.
    """
    if not raw_workflow_path or not raw_workflow_path.strip():
        return None
    spec_path_text, _ = split_workflow_spec_class_suffix(raw_workflow_path.strip())
    if not spec_path_text:
        return None
    candidate_path = Path(spec_path_text).expanduser()
    if candidate_path.name == "workflow.py":
        candidate_path = candidate_path.parent
    with suppress(OSError):
        resolved = candidate_path.resolve()
        if (direct_id := workspace_path_to_id.get(resolved)) is not None:
            return direct_id
        if resolved.parent == workspaces_directory.resolve():
            prefix, separator, _ = resolved.name.partition("-")
            if separator and (
                prefix in node_ids or (allow_unregistered_numeric_prefix and prefix.isdigit())
            ):
                return prefix

    normalized = spec_path_text.replace("\\", "/").rstrip("/").removesuffix("/workflow.py")
    parts = [part for part in normalized.split("/") if part]
    if WorkflowConfig.WORKSPACES_DIR_NAME not in parts:
        return None
    workspaces_index = len(parts) - 1 - parts[::-1].index(WorkflowConfig.WORKSPACES_DIR_NAME)
    if workspaces_index + 1 >= len(parts):
        return None
    owner_segment = parts[workspaces_index - 1] if workspaces_index >= 1 else None
    if owner_segment is not None and owner_segment not in allowed_workspace_owner_names(
        session_directory
    ):
        return None
    workspace_leaf = parts[workspaces_index + 1]
    for workspace_path, exploration_id in workspace_path_to_id.items():
        if workspace_path.name == workspace_leaf:
            return exploration_id
    prefix, separator, _ = workspace_leaf.partition("-")
    if separator and prefix in node_ids:
        return prefix
    return None


def allowed_workspace_owner_names(session_directory: Path) -> set[str]:
    """Return valid `<owner>` directory names for `session_directory` across local, relocated, and `--ssh` mirrors."""
    session_root = session_directory.expanduser().resolve()
    allowed = {session_root.name}
    record = read_session_workflow_record(session_root)
    if isinstance(record, Mapping):
        for key in ("session_name", "remote_session_name"):
            raw_name = record.get(key)
            if isinstance(raw_name, str) and raw_name.strip():
                allowed.add(raw_name.strip())
    return allowed


def resolve_session_workspace_subpath(
    raw_path_text: str,
    *,
    session_root: Path,
    output_root: Path,
    prior_session_name: str | None = None,
    require_own_session: bool = False,
) -> Path | None:
    """Resolve `<owner>/workspaces/<leaf>[/<tail>]` to `<session_root>/workspaces/...` or a sibling session."""
    normalized = raw_path_text.replace("\\", "/")
    path_parts = [part for part in normalized.split("/") if part]
    if "workspaces" not in path_parts:
        return None
    workspaces_index = len(path_parts) - 1 - path_parts[::-1].index("workspaces")
    if workspaces_index < 1 or workspaces_index + 1 >= len(path_parts):
        return None
    owner_session = path_parts[workspaces_index - 1]
    candidate_leaf = path_parts[workspaces_index + 1]
    trailing_parts = path_parts[workspaces_index + 2 :]
    own_session_names = {session_root.name}
    if prior_session_name:
        own_session_names.add(prior_session_name)

    in_session_base = session_root / WorkflowConfig.WORKSPACES_DIR_NAME / candidate_leaf
    in_session_target = (
        in_session_base.joinpath(*trailing_parts) if trailing_parts else in_session_base
    )
    if owner_session in own_session_names and in_session_target.exists():
        return in_session_target.resolve()
    if require_own_session:
        return None

    sibling_base = output_root / owner_session / WorkflowConfig.WORKSPACES_DIR_NAME / candidate_leaf
    sibling_target = sibling_base.joinpath(*trailing_parts) if trailing_parts else sibling_base
    if sibling_target.exists():
        return sibling_target.resolve()
    if in_session_target.exists():
        return in_session_target.resolve()
    return None


def rebase_workflow_spec(
    raw_spec: str,
    *,
    fallback_workflow_name: str,
    session_root: Path,
    output_root: Path,
    prefer_portable: bool = False,
    prior_session_name: str | None = None,
    allow_co_relocated_sibling: bool = False,
) -> str:
    """Rebase a relocated directory/file `workflow_spec` or fall back cleanly to portable/built-in specs."""
    cleaned_spec = raw_spec.strip()
    if not cleaned_spec:
        return fallback_workflow_name
    spec_path_text, class_suffix = split_workflow_spec_class_suffix(cleaned_spec)
    rebased_internal = rebase_session_internal_path(spec_path_text, session_root)
    if rebased_internal != spec_path_text:
        rebased_internal_path = Path(rebased_internal)
        if rebased_internal.endswith(".py") and rebased_internal_path.is_file():
            return f"{rebased_internal_path.resolve()}{class_suffix}"
        resolved_internal_dir = resolve_local_workflow_spec_dir(rebased_internal)
        if resolved_internal_dir is not None:
            if class_suffix:
                return f"{(resolved_internal_dir / 'workflow.py').resolve()}{class_suffix}"
            return str(resolved_internal_dir)
    if not looks_like_workflow_path_spec(spec_path_text):
        return cleaned_spec

    portable_directory = session_root / WorkflowConfig.RUNTIME_DIR_NAME / PORTABLE_WORKFLOW_DIR_NAME
    if prefer_portable and not is_inside(Path(spec_path_text).expanduser(), session_root):
        in_session_workspace = resolve_session_workspace_subpath(
            spec_path_text,
            session_root=session_root,
            output_root=output_root,
            prior_session_name=prior_session_name,
            require_own_session=not allow_co_relocated_sibling,
        )
        if in_session_workspace is not None:
            if (
                in_session_workspace.is_dir()
                and class_suffix
                and (in_session_workspace / "workflow.py").is_file()
            ):
                return f"{(in_session_workspace / 'workflow.py').resolve()}{class_suffix}"
            return f"{in_session_workspace}{class_suffix}"
        if (portable_directory / "workflow.py").is_file():
            return f"{(portable_directory / 'workflow.py').resolve()}{class_suffix}"

    if resolve_local_workflow_spec_dir(spec_path_text) is not None:
        return cleaned_spec
    if spec_path_text.endswith(".py") and Path(spec_path_text).expanduser().is_file():
        return cleaned_spec

    workspace_target = resolve_session_workspace_subpath(
        spec_path_text,
        session_root=session_root,
        output_root=output_root,
        prior_session_name=prior_session_name,
        require_own_session=False,
    )
    if workspace_target is not None:
        if (
            workspace_target.is_dir()
            and class_suffix
            and (workspace_target / "workflow.py").is_file()
        ):
            return f"{(workspace_target / 'workflow.py').resolve()}{class_suffix}"
        return f"{workspace_target}{class_suffix}"

    if (portable_directory / "workflow.py").is_file():
        return f"{(portable_directory / 'workflow.py').resolve()}{class_suffix}"

    archive_root = session_root / WorkflowConfig.RUNTIME_DIR_NAME / "workflow_archive"
    if archive_root.is_dir():
        archived_snapshots = sorted(
            (
                entry
                for entry in archive_root.iterdir()
                if entry.is_dir() and (entry / "workflow.py").is_file()
            ),
            reverse=True,
        )
        if archived_snapshots:
            return f"{(archived_snapshots[0] / 'workflow.py').resolve()}{class_suffix}"

    return fallback_workflow_name


def detect_unmarked_session_relocation(
    session_root: Path,
    record: Mapping[str, object],
) -> bool:
    """Infer cross-directory or cross-host relocation causally when `.host-location.json` is absent.

    Probe flow:
        `runtime/subworkflows.json` --> outside `session_root`? -> True
        `explorations/lineage.sqlite3` --> `detect_unmarked_lineage_relocation` -> True
        `runtime/harnesses/{claude,agy}` --> `detect_unmarked_harness_relocation` -> True
        `runtime/active_workflow.json` & `workflow.json` (`working_directory`/`cache_dir`/`task`/`workflow_spec`)
            --> missing local path or foreign session-internal path -> True
    """
    runtime_dir = session_root / WorkflowConfig.RUNTIME_DIR_NAME
    if detect_unmarked_subworkflows_relocation(runtime_dir, session_root):
        return True
    if detect_unmarked_lineage_relocation(session_root):
        return True
    if detect_unmarked_harness_relocation(runtime_dir, session_root):
        return True

    output_root = session_root.parent.resolve()
    prior_session_name = str(record.get("session_name") or "").strip() or None
    same_session_name = prior_session_name is None or prior_session_name == session_root.name

    def points_to_foreign_co_relocated_workspace(raw_path_text: str) -> bool:
        if not same_session_name or not raw_path_text:
            return False
        co_relocated = resolve_session_workspace_subpath(
            raw_path_text,
            session_root=session_root,
            output_root=output_root,
            prior_session_name=prior_session_name,
            require_own_session=False,
        )
        if co_relocated is None:
            return False
        with suppress(OSError):
            return Path(raw_path_text).expanduser().resolve() != co_relocated
        return True

    active_path = runtime_dir / "active_workflow.json"
    if active_path.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            active_payload = json.loads(active_path.read_text(encoding="utf-8"))
            if isinstance(active_payload, dict):
                effective_key = (
                    "workflow_dir" if active_payload.get("status") == "active" else "fallback_dir"
                )
                for dir_key in ("workflow_dir", "fallback_dir", "previous_workflow_dir"):
                    active_dir = str(active_payload.get(dir_key) or "").strip()
                    if active_dir and (
                        (dir_key == effective_key and not Path(active_dir).expanduser().is_dir())
                        or (
                            rebase_session_internal_path(active_dir, session_root) != active_dir
                            and not is_inside(Path(active_dir).expanduser(), session_root)
                        )
                        or points_to_foreign_co_relocated_workspace(active_dir)
                    ):
                        return True

    history_path = runtime_dir / "workflow_archive" / "history.jsonl"
    if history_path.is_file():
        with suppress(OSError, UnicodeError):
            for raw_line in history_path.read_text(encoding="utf-8").splitlines():
                if not raw_line.strip():
                    continue
                with suppress(json.JSONDecodeError):
                    entry = json.loads(raw_line)
                    if not isinstance(entry, dict):
                        continue
                    archived_dir = str(entry.get("archived_workflow_dir") or "").strip()
                    if (
                        archived_dir
                        and rebase_session_internal_path(archived_dir, session_root) != archived_dir
                        and not is_inside(Path(archived_dir).expanduser(), session_root)
                    ):
                        return True
                    for spec_key in ("previous_workflow_spec", "next_workflow_dir"):
                        spec_val = str(entry.get(spec_key) or "").strip()
                        spec_path, _ = split_workflow_spec_class_suffix(spec_val)
                        if points_to_foreign_co_relocated_workspace(spec_path):
                            return True

    saved_working_dir = record.get("working_directory")
    if isinstance(saved_working_dir, str) and saved_working_dir.strip():
        working_dir_candidate = Path(saved_working_dir).expanduser()
        if not working_dir_candidate.is_dir():
            return True
        if rebase_session_internal_path(
            saved_working_dir, session_root
        ) != saved_working_dir and not is_inside(working_dir_candidate, session_root):
            return True
    saved_agent_cwd = record.get("agent_working_directory")
    if (
        isinstance(saved_agent_cwd, str)
        and saved_agent_cwd.strip()
        and not Path(saved_agent_cwd).expanduser().is_dir()
    ):
        return True
    saved_cache = record.get("cache_dir")
    if (
        isinstance(saved_cache, str)
        and saved_cache.strip()
        and not is_directory_usable_for_cache(saved_cache)
    ):
        return True
    saved_task = record.get("task")
    if isinstance(saved_task, str) and saved_task.strip():
        task_candidate = Path(saved_task).expanduser()
        if not task_candidate.is_file():
            return True
        if rebase_session_internal_path(saved_task, session_root) != saved_task and not is_inside(
            task_candidate, session_root
        ):
            return True
    saved_spec = str(record.get("workflow_spec") or "").strip()
    spec_path_text, _ = split_workflow_spec_class_suffix(saved_spec)
    if saved_spec and (
        (
            rebase_session_internal_path(spec_path_text, session_root) != spec_path_text
            and not is_inside(Path(spec_path_text).expanduser(), session_root)
        )
        or points_to_foreign_co_relocated_workspace(spec_path_text)
    ):
        return True
    return bool(
        saved_spec
        and looks_like_workflow_path_spec(spec_path_text)
        and resolve_local_workflow_spec_dir(spec_path_text) is None
        and not Path(spec_path_text).expanduser().exists()
    )


def looks_like_workflow_path_spec(spec_path_text: str) -> bool:
    """Return True when `spec_path_text` uses filesystem path separators, `.py`, `~`/`.`, or a Windows drive."""
    return (
        "/" in spec_path_text
        or "\\" in spec_path_text
        or spec_path_text.endswith(".py")
        or spec_path_text.startswith((".", "~"))
        or (len(spec_path_text) >= 2 and spec_path_text[0].isalpha() and spec_path_text[1] == ":")
    )


def split_workflow_spec_class_suffix(workflow_spec: str) -> tuple[str, str]:
    """Split `workflow_spec` into `(path_or_module, ':ClassName')`, preserving Windows drive letters."""
    cleaned = workflow_spec.strip()
    if not cleaned or ":" not in cleaned:
        return cleaned, ""
    prefix, _, suffix = cleaned.rpartition(":")
    if (
        prefix
        and suffix
        and "/" not in suffix
        and "\\" not in suffix
        and not (
            len(cleaned) >= 2 and cleaned[0].isalpha() and cleaned[1] == ":" and len(prefix) == 1
        )
    ):
        return prefix, f":{suffix}"
    return cleaned, ""


def read_session_workflow_record(session_root: Path) -> dict[str, object] | None:
    """Read `<session_root>/runtime/workflow.json` as a dictionary when present and valid."""
    record_path = (
        session_root / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )
    if not record_path.is_file():
        return None
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        parsed = json.loads(record_path.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            return parsed
    return None


def resolve_remote_ssh_mirror(
    session_directory: Path,
    record: Mapping[str, object] | None = None,
) -> tuple[str | None, Path]:
    """Return `(remote_ssh_target, mirror_root)` for a local `--ssh` mirror, else `(None, resolved)`."""
    resolved = session_directory.expanduser().resolve()
    if resolved.parent.name == WorkflowConfig.SUBWORKFLOWS_DIR_NAME:
        parent_root = resolved.parent.parent
        parent_record = read_session_workflow_record(parent_root) or {}
        parent_target = parent_record.get("remote_ssh_target")
        if isinstance(parent_target, str) and parent_target.strip():
            return parent_target.strip(), parent_root
    effective_record = (
        record if record is not None else (read_session_workflow_record(resolved) or {})
    )
    raw_target = effective_record.get("remote_ssh_target")
    if isinstance(raw_target, str) and raw_target.strip():
        return raw_target.strip(), resolved
    return None, resolved


def is_remote_ssh_mirror_directory(
    session_directory: Path,
    record: Mapping[str, object] | None = None,
) -> bool:
    """Return whether `session_directory` is a local `--ssh` mirror record (`remote_ssh_target` set)."""
    return resolve_remote_ssh_mirror(session_directory, record)[0] is not None


def detect_unmarked_subworkflows_relocation(runtime_dir: Path, session_root: Path) -> bool:
    """Return `True` when `runtime/subworkflows.json` points to directories outside `session_root`."""
    subworkflows_record = runtime_dir / WorkflowConfig.SUBWORKFLOWS_RECORD_NAME
    if not subworkflows_record.is_file():
        return False
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        subworkflows_payload = json.loads(subworkflows_record.read_text(encoding="utf-8"))
        if isinstance(subworkflows_payload, dict) and isinstance(
            subworkflows_payload.get("subworkflows"), list
        ):
            for entry in subworkflows_payload["subworkflows"]:
                if not isinstance(entry, dict):
                    continue
                raw_subworkflow_dir = str(entry.get("directory") or "").strip()
                if raw_subworkflow_dir and not is_inside(
                    Path(raw_subworkflow_dir).expanduser(), session_root
                ):
                    return True
    return False


def detect_unmarked_lineage_relocation(session_root: Path) -> bool:
    """Return `True` when `explorations/lineage.sqlite3` records workspaces outside `session_root`."""
    database_path = session_root / "explorations" / "lineage.sqlite3"
    if not database_path.is_file():
        return False
    rows: list[tuple[object, object]] = []
    with (
        suppress(sqlite3.Error),
        closing(sqlite3.connect(database_path, timeout=5.0)) as connection,
    ):
        rows = connection.execute(
            "SELECT exploration_id, code_workspace_path FROM explorations "
            "WHERE code_workspace_path IS NOT NULL AND code_workspace_path != ''"
        ).fetchall()
    for exploration_id, raw_workspace_path in rows:
        workspace_path_text = str(raw_workspace_path).strip()
        if not workspace_path_text:
            continue
        if (
            segment_match := WORKSPACES_SEGMENT_RE.search(workspace_path_text.rstrip("/\\"))
        ) is not None:
            if not is_inside(Path(workspace_path_text).expanduser(), session_root) and (
                str(exploration_id) != "0"
                or not Path(workspace_path_text).expanduser().exists()
                or (
                    session_root / WorkflowConfig.WORKSPACES_DIR_NAME / segment_match.group(1)
                ).exists()
            ):
                return True
        elif str(exploration_id) == "0" and not Path(workspace_path_text).expanduser().exists():
            return True
    return False


def detect_unmarked_harness_relocation(runtime_dir: Path, session_root: Path) -> bool:
    """Return `True` when `claude` or `agy` member state references another session directory."""
    harnesses_dir = runtime_dir / WorkflowConfig.HARNESSES_DIR_NAME
    claude_dir = harnesses_dir / "claude"
    if claude_dir.is_dir():
        claude_marker = (
            f"/{WorkflowConfig.RUNTIME_DIR_NAME}/{WorkflowConfig.HARNESSES_DIR_NAME}/claude/"
        )
        with suppress(OSError):
            for session_file in claude_dir.glob("member-*.session"):
                with suppress(OSError, UnicodeError, json.JSONDecodeError):
                    parsed_session = json.loads(session_file.read_text(encoding="utf-8"))
                    if not isinstance(parsed_session, dict):
                        continue
                    raw_link = str(parsed_session.get("transcript_link") or "").strip()
                    if not raw_link:
                        continue
                    if is_foreign_os_path(raw_link):
                        return True
                    link_path = Path(raw_link).expanduser()
                    if link_path.is_symlink():
                        resolved_target = link_path.resolve()
                        normalized_target = str(resolved_target).replace("\\", "/")
                        if claude_marker in normalized_target and not is_inside(
                            resolved_target, session_root
                        ):
                            return True
                    elif link_path.is_file():
                        conversation_id = str(parsed_session.get("id") or "").strip()
                        member_stem = session_file.name.split(".scope-", 1)[0].removesuffix(
                            ".session"
                        )
                        expected_owned = (
                            claude_dir
                            / "projects"
                            / "agents"
                            / member_stem
                            / f"{conversation_id}.jsonl"
                        )
                        if (
                            conversation_id
                            and expected_owned.is_file()
                            and link_path.stat().st_nlink > 1
                            and not os.path.samefile(link_path, expected_owned)
                        ):
                            return True

    agy_dir = harnesses_dir / "agy"
    if agy_dir.is_dir():
        agy_marker = f"/{WorkflowConfig.RUNTIME_DIR_NAME}/{WorkflowConfig.HARNESSES_DIR_NAME}/agy/"
        with suppress(OSError):
            for settings_file in agy_dir.glob("member-*.settings.json"):
                with suppress(OSError, UnicodeError):
                    raw_settings = settings_file.read_text(encoding="utf-8", errors="ignore")
                    normalized_settings = raw_settings.replace("\\\\", "/").replace("\\", "/")
                    if agy_marker in normalized_settings:
                        expected_prefix = str(agy_dir.resolve()).replace("\\", "/")
                        if expected_prefix not in normalized_settings:
                            return True
    return False


def resolve_enclosing_git_root(directory: Path) -> Path:
    """Return the innermost ancestor of `directory` containing `.git`, or `directory.resolve()`."""
    resolved = directory.expanduser().resolve()
    return next(
        (candidate for candidate in (resolved, *resolved.parents) if (candidate / ".git").exists()),
        resolved,
    )


def _extract_session_uuid_from_record(record: Mapping[str, object] | None) -> str:
    """Extract a validated `session_uuid` from `record`, generating a fresh hex UUID when absent."""
    if record is not None:
        raw_uuid = record.get("session_uuid")
        if isinstance(raw_uuid, str) and SAFE_SESSION_UUID_RE.fullmatch(raw_uuid.strip()):
            return raw_uuid.strip()
        raw_agent_cwd = record.get("agent_working_directory")
        if isinstance(raw_agent_cwd, str) and raw_agent_cwd.strip():
            normalized = raw_agent_cwd.strip().replace("\\", "/").rstrip("/")
            marker = f"/{SESSION_CWDS_DIR_NAME}/"
            if marker in normalized:
                tail = normalized.rsplit(marker, 1)[-1]
                if SAFE_SESSION_UUID_RE.fullmatch(tail):
                    return tail
    return uuid4().hex


def ensure_isolated_session_cwd(session_uuid: str) -> Path:
    """Idempotently create `<user_state_dir>/session-cwds/<session_uuid>/` with an empty `.git` boundary."""
    clean_uuid = (
        session_uuid.strip()
        if SAFE_SESSION_UUID_RE.fullmatch(session_uuid.strip())
        else uuid4().hex
    )
    cwd_dir = (user_state_dir() / SESSION_CWDS_DIR_NAME / clean_uuid).resolve()
    cwd_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    git_dir = cwd_dir / ".git"
    if not git_dir.exists():
        (git_dir / "objects").mkdir(mode=0o700, parents=True, exist_ok=True)
        (git_dir / "refs").mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(git_dir / "HEAD", "ref: refs/heads/main\n")
    return cwd_dir


def is_isolated_session_cwd(directory: Path) -> bool:
    """Return whether `directory` is a ForeRSI-managed `<user_state_dir>/session-cwds/<uuid>` folder."""
    try:
        cwds_root = (user_state_dir() / SESSION_CWDS_DIR_NAME).resolve()
        resolved = directory.expanduser().resolve()
    except OSError:
        return False
    return resolved != cwds_root and resolved.is_relative_to(cwds_root)


def resolve_session_agent_working_directory(
    session_directory: Path,
    *,
    binds_launch_repository_cwd: bool,
    launch_working_directory: Path,
    record: Mapping[str, object] | None = None,
) -> tuple[str, Path, Path]:
    """Resolve constant `(session_uuid, agent_working_directory, context_scope_root)` for `session_directory`."""
    _ = session_directory
    session_uuid = _extract_session_uuid_from_record(record)
    if not binds_launch_repository_cwd:
        isolated = ensure_isolated_session_cwd(session_uuid)
        return session_uuid, isolated, isolated

    if record is not None:
        raw_saved = record.get("agent_working_directory")
        if isinstance(raw_saved, str) and raw_saved.strip():
            saved_candidate = Path(raw_saved.strip()).expanduser()
            if saved_candidate.is_dir():
                resolved_saved = saved_candidate.resolve()
                raw_scope = record.get("context_scope_root")
                scope_root = (
                    Path(raw_scope.strip()).expanduser().resolve()
                    if isinstance(raw_scope, str)
                    and raw_scope.strip()
                    and Path(raw_scope.strip()).expanduser().is_dir()
                    else resolved_saved
                )
                return session_uuid, resolved_saved, scope_root

    repo_root = resolve_enclosing_git_root(launch_working_directory)
    return session_uuid, repo_root, repo_root


def ensure_saved_session_agent_working_directory(
    session_directory: Path,
    *,
    fallback_working_directory: Path | None = None,
) -> Path | None:
    """Idempotently materialize `agent_working_directory` from `runtime/workflow.json` before backend launch."""
    record_path = (
        session_directory.expanduser().resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.SESSION_RECORD_NAME
    )
    if not record_path.is_file():
        return None
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(record, dict):
        return None

    binds_repo = bool(record.get("binds_launch_repository_cwd"))
    raw_wd = record.get("working_directory")
    launch_wd = (
        Path(raw_wd).expanduser().resolve()
        if isinstance(raw_wd, str) and raw_wd.strip() and Path(raw_wd).expanduser().is_dir()
        else (fallback_working_directory or Path.cwd()).expanduser().resolve()
    )
    session_uuid, agent_cwd, scope_root = resolve_session_agent_working_directory(
        session_directory,
        binds_launch_repository_cwd=binds_repo,
        launch_working_directory=launch_wd,
        record=record,
    )
    changed = False
    if record.get("session_uuid") != session_uuid:
        record["session_uuid"] = session_uuid
        changed = True
    if record.get("agent_working_directory") != str(agent_cwd):
        record["agent_working_directory"] = str(agent_cwd)
        changed = True
    if record.get("context_scope_root") != str(scope_root):
        record["context_scope_root"] = str(scope_root)
        changed = True
    if changed:
        with suppress(OSError):
            write_private_text(record_path, json.dumps(record, indent=2) + "\n")
    return agent_cwd


def cleanup_session_agent_working_directories(session_directory: Path) -> None:
    """Remove `<user_state_dir>/session-cwds/<uuid>` owned by `session_directory` and nested subworkflows."""
    cwds_root = (user_state_dir() / SESSION_CWDS_DIR_NAME).resolve()
    if not cwds_root.is_dir():
        return
    pending = [session_directory.expanduser()]
    seen: set[Path] = set()
    while pending:
        current = pending.pop(0)
        resolved = current.resolve() if current.exists() else current
        if resolved in seen:
            continue
        seen.add(resolved)
        record = read_session_workflow_record(current)
        if record is not None:
            candidates: list[Path] = []
            raw_uuid = record.get("session_uuid")
            if isinstance(raw_uuid, str) and SAFE_SESSION_UUID_RE.fullmatch(raw_uuid.strip()):
                candidates.append((cwds_root / raw_uuid.strip()).resolve())
            raw_agent_cwd = record.get("agent_working_directory")
            if isinstance(raw_agent_cwd, str) and raw_agent_cwd.strip():
                with suppress(OSError):
                    candidates.append(Path(raw_agent_cwd.strip()).expanduser().resolve())
            for target in dict.fromkeys(candidates):
                if is_isolated_session_cwd(target) and target.exists():
                    remove_directory_tree(target, ignore_errors=True)
        sub_root = current / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
        if sub_root.is_dir():
            with suppress(OSError):
                pending.extend(
                    entry
                    for entry in sorted(sub_root.iterdir())
                    if entry.is_dir() and not entry.is_symlink()
                )


def discover_managed_inner_session_dirs(session_directory: Path) -> list[Path]:
    """Return existing managed inner session directories referenced by `runtime/workflow/checkpoint.json`."""
    ckpt_path = (
        session_directory.expanduser().resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / "workflow"
        / "checkpoint.json"
    )
    if not ckpt_path.is_file():
        return []
    raw_ckpt: object = None
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        raw_ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    if not isinstance(raw_ckpt, Mapping):
        return []
    refs: list[str] = []
    if isinstance(managed := raw_ckpt.get("managed_inner_sessions"), list):
        refs.extend(item.strip() for item in managed if isinstance(item, str) and item.strip())
    if (
        isinstance(active := raw_ckpt.get("active_inner_session"), str)
        and active.strip()
        and active.strip() not in refs
    ):
        refs.append(active.strip())
    if not refs:
        return []

    sub_root = session_directory / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
    found: list[Path] = []
    seen: set[Path] = set()
    for ref in refs:
        resolved = resolve_sibling_or_subworkflow_session_dir(
            ref,
            session_root=session_directory,
            output_root=session_directory.parent,
            sub_root=sub_root,
        )
        if (
            resolved is not None
            and resolved != session_directory
            and resolved not in seen
            and (
                (resolved / WorkflowConfig.RUNTIME_DIR_NAME / "workflow.json").is_file()
                or (resolved / "explorations" / "lineage.sqlite3").is_file()
            )
        ):
            seen.add(resolved)
            found.append(resolved)
    return found


def session_logical_name(session_directory: Path) -> str:
    """Return `remote_session_name` for `--ssh` mirror directories, else `session_directory.name`."""
    record = read_session_workflow_record(session_directory)
    if record is not None and record.get("remote_ssh_target"):
        remote_name = str(record.get("remote_session_name") or "").strip()
        if remote_name:
            return remote_name
    return session_directory.name


def resolve_sibling_or_subworkflow_session_dir(
    raw_ref: str | None,
    *,
    session_root: Path,
    output_root: Path | None = None,
    sub_root: Path | None = None,
) -> Path | None:
    """Resolve `raw_ref` across `<session>/subworkflows/`, `<output_root>/`, and `--ssh` mirror siblings."""
    if not raw_ref or not raw_ref.strip():
        return None
    cleaned = raw_ref.strip()
    normalized = cleaned.replace("\\", "/").rstrip("/")
    leaf_name = normalized.rsplit("/", 1)[-1]
    eff_output = (output_root if output_root is not None else session_root.parent).resolve()

    raw_outer = read_session_workflow_record(session_root) or {}
    remote_name = str(raw_outer.get("remote_session_name") or "").strip()
    has_mirror_prefix = bool(remote_name) and session_root.name.endswith(f"-{remote_name}")
    is_ssh_mirror = bool(raw_outer.get("remote_ssh_target")) and has_mirror_prefix

    if is_ssh_mirror and leaf_name:
        if sub_root is not None and (sub_cand := (sub_root / leaf_name).resolve()).is_dir():
            return sub_cand
        mirror_prefix = session_root.name[: -len(remote_name)]
        mirror_sibling = (eff_output / f"{mirror_prefix}{leaf_name}").resolve()
        if mirror_sibling.is_dir():
            return mirror_sibling

    if not is_foreign_os_path(cleaned):
        candidate = Path(cleaned).expanduser()
        if candidate.is_absolute() or len(candidate.parts) > 1 or "/" in normalized:
            with suppress(OSError):
                resolved_candidate = candidate.resolve()
                if resolved_candidate.is_dir():
                    return resolved_candidate

    if leaf_name:
        if sub_root is not None and (sub_cand := (sub_root / leaf_name).resolve()).is_dir():
            return sub_cand
        if (sibling_cand := (eff_output / leaf_name).resolve()).is_dir():
            return sibling_cand
        if has_mirror_prefix:
            mirror_prefix = session_root.name[: -len(remote_name)]
            mirror_sibling = (eff_output / f"{mirror_prefix}{leaf_name}").resolve()
            if mirror_sibling.is_dir():
                return mirror_sibling
    return None

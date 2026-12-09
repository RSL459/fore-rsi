# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Deterministic workflow-directory archival, unified diffing, and starter materialization.

Whenever `Supervisor` saves or modifies a candidate workflow directory (`workspaces/<id>-<name>/`),
or before any candidate directory is settled and reclaimed, `archive_workflow_revision` snapshots
the full prior/current workflow tree under `explorations/<id>-<name>/archive/rev-<k>/` alongside
exact unified diffs against both its parent workflow (`workspace.patch`, `rev-<k>.patch`) and the
immediately preceding revision (`rev-<k>.from-rev-<k-1>.patch`). Live session hot-switches and
`forersi resume --workflow <dir>` reloads archive the previously active session workflow under
`<session>/runtime/workflow_archive/` via `forersi.workflow_runtimes.loader.archive_prior_session_workflow`.
"""

from __future__ import annotations

import difflib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from mcp.server.mcpserver.exceptions import ToolError

from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.loader import (
    SKIPPED_WORKFLOW_COPY_NAMES,
    collect_workflow_files,
    copy_workflow_tree,
    sanitize_archive_slug,
    workflow_trees_equal,
)

if TYPE_CHECKING:
    from .workflow import DefaultRsiWorkflow

__all__ = [
    "MAX_WORKFLOW_PATCH_BYTES",
    "SKIPPED_WORKFLOW_COPY_NAMES",
    "StarterWorkflowKind",
    "archive_candidate_snapshot",
    "archive_workflow_revision",
    "collect_workflow_files",
    "compute_workflow_directory_diff",
    "copy_workflow_tree",
    "find_pool_item",
    "materialize_starter_workflow",
    "require_candidate_item",
    "resolve_parent_workspace_path",
    "sanitize_archive_slug",
    "workflow_trees_equal",
]

type StarterWorkflowKind = Literal["default_subclass", "custom_base"]

MAX_WORKFLOW_PATCH_BYTES = 512 * 1024


def archive_workflow_revision(
    item_dir: Path,
    candidate_dir: Path,
    *,
    parent_dir: Path | None,
    reason: str = "submission",
) -> dict[str, object]:
    """Snapshot `candidate_dir` into `<item_dir>/archive/rev-<k>/` and refresh `workspace.patch`.

    Archival flow:
        compute unified diff (`parent_dir` -> `candidate_dir`) --> write `<item_dir>/workspace.patch`
            --> inspect latest `<item_dir>/archive/rev-<k>/`:
                +-- identical bytes to `candidate_dir` --> reuse `rev-<k>` without duplicate copy
                +-- new or modified workflow code      --> copy tree to `archive/rev-<k+1>/`
                                                           + write `rev-<k+1>.patch`
                                                           + [if k >= 1] write `rev-<k+1>.from-rev-<k>.patch`
                                                           + append `archive/manifest.jsonl`
    """
    resolved_item_dir = item_dir.resolve()
    resolved_candidate = candidate_dir.resolve()
    resolved_parent = (
        parent_dir.resolve() if parent_dir is not None and parent_dir.is_dir() else None
    )
    resolved_item_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    archive_root = resolved_item_dir / "archive"
    archive_root.mkdir(mode=0o700, parents=True, exist_ok=True)

    full_diff, changed_vs_parent = compute_workflow_directory_diff(
        resolved_parent,
        resolved_candidate,
    )
    workspace_patch_path = resolved_item_dir / "workspace.patch"
    patch_body = full_diff if full_diff else "# No file differences relative to parent workflow.\n"
    write_bounded_patch(workspace_patch_path, patch_body)

    existing_revs = list_revision_directories(archive_root)
    last_rev_num, last_rev_dir = existing_revs[-1] if existing_revs else (0, None)
    if last_rev_dir is not None and workflow_trees_equal(last_rev_dir, resolved_candidate):
        return {
            "created_new_revision": False,
            "revision": last_rev_num,
            "archive_dir": str(last_rev_dir),
            "patch_path": str(archive_root / f"rev-{last_rev_num}.patch"),
            "incremental_patch_path": (
                str(inc)
                if last_rev_num > 1
                and (inc := archive_root / f"rev-{last_rev_num}.from-rev-{last_rev_num - 1}.patch").is_file()
                else None
            ),
            "workspace_patch": str(workspace_patch_path),
            "changed_files": changed_vs_parent,
        }

    next_rev_num = last_rev_num + 1
    rev_dir = archive_root / f"rev-{next_rev_num}"
    copy_workflow_tree(resolved_candidate, rev_dir)
    rev_patch_path = archive_root / f"rev-{next_rev_num}.patch"
    write_bounded_patch(rev_patch_path, patch_body)

    incremental_patch_path: Path | None = None
    incremental_changed: list[str] = []
    if last_rev_dir is not None:
        inc_diff, incremental_changed = compute_workflow_directory_diff(
            last_rev_dir,
            resolved_candidate,
        )
        incremental_patch_path = (
            archive_root / f"rev-{next_rev_num}.from-rev-{last_rev_num}.patch"
        )
        write_bounded_patch(
            incremental_patch_path,
            inc_diff if inc_diff else "# No file differences relative to prior revision.\n",
        )

    manifest_entry: dict[str, object] = {
        "revision": next_rev_num,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "reason": reason,
        "archive_dir": str(rev_dir),
        "patch_path": str(rev_patch_path),
        "incremental_patch_path": (
            str(incremental_patch_path) if incremental_patch_path is not None else None
        ),
        "changed_files": changed_vs_parent,
        "incremental_changed_files": incremental_changed,
    }
    append_jsonl_entry(archive_root / "manifest.jsonl", manifest_entry)
    return {
        "created_new_revision": True,
        **manifest_entry,
        "workspace_patch": str(workspace_patch_path),
    }


def compute_workflow_directory_diff(
    source_dir: Path | None,
    target_dir: Path,
) -> tuple[str, list[str]]:
    """Compute a unified diff and changed-file list from `source_dir` (or empty) to `target_dir`."""
    src_files = (
        collect_workflow_files(source_dir)
        if source_dir is not None and source_dir.is_dir()
        else {}
    )
    dst_files = collect_workflow_files(target_dir) if target_dir.is_dir() else {}

    diff_chunks: list[str] = []
    changed_paths: list[str] = []
    for rel_path in sorted(set(src_files) | set(dst_files)):
        src_bytes = src_files.get(rel_path)
        dst_bytes = dst_files.get(rel_path)
        if src_bytes == dst_bytes:
            continue
        changed_paths.append(rel_path)
        header = f"diff --git a/{rel_path} b/{rel_path}\n"
        src_text = decode_utf8_text(src_bytes) if src_bytes is not None else ""
        dst_text = decode_utf8_text(dst_bytes) if dst_bytes is not None else ""
        if (src_bytes is not None and src_text is None) or (
            dst_bytes is not None and dst_text is None
        ):
            diff_chunks.append(f"{header}Binary files differ\n")
            continue
        assert src_text is not None and dst_text is not None
        from_label = "/dev/null" if src_bytes is None else f"a/{rel_path}"
        to_label = "/dev/null" if dst_bytes is None else f"b/{rel_path}"
        hunk_lines = list(
            difflib.unified_diff(
                src_text.splitlines(keepends=True),
                dst_text.splitlines(keepends=True),
                fromfile=from_label,
                tofile=to_label,
            )
        )
        if hunk_lines:
            body = "".join(
                line if line.endswith("\n") else f"{line}\n\\ No newline at end of file\n"
                for line in hunk_lines
            )
            diff_chunks.append(f"{header}{body}")
        else:
            diff_chunks.append(header)
    return "\n".join(chunk.rstrip("\n") for chunk in diff_chunks) + ("\n" if diff_chunks else ""), changed_paths


def materialize_starter_workflow(
    destination_dir: Path,
    *,
    workflow_slug: str,
    starter_kind: StarterWorkflowKind = "default_subclass",
) -> None:
    """Write a minimal preflight-ready starter workflow directory into `destination_dir`.

    - `starter_kind="default_subclass"` (default): incremental `DefaultWorkflow` subclass reusing
      the asynchronous `Explorer`/`Experimenter`/`Checker`/`Watchdog` pool scheduler.
    - `starter_kind="custom_base"`: clean `BaseWorkflow` + `BaseAgent` starter for non-pool
      collaboration topologies (such as self-play arenas or adversarial co-evolution).
    """
    destination_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    (destination_dir / "__init__.py").write_text(
        "# SPDX-License-Identifier: Apache-2.0\n"
        "# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project\n\n"
        '"""Custom workflow package."""\n',
        encoding="utf-8",
    )
    for rel_dir in ("prompts", "knowledge_base/knowledge", "knowledge_base/meta-knowledge"):
        (destination_dir / rel_dir).mkdir(mode=0o700, parents=True, exist_ok=True)

    if starter_kind == "custom_base":
        (destination_dir / "workflow.py").write_text(
            "# SPDX-License-Identifier: Apache-2.0\n"
            "# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project\n\n"
            '"""Custom BaseWorkflow topology authored by ForeRSI Layer 2."""\n\n'
            "from collections.abc import Mapping\n"
            "from pathlib import Path\n"
            "from typing import Any, ClassVar\n\n"
            "from forersi import AgentConfig, BaseAgent, BaseWorkflow, Workgroup, WorkflowState\n"
            "from forersi.utils.prompt_renderer import render_prompt_from_dirs\n\n"
            "PACKAGE_DIR = Path(__file__).resolve().parent\n"
            'PROMPTS_DIR = (PACKAGE_DIR / "prompts").resolve()\n'
            'KNOWLEDGE_BASE_DIR = (PACKAGE_DIR / "knowledge_base").resolve()\n\n\n'
            "class CoordinatorAgent(BaseAgent):\n"
            '    """Entry Coordinator role for a custom BaseWorkflow topology."""\n\n'
            '    role_name = "Coordinator"\n\n'
            "    def __init__(\n"
            "        self,\n"
            "        agent_name: str,\n"
            "        workgroup: Workgroup,\n"
            "        agent_config: AgentConfig,\n"
            "        *,\n"
            '        workflow: "CustomWorkflow",\n'
            "    ) -> None:\n"
            '        """Bind resident Coordinator prompt before launching the native pane."""\n'
            "        super().__init__(agent_name, workgroup, agent_config, workflow=workflow)\n"
            "        self.workflow = workflow\n"
            "        self.system_prompt = workflow.render_role_prompt(\n"
            '            "coordinator/system.j2",\n'
            '            {"role_name": self.role_name},\n'
            "        )\n\n\n"
            "class CustomWorkflow(BaseWorkflow):\n"
            '    """Custom multi-agent workflow topology built directly on BaseWorkflow."""\n\n'
            f'    workflow_name = "{workflow_slug}"\n'
            "    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR,)\n"
            "    knowledge_base_dirs: ClassVar[tuple[Path, ...]] = (KNOWLEDGE_BASE_DIR,)\n"
            "    agent_roles: ClassVar[dict[str, type[BaseAgent]]] = {\n"
            "        CoordinatorAgent.role_name: CoordinatorAgent,\n"
            "    }\n\n"
            "    def render_role_prompt(\n"
            "        self,\n"
            "        template_name: str,\n"
            "        context: Mapping[str, Any] | None = None,\n"
            "    ) -> str:\n"
            '        """Render a role template from `prompts_dirs` with session context."""\n'
            "        merged: dict[str, Any] = {\n"
            '            "session_directory": self.session_directory,\n'
            '            "shared_cache": self.shared_cache,\n'
            "        }\n"
            "        if context:\n"
            "            merged.update(context)\n"
            "        return render_prompt_from_dirs(template_name, self.prompts_dirs, merged)\n\n"
            "    async def run_workflow(self, workspace_id: str) -> WorkflowState | None:\n"
            '        """Start the entry Coordinator and drive custom workflow subflows."""\n'
            "        await self.start_entry_agent(CoordinatorAgent, workspace_id)\n"
            "        return WorkflowState.STOPPED\n",
            encoding="utf-8",
        )
        coord_prompt_dir = destination_dir / "prompts" / "coordinator"
        coord_prompt_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        (coord_prompt_dir / "system.j2").write_text(
            "{#\n"
            "SPDX-License-Identifier: Apache-2.0\n"
            "SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project\n"
            "#}\n\n"
            "You are the {{ role_name }} coordinating this custom ForeRSI workflow in `{{ session_directory }}`.\n",
            encoding="utf-8",
        )
    else:
        (destination_dir / "workflow.py").write_text(
            "# SPDX-License-Identifier: Apache-2.0\n"
            "# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project\n\n"
            '"""Custom task workflow authored by ForeRSI Layer 2."""\n\n'
            "from pathlib import Path\n"
            "from typing import ClassVar\n\n"
            "from forersi import DefaultWorkflow\n\n"
            "PACKAGE_DIR = Path(__file__).resolve().parent\n"
            'PROMPTS_DIR = (PACKAGE_DIR / "prompts").resolve()\n'
            'KNOWLEDGE_BASE_DIR = (PACKAGE_DIR / "knowledge_base").resolve()\n\n\n'
            "class CustomTaskWorkflow(DefaultWorkflow):\n"
            '    """Domain-specialized task workflow directory built on DefaultWorkflow."""\n\n'
            f'    workflow_name = "{workflow_slug}"\n'
            "    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR, *DefaultWorkflow.prompts_dirs)\n"
            "    knowledge_base_dirs: ClassVar[tuple[Path, ...]] = (\n"
            "        KNOWLEDGE_BASE_DIR,\n"
            "        *DefaultWorkflow.knowledge_base_dirs,\n"
            "    )\n",
            encoding="utf-8",
        )

    for kind, title in (
        ("knowledge", "Knowledge Index"),
        ("meta-knowledge", "Meta-Knowledge Index"),
    ):
        (destination_dir / "knowledge_base" / kind / "index.md").write_text(
            "<!--\n"
            "SPDX-License-Identifier: Apache-2.0\n"
            "SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project\n"
            "-->\n\n"
            f"# {title}\n",
            encoding="utf-8",
        )


def list_revision_directories(archive_root: Path) -> list[tuple[int, Path]]:
    """Return sorted `(revision_number, path)` pairs for `rev-<k>` directories under `archive_root`."""
    revs: list[tuple[int, Path]] = []
    if not archive_root.is_dir():
        return revs
    for entry in archive_root.iterdir():
        if not entry.is_dir() or entry.is_symlink() or not entry.name.startswith("rev-"):
            continue
        suffix = entry.name.removeprefix("rev-")
        if suffix.isdigit():
            revs.append((int(suffix), entry.resolve()))
    revs.sort(key=lambda pair: pair[0])
    return revs


def decode_utf8_text(raw: bytes) -> str | None:
    """Decode `raw` as UTF-8 text when non-binary, else return `None`."""
    if b"\x00" in raw:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def write_bounded_patch(patch_path: Path, text: str) -> None:
    """Write `text` to `patch_path`, truncating cleanly at `MAX_WORKFLOW_PATCH_BYTES` if huge."""
    encoded = text.encode("utf-8")
    if len(encoded) > MAX_WORKFLOW_PATCH_BYTES:
        marker = "\n# [patch truncated at 512 KiB; full snapshot stored in archive/rev-<k>/]\n"
        limit = MAX_WORKFLOW_PATCH_BYTES - len(marker.encode("utf-8"))
        text = encoded[:limit].decode("utf-8", errors="ignore").rstrip("\n") + marker
    write_private_text(patch_path, text, newline="\n")


def append_jsonl_entry(jsonl_path: Path, payload: dict[str, object]) -> None:
    """Append one JSON object line to `jsonl_path` with private file permissions."""
    line = json.dumps(payload, ensure_ascii=False)
    prior = jsonl_path.read_text(encoding="utf-8") if jsonl_path.is_file() else ""
    merged = f"{prior.rstrip()}\n{line}\n" if prior.strip() else f"{line}\n"
    write_private_text(jsonl_path, merged, newline="\n")


def find_pool_item(
    workflow: DefaultRsiWorkflow,
    candidate_id: str,
) -> ExplorationItem | None:
    """Return `candidate_id` from `ExplorationPool`, or `None` when absent."""
    try:
        return workflow.exploration_pool.get(candidate_id)
    except FileNotFoundError:
        return None


def require_candidate_item(
    workflow: DefaultRsiWorkflow,
    candidate_id: str,
) -> ExplorationItem:
    """Fetch `candidate_id` from `ExplorationPool` or raise an actionable `ToolError`."""
    item = find_pool_item(workflow, candidate_id)
    if item is None:
        raise ToolError(f"Candidate #{candidate_id} does not exist in ExplorationPool.")
    return item


def resolve_parent_workspace_path(
    workflow: DefaultRsiWorkflow,
    item: ExplorationItem,
) -> Path | None:
    """Resolve `item`'s primary parent workflow directory on disk (or `#0` / `None` for cold-start `#0`)."""
    for pid in item.parent_exploration_ids:
        parent = find_pool_item(workflow, pid)
        if (
            parent is not None
            and parent.code_workspace_path
            and Path(parent.code_workspace_path).is_dir()
        ):
            return Path(parent.code_workspace_path).resolve()
        if parent is not None and parent.exploration_id is not None:
            parent_item_dir = workflow.exploration_pool.item_directory(
                parent.exploration_id, parent.name
            )
            parent_archive = parent_item_dir / "archive"
            if parent_archive.is_dir():
                revs = sorted(
                    d for d in parent_archive.iterdir() if d.is_dir() and d.name.startswith("rev-")
                )
                if revs:
                    return revs[-1].resolve()
    if item.exploration_id != BASELINE_ID:
        return workflow.baseline_workspace_path()
    return None


def archive_candidate_snapshot(
    workflow: DefaultRsiWorkflow,
    item: ExplorationItem,
    *,
    reason: str,
) -> dict[str, object]:
    """Archive `item`'s current workflow directory into `explorations/<id>-<name>/archive/rev-<k>/`."""
    if not item.exploration_id or not item.code_workspace_path:
        return {}
    cand_dir = Path(item.code_workspace_path)
    if not cand_dir.is_dir():
        return {}
    item_dir = workflow.exploration_pool.item_directory(item.exploration_id, item.name)
    parent_dir = resolve_parent_workspace_path(workflow, item)
    return archive_workflow_revision(
        item_dir,
        cand_dir,
        parent_dir=parent_dir,
        reason=reason,
    )

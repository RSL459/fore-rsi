# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure workspace diff ledger and overlay inheritance helpers for Layer-2 and Layer-3 `Checker` reviews."""

from __future__ import annotations

import ast
import difflib
import inspect
import re
import subprocess
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.hygiene import EXCLUDED_WALK_DIRECTORIES
from forersi.workflow_runtimes.knowledge import resolve_knowledge_base_specs
from forersi.workflow_runtimes.knowledge_base import KNOWLEDGE_BASE_DIR_NAME
from forersi.workflow_runtimes.loader import (
    collect_workflow_files,
    discover_builtin_workflows,
    load_workflow_class_from_directory,
)
from forersi.workflow_runtimes.workspace_provisioning import is_git_working_tree_dirty

__all__ = [
    "JINJA_EXTENDS_RE",
    "WorkspaceChangeLedger",
    "collect_git_worktree_files",
    "collect_inherited_overlay_entries",
    "compute_workspace_change_ledger",
    "resolve_effective_jinja_template",
    "run_git_query",
]

GIT_READ_CMD = ("git", "--no-optional-locks", "-c", "core.quotepath=false")
FLOW_AST_NODES = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try)
AST_BRANCH_TYPES = (*FLOW_AST_NODES, ast.TryStar, ast.Match, ast.IfExp)
JINJA_COMMENT_RE = re.compile(r"\{#.*?#\}", re.DOTALL)
JINJA_EXTENDS_RE = re.compile(r"\{%-?\s*extends\s+[\"']([^\"']+)[\"']\s*-?%\}")
JINJA_NAMED_BLOCK_RE = re.compile(
    r"(\{%-?\s*block\s+(\w+)(?:\s+scoped)?\s*-?%\})(.*?)(\{%-?\s*endblock(?:\s+\2)?\s*-?%\})",
    re.DOTALL,
)
JINJA_SUPER_CALL_RE = re.compile(r"\{\{-?\s*super\(\)\s*-?\}\}")


@dataclass(frozen=True, slots=True)
class WorkspaceChangeLedger:
    """Whole-workspace objective diff metrics injected at line 1 of blind `Checker` Pass 1."""

    added_lines: int = 0
    deleted_lines: int = 0
    net_lines: int = 0
    new_files: int = 0
    deleted_files: int = 0
    modified_files: int = 0
    ast_branch_delta: int = 0
    j2_bytes_delta: int = 0
    tests_lines_delta: int = 0

    @property
    def has_code_or_doc_changes(self) -> bool:
        """Return `True` when any tracked or untracked file was added, modified, or deleted."""
        file_delta = self.new_files + self.deleted_files + self.modified_files
        return (self.added_lines + self.deleted_lines + file_delta) > 0

    def format_headline(self, *, baseline_j2_delta_bytes: int | None = None) -> str:
        """Format a single-line objective diff header for blind `Checker` Pass 1."""
        j2_note = f"{self.j2_bytes_delta:+d}B"
        if baseline_j2_delta_bytes is not None and baseline_j2_delta_bytes != self.j2_bytes_delta:
            j2_note = f"{j2_note} (vs_#0={baseline_j2_delta_bytes:+d}B)"
        return (
            f"Objective change ledger: net_lines={self.net_lines:+d} (+{self.added_lines}/-{self.deleted_lines}), "
            f"new_files={self.new_files}, deleted_files={self.deleted_files}, "
            f"ast_branch_delta={self.ast_branch_delta:+d}, j2_bytes_delta={j2_note}, "
            f"tests_lines_delta={self.tests_lines_delta:+d}"
        )


def compute_workspace_change_ledger(
    candidate_directory: Path | None,
    *,
    base_directory: Path | None = None,
    git_base: str | None = None,
    effective_j2_delta_bytes: int | None = None,
) -> WorkspaceChangeLedger:
    """Compute whole-workspace line, new-file, AST-branch, `.j2`-byte, and test-line deltas."""
    if candidate_directory is None or not candidate_directory.is_dir():
        return WorkspaceChangeLedger()
    candidate_root = candidate_directory.expanduser().resolve()
    has_base = base_directory is not None and base_directory.is_dir()
    base_root = base_directory.expanduser().resolve() if base_directory and has_base else None
    if not (candidate_root / ".git").exists():
        return compute_directory_overlay_ledger(candidate_root, base_root, effective_j2_delta_bytes)
    dirty_base = (
        base_root is not None
        and base_root != candidate_root
        and (base_root / ".git").exists()
        and is_git_working_tree_dirty(base_root)
    )
    snapshots = (
        (collect_git_worktree_files(base_root), collect_git_worktree_files(candidate_root))
        if dirty_base and base_root is not None
        else collect_changed_git_snapshots(candidate_root, git_base)
    )
    return diff_file_maps(*snapshots, effective_j2_delta_bytes, track_tests=True)


def resolve_effective_jinja_template(
    template_text: str, fallback_parent_text: str | None = None, *, depth: int = 0
) -> str:
    """Resolve `{% extends '<workflow>/<role>/<step>.j2' %}` blocks and `{{ super() }}`."""
    extends_match = JINJA_EXTENDS_RE.search(template_text)
    if extends_match is None or depth > 6:
        return template_text
    prefix, separator, target_rel = extends_match.group(1).strip().partition("/")
    builtins = discover_builtin_workflows()
    parent_text: str | None = None
    if separator and prefix in builtins:
        builtin_file = builtins[prefix].package_dir.resolve() / "prompts" / target_rel
        if builtin_file.is_file():
            raw_parent = builtin_file.read_text(encoding="utf-8", errors="replace")
            parent_text = resolve_effective_jinja_template(raw_parent, depth=depth + 1)
    parent_text = parent_text if parent_text is not None else fallback_parent_text
    if parent_text is None:
        return template_text
    child_blocks = {m.group(2): m.group(3) for m in JINJA_NAMED_BLOCK_RE.finditer(template_text)}
    stripped = JINJA_COMMENT_RE.sub("", JINJA_NAMED_BLOCK_RE.sub("", template_text))
    extra = JINJA_EXTENDS_RE.sub("", stripped).strip()
    matched: set[str] = set()

    def replace_block(match: re.Match[str]) -> str:
        open_tag, name, parent_body, close_tag = match.groups()
        if name not in child_blocks:
            return match.group(0)
        matched.add(name)
        body = child_blocks[name]
        merged = (
            JINJA_SUPER_CALL_RE.sub(lambda _: parent_body, body)
            if JINJA_SUPER_CALL_RE.search(body)
            else body
        )
        return f"{open_tag}{merged}{close_tag}"

    resolved = JINJA_NAMED_BLOCK_RE.sub(replace_block, parent_text)
    for name, body in child_blocks.items():
        if name not in matched:
            resolved += f"\n{{% block {name} %}}{JINJA_SUPER_CALL_RE.sub('', body)}{{% endblock %}}"
    return f"{resolved}\n{extra}" if extra else resolved


def collect_inherited_overlay_entries(
    candidate_directory: Path,
    base_directory: Path | None = None,
    *,
    workflow_class: type[BaseWorkflow] | None = None,
) -> list[tuple[str, bytes]]:
    """Collect `(relative_path, raw_bytes)` from inherited MRO `.py`/`.j2`/`knowledge_base/` and sidecar layers."""
    candidate_root = candidate_directory.expanduser().resolve()
    base_root = base_directory.expanduser().resolve() if base_directory is not None else None
    excluded = {candidate_root, *([base_root] if base_root is not None else [])}
    loaded_class = workflow_class
    for root in () if loaded_class is not None else (candidate_root, base_root):
        if root is not None and (root / "workflow.py").is_file():
            with suppress(OSError, SyntaxError, ImportError, TypeError, ValueError):
                loaded_class = load_workflow_class_from_directory(root)
                break
    if loaded_class is None:
        return []
    entries: list[tuple[str, bytes]] = []

    def scan_tree(directory: Path | None, prefix: str = "", pattern: str = "*") -> None:
        if not directory or not directory.is_dir():
            return
        if any(directory.is_relative_to(p) for p in excluded):
            return
        for file_path in sorted(directory.rglob(pattern)):
            if file_path.is_file():
                rel = f"{prefix}{file_path.relative_to(directory).as_posix()}"
                entries.append((rel, file_path.read_bytes()))

    kb_prefix = f"{KNOWLEDGE_BASE_DIR_NAME}/"
    scanned_dirs: set[tuple[str, Path]] = set()
    for raw_dir in getattr(loaded_class, "prompts_dirs", ()):
        resolved_prompt_dir = Path(raw_dir).resolve()
        if ("prompts/", resolved_prompt_dir) not in scanned_dirs:
            scanned_dirs.add(("prompts/", resolved_prompt_dir))
            scan_tree(resolved_prompt_dir, "prompts/")
    inherited_kb_dirs: list[Path] = [
        Path(raw_dir).resolve() for raw_dir in getattr(loaded_class, "knowledge_base_dirs", ())
    ]
    if declared_kbs := getattr(loaded_class, "knowledge_bases", ()):
        with suppress(OSError, ValueError):
            inherited_kb_dirs.extend(
                kb.source_directory.resolve()
                for kb in resolve_knowledge_base_specs(
                    declared_kbs,
                    working_directory=candidate_root,
                )
            )
    for resolved_kb_dir in inherited_kb_dirs:
        if (kb_prefix, resolved_kb_dir) not in scanned_dirs:
            scanned_dirs.add((kb_prefix, resolved_kb_dir))
            scan_tree(resolved_kb_dir, kb_prefix)
    if any(cls.__module__.startswith("forersi.workflows.task.") for cls in loaded_class.__mro__):
        builtins = discover_builtin_workflows()
        for sidecar_name, subdir in (
            ("sidecar-checker", "checker"),
            ("sidecar-watchdog", "auditor"),
        ):
            decl = builtins.get(sidecar_name)
            role_dir = decl.package_dir.resolve() / "prompts" / subdir if decl else None
            scan_tree(role_dir, f"prompts/{subdir}/", "*.j2")
    for base_class in loaded_class.__mro__[1:]:
        if base_class.__module__.startswith("forersi.workflows."):
            with suppress(OSError, TypeError):
                scan_tree(Path(inspect.getfile(base_class)).resolve().parent, "", "*.py")
    return entries


def collect_git_worktree_files(worktree_root: Path) -> dict[str, bytes]:
    """Snapshot tracked and non-ignored untracked working-tree files for dirty-parent Git diffs."""
    raw = run_git_query(worktree_root, ["ls-files", "--cached", "--others", "--exclude-standard"])
    return read_worktree_files(worktree_root, filter_walkable_paths(raw.splitlines()))


def run_git_query(worktree_root: Path, args: list[str]) -> str:
    """Run a read-only `git` command in `worktree_root` and return UTF-8 `stdout` (`""` on error)."""
    raw = run_git_bytes(worktree_root, args)
    return raw.decode("utf-8", errors="replace") if raw is not None else ""


def run_git_bytes(worktree_root: Path, args: list[str]) -> bytes | None:
    """Run a read-only `git` command in `worktree_root` and return raw `stdout` bytes (`None` on error)."""
    cmd = [*GIT_READ_CMD, "-C", str(worktree_root), *args]
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=15,
        check=False,
        creationflags=BACKGROUND_PROCESS_FLAGS,
    )
    return proc.stdout if proc.returncode == 0 else None


def filter_walkable_paths(raw_lines: list[str]) -> list[str]:
    """Deduplicate, sort, and exclude ignored cache/build directories from relative Git paths."""
    unique = sorted({line.strip() for line in raw_lines if line.strip()})
    return [
        p
        for p in unique
        if not any(x in EXCLUDED_WALK_DIRECTORIES or x.endswith(".egg-info") for x in Path(p).parts)
    ]


def read_worktree_files(worktree_root: Path, paths: list[str]) -> dict[str, bytes]:
    """Read non-symlink disk files from `worktree_root` for pre-filtered relative paths."""
    files: dict[str, bytes] = {}
    for relative_path in paths:
        disk_file = worktree_root / relative_path
        if not disk_file.is_symlink() and disk_file.is_file():
            with suppress(OSError):
                files[relative_path] = disk_file.read_bytes()
    return files


def collect_changed_git_snapshots(
    worktree_root: Path, git_base: str | None
) -> tuple[dict[str, bytes], dict[str, bytes]]:
    """Collect `(base_files, candidate_files)` strictly across paths modified, deleted, or untracked vs `git_base`."""
    revision = (git_base or "HEAD").strip() or "HEAD"
    diff_out = run_git_query(worktree_root, ["diff", "--name-only", "--no-renames", revision])
    untracked_out = run_git_query(worktree_root, ["ls-files", "--others", "--exclude-standard"])
    paths = filter_walkable_paths([*diff_out.splitlines(), *untracked_out.splitlines()])
    base_files = {
        p: raw
        for p in paths
        if (raw := run_git_bytes(worktree_root, ["show", f"{revision}:{p}"])) is not None
    }
    return base_files, read_worktree_files(worktree_root, paths)


def compute_directory_overlay_ledger(
    candidate_directory: Path, base_directory: Path | None, effective_j2_delta_bytes: int | None
) -> WorkspaceChangeLedger:
    """Compute symmetric `WorkspaceChangeLedger` between delta-only workflow overlays and inherited bases."""
    candidate_files = collect_workflow_files(candidate_directory)
    base_files = collect_workflow_files(base_directory) if base_directory is not None else {}
    inherited: dict[str, bytes] = {}
    for relative_path, raw_bytes in collect_inherited_overlay_entries(
        candidate_directory, base_directory
    ):
        inherited.setdefault(relative_path, raw_bytes)

    def materialize(relative_path: str, local_bytes: bytes | None) -> bytes | None:
        raw_bytes = local_bytes if local_bytes is not None else inherited.get(relative_path)
        if raw_bytes is None or not (
            relative_path.startswith("prompts/") and relative_path.endswith(".j2")
        ):
            return raw_bytes
        inherited_raw = inherited.get(relative_path)
        inherited_resolved = (
            resolve_effective_jinja_template(inherited_raw.decode("utf-8", errors="replace"))
            if inherited_raw is not None
            else None
        )
        return resolve_effective_jinja_template(
            raw_bytes.decode("utf-8", errors="replace"), inherited_resolved
        ).encode("utf-8")

    all_paths = sorted(set(candidate_files) | set(base_files))
    pairs = [
        (p, materialize(p, base_files.get(p)), materialize(p, candidate_files.get(p)))
        for p in all_paths
    ]
    base_map = {p: old for p, old, new in pairs if old != new and old is not None}
    candidate_map = {p: new for p, old, new in pairs if old != new and new is not None}
    return diff_file_maps(base_map, candidate_map, effective_j2_delta_bytes)


def diff_file_maps(
    base_files: dict[str, bytes],
    candidate_files: dict[str, bytes],
    effective_j2_delta_bytes: int | None,
    *,
    track_tests: bool = False,
) -> WorkspaceChangeLedger:
    """Compute binary-safe `WorkspaceChangeLedger` directly between two byte snapshots."""
    added = deleted = new_files = deleted_files = modified = ast_delta = j2_delta = tests_delta = 0
    for relative_path in sorted(set(candidate_files) | set(base_files)):
        old_raw, new_raw = base_files.get(relative_path), candidate_files.get(relative_path)
        if old_raw == new_raw:
            continue
        new_files += old_raw is None and new_raw is not None
        deleted_files += new_raw is None and old_raw is not None
        modified += old_raw is not None and new_raw is not None
        if b"\x00" in (old_raw or b"") or b"\x00" in (new_raw or b""):
            continue
        old_text = old_raw.decode("utf-8", errors="replace") if old_raw is not None else ""
        new_text = new_raw.decode("utf-8", errors="replace") if new_raw is not None else ""
        added_count = len(new_text.splitlines()) if old_raw is None else 0
        deleted_count = len(old_text.splitlines()) if new_raw is None else 0
        if old_raw is not None and new_raw is not None:
            for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
                a=old_text.splitlines(), b=new_text.splitlines()
            ).get_opcodes():
                deleted_count += (i2 - i1) if tag in ("replace", "delete") else 0
                added_count += (j2 - j1) if tag in ("replace", "insert") else 0
        added += added_count
        deleted += deleted_count
        if track_tests and relative_path.replace("\\", "/").startswith("tests/"):
            tests_delta += added_count - deleted_count
        if relative_path.endswith(".py"):
            ast_delta += count_python_ast_branches(new_text) - count_python_ast_branches(old_text)
        elif relative_path.endswith(".j2"):
            j2_delta += len(new_raw or b"") - len(old_raw or b"")
    resolved_j2 = effective_j2_delta_bytes if effective_j2_delta_bytes is not None else j2_delta
    counts = (added, deleted, added - deleted, new_files, deleted_files, modified)
    return WorkspaceChangeLedger(*counts, ast_delta, resolved_j2, tests_delta)


def count_python_ast_branches(source_text: str) -> int:
    """Count Python control-flow branch nodes in `source_text` (`0` on unparseable drafts)."""
    if not source_text:
        return 0
    with suppress(SyntaxError):
        return sum(
            1 for node in ast.walk(ast.parse(source_text)) if isinstance(node, AST_BRANCH_TYPES)
        )
    return 0

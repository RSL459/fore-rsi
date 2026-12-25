# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-neutral, zero-false-positive mechanical hygiene checks shared across layers.

Validates exact syntax and structural contracts on any workflow package or directory without
encoding ForeRSI-repository-specific policies (such as SPDX headers, `AGENTS.md` size limits,
or bilingual docs) or brittle style heuristics:
  - Python AST syntax (`ast.parse`)
  - Static module `__all__` export resolution (including top-level `if` / `try` / `with` blocks)
  - Jinja2 `.j2` template syntax (`jinja2.Environment.parse`)
  - `knowledge_base/` index-to-article parity (`validate_knowledge_tree`)
  - Empty `__pycache__`-only ghost directories left behind after deletes or moves
  - Explicit `expected_deleted_paths` verification
"""

from __future__ import annotations

import ast
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

__all__ = [
    "EXCLUDED_WALK_DIRECTORIES",
    "WorkflowHygieneReport",
    "check_workflow_hygiene",
    "find_stray_build_artifacts",
    "has_excluded_directory",
]

KNOWLEDGE_BASE_DIR_NAME = "knowledge_base"
EXCLUDED_WALK_DIRECTORIES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "_site",
        "__pycache__",
        "build",
        "dist",
        "target",
        "node_modules",
        "vendor",
        "outputs",
        "cache",
        "local",
    }
)


@dataclass(frozen=True, slots=True)
class WorkflowHygieneReport:
    """Result of workflow-neutral mechanical hygiene checks under `root_directory`."""

    root_directory: str
    inspected_paths: tuple[str, ...]
    violations: tuple[str, ...]


def check_workflow_hygiene(
    root_directory: Path,
    *,
    target_paths: Sequence[str | Path] | None = None,
    expected_deleted_paths: Sequence[str | Path] = (),
    knowledge_source: Literal["builtin", "session"] = "builtin",
) -> WorkflowHygieneReport:
    """Run workflow-neutral syntax, `__all__`, Jinja2, knowledge-tree, and ghost-dir checks."""
    resolved_root = root_directory.expanduser().resolve()
    files = resolve_hygiene_targets(resolved_root, target_paths=target_paths)
    violations: list[str] = []

    for deleted_entry in expected_deleted_paths:
        raw_deleted = str(deleted_entry).strip()
        if not raw_deleted or (" " in raw_deleted and "/" not in raw_deleted):
            continue
        deleted_candidate = Path(raw_deleted).expanduser()
        if not deleted_candidate.is_absolute():
            deleted_candidate = (resolved_root / deleted_candidate).resolve()
        if deleted_candidate.exists() and deleted_candidate.is_relative_to(resolved_root):
            rel_deleted = deleted_candidate.relative_to(resolved_root).as_posix()
            violations.append(f"`{rel_deleted}` was listed for deletion but still exists on disk.")

    ghost_scan_root = (
        resolved_root / "src" / "forersi"
        if (resolved_root / "src" / "forersi").is_dir()
        else resolved_root
    )
    for ghost_dir in find_pycache_ghost_directories(ghost_scan_root, relative_to=resolved_root):
        violations.append(
            f"`{ghost_dir}` is an empty/__pycache__-only ghost directory left behind after move/delete."
        )

    checked_kb_roots = discover_knowledge_base_roots(
        resolved_root,
        target_paths=target_paths,
        files=files,
    )
    if checked_kb_roots:
        from forersi.workflow_runtimes.knowledge_base import validate_knowledge_tree

        for kb_root in checked_kb_roots:
            rel_kb = (
                kb_root.relative_to(resolved_root).as_posix()
                if kb_root.is_relative_to(resolved_root)
                else str(kb_root)
            )
            try:
                validate_knowledge_tree(kb_root, source=knowledge_source)
            except (OSError, UnicodeError, ValueError) as error:
                violations.append(f"Invalid knowledge tree `{rel_kb}`: {error}")

    import jinja2

    jinja_environment = jinja2.Environment()
    inspected_rel_paths: list[str] = []
    for file_path in files:
        if not file_path.is_file():
            continue
        rel_path = (
            file_path.relative_to(resolved_root).as_posix()
            if file_path.is_relative_to(resolved_root)
            else str(file_path)
        )
        if "/vendor/" in f"/{rel_path}" or rel_path.startswith("terminal/vendor/"):
            continue
        inspected_rel_paths.append(rel_path)

        try:
            source_text = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue

        if file_path.suffix == ".j2":
            try:
                jinja_environment.parse(source_text)
            except jinja2.TemplateSyntaxError as error:
                violations.append(
                    f"`{rel_path}:{error.lineno}` invalid Jinja2 syntax: {error.message}"
                )
            continue

        if file_path.suffix == ".py":
            try:
                tree = ast.parse(source_text)
            except SyntaxError as error:
                violations.append(f"`{rel_path}:{error.lineno}` Python SyntaxError: {error.msg}")
                continue
            in_knowledge_base = f"/{KNOWLEDGE_BASE_DIR_NAME}/" in f"/{rel_path}" or any(
                file_path.is_relative_to(kb_root) for kb_root in checked_kb_roots
            )
            if not in_knowledge_base:
                check_module_dunder_all_exports(rel_path, tree, violations=violations)

    return WorkflowHygieneReport(
        root_directory=str(resolved_root),
        inspected_paths=tuple(inspected_rel_paths),
        violations=tuple(violations),
    )


def check_module_dunder_all_exports(
    rel_path: str,
    tree: ast.Module,
    *,
    violations: list[str],
) -> None:
    """Verify static string entries in module `__all__` resolve to defined, imported, or `__getattr__` symbols."""
    declared_all: list[tuple[int, str]] = []
    defined_names: set[str] = set()
    has_module_getattr = False
    has_star_import = False

    def collect_statements(statements: Sequence[ast.stmt]) -> None:
        nonlocal has_module_getattr, has_star_import
        for node in statements:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defined_names.add(node.name)
                if node.name == "__getattr__":
                    has_module_getattr = True
            elif isinstance(node, ast.ClassDef):
                defined_names.add(node.name)
            elif isinstance(node, ast.TypeAlias):
                defined_names.add(node.name.id)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    defined_names.add(alias.asname or alias.name.split(".", 1)[0])
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name == "*":
                        has_star_import = True
                        return
                    defined_names.add(alias.asname or alias.name)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        defined_names.add(target.id)
                        if target.id == "__all__" and isinstance(node.value, (ast.List, ast.Tuple)):
                            for elt in node.value.elts:
                                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                    declared_all.append((elt.lineno, elt.value))
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                defined_names.add(node.target.id)
            elif isinstance(node, ast.If):
                collect_statements(node.body)
                collect_statements(node.orelse)
            elif isinstance(node, (ast.Try, ast.TryStar)):
                collect_statements(node.body)
                for handler in node.handlers:
                    if handler.name:
                        defined_names.add(handler.name)
                    collect_statements(handler.body)
                collect_statements(node.orelse)
                collect_statements(node.finalbody)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if isinstance(item.optional_vars, ast.Name):
                        defined_names.add(item.optional_vars.id)
                collect_statements(node.body)

    collect_statements(tree.body)
    if has_module_getattr or has_star_import or not declared_all:
        return
    for lineno, symbol in declared_all:
        if symbol not in defined_names:
            violations.append(
                f"`{rel_path}:{lineno}` exports `{symbol}` in `__all__` without a top-level "
                "definition or import."
            )


def find_pycache_ghost_directories(
    scan_root: Path,
    *,
    relative_to: Path | None = None,
) -> list[str]:
    """Return relative paths of directories under `scan_root` containing only `__pycache__`/`.pyc`."""
    resolved_scan = scan_root.expanduser().resolve()
    base = relative_to.expanduser().resolve() if relative_to is not None else resolved_scan
    if not resolved_scan.is_dir():
        return []
    ghosts: list[str] = []
    for directory in sorted(resolved_scan.rglob("*")):
        rel_parts = directory.relative_to(resolved_scan).parts
        if (
            not directory.is_dir()
            or directory.name == "__pycache__"
            or "__pycache__" in rel_parts
            or any(part in EXCLUDED_WALK_DIRECTORIES for part in rel_parts)
        ):
            continue
        non_cache_entries = [
            entry
            for entry in directory.rglob("*")
            if entry.is_file()
            and "__pycache__" not in entry.relative_to(directory).parts
            and not entry.name.endswith((".pyc", ".pyo", ".DS_Store"))
        ]
        has_cache = any(entry.name == "__pycache__" for entry in directory.iterdir())
        if has_cache and not non_cache_entries:
            rel = (
                directory.relative_to(base).as_posix()
                if directory.is_relative_to(base)
                else str(directory)
            )
            ghosts.append(rel)
    return ghosts


def find_stray_build_artifacts(worktree_root: Path) -> list[str]:
    """Return relative names of leftover temporary build/packaging directories in `worktree_root`."""
    resolved = worktree_root.expanduser().resolve()
    if not resolved.is_dir():
        return []
    stray: list[str] = []
    candidate_names = ["dist", "build", "_site", "terminal/vendor/libghostty-vt/.zig-cache"]
    if not (bool(os.environ.get("CI")) or os.environ.get("GITHUB_ACTIONS") == "true"):
        candidate_names.append("terminal/target")
    for candidate_name in candidate_names:
        if (resolved / candidate_name).exists():
            stray.append(candidate_name)
    for egg_info in sorted(resolved.glob("*.egg-info")):
        stray.append(egg_info.name)
    src_directory = resolved / "src"
    if src_directory.is_dir():
        for egg_info in sorted(src_directory.glob("*.egg-info")):
            stray.append(f"src/{egg_info.name}")
    return stray


def has_excluded_directory(path: Path, *, relative_to: Path) -> bool:
    """Return `True` when any path segment below `relative_to` matches `EXCLUDED_WALK_DIRECTORIES`.

    Checking relative segments prevents false skips when a workflow candidate or worktree lives
    under an ancestor directory named `outputs/`, `build/`, or `cache/`.
    """
    rel_parts = (
        path.relative_to(relative_to).parts if path.is_relative_to(relative_to) else path.parts
    )
    return any(part in EXCLUDED_WALK_DIRECTORIES for part in rel_parts)


def _is_knowledge_tree_root(directory: Path, *, rel_base: Path) -> bool:
    """Return `True` when `directory` is a non-template `knowledge_base/` dir or leaf knowledge package."""
    if (
        not directory.is_dir()
        or directory.is_symlink()
        or directory.parent.name == "templates"
        or has_excluded_directory(directory, relative_to=rel_base)
    ):
        return False
    if directory.name == KNOWLEDGE_BASE_DIR_NAME:
        return True
    return (directory / "knowledge" / "index.md").is_file() or (
        directory / "meta-knowledge" / "index.md"
    ).is_file()


def discover_knowledge_base_roots(
    resolved_root: Path,
    *,
    target_paths: Sequence[str | Path] | None,
    files: Sequence[Path],
) -> list[Path]:
    """Find all non-template `knowledge_base/` roots and `knowledge/<pkg>/` trees.

    Scans directory entries directly rather than inferring roots solely from `.py`/`.j2` files so
    Markdown-only knowledge packages (under top-level `knowledge/` or custom workflow
    `knowledge_base/` directories) are always validated.
    """
    discovered: set[Path] = set()

    def record_kb_root(kb_dir: Path, *, rel_base: Path) -> None:
        if _is_knowledge_tree_root(kb_dir, rel_base=rel_base):
            discovered.add(kb_dir.resolve())

    def scan_subtree(base_dir: Path, *, rel_base: Path) -> None:
        record_kb_root(base_dir, rel_base=rel_base)
        for kb_dir in sorted(base_dir.rglob(KNOWLEDGE_BASE_DIR_NAME)):
            record_kb_root(kb_dir, rel_base=rel_base)
        for index_file in sorted(base_dir.rglob("index.md")):
            if index_file.parent.name in ("knowledge", "meta-knowledge"):
                record_kb_root(index_file.parent.parent, rel_base=rel_base)

    if target_paths:
        for entry in target_paths:
            candidate = Path(entry).expanduser()
            candidate = (
                candidate.resolve()
                if candidate.is_absolute()
                else (resolved_root / candidate).resolve()
            )
            if candidate.is_dir():
                rel_base = resolved_root if candidate.is_relative_to(resolved_root) else candidate
                scan_subtree(candidate, rel_base=rel_base)
            elif candidate.is_file():
                rel_base = (
                    resolved_root if candidate.is_relative_to(resolved_root) else candidate.parent
                )
                for ancestor in candidate.parents:
                    if _is_knowledge_tree_root(ancestor, rel_base=rel_base) and (
                        ancestor.is_relative_to(resolved_root) or ancestor.is_relative_to(rel_base)
                    ):
                        record_kb_root(ancestor, rel_base=rel_base)
                        break
    else:
        scan_subtree(resolved_root, rel_base=resolved_root)

    for file_path in files:
        for ancestor in (file_path, *file_path.parents):
            if ancestor.is_relative_to(resolved_root) and _is_knowledge_tree_root(
                ancestor, rel_base=resolved_root
            ):
                record_kb_root(ancestor, rel_base=resolved_root)
                break
    return sorted(discovered)


def resolve_hygiene_targets(
    root_directory: Path,
    *,
    target_paths: Sequence[str | Path] | None,
) -> list[Path]:
    """Resolve explicit `target_paths` or walk all `.py` and `.j2` files under `root_directory`."""
    if target_paths:
        resolved_targets: list[Path] = []
        for entry in target_paths:
            candidate = Path(entry).expanduser()
            candidate = (
                candidate.resolve()
                if candidate.is_absolute()
                else (root_directory / candidate).resolve()
            )
            if candidate.is_file():
                resolved_targets.append(candidate)
            elif candidate.is_dir():
                rel_base = root_directory if candidate.is_relative_to(root_directory) else candidate
                for child in sorted(candidate.rglob("*")):
                    if is_hygiene_file(child, relative_to=rel_base):
                        resolved_targets.append(child.resolve())
        return list(dict.fromkeys(resolved_targets))
    return [
        child.resolve()
        for child in sorted(root_directory.rglob("*"))
        if is_hygiene_file(child, relative_to=root_directory)
    ]


def is_hygiene_file(file_path: Path, *, relative_to: Path) -> bool:
    """Return `True` for non-excluded `.py` or `.j2` files relative to `relative_to`."""
    if not file_path.is_file() or file_path.suffix not in {".py", ".j2"}:
        return False
    return not has_excluded_directory(file_path, relative_to=relative_to)

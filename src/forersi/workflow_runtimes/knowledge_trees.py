# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Knowledge-tree snapshotting, validation, diffing, and atomic synchronization helpers.

Owns deterministic file operations for candidate knowledge-base workspaces
(`workspaces/<id>-<slug>/knowledge_base/`), `<session>/knowledge_base/`, and authorized
formal repository `knowledge_base/` targets in `sidecar-knowledge`.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from forersi.utils.paths import remove_directory_tree, replace_path, write_private_text
from forersi.workflow_runtimes.knowledge_base import (
    IGNORED_KNOWLEDGE_ASSET_NAMES,
    INDEX_FILENAME,
    KNOWLEDGE_BASE_DIR_NAME,
    KNOWLEDGE_KIND,
    META_KNOWLEDGE_KIND,
    KnowledgeEntry,
    validate_knowledge_tree,
)
from forersi.workflow_runtimes.loader import load_workflow_class

__all__ = [
    "KnowledgeTreeDiff",
    "copy_knowledge_tree",
    "diff_knowledge_trees",
    "initialize_empty_knowledge_tree",
    "mirror_knowledge_tree",
    "resolve_source_knowledge_dir",
]


@dataclass(frozen=True, slots=True)
class KnowledgeTreeDiff:
    """Deterministic entry-level comparison between a candidate knowledge tree and its parent."""

    added: tuple[str, ...]
    updated: tuple[str, ...]
    removed: tuple[str, ...]
    unchanged: tuple[str, ...]
    domain_count: int
    meta_count: int

    @property
    def total_count(self) -> int:
        """Return total validated entries across `knowledge` and `meta-knowledge`."""
        return self.domain_count + self.meta_count

    @property
    def has_changes(self) -> bool:
        """Return whether at least one entry was added, updated, or removed."""
        return bool(self.added or self.updated or self.removed)

    def compact_badge(self) -> str:
        """Format a concise status line (`+3 added · ↑2 updated · −1 pruned · 18 entries`)."""
        parts: list[str] = []
        if self.added:
            parts.append(f"+{len(self.added)} added")
        if self.updated:
            parts.append(f"↑{len(self.updated)} updated")
        if self.removed:
            parts.append(f"−{len(self.removed)} pruned")
        parts.append(f"{self.total_count} entries")
        return " · ".join(parts)

    def to_markdown_lines(self) -> list[str]:
        """Render an auditable Markdown diff block for `record.md` and `Checker` prompts."""
        return [
            f"- Total entries: `{self.total_count}` (`{self.domain_count}` domain, `{self.meta_count}` meta-knowledge)",
            f"- Added (`{len(self.added)}`): {', '.join(f'`{p}`' for p in self.added) if self.added else 'none'}",
            f"- Updated (`{len(self.updated)}`): {', '.join(f'`{p}`' for p in self.updated) if self.updated else 'none'}",
            f"- Pruned (`{len(self.removed)}`): {', '.join(f'`{p}`' for p in self.removed) if self.removed else 'none'}",
        ]


def diff_knowledge_trees(
    parent_kb_dir: Path | None,
    candidate_kb_dir: Path,
) -> KnowledgeTreeDiff:
    """Validate `candidate_kb_dir` and compute added, updated, and pruned entries vs `parent_kb_dir`."""
    cand_tree = validate_knowledge_tree(candidate_kb_dir, source="builtin")
    cand_entries: list[KnowledgeEntry] = [
        entry for bucket in cand_tree.values() for entry in bucket
    ]
    parent_tree = (
        validate_knowledge_tree(parent_kb_dir, source="builtin")
        if parent_kb_dir is not None and parent_kb_dir.is_dir()
        else {}
    )
    parent_entries: list[KnowledgeEntry] = [
        entry for bucket in parent_tree.values() for entry in bucket
    ]

    def snapshot_entry(entry: KnowledgeEntry) -> tuple[str, str, tuple[tuple[str, bytes], ...]]:
        body = entry.path.read_text(encoding="utf-8")
        assets: list[tuple[str, bytes]] = []
        assets_root = entry.assets_directory
        if assets_root.is_dir():
            for asset in entry.list_asset_files():
                rel = asset.relative_to(assets_root).as_posix()
                assets.append((rel, asset.read_bytes()))
        return (entry.summary, body, tuple(assets))

    parent_map = {f"{e.kind}/{e.relative_path}": snapshot_entry(e) for e in parent_entries}
    cand_map = {f"{e.kind}/{e.relative_path}": snapshot_entry(e) for e in cand_entries}

    added = tuple(sorted(k for k in cand_map if k not in parent_map))
    removed = tuple(sorted(k for k in parent_map if k not in cand_map))
    updated = tuple(sorted(k for k in cand_map if k in parent_map and cand_map[k] != parent_map[k]))
    unchanged = tuple(
        sorted(k for k in cand_map if k in parent_map and cand_map[k] == parent_map[k])
    )
    domain_count = sum(1 for e in cand_entries if e.kind == KNOWLEDGE_KIND)
    meta_count = sum(1 for e in cand_entries if e.kind == META_KNOWLEDGE_KIND)
    return KnowledgeTreeDiff(
        added=added,
        updated=updated,
        removed=removed,
        unchanged=unchanged,
        domain_count=domain_count,
        meta_count=meta_count,
    )


def mirror_knowledge_tree(source_kb_dir: Path, target_kb_dir: Path) -> Path:
    """Validate `source_kb_dir` and mirror it atomically via staging swap into `target_kb_dir`.

    Atomic swap flow:
        validate `source_kb_dir` --> copy into `.<target>.staging` --> validate staging tree
            --> move existing `target_kb_dir` to `.<target>.backup`
            --> rename `.<target>.staging` -> `target_kb_dir` --> remove backup
        [rename failure] --> restore `.<target>.backup` -> `target_kb_dir` & clean temp dirs
    """
    src = source_kb_dir.expanduser().resolve()
    dst = target_kb_dir.expanduser().resolve()
    validate_knowledge_tree(src, source="builtin")
    if src == dst:
        return dst

    dst.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    staging = dst.parent / f".{dst.name}.staging"
    backup = dst.parent / f".{dst.name}.backup"
    if staging.exists():
        remove_directory_tree(staging)
    if backup.exists():
        remove_directory_tree(backup)

    copy_knowledge_tree(src, staging)
    validate_knowledge_tree(staging, source="builtin")
    had_existing = dst.exists()
    if had_existing:
        replace_path(dst, backup)
    try:
        replace_path(staging, dst)
    except BaseException:
        if had_existing and backup.exists() and not dst.exists():
            replace_path(backup, dst)
        raise
    finally:
        if staging.exists():
            remove_directory_tree(staging)
        if backup.exists():
            remove_directory_tree(backup)
    return dst


def resolve_source_knowledge_dir(source: str) -> Path:
    """Resolve a knowledge package name, built-in workflow name, workflow/session directory, or `knowledge_base/` path."""
    from forersi.workflow_runtimes.knowledge import (
        load_snapshotted_session_knowledge_bases,
        resolve_knowledge_base_specs,
    )

    cleaned = source.strip()
    if not cleaned:
        raise ValueError(
            "`source` must be a non-empty knowledge base or workflow name or directory path."
        )

    candidate_path = Path(cleaned).expanduser()
    if candidate_path.is_dir():
        resolved = candidate_path.resolve()
        if resolved.name == KNOWLEDGE_BASE_DIR_NAME:
            return resolved
        nested_kb = resolved / KNOWLEDGE_BASE_DIR_NAME
        if nested_kb.is_dir():
            return nested_kb.resolve()
        if (resolved / KNOWLEDGE_KIND / INDEX_FILENAME).is_file() or (
            resolved / META_KNOWLEDGE_KIND / INDEX_FILENAME
        ).is_file():
            return resolved
        snapshotted = load_snapshotted_session_knowledge_bases(resolved)
        if snapshotted:
            return snapshotted[0].directory.resolve()
        if (resolved / "workflow.py").is_file():
            wf_cls = load_workflow_class(str(resolved))
            declared_specs = getattr(wf_cls, "knowledge_bases", ())
            if declared_specs:
                resolved_kbs = resolve_knowledge_base_specs(
                    declared_specs, working_directory=resolved
                )
                if resolved_kbs:
                    return resolved_kbs[0].source_directory.resolve()
            if wf_cls.knowledge_base_dirs:
                return Path(wf_cls.knowledge_base_dirs[0]).resolve()
        raise ValueError(
            f"Directory {resolved} does not contain a `{KNOWLEDGE_BASE_DIR_NAME}/` or knowledge package tree."
        )

    try:
        resolved_specs = resolve_knowledge_base_specs((cleaned,))
    except ValueError:
        resolved_specs = ()
    if len(resolved_specs) == 1:
        return resolved_specs[0].source_directory.resolve()
    if len(resolved_specs) > 1:
        names = ", ".join(f"`{kb.slug}`" for kb in resolved_specs)
        raise ValueError(
            f"`source` category {cleaned!r} contains multiple knowledge packages ({names}); specify one package."
        )

    wf_cls = load_workflow_class(cleaned)
    declared_specs = getattr(wf_cls, "knowledge_bases", ())
    if declared_specs:
        resolved_kbs = resolve_knowledge_base_specs(declared_specs)
        if resolved_kbs:
            return resolved_kbs[0].source_directory.resolve()
    if not wf_cls.knowledge_base_dirs:
        raise ValueError(
            f"Workflow {cleaned!r} does not define any `knowledge_bases` or `knowledge_base_dirs`."
        )
    kb_dir = Path(wf_cls.knowledge_base_dirs[0]).resolve()
    if not kb_dir.is_dir():
        raise ValueError(f"Knowledge base directory for {cleaned!r} does not exist: {kb_dir}")
    return kb_dir


def initialize_empty_knowledge_tree(destination_kb_dir: Path) -> Path:
    """Create a clean, schema-valid empty `knowledge_base/` tree at `destination_kb_dir`."""
    resolved = destination_kb_dir.resolve()
    for kind, heading in (
        (KNOWLEDGE_KIND, "# Domain Knowledge\n"),
        (META_KNOWLEDGE_KIND, "# Meta-Knowledge\n"),
    ):
        kind_dir = resolved / kind
        kind_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
        index_file = kind_dir / INDEX_FILENAME
        if not index_file.is_file():
            write_private_text(index_file, heading)
            index_file.chmod(0o644)
    validate_knowledge_tree(resolved, source="builtin")
    return resolved


def copy_knowledge_tree(source_kb_dir: Path, destination_kb_dir: Path) -> Path:
    """Copy a knowledge tree cleanly into `destination_kb_dir`, omitting transient cache noise."""
    src = source_kb_dir.expanduser().resolve()
    dst = destination_kb_dir.expanduser().resolve()
    if not src.is_dir():
        raise ValueError(f"Source knowledge base directory does not exist: {src}")
    if src == dst:
        return dst
    if dst.exists():
        remove_directory_tree(dst)
    dst.parent.mkdir(mode=0o755, parents=True, exist_ok=True)

    def ignore_names(directory: str, names: list[str]) -> set[str]:
        _ = directory
        return {n for n in names if n in IGNORED_KNOWLEDGE_ASSET_NAMES or n.endswith(".pyc")}

    shutil.copytree(src, dst, symlinks=False, ignore=ignore_names)
    for kind, heading in (
        (KNOWLEDGE_KIND, "# Domain Knowledge\n"),
        (META_KNOWLEDGE_KIND, "# Meta-Knowledge\n"),
    ):
        index_file = dst / kind / INDEX_FILENAME
        if not index_file.is_file():
            index_file.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
            write_private_text(index_file, heading)
            index_file.chmod(0o644)
    return dst

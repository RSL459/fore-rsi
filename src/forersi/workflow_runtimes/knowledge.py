# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Knowledge-package discovery, five-tier resolution, category expansion, and session snapshotting.

Supports public and private knowledge packages organized in nested category directories of
arbitrary depth while preserving each session's writable `<session>/knowledge_base/` output tree:
- Any directory containing `knowledge/index.md` or `meta-knowledge/index.md` is treated as a leaf
  knowledge package and verified via `validate_knowledge_tree(..., source="builtin")`.
- Passing a parent category directory expands deterministically to every leaf knowledge package
  nested beneath it.
- Specs resolve in strict five-tier priority order:
    1. Explicit filesystem path (`./my-kb`, `../my-kb`, `/abs/path/to/kb`)
    2. Workspace / repository private `local/knowledge/` (Git-ignored)
    3. Workspace / repository public `knowledge/` (when distinct from packaged built-ins)
    4. User-level `~/.config/forersi/knowledge/` (`user_config_dir() / "knowledge"`)
    5. Packaged built-in `knowledge/` (source checkout or wheel `share/forersi/knowledge/`)
- Active sessions snapshot mounted packages into `<session>/runtime/knowledge/<slug>/` with
  `<session>/runtime/knowledge/manifest.json` (while reading pre-existing
  `<session>/runtime/knowledge_bases/` snapshots seamlessly when `runtime/knowledge/` is absent)
  so detached hosts, `forersi resume`, relocated directories, `--ssh` delta mirrors, `--reference`
  continuations, offline `Work progress` TUI, and `report.md` stay self-contained without dangling
  external links.
"""

from __future__ import annotations

import functools
import importlib.metadata
import json
import re
import sys
import sysconfig
from collections.abc import Iterable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from forersi.config import WorkflowConfig, user_config_dir
from forersi.utils.paths import remove_directory_tree, write_private_text
from forersi.workflow_runtimes.knowledge_base import (
    INDEX_FILENAME,
    KNOWLEDGE_KIND,
    META_KNOWLEDGE_KIND,
    KnowledgeEntry,
    validate_knowledge_tree,
)
from forersi.workflow_runtimes.knowledge_trees import copy_knowledge_tree
from forersi.workflow_runtimes.session_location import resolve_enclosing_git_root

__all__ = [
    "BUILTIN_KNOWLEDGE_DIR",
    "KNOWLEDGE_MANIFEST_FILENAME",
    "LOCAL_DIR_NAME",
    "PUBLIC_KNOWLEDGE_DIR_NAME",
    "SESSION_KNOWLEDGE_DIR_NAME",
    "KnowledgeBaseOrigin",
    "ResolvedKnowledgeBase",
    "SnapshottedKnowledgeBase",
    "candidate_knowledge_base_roots",
    "discover_available_knowledge_bases",
    "is_knowledge_tree_leaf_dir",
    "load_snapshotted_session_knowledge_bases",
    "packaged_builtin_knowledge_roots",
    "resolve_builtin_knowledge_base_dir",
    "resolve_knowledge_base_specs",
    "session_knowledge_bases_manifest_path",
    "session_knowledge_bases_root",
    "snapshot_session_knowledge_bases",
]

PUBLIC_KNOWLEDGE_DIR_NAME = "knowledge"
_LEGACY_SESSION_KNOWLEDGE_DIR_NAME = "knowledge_bases"
LOCAL_DIR_NAME = "local"
SESSION_KNOWLEDGE_DIR_NAME = "knowledge"
KNOWLEDGE_MANIFEST_FILENAME = "manifest.json"
BUILTIN_KNOWLEDGE_DIR = (Path(__file__).resolve().parents[3] / PUBLIC_KNOWLEDGE_DIR_NAME).resolve()

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9_-]+")
_SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "__pycache__",
        "node_modules",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "templates",
    }
)

type KnowledgeBaseOrigin = Literal["explicit", "local", "project", "user", "builtin"]


@dataclass(frozen=True, slots=True)
class ResolvedKnowledgeBase:
    """One validated leaf knowledge package resolved from disk before session snapshotting."""

    slug: str
    name: str
    description: str
    domain_count: int
    meta_count: int
    source_directory: Path
    origin: KnowledgeBaseOrigin

    @property
    def total_count(self) -> int:
        """Return total indexed entries across `knowledge` and `meta-knowledge`."""
        return self.domain_count + self.meta_count


@dataclass(frozen=True, slots=True)
class SnapshottedKnowledgeBase:
    """One read-only knowledge package materialized inside `<session>/runtime/knowledge/<slug>/`."""

    slug: str
    name: str
    description: str
    domain_count: int
    meta_count: int
    directory: Path
    origin: KnowledgeBaseOrigin
    source_directory: str = ""

    @property
    def total_count(self) -> int:
        """Return total indexed entries across `knowledge` and `meta-knowledge`."""
        return self.domain_count + self.meta_count

    @property
    def domain_index_path(self) -> Path:
        """Return `<directory>/knowledge/index.md` inside the session snapshot."""
        return self.directory / KNOWLEDGE_KIND / INDEX_FILENAME

    @property
    def meta_index_path(self) -> Path:
        """Return `<directory>/meta-knowledge/index.md` inside the session snapshot."""
        return self.directory / META_KNOWLEDGE_KIND / INDEX_FILENAME


def session_knowledge_bases_root(session_directory: Path) -> Path:
    """Return `<session>/runtime/knowledge` (or pre-existing `<session>/runtime/knowledge_bases` when present)."""
    runtime_dir = session_directory.expanduser().resolve() / WorkflowConfig.RUNTIME_DIR_NAME
    preferred = runtime_dir / SESSION_KNOWLEDGE_DIR_NAME
    if preferred.is_dir():
        return preferred
    legacy = runtime_dir / _LEGACY_SESSION_KNOWLEDGE_DIR_NAME
    if legacy.is_dir():
        return legacy
    return preferred


def session_knowledge_bases_manifest_path(session_directory: Path) -> Path:
    """Return `<session>/runtime/knowledge/manifest.json` (or legacy `runtime/knowledge_bases/manifest.json`)."""
    return session_knowledge_bases_root(session_directory) / KNOWLEDGE_MANIFEST_FILENAME


@functools.cache
def _packaged_knowledge_directory() -> Path | None:
    """Locate packaged `share/forersi/knowledge` via `importlib.metadata` across wheel installs."""
    with suppress(importlib.metadata.PackageNotFoundError, OSError):
        dist = importlib.metadata.distribution("forersi")
        marker = ("share", "forersi", PUBLIC_KNOWLEDGE_DIR_NAME)
        for entry in dist.files or ():
            parts = Path(str(entry)).parts
            for idx in range(len(parts) - len(marker) + 1):
                if parts[idx : idx + len(marker)] == marker:
                    located = Path(str(dist.locate_file(entry))).resolve()
                    tail_depth = len(parts) - (idx + len(marker))
                    kb_root = located.parents[tail_depth - 1] if tail_depth > 0 else located
                    if kb_root.is_dir():
                        return kb_root.resolve()
                    break
    return None


@functools.cache
def packaged_builtin_knowledge_roots() -> tuple[Path, ...]:
    """Locate packaged `knowledge/` across editable checkouts and wheel installs."""
    candidates: list[Path] = []
    if (
        BUILTIN_KNOWLEDGE_DIR.parent / "pyproject.toml"
    ).is_file() and BUILTIN_KNOWLEDGE_DIR.is_dir():
        candidates.append(BUILTIN_KNOWLEDGE_DIR)
    if packaged_dir := _packaged_knowledge_directory():
        candidates.append(packaged_dir)

    data_prefixes = {
        Path(sys.prefix),
        Path(sys.base_prefix),
        Path(sysconfig.get_path("data")),
    }
    for prefix in sorted(data_prefixes, key=str):
        installed = (prefix / "share" / "forersi" / PUBLIC_KNOWLEDGE_DIR_NAME).resolve()
        if installed.is_dir():
            candidates.append(installed)

    unique: list[Path] = []
    seen: set[Path] = set()
    for root in candidates:
        resolved = root.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return tuple(unique)


def resolve_builtin_knowledge_base_dir(package_name: str) -> Path:
    """Resolve a built-in knowledge package directory (`task-default`, `task-inference`, etc.)."""
    cleaned = package_name.strip().strip("/\\")
    for root in packaged_builtin_knowledge_roots():
        candidate = (root / cleaned).resolve()
        if candidate.is_dir():
            return candidate
    return (BUILTIN_KNOWLEDGE_DIR / cleaned).resolve()


def candidate_knowledge_base_roots(
    working_directory: Path | None = None,
) -> list[tuple[KnowledgeBaseOrigin, Path]]:
    """Return ordered `(origin, root_dir)` search roots (`local -> project -> user -> builtin`)."""
    cwd = (working_directory or Path.cwd()).expanduser().resolve()
    git_root = resolve_enclosing_git_root(cwd)
    builtin_roots = packaged_builtin_knowledge_roots()
    builtin_set = set(builtin_roots)
    repo_root_candidate = BUILTIN_KNOWLEDGE_DIR.parent
    source_repo_root = (
        repo_root_candidate if (repo_root_candidate / "pyproject.toml").is_file() else None
    )

    search_bases: list[Path] = []
    for base in (cwd, git_root, source_repo_root):
        if base is not None:
            resolved_base = base.resolve()
            if resolved_base not in search_bases:
                search_bases.append(resolved_base)

    project_bases: list[Path] = []
    for base in (cwd, git_root):
        if base is not None:
            resolved_base = base.resolve()
            if resolved_base not in project_bases:
                project_bases.append(resolved_base)

    ordered: list[tuple[KnowledgeBaseOrigin, Path]] = []
    seen: set[Path] = set()

    def add_root(origin: KnowledgeBaseOrigin, path: Path | None) -> None:
        if path is None or not path.is_dir():
            return
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            ordered.append((origin, resolved))

    for base in search_bases:
        add_root("local", base / LOCAL_DIR_NAME / PUBLIC_KNOWLEDGE_DIR_NAME)
    for base in project_bases:
        proj_kbs = (base / PUBLIC_KNOWLEDGE_DIR_NAME).resolve()
        if proj_kbs not in builtin_set:
            add_root("project", proj_kbs)
    add_root("user", user_config_dir() / PUBLIC_KNOWLEDGE_DIR_NAME)
    for builtin_root in builtin_roots:
        add_root("builtin", builtin_root)
    return ordered


def is_knowledge_tree_leaf_dir(directory: Path) -> bool:
    """Return `True` when `directory` contains `knowledge/index.md` or `meta-knowledge/index.md`."""
    if not directory.is_dir() or directory.is_symlink() or directory.parent.name == "templates":
        return False
    return (directory / KNOWLEDGE_KIND / INDEX_FILENAME).is_file() or (
        directory / META_KNOWLEDGE_KIND / INDEX_FILENAME
    ).is_file()


def resolve_knowledge_base_specs(
    specs: Iterable[str | Path],
    *,
    working_directory: Path | None = None,
) -> tuple[ResolvedKnowledgeBase, ...]:
    """Resolve CLI, workflow, or Coordinator knowledge-package specs into deduplicated leaf packages.

    Resolution flow:
        normalize & split comma/list specs
          --> Tier 1: explicit filesystem path (`./kb`, `/abs/kb`, or existing relative subpath)
          --> Tiers 2..5: `local/knowledge/` -> `knowledge/` -> user config -> builtin
          --> leaf package (`knowledge/index.md` | `meta-knowledge/index.md`) -> `validate_knowledge_tree`
          --> parent category folder -> deterministically expand all leaf packages beneath it
        [missing target, invalid tree, or cross-category bare-name ambiguity] --> raise `ValueError`
    """
    base_cwd = (working_directory or Path.cwd()).expanduser().resolve()
    roots = candidate_knowledge_base_roots(base_cwd)

    resolved_items: list[ResolvedKnowledgeBase] = []
    seen_dirs: set[Path] = set()
    used_slugs: set[str] = set()

    for raw_spec in _iter_normalized_specs(specs):
        expanded = _resolve_single_spec(raw_spec, base_cwd=base_cwd, roots=roots)
        for origin, leaf_dir, preferred_name in expanded:
            canonical_dir = leaf_dir.resolve()
            if canonical_dir in seen_dirs:
                continue
            seen_dirs.add(canonical_dir)
            domain_count, meta_count, description = _inspect_validated_knowledge_leaf(canonical_dir)
            clean_name = (preferred_name or canonical_dir.name).strip() or canonical_dir.name
            base_slug = _slugify_name(clean_name) or _slugify_name(canonical_dir.name) or "kb"
            slug = base_slug
            suffix = 2
            while slug in used_slugs:
                slug = f"{base_slug}-{suffix}"
                suffix += 1
            used_slugs.add(slug)
            resolved_items.append(
                ResolvedKnowledgeBase(
                    slug=slug,
                    name=clean_name,
                    description=description,
                    domain_count=domain_count,
                    meta_count=meta_count,
                    source_directory=canonical_dir,
                    origin=origin,
                )
            )
    return tuple(resolved_items)


def discover_available_knowledge_bases(
    *,
    working_directory: Path | None = None,
    origins: Sequence[KnowledgeBaseOrigin] = ("local", "project", "user", "builtin"),
) -> tuple[ResolvedKnowledgeBase, ...]:
    """Scan configured `knowledge/` roots for valid leaf knowledge packages without mutating disk."""
    base_cwd = (working_directory or Path.cwd()).expanduser().resolve()
    allowed_origins = set(origins)
    discovered: list[ResolvedKnowledgeBase] = []
    seen_dirs: set[Path] = set()
    seen_names: set[str] = set()

    for origin, root in candidate_knowledge_base_roots(base_cwd):
        if origin not in allowed_origins:
            continue
        with suppress(ValueError, OSError):
            leaf_dirs = _collect_leaf_knowledge_dirs(root, allow_empty=True)
        for leaf_dir in leaf_dirs:
            canonical_dir = leaf_dir.resolve()
            if canonical_dir in seen_dirs:
                continue
            try:
                domain_count, meta_count, description = _inspect_validated_knowledge_leaf(
                    canonical_dir
                )
            except (OSError, UnicodeError, ValueError):
                continue
            seen_dirs.add(canonical_dir)
            clean_name = canonical_dir.name
            base_slug = _slugify_name(clean_name) or "kb"
            if base_slug in seen_names:
                rel_slug = _slugify_name(
                    canonical_dir.relative_to(root).as_posix().replace("/", "-")
                )
                slug = rel_slug if (rel_slug and rel_slug not in seen_names) else base_slug
                if slug in seen_names:
                    continue
            else:
                slug = base_slug
            seen_names.add(slug)
            discovered.append(
                ResolvedKnowledgeBase(
                    slug=slug,
                    name=clean_name,
                    description=description,
                    domain_count=domain_count,
                    meta_count=meta_count,
                    source_directory=canonical_dir,
                    origin=origin,
                )
            )
    return tuple(discovered)


def snapshot_session_knowledge_bases(
    session_directory: Path,
    knowledge_bases: Sequence[ResolvedKnowledgeBase],
    *,
    additive: bool = True,
) -> tuple[SnapshottedKnowledgeBase, ...]:
    """Copy resolved knowledge packages into `<session>/runtime/knowledge/<slug>/` + `manifest.json`."""
    existing = load_snapshotted_session_knowledge_bases(session_directory) if additive else ()
    if not knowledge_bases and not existing:
        return ()

    root = (
        session_directory.expanduser().resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / SESSION_KNOWLEDGE_DIR_NAME
    )
    root.mkdir(mode=0o755, parents=True, exist_ok=True)
    if not additive:
        for child in list(root.iterdir()):
            if child.name == KNOWLEDGE_MANIFEST_FILENAME:
                child.unlink(missing_ok=True)
            elif child.is_dir() and not child.is_symlink():
                remove_directory_tree(child)

    by_slug: dict[str, SnapshottedKnowledgeBase] = {}
    for item in existing:
        migrated_dir = (root / item.slug).resolve()
        if item.directory.resolve() != migrated_dir and is_knowledge_tree_leaf_dir(item.directory):
            copy_knowledge_tree(item.directory, migrated_dir)
        by_slug[item.slug] = (
            item
            if item.directory.resolve() == migrated_dir
            else SnapshottedKnowledgeBase(
                slug=item.slug,
                name=item.name,
                description=item.description,
                domain_count=item.domain_count,
                meta_count=item.meta_count,
                directory=migrated_dir,
                origin=item.origin,
                source_directory=item.source_directory,
            )
        )
    by_source: dict[str, str] = {
        item.source_directory: item.slug for item in by_slug.values() if item.source_directory
    }
    by_name: dict[str, str] = {item.name.lower(): item.slug for item in by_slug.values()}

    for kb in knowledge_bases:
        src_str = str(kb.source_directory.resolve())
        existing_slug_for_src = by_source.get(src_str)
        existing_slug_for_dir = (
            by_source.get(str(kb.source_directory)) if not existing_slug_for_src else None
        )
        # If the source IS already one of our own session snapshot dirs, keep it in place.
        if kb.source_directory.resolve().parent == root.resolve() and kb.slug in by_slug:
            continue
        if existing_slug_for_src and existing_slug_for_src in by_slug:
            target_slug = existing_slug_for_src
        elif existing_slug_for_dir and existing_slug_for_dir in by_slug:
            target_slug = existing_slug_for_dir
        elif kb.name.lower() in by_name and kb.origin != "explicit":
            # Higher-priority or refreshed named package replaces the same logical package slug.
            target_slug = by_name[kb.name.lower()]
        else:
            base_slug = kb.slug
            target_slug = base_slug
            suffix = 2
            while target_slug in by_slug:
                target_slug = f"{base_slug}-{suffix}"
                suffix += 1

        dest_dir = (root / target_slug).resolve()
        if kb.source_directory.resolve() != dest_dir:
            copy_knowledge_tree(kb.source_directory, dest_dir)
        snap = SnapshottedKnowledgeBase(
            slug=target_slug,
            name=kb.name,
            description=kb.description,
            domain_count=kb.domain_count,
            meta_count=kb.meta_count,
            directory=dest_dir,
            origin=kb.origin,
            source_directory=src_str,
        )
        by_slug[target_slug] = snap
        by_source[src_str] = target_slug
        by_name[kb.name.lower()] = target_slug

    ordered = tuple(by_slug.values())
    manifest_payload = {
        "knowledge": [
            {
                "slug": item.slug,
                "name": item.name,
                "description": item.description,
                "domain_count": item.domain_count,
                "meta_count": item.meta_count,
                "origin": item.origin,
                "source_directory": item.source_directory,
            }
            for item in ordered
        ]
    }
    manifest_path = root / KNOWLEDGE_MANIFEST_FILENAME
    write_private_text(
        manifest_path,
        json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n",
    )
    with suppress(OSError):
        manifest_path.chmod(0o644)
    return ordered


def load_snapshotted_session_knowledge_bases(
    session_directory: Path,
) -> tuple[SnapshottedKnowledgeBase, ...]:
    """Load persisted `SnapshottedKnowledgeBase` records from `<session>/runtime/knowledge/` (or legacy `runtime/knowledge_bases/`)."""
    root = session_knowledge_bases_root(session_directory)
    manifest_path = session_knowledge_bases_manifest_path(session_directory)
    if not root.is_dir():
        return ()

    loaded: list[SnapshottedKnowledgeBase] = []
    seen_slugs: set[str] = set()
    if manifest_path.is_file():
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            payload = None
        entries = (
            payload.get("knowledge")
            if isinstance(payload, dict) and isinstance(payload.get("knowledge"), list)
            else (payload.get("knowledge_bases") if isinstance(payload, dict) else None)
        )
        if isinstance(entries, list):
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                slug = str(entry.get("slug") or "").strip()
                if not slug or slug in seen_slugs or "/" in slug or "\\" in slug:
                    continue
                kb_dir = (root / slug).resolve()
                if not is_knowledge_tree_leaf_dir(kb_dir):
                    continue
                raw_origin = str(entry.get("origin") or "explicit").strip()
                origin: KnowledgeBaseOrigin = (
                    raw_origin  # type: ignore[assignment]
                    if raw_origin in ("explicit", "local", "project", "user", "builtin")
                    else "explicit"
                )
                domain_n = entry.get("domain_count")
                meta_n = entry.get("meta_count")
                desc = str(entry.get("description") or "").strip()
                if not isinstance(domain_n, int) or not isinstance(meta_n, int) or not desc:
                    with suppress(OSError, UnicodeError, ValueError):
                        domain_n, meta_n, fallback_desc = _inspect_validated_knowledge_leaf(kb_dir)
                        desc = desc or fallback_desc
                seen_slugs.add(slug)
                loaded.append(
                    SnapshottedKnowledgeBase(
                        slug=slug,
                        name=str(entry.get("name") or slug).strip() or slug,
                        description=desc,
                        domain_count=int(domain_n) if isinstance(domain_n, int) else 0,
                        meta_count=int(meta_n) if isinstance(meta_n, int) else 0,
                        directory=kb_dir,
                        origin=origin,
                        source_directory=str(entry.get("source_directory") or "").strip(),
                    )
                )

    for child in sorted(root.iterdir()):
        if (
            child.name == KNOWLEDGE_MANIFEST_FILENAME
            or child.name in seen_slugs
            or not is_knowledge_tree_leaf_dir(child)
        ):
            continue
        try:
            domain_n, meta_n, desc = _inspect_validated_knowledge_leaf(child)
        except (OSError, UnicodeError, ValueError):
            continue
        seen_slugs.add(child.name)
        loaded.append(
            SnapshottedKnowledgeBase(
                slug=child.name,
                name=child.name,
                description=desc,
                domain_count=domain_n,
                meta_count=meta_n,
                directory=child.resolve(),
                origin="explicit",
            )
        )
    return tuple(loaded)


# ------------------------------------------------------------------
# Private five-tier resolution, category expansion, and summary helpers
# ------------------------------------------------------------------


def _iter_normalized_specs(specs: Iterable[str | Path]) -> list[str]:
    items: list[str] = []
    for raw in specs:
        if isinstance(raw, Path):
            text = str(raw).strip()
            if text:
                items.append(text)
            continue
        for piece in str(raw).split(","):
            cleaned = piece.strip()
            if cleaned:
                items.append(cleaned)
    return items


def _classify_explicit_origin(
    target_dir: Path,
    roots: Sequence[tuple[KnowledgeBaseOrigin, Path]],
) -> KnowledgeBaseOrigin:
    resolved = target_dir.resolve()
    for origin, root in roots:
        if resolved == root or resolved.is_relative_to(root):
            return origin
    return "explicit"


def _resolve_single_spec(
    raw_spec: str,
    *,
    base_cwd: Path,
    roots: Sequence[tuple[KnowledgeBaseOrigin, Path]],
) -> list[tuple[KnowledgeBaseOrigin, Path, str | None]]:
    raw = raw_spec.strip()
    expanded_path = Path(raw).expanduser()
    looks_explicit = (
        expanded_path.is_absolute()
        or raw.startswith((".", "~", "/", "\\"))
        or (len(raw) >= 2 and raw[0].isalpha() and raw[1] == ":")
    )
    if looks_explicit:
        candidate = (
            expanded_path.resolve()
            if expanded_path.is_absolute()
            else (base_cwd / expanded_path).resolve()
        )
        if not candidate.exists():
            raise ValueError(f"Knowledge base path does not exist: {raw_spec!r} ({candidate}).")
        return [
            (_classify_explicit_origin(d, roots), d, None)
            for d in _expand_knowledge_target(candidate, raw_spec)
        ]

    normalized_rel = raw.replace("\\", "/").strip("/")
    if not normalized_rel or ".." in Path(normalized_rel).parts:
        candidate = (base_cwd / expanded_path).resolve()
        if candidate.exists():
            return [("explicit", d, None) for d in _expand_knowledge_target(candidate, raw_spec)]
        raise ValueError(f"Invalid knowledge base specification: {raw_spec!r}.")

    # Relative path with separator: check explicit cwd target first if it exists outside named roots,
    # otherwise search `local -> project -> user -> builtin` category subpaths.
    if "/" in normalized_rel:
        cwd_candidate = (base_cwd / normalized_rel).resolve()
        if cwd_candidate.exists() and not any(
            cwd_candidate == root or cwd_candidate.is_relative_to(root) for _, root in roots
        ):
            return [
                ("explicit", d, None) for d in _expand_knowledge_target(cwd_candidate, raw_spec)
            ]
        for origin, root in roots:
            sub_target = (root / normalized_rel).resolve()
            if sub_target.is_dir() and sub_target.is_relative_to(root):
                return [(origin, d, None) for d in _expand_knowledge_target(sub_target, raw_spec)]
        if cwd_candidate.exists():
            return [
                ("explicit", d, None) for d in _expand_knowledge_target(cwd_candidate, raw_spec)
            ]
        searched = ", ".join(str(r) for _, r in roots) or str(base_cwd)
        raise ValueError(
            f"Knowledge package {raw_spec!r} was not found under configured knowledge directories ({searched})."
        )

    # Bare name: check Tiers 2..5 (`local -> project -> user -> builtin`) in strict priority order,
    # grouping roots of the same origin tier so cross-category duplicates fail deterministically.
    by_origin: list[tuple[KnowledgeBaseOrigin, list[Path]]] = []
    for origin, root in roots:
        if by_origin and by_origin[-1][0] == origin:
            by_origin[-1][1].append(root)
        else:
            by_origin.append((origin, [root]))

    for origin, tier_roots in by_origin:
        for root in tier_roots:
            direct = (root / normalized_rel).resolve()
            if direct.is_dir() and direct.is_relative_to(root):
                preferred = normalized_rel if _looks_like_single_package_dir(direct) else None
                return [
                    (origin, d, preferred if len(expanded_dirs) == 1 else None)
                    for expanded_dirs in (_expand_knowledge_target(direct, raw_spec),)
                    for d in expanded_dirs
                ]

        nested_matches: list[tuple[Path, Path]] = []
        seen_nested: set[Path] = set()
        for root in tier_roots:
            for match_dir in _find_named_subdirs_under_root(root, normalized_rel):
                resolved_match = match_dir.resolve()
                if resolved_match not in seen_nested:
                    seen_nested.add(resolved_match)
                    nested_matches.append((root, resolved_match))
        if len(nested_matches) > 1:
            choices = ", ".join(f"`{m.relative_to(r).as_posix()}`" for r, m in nested_matches)
            raise ValueError(
                f"Knowledge base name {raw_spec!r} is ambiguous across categories ({choices}); "
                f"pass `<category>/{normalized_rel}` or an explicit path."
            )
        if len(nested_matches) == 1:
            _, chosen = nested_matches[0]
            expanded_dirs = _expand_knowledge_target(chosen, raw_spec)
            preferred = (
                normalized_rel
                if len(expanded_dirs) == 1 and chosen.name == normalized_rel
                else None
            )
            return [(origin, d, preferred) for d in expanded_dirs]

    # Fallback: an explicit bare directory right in `base_cwd` if it exists outside named roots.
    root_paths = {r for _, r in roots}
    cwd_direct = (base_cwd / normalized_rel).resolve()
    if cwd_direct.exists() and cwd_direct not in root_paths:
        return [("explicit", d, None) for d in _expand_knowledge_target(cwd_direct, raw_spec)]

    searched = ", ".join(str(r) for _, r in roots) or str(base_cwd)
    raise ValueError(
        f"Knowledge package {raw_spec!r} was not found under configured knowledge directories ({searched})."
    )


def _has_nested_leaf_knowledge_dir(directory: Path) -> bool:
    try:
        children = sorted(directory.iterdir(), key=lambda p: p.name)
    except OSError:
        return False
    for child in children:
        if (
            not child.is_dir()
            or child.is_symlink()
            or child.name.startswith(".")
            or child.name in _SKIP_DIR_NAMES
        ):
            continue
        if is_knowledge_tree_leaf_dir(child) or _has_nested_leaf_knowledge_dir(child):
            return True
    return False


def _looks_like_single_package_dir(directory: Path) -> bool:
    if is_knowledge_tree_leaf_dir(directory):
        return True
    if (directory / KNOWLEDGE_KIND).is_dir() or (directory / META_KNOWLEDGE_KIND).is_dir():
        return not _has_nested_leaf_knowledge_dir(directory)
    return False


def _expand_knowledge_target(target: Path, raw_spec: str) -> list[Path]:
    if target.is_file():
        if target.name == INDEX_FILENAME and target.parent.name in (
            KNOWLEDGE_KIND,
            META_KNOWLEDGE_KIND,
        ):
            leaf = target.parent.parent.resolve()
            validate_knowledge_tree(leaf, source="builtin")
            return [leaf]
        raise ValueError(
            f"Knowledge base target {raw_spec!r} points to a file ({target}); pass a knowledge package directory."
        )
    if not target.is_dir():
        raise ValueError(f"Knowledge base directory does not exist: {raw_spec!r} ({target}).")
    return _collect_leaf_knowledge_dirs(target.resolve(), raw_spec=raw_spec)


_BUILTIN_LEAF_SUMMARY_CACHE: dict[
    tuple[Path, int | None, int | None],
    tuple[int, int, str],
] = {}


def _collect_leaf_knowledge_dirs(
    root_dir: Path,
    *,
    raw_spec: str = "",
    allow_empty: bool = False,
) -> list[Path]:
    resolved_root = root_dir.resolve()
    if _looks_like_single_package_dir(resolved_root):
        _inspect_validated_knowledge_leaf(resolved_root)
        return [resolved_root]

    leaves: list[Path] = []

    def walk(current: Path) -> None:
        try:
            children = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError:
            return
        for child in children:
            if (
                not child.is_dir()
                or child.is_symlink()
                or child.name.startswith(".")
                or child.name in _SKIP_DIR_NAMES
            ):
                continue
            if _looks_like_single_package_dir(child):
                resolved_leaf = child.resolve()
                _inspect_validated_knowledge_leaf(resolved_leaf)
                leaves.append(resolved_leaf)
            else:
                walk(child)

    walk(resolved_root)
    if not leaves and not allow_empty:
        label = raw_spec or str(resolved_root)
        raise ValueError(
            f"No valid knowledge base package (containing `{KNOWLEDGE_KIND}/{INDEX_FILENAME}` or "
            f"`{META_KNOWLEDGE_KIND}/{INDEX_FILENAME}`) found under {label!r} ({resolved_root})."
        )
    return sorted(leaves, key=lambda p: p.relative_to(resolved_root).as_posix())


def _find_named_subdirs_under_root(root_dir: Path, target_name: str) -> list[Path]:
    resolved_root = root_dir.resolve()
    matches: list[Path] = []

    def walk(current: Path) -> None:
        try:
            children = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError:
            return
        for child in children:
            if (
                not child.is_dir()
                or child.is_symlink()
                or child.name.startswith(".")
                or child.name in _SKIP_DIR_NAMES
            ):
                continue
            if child.name == target_name:
                matches.append(child.resolve())
            if not _looks_like_single_package_dir(child):
                walk(child)

    walk(resolved_root)
    return sorted(matches, key=lambda p: p.relative_to(resolved_root).as_posix())


def _stat_mtime_ns(path: Path) -> int | None:
    with suppress(OSError):
        return path.stat().st_mtime_ns
    return None


def _inspect_validated_knowledge_leaf(leaf_dir: Path) -> tuple[int, int, str]:
    resolved_leaf = leaf_dir.resolve()
    is_immutable_builtin = any(
        resolved_leaf.is_relative_to(b_root) for b_root in packaged_builtin_knowledge_roots()
    )
    cache_key: tuple[Path, int | None, int | None] | None = None
    if is_immutable_builtin:
        cache_key = (
            resolved_leaf,
            _stat_mtime_ns(resolved_leaf / KNOWLEDGE_KIND / INDEX_FILENAME),
            _stat_mtime_ns(resolved_leaf / META_KNOWLEDGE_KIND / INDEX_FILENAME),
        )
        if (cached := _BUILTIN_LEAF_SUMMARY_CACHE.get(cache_key)) is not None:
            return cached

    validated = validate_knowledge_tree(resolved_leaf, source="builtin")
    domain_entries: list[KnowledgeEntry] = list(validated.get(KNOWLEDGE_KIND, ()))
    meta_entries: list[KnowledgeEntry] = list(validated.get(META_KNOWLEDGE_KIND, ()))
    domain_count = len(domain_entries)
    meta_count = len(meta_entries)

    categories: list[str] = []
    for entry in (*domain_entries, *meta_entries):
        if entry.category_title not in categories:
            categories.append(entry.category_title)
    cat_preview = ", ".join(categories[:4])
    if len(categories) > 4:
        cat_preview = f"{cat_preview}, +{len(categories) - 4} more"

    counts_label = f"{domain_count} domain, {meta_count} meta-knowledge entries"
    description = f"{counts_label} ({cat_preview})" if cat_preview else counts_label
    summary = (domain_count, meta_count, description)
    if cache_key is not None:
        _BUILTIN_LEAF_SUMMARY_CACHE[cache_key] = summary
    return summary


def _slugify_name(raw: str) -> str:
    cleaned = _SLUG_CLEAN_RE.sub("-", raw.strip().lower()).strip("-_")
    return cleaned

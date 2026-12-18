# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Isolated staging directory and conflict-safe atomic commit for Watchdog file edits.

Instead of mutating `<target_session>` directly during an unverified audit and maintaining a
post-hoc rollback engine, `AuditorAgent` edits files inside `<sidecar>/runtime/workflow/staging/review-<N>/`
pre-seeded with `<target_session>/shared/` and `<target_session>/knowledge_base/`. Blind `Checker`
inspects the staged diff against the untouched live target session; only after `Checker` approves
does `apply_staged_changes` atomically commit non-conflicting files onto `<target_session>`.
"""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

from forersi.config import WorkflowConfig
from forersi.utils.paths import remove_directory_tree, replace_path
from forersi.workflow_runtimes.knowledge_base import (
    IGNORED_KNOWLEDGE_ASSET_NAMES,
    KNOWLEDGE_BASE_DIR_NAME,
)

__all__ = [
    "ALLOWED_STAGED_SUBTREES",
    "STAGING_DIR_NAME",
    "ApplyStagedResult",
    "StagedDiffSummary",
    "WatchdogStagingArea",
    "apply_staged_changes",
    "clear_watchdog_staging",
    "collect_staged_changes",
    "prepare_watchdog_staging",
    "resolve_watchdog_path",
    "staging_base_directory",
]

STAGING_DIR_NAME = "staging"
ALLOWED_STAGED_SUBTREES: tuple[str, ...] = (KNOWLEDGE_BASE_DIR_NAME, "shared")
EXCLUDED_SHARED_SUBDIRS: frozenset[str] = frozenset({"messages", "workgroups"})
EXCLUDED_SHARED_FILES: frozenset[str] = frozenset({".operator-intent-revision.json"})


@dataclass(frozen=True, slots=True)
class WatchdogStagingArea:
    """Isolated pre-seeded copy of `<target_session>/{shared,knowledge_base}` for one review."""

    staging_root: Path
    target_session_dir: Path
    review_number: int
    shared_dir: Path
    knowledge_base_dir: Path
    base_digests: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class StagedDiffSummary:
    """Relative POSIX paths added, modified, or deleted inside a `WatchdogStagingArea`."""

    added: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    deleted: tuple[str, ...] = ()

    @property
    def has_changes(self) -> bool:
        """Return `True` when at least one staged file was added, modified, or deleted."""
        return bool(self.added or self.modified or self.deleted)

    @property
    def all_relative_paths(self) -> tuple[str, ...]:
        """Return all changed relative POSIX paths in deterministic sorted order."""
        return tuple(sorted((*self.added, *self.modified, *self.deleted)))

    @property
    def touches_knowledge_base(self) -> bool:
        """Return `True` when any staged change belongs to `knowledge_base/`."""
        prefix = f"{KNOWLEDGE_BASE_DIR_NAME}/"
        return any(path.startswith(prefix) for path in self.all_relative_paths)


@dataclass(frozen=True, slots=True)
class ApplyStagedResult:
    """Outcome of committing verified staged changes onto `<target_session>`."""

    applied: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()


def staging_base_directory(sidecar_session_dir: Path) -> Path:
    """Return `<sidecar_session>/runtime/workflow/staging`."""
    return (
        sidecar_session_dir.expanduser().resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / STAGING_DIR_NAME
    )


def clear_watchdog_staging(
    sidecar_session_dir: Path,
    *,
    review_number: int | None = None,
) -> None:
    """Remove `<sidecar>/runtime/workflow/staging/review-<N>` (or the entire staging root)."""
    base = staging_base_directory(sidecar_session_dir)
    target = base / f"review-{review_number}" if review_number is not None else base
    remove_directory_tree(target, ignore_errors=True)


def prepare_watchdog_staging(
    sidecar_session_dir: Path,
    target_session_dir: Path,
    *,
    review_number: int,
) -> WatchdogStagingArea:
    """Create a fresh staging area seeded from `<target_session>/{shared,knowledge_base}`."""
    resolved_target = target_session_dir.expanduser().resolve()
    staging_root = (
        staging_base_directory(sidecar_session_dir) / f"review-{review_number}"
    ).resolve()
    remove_directory_tree(staging_root, ignore_errors=True)

    staged_shared = staging_root / "shared"
    staged_kb = staging_root / KNOWLEDGE_BASE_DIR_NAME
    staged_shared.mkdir(mode=0o700, parents=True, exist_ok=True)
    staged_kb.mkdir(mode=0o700, parents=True, exist_ok=True)

    base_digests: dict[str, str] = {}
    for subtree_name in ALLOWED_STAGED_SUBTREES:
        source_root = resolved_target / subtree_name
        if not source_root.is_dir():
            continue
        for source_file in sorted(source_root.rglob("*")):
            if source_file.is_symlink() or not source_file.is_file():
                continue
            rel_posix = source_file.relative_to(resolved_target).as_posix()
            if is_excluded_staged_relative_path(rel_posix):
                continue
            digest = compute_file_sha256(source_file)
            if digest is None:
                continue
            dest_file = staging_root / rel_posix
            dest_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            shutil.copy2(source_file, dest_file)
            base_digests[rel_posix] = digest

    return WatchdogStagingArea(
        staging_root=staging_root,
        target_session_dir=resolved_target,
        review_number=review_number,
        shared_dir=staged_shared,
        knowledge_base_dir=staged_kb,
        base_digests=base_digests,
    )


def collect_staged_changes(staging: WatchdogStagingArea) -> StagedDiffSummary:
    """Diff `<staging_root>/{shared,knowledge_base}` against `staging.base_digests`."""
    current_digests: dict[str, str] = {}
    for subtree_name in ALLOWED_STAGED_SUBTREES:
        staged_subtree = staging.staging_root / subtree_name
        if not staged_subtree.is_dir():
            continue
        for staged_file in sorted(staged_subtree.rglob("*")):
            if staged_file.is_symlink() or not staged_file.is_file():
                continue
            rel_posix = staged_file.relative_to(staging.staging_root).as_posix()
            if is_excluded_staged_relative_path(rel_posix):
                continue
            digest = compute_file_sha256(staged_file)
            if digest is not None:
                current_digests[rel_posix] = digest

    added = tuple(sorted(rel for rel in current_digests if rel not in staging.base_digests))
    modified = tuple(
        sorted(
            rel
            for rel, digest in current_digests.items()
            if rel in staging.base_digests and staging.base_digests[rel] != digest
        )
    )
    deleted = tuple(sorted(rel for rel in staging.base_digests if rel not in current_digests))
    return StagedDiffSummary(added=added, modified=modified, deleted=deleted)


def apply_staged_changes(
    staging: WatchdogStagingArea,
    diff: StagedDiffSummary,
) -> ApplyStagedResult:
    """Atomically commit verified staged changes to `<target_session>`, skipping concurrent conflicts.

    All `knowledge_base/` changes are conflict-checked together as one unit so a concurrent write
    can never leave `index.md` out of sync with articles on disk.
    """
    if not diff.has_changes:
        return ApplyStagedResult()

    resolved_target = staging.target_session_dir.resolve()
    kb_prefix = f"{KNOWLEDGE_BASE_DIR_NAME}/"
    kb_added = [rel for rel in diff.added if rel.startswith(kb_prefix)]
    kb_modified = [rel for rel in diff.modified if rel.startswith(kb_prefix)]
    kb_deleted = [rel for rel in diff.deleted if rel.startswith(kb_prefix)]
    shared_added = [rel for rel in diff.added if not rel.startswith(kb_prefix)]
    shared_modified = [rel for rel in diff.modified if not rel.startswith(kb_prefix)]
    shared_deleted = [rel for rel in diff.deleted if not rel.startswith(kb_prefix)]

    applied: list[str] = []
    conflicts: list[str] = []

    # Check the entire `knowledge_base/` batch before touching disk so it commits all-or-nothing.
    kb_conflicts = [
        rel
        for rel, kind in (
            *((r, "added") for r in kb_added),
            *((r, "modified") for r in kb_modified),
            *((r, "deleted") for r in kb_deleted),
        )
        if has_live_conflict(staging, resolved_target, rel, kind=kind)
    ]
    if kb_conflicts:
        conflicts.extend(sorted((*kb_added, *kb_modified, *kb_deleted)))
    else:
        for rel in (*kb_added, *kb_modified):
            if copy_staged_file_atomically(staging.staging_root, resolved_target, rel):
                applied.append(rel)
            else:
                conflicts.append(rel)
        for rel in kb_deleted:
            if remove_live_file_and_empty_parents(resolved_target, rel):
                applied.append(rel)
            else:
                conflicts.append(rel)

    for rel, kind in (
        *((r, "added") for r in shared_added),
        *((r, "modified") for r in shared_modified),
        *((r, "deleted") for r in shared_deleted),
    ):
        if has_live_conflict(staging, resolved_target, rel, kind=kind):
            conflicts.append(rel)
            continue
        if kind == "deleted":
            if remove_live_file_and_empty_parents(resolved_target, rel):
                applied.append(rel)
            else:
                conflicts.append(rel)
        elif copy_staged_file_atomically(staging.staging_root, resolved_target, rel):
            applied.append(rel)
        else:
            conflicts.append(rel)

    return ApplyStagedResult(
        applied=tuple(sorted(applied)),
        conflicts=tuple(sorted(set(conflicts))),
    )


def resolve_watchdog_path(
    raw_path: str,
    *,
    target_dir: Path | None = None,
    preferred_roots: Sequence[Path] = (),
) -> Path:
    """Resolve an absolute, root-relative, or cwd-relative Watchdog inspection path."""
    candidate = Path(raw_path.strip()).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()

    ordered_roots: list[Path] = []
    for root in preferred_roots:
        resolved_root = root.expanduser().resolve()
        if resolved_root not in ordered_roots:
            ordered_roots.append(resolved_root)
    if target_dir is not None:
        resolved_target = target_dir.expanduser().resolve()
        if resolved_target not in ordered_roots:
            ordered_roots.append(resolved_target)

    root_candidates = [(root / candidate).resolve() for root in ordered_roots]
    cwd_candidate = candidate.resolve()
    for resolved in (*root_candidates, cwd_candidate):
        if resolved.exists():
            return resolved
    return root_candidates[0] if root_candidates else cwd_candidate


def is_excluded_staged_relative_path(rel_posix: str) -> bool:
    """Return `True` for message logs, workgroup notes, lock metadata, or bytecode artifacts."""
    parts = Path(rel_posix).parts
    if len(parts) < 2 or parts[0] not in ALLOWED_STAGED_SUBTREES:
        return True
    if parts[0] == "shared":
        if parts[1] in EXCLUDED_SHARED_SUBDIRS:
            return True
        if len(parts) == 2 and parts[1] in EXCLUDED_SHARED_FILES:
            return True
    return any(part in IGNORED_KNOWLEDGE_ASSET_NAMES for part in parts) or parts[-1].endswith(
        ".pyc"
    )


def has_live_conflict(
    staging: WatchdogStagingArea,
    resolved_target: Path,
    rel_posix: str,
    *,
    kind: str,
) -> bool:
    """Return `True` if `<target_session>/<rel_posix>` changed concurrently since staging prep."""
    if is_excluded_staged_relative_path(rel_posix):
        return True
    live_path = safe_target_child(resolved_target, rel_posix)
    if live_path is None:
        return True
    if kind == "added":
        return live_path.exists() or live_path.is_symlink()
    expected_digest = staging.base_digests.get(rel_posix)
    if expected_digest is None:
        return True
    if kind == "deleted":
        if not live_path.exists() and not live_path.is_symlink():
            return False
        return live_path.is_symlink() or compute_file_sha256(live_path) != expected_digest
    if live_path.is_symlink() or not live_path.is_file():
        return True
    return compute_file_sha256(live_path) != expected_digest


def copy_staged_file_atomically(
    staging_root: Path,
    resolved_target: Path,
    rel_posix: str,
) -> bool:
    """Atomically replace `<resolved_target>/<rel_posix>` from `<staging_root>/<rel_posix>`."""
    source_path = safe_target_child(staging_root.resolve(), rel_posix)
    dest_path = safe_target_child(resolved_target, rel_posix)
    if source_path is None or dest_path is None or not source_path.is_file():
        return False
    dest_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with NamedTemporaryFile(mode="wb", dir=dest_path.parent, delete=False) as handle:
            temp_path = Path(handle.name)
        shutil.copy2(source_path, temp_path)
        replace_path(temp_path, dest_path)
        return True
    except OSError:
        return False
    finally:
        if temp_path is not None:
            with suppress(OSError):
                temp_path.unlink(missing_ok=True)


def remove_live_file_and_empty_parents(resolved_target: Path, rel_posix: str) -> bool:
    """Delete `<resolved_target>/<rel_posix>` and prune empty intermediate directories."""
    dest_path = safe_target_child(resolved_target, rel_posix)
    if dest_path is None:
        return False
    top_subtree = resolved_target / Path(rel_posix).parts[0]
    try:
        if dest_path.is_file() or dest_path.is_symlink():
            dest_path.unlink(missing_ok=True)
        parent = dest_path.parent
        while parent != top_subtree and parent.is_relative_to(top_subtree):
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent
        return True
    except OSError:
        return False


def safe_target_child(root: Path, rel_posix: str) -> Path | None:
    """Resolve `root / rel_posix` and ensure it stays strictly inside `root`."""
    resolved_root = root.resolve()
    candidate = (resolved_root / rel_posix).resolve()
    if not candidate.is_relative_to(resolved_root) or candidate == resolved_root:
        return None
    return candidate


def compute_file_sha256(file_path: Path) -> str | None:
    """Compute SHA-256 hex digest of a regular file without buffering it all in memory."""
    try:
        with file_path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()
    except OSError:
        return None

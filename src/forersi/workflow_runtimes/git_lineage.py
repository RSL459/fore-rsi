# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Git-native exploration node snapshots, portable bundles, and session ref lifecycle.

Single-owner module for immutable session-scoped Git snapshot refs
(`refs/forersi/sessions/<namespace>/node-<id>`), portable bundles under
`<session>/runtime/git_lineage/`, incremental fingerprint-cached snapshotting,
read-only snapshot materialization (preserving `verified_workspace_fingerprint`
parity via `Forersi-Base-Head`), namespace rotation for isolated relocated copies,
and external ref cleanup on session deletion.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import subprocess
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from loguru import logger

from forersi.config import WorkflowConfig
from forersi.utils.paths import (
    remove_directory_tree,
    replace_path,
    write_private_bytes,
    write_private_text,
)
from forersi.workflow_runtimes.types import BASELINE_ID
from forersi.workflow_runtimes.workspace_provisioning import (
    acquire_git_worktree_lock,
    clean_git_subprocess_env,
    compute_workspace_fingerprint,
    has_nested_git_marker,
    init_standalone_git_from_fetch,
    inside_directory,
    is_git_working_tree_dirty,
    is_ignored_fingerprint_rel_path,
    is_populated_checkout_directory,
    prune_git_common_dir,
    resolve_git_common_dir,
    resolve_git_head,
    run_git,
    safe_checkout_entry,
    same_directory,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool

__all__ = [
    "NodeSnapshotRef",
    "acquire_session_lineage_lock",
    "cleanup_deleted_session_git_refs",
    "clone_git_workspace_from_bundle",
    "collect_existing_checkouts",
    "commit_workspace_snapshot_ref",
    "compute_refs_digest",
    "ensure_session_snapshot_namespace",
    "extract_namespace_from_snapshot_ref",
    "fetch_git_snapshot_bundle_refs",
    "hydrate_relocated_git_lineage_refs",
    "iter_lineage_ancestor_ids",
    "iter_pool_git_repositories",
    "iter_session_lineage_bundles",
    "list_git_node_snapshot_refs",
    "load_snapshot_cache",
    "materialize_snapshot_ref_readonly",
    "node_snapshot_ref_name",
    "provision_workspace_from_git_ref",
    "read_session_snapshot_namespace",
    "resolve_git_ref_commit",
    "resolve_node_snapshot_ref",
    "restore_snapshot_base_head",
    "rotate_isolated_session_lineage_namespace",
    "save_snapshot_cache",
    "snapshot_git_lineage_nodes",
    "snapshot_portable_git_lineage",
    "standalone_repo_holds_surviving_refs",
    "sync_external_lineage_bundles",
]

GIT_LINEAGE_DIR_NAME = "git_lineage"
SESSION_NAMESPACE_FILENAME = "session-id"
LINEAGE_BUNDLE_FILENAME = "lineage.bundle"
SNAPSHOT_CACHE_FILENAME = "snapshot-cache.json"
LINEAGE_LOCK_FILENAME = "lineage.lock"

SESSION_SNAPSHOT_REF_PREFIX = "refs/forersi/sessions/"
SNAPSHOT_BASE_HEAD_TRAILER = "Forersi-Base-Head"
SAFE_NODE_REF_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

MAX_SNAPSHOT_UNTRACKED_FILE_BYTES = 32 * 1024 * 1024
MAX_SNAPSHOT_UNTRACKED_TOTAL_BYTES = 128 * 1024 * 1024
LINEAGE_LOCK_TIMEOUT_SECONDS = 180.0
SNAPSHOT_CACHE_VERSION = 1

SESSION_LINEAGE_LOCK_GUARD = threading.Lock()
SESSION_LINEAGE_THREAD_LOCKS: dict[str, threading.RLock] = {}
HELD_SESSION_LINEAGE_LOCKS = threading.local()


@dataclass(frozen=True, slots=True)
class NodeSnapshotRef:
    """Resolved immutable session-scoped Git snapshot ref in a live repo or portable bundle."""

    common_dir: Path | None
    ref_name: str
    commit_sha: str
    repo_checkout: Path | None
    bundle_path: Path | None = None


@dataclass(frozen=True, slots=True)
class SnapshotWorktreeInspection:
    """Validated working-tree paths eligible for lossless Git snapshot staging."""

    extra_paths: tuple[str, ...]
    rejection_reason: str | None = None


# ------------------------------------------------------------------
# Primary Git snapshot commit, materialization, and resolution APIs
# ------------------------------------------------------------------


def commit_workspace_snapshot_ref(
    workspace: Path,
    *,
    ref_name: str,
    parent_ref: str | None = None,
    message: str,
    max_untracked_file_bytes: int = MAX_SNAPSHOT_UNTRACKED_FILE_BYTES,
    max_untracked_total_bytes: int = MAX_SNAPSHOT_UNTRACKED_TOTAL_BYTES,
) -> str | None:
    """Snapshot `workspace`'s working tree onto `ref_name` without mutating `HEAD` or `.git/index`.

    Refuses checkouts containing nested `.git` directories / submodules, absolute or escaping
    symlinks, `AD` / force-staged `.gitignore`-matched entries, or untracked/staged files
    exceeding the configured byte caps. Embeds `Forersi-Base-Head: <head_rev>` in the commit
    message so materialized checkouts restore exact `verified_workspace_fingerprint` parity.
    """
    cleaned_ref = ref_name.strip()
    if (
        not cleaned_ref.startswith("refs/")
        or ".." in cleaned_ref
        or any(ch.isspace() for ch in cleaned_ref)
        or cleaned_ref.endswith(("/", ".", ".lock"))
    ):
        return None
    if workspace.is_symlink() or not workspace.is_dir():
        return None
    resolved = workspace.resolve()
    if not (resolved / ".git").exists():
        return None
    if has_nested_git_marker(resolved):
        logger.warning(
            "Skipping Git snapshot for {}: checkout contains nested `.git` repository or submodule.",
            resolved,
        )
        return None
    common_dir = resolve_git_common_dir(resolved)
    if common_dir is None:
        return None

    head_rev = resolve_git_head(resolved)
    base_env = clean_git_subprocess_env()
    inspection = inspect_snapshot_working_tree(
        resolved,
        has_head=head_rev is not None,
        base_env=base_env,
        max_untracked_file_bytes=max_untracked_file_bytes,
        max_untracked_total_bytes=max_untracked_total_bytes,
    )
    if inspection.rejection_reason is not None:
        logger.warning("Skipping Git snapshot for {}: {}", resolved, inspection.rejection_reason)
        return None

    with acquire_git_worktree_lock(common_dir):
        resolved_parent = resolve_git_ref_commit(common_dir, parent_ref) if parent_ref else None
        if resolved_parent is None and head_rev is not None:
            resolved_parent = head_rev

        commit_parents: list[str] = [resolved_parent] if resolved_parent is not None else []
        if (
            head_rev is not None
            and head_rev not in commit_parents
            and (
                resolved_parent is None
                or not is_git_commit_ancestor_of(common_dir, head_rev, resolved_parent)
            )
        ):
            commit_parents.append(head_rev)

        try:
            tree_sha = (
                git_commit_tree_sha(common_dir, head_rev, base_env=base_env)
                if head_rev is not None and not is_git_working_tree_dirty(resolved)
                else None
            )
            if tree_sha is None:
                tree_sha = write_temp_index_tree(
                    resolved,
                    head_rev=head_rev,
                    extra_paths=inspection.extra_paths,
                    base_env=base_env,
                )
            if not tree_sha:
                return None

            existing_sha = resolve_git_ref_commit(common_dir, cleaned_ref)
            if (
                existing_sha is not None
                and parent_ref is None
                and head_rev is not None
                and existing_sha == head_rev
                and git_commit_tree_sha(common_dir, existing_sha, base_env=base_env) == tree_sha
            ):
                return existing_sha
            if existing_sha is not None and git_commit_matches_snapshot(
                common_dir,
                existing_sha,
                tree_sha=tree_sha,
                expected_parents=commit_parents,
                expected_base_head=head_rev,
                base_env=base_env,
            ):
                return existing_sha

            if (
                parent_ref is None
                and head_rev is not None
                and git_commit_tree_sha(common_dir, head_rev, base_env=base_env) == tree_sha
            ):
                commit_sha = head_rev
            else:
                commit_env = {
                    **base_env,
                    "GIT_AUTHOR_NAME": "ForeRSI",
                    "GIT_AUTHOR_EMAIL": "forersi@local",
                    "GIT_COMMITTER_NAME": "ForeRSI",
                    "GIT_COMMITTER_EMAIL": "forersi@local",
                }
                commit_args = ["commit-tree", tree_sha]
                for parent_sha in commit_parents:
                    commit_args.extend(["-p", parent_sha])
                commit_proc = run_git(
                    common_dir,
                    commit_args,
                    input_text=format_snapshot_commit_message(message, base_head=head_rev),
                    env=commit_env,
                    timeout=30,
                    check=True,
                )
                commit_sha = commit_proc.stdout.strip()
                if not commit_sha:
                    return None

            run_git(
                common_dir,
                ["update-ref", cleaned_ref, commit_sha],
                env=base_env,
                timeout=15,
                check=True,
            )
            return commit_sha
        except (OSError, subprocess.SubprocessError):
            return None


def provision_workspace_from_git_ref(
    common_dir: Path,
    commit_or_ref: str,
    dest_workspace: Path,
    *,
    overwrite_non_empty: bool = False,
) -> bool:
    """Materialize a detached linked Git worktree at `dest_workspace` from `commit_or_ref` with fingerprint parity."""
    if dest_workspace.is_symlink() or common_dir.is_symlink() or not common_dir.is_dir():
        return False
    resolved_common = common_dir.resolve()
    dest = dest_workspace.resolve()
    if (
        dest == resolved_common
        or dest.is_relative_to(resolved_common)
        or resolved_common.is_relative_to(dest)
    ):
        return False
    if dest.exists() and (not dest.is_dir() or (not overwrite_non_empty and any(dest.iterdir()))):
        return False

    commit_sha = resolve_git_ref_commit(resolved_common, commit_or_ref)
    if commit_sha is None:
        return False

    try:
        with acquire_git_worktree_lock(resolved_common):
            if dest.exists():
                remove_directory_tree(dest, ignore_errors=True)
            dest.parent.mkdir(parents=True, exist_ok=True)
            run_git(resolved_common, ["worktree", "prune"], timeout=15)
            run_git(
                resolved_common,
                ["worktree", "add", "--detach", str(dest), commit_sha],
                timeout=60,
                check=True,
            )
        restore_snapshot_base_head(dest, commit_sha)
        return True
    except (OSError, subprocess.SubprocessError):
        remove_directory_tree(dest, ignore_errors=True)
        prune_git_common_dir(resolved_common)
        return False


def materialize_snapshot_ref_readonly(
    snapshot: NodeSnapshotRef,
    dest_workspace: Path,
    *,
    overwrite_non_empty: bool = False,
) -> bool:
    """Materialize `snapshot` as a standalone Git checkout at `dest_workspace` without mutating the source repo."""
    if snapshot.bundle_path is not None:
        return clone_git_workspace_from_bundle(
            snapshot.bundle_path,
            snapshot.commit_sha,
            dest_workspace,
            overwrite_non_empty=overwrite_non_empty,
        )
    if (
        snapshot.common_dir is None
        or snapshot.common_dir.is_symlink()
        or not snapshot.common_dir.is_dir()
        or dest_workspace.is_symlink()
    ):
        return False
    resolved_common = snapshot.common_dir.resolve()
    dest = dest_workspace.resolve()
    if (
        dest == resolved_common
        or dest.is_relative_to(resolved_common)
        or resolved_common.is_relative_to(dest)
    ):
        return False
    resolved_sha = init_standalone_git_from_fetch(
        dest,
        resolved_common,
        snapshot.ref_name,
        target_ref=snapshot.commit_sha,
        fallback_fetch_head=True,
        overwrite_non_empty=overwrite_non_empty,
    )
    if resolved_sha is None:
        return False
    try:
        restore_snapshot_base_head(dest, resolved_sha)
        return True
    except (OSError, subprocess.SubprocessError):
        remove_directory_tree(dest, ignore_errors=True)
        return False


def clone_git_workspace_from_bundle(
    bundle_path: Path,
    commit_or_ref: str,
    dest_workspace: Path,
    *,
    overwrite_non_empty: bool = False,
) -> bool:
    """Materialize a standalone detached checkout at `dest_workspace` directly from `bundle_path`."""
    if bundle_path.is_symlink() or not bundle_path.is_file() or dest_workspace.is_symlink():
        return False
    resolved_bundle = bundle_path.resolve()
    dest = dest_workspace.resolve()
    if dest == resolved_bundle or resolved_bundle.is_relative_to(dest):
        return False
    resolved_sha = init_standalone_git_from_fetch(
        dest,
        resolved_bundle,
        f"+{SESSION_SNAPSHOT_REF_PREFIX}*:{SESSION_SNAPSHOT_REF_PREFIX}*",
        target_ref=commit_or_ref,
        overwrite_non_empty=overwrite_non_empty,
    )
    if resolved_sha is None:
        return False
    try:
        restore_snapshot_base_head(dest, resolved_sha)
        return True
    except (OSError, subprocess.SubprocessError):
        remove_directory_tree(dest, ignore_errors=True)
        return False


def resolve_node_snapshot_ref(
    pool: ExplorationPool,
    item_id: str,
    *,
    exclude_workspace: Path | None = None,
) -> NodeSnapshotRef | None:
    """Resolve `item_id`'s session-scoped Git snapshot ref from live repos or portable bundles."""
    clean_id = item_id.strip().lstrip("#").strip()
    if not clean_id:
        return None
    try:
        item = pool.get(clean_id)
    except (FileNotFoundError, KeyError):
        return None
    patch_file = pool.item_directory(clean_id, item.name) / "workspace.patch"
    has_patch = patch_file.is_file() and not patch_file.is_symlink()
    if not item.code_workspace_path and not has_patch:
        return None
    patch_snapshot_ref = read_patch_snapshot_ref(patch_file) if has_patch else None

    session_ns = read_session_snapshot_namespace(pool, fallback_item_id=clean_id)
    candidate_refs: list[str] = []
    if session_ns is not None:
        with suppress(ValueError):
            candidate_refs.append(node_snapshot_ref_name(clean_id, namespace=session_ns))
    if (
        patch_snapshot_ref
        and patch_snapshot_ref.startswith(SESSION_SNAPSHOT_REF_PREFIX)
        and patch_snapshot_ref not in candidate_refs
    ):
        candidate_refs.append(patch_snapshot_ref)

    repos = iter_pool_git_repositories(
        pool,
        preferred_item_id=clean_id,
        exclude_workspace=exclude_workspace,
    )
    if candidate_refs:
        for common_dir, repo_checkout in repos:
            for ref_name in candidate_refs:
                commit_sha = resolve_git_ref_commit(common_dir, ref_name)
                if commit_sha is not None:
                    return NodeSnapshotRef(
                        common_dir=common_dir,
                        ref_name=ref_name,
                        commit_sha=commit_sha,
                        repo_checkout=repo_checkout,
                        bundle_path=None,
                    )

    for bundle_path in iter_session_lineage_bundles(pool.workspace):
        bundle_refs = list_git_bundle_node_refs(bundle_path, namespace=session_ns)
        bundle_hit = bundle_refs.get(clean_id)
        if bundle_hit is not None:
            ref_name, commit_sha = bundle_hit
            first_common, first_checkout = repos[0] if repos else (None, None)
            return NodeSnapshotRef(
                common_dir=first_common,
                ref_name=ref_name,
                commit_sha=commit_sha,
                repo_checkout=first_checkout,
                bundle_path=bundle_path.resolve(),
            )
    return None


def snapshot_git_lineage_nodes(
    session_root: Path,
    items: Sequence[ExplorationItem],
    *,
    items_by_id: Mapping[str, ExplorationItem],
    existing_checkout_by_id: Mapping[str, Path],
    durable_git_common_by_id: Mapping[str, Path],
    existing_refs_by_common: Mapping[Path, dict[str, str]],
    session_namespace: str,
    cache: dict[str, Any],
) -> tuple[dict[str, tuple[Path, str, str, str | None, str | None]], bool]:
    """Incrementally snapshot settled Git nodes using `snapshot-cache.json` to skip unchanged trees."""
    known_refs_by_common: dict[Path, dict[str, str]] = {
        common_dir: dict(ref_map) for common_dir, ref_map in existing_refs_by_common.items()
    }
    committed: dict[str, tuple[Path, str, str, str | None, str | None]] = {}
    cached_nodes: dict[str, Any] = cache.setdefault("nodes", {})
    skipped_nodes: dict[str, Any] = cache.setdefault("skipped_nodes", {})
    cache_dirty = cache.get("namespace") != session_namespace
    if cache_dirty:
        cache["namespace"] = session_namespace

    for item in sort_items_topologically(items, items_by_id):
        item_id = item.exploration_id
        if (
            item_id is None
            or item.cleanup_pending
            or item.status not in ("mature", "retired", "rejected")
            or item_id not in durable_git_common_by_id
            or item_id not in existing_checkout_by_id
        ):
            continue
        common_dir = durable_git_common_by_id[item_id]
        checkout = existing_checkout_by_id[item_id]
        try:
            ref_name = node_snapshot_ref_name(item_id, namespace=session_namespace)
        except ValueError:
            continue

        refs_map = known_refs_by_common.setdefault(common_dir, {})
        parent_ref_name, parent_id_used, parent_sha = resolve_parent_snapshot_for_item(
            item,
            items_by_id=items_by_id,
            refs_map=refs_map,
            session_namespace=session_namespace,
        )
        existing_ref_sha = refs_map.get(item_id)
        current_fp = compute_workspace_fingerprint(checkout)
        cached_entry = cached_nodes.get(item_id)
        if (
            current_fp is not None
            and isinstance(cached_entry, dict)
            and existing_ref_sha is not None
            and cached_entry.get("fingerprint") == current_fp
            and cached_entry.get("common_dir") == str(common_dir)
            and cached_entry.get("parent_sha") == parent_sha
            and cached_entry.get("commit_sha") == existing_ref_sha
            and cached_entry.get("ref_name") == ref_name
        ):
            committed[item_id] = (
                common_dir,
                ref_name,
                existing_ref_sha,
                parent_ref_name,
                parent_id_used,
            )
            continue

        nested_git = has_nested_git_marker(checkout)
        skipped_entry = skipped_nodes.get(item_id)
        if (
            existing_ref_sha is None
            and current_fp is not None
            and isinstance(skipped_entry, dict)
            and skipped_entry.get("fingerprint") == current_fp
            and skipped_entry.get("common_dir") == str(common_dir)
            and skipped_entry.get("has_nested_git") == nested_git
        ):
            continue

        snapshot_sha = commit_workspace_snapshot_ref(
            checkout,
            ref_name=ref_name,
            parent_ref=parent_ref_name,
            message=f"ForeRSI node #{item_id}: {item.name}",
        )
        if snapshot_sha is not None:
            refs_map[item_id] = snapshot_sha
            committed[item_id] = (
                common_dir,
                ref_name,
                snapshot_sha,
                parent_ref_name,
                parent_id_used,
            )
            if item_id in skipped_nodes:
                skipped_nodes.pop(item_id, None)
                cache_dirty = True
            if current_fp is not None:
                cached_nodes[item_id] = {
                    "fingerprint": current_fp,
                    "parent_sha": parent_sha,
                    "common_dir": str(common_dir),
                    "ref_name": ref_name,
                    "commit_sha": snapshot_sha,
                }
                cache_dirty = True
        elif current_fp is not None:
            skipped_nodes[item_id] = {
                "fingerprint": current_fp,
                "common_dir": str(common_dir),
                "has_nested_git": nested_git,
            }
            cache_dirty = True

    external_recorded = set(cache.get("external_common_dirs", ()))
    for common_dir in dict.fromkeys(durable_git_common_by_id.values()):
        if not inside_directory(common_dir, session_root):
            common_str = str(common_dir.resolve())
            if common_str not in external_recorded:
                external_recorded.add(common_str)
                cache["external_common_dirs"] = sorted(external_recorded)
                cache_dirty = True
    return committed, cache_dirty


def sync_external_lineage_bundles(
    session_root: Path,
    *,
    external_common_dirs: Collection[Path],
    session_namespace: str,
    cache: dict[str, Any],
) -> tuple[set[Path], bool]:
    """Export portable `.bundle` files for external repos only when snapshot SHAs changed.

    Persists `primary_common_dir` in `snapshot-cache.json` once `lineage.bundle` is assigned so
    adding an alphabetically earlier external repository never flips bundle filenames across repos.
    """
    resolved_externals = sorted(
        {path.resolve() for path in external_common_dirs if path.is_dir()},
        key=str,
    )
    if not resolved_externals:
        return set(), False

    bundles_meta: dict[str, Any] = cache.setdefault("bundles", {})
    failed_meta: dict[str, Any] = cache.setdefault("failed_bundles", {})
    cache_dirty = False
    raw_primary = cache.get("primary_common_dir")
    if isinstance(raw_primary, str) and raw_primary.strip():
        primary_common = Path(raw_primary).resolve()
    else:
        primary_common = resolved_externals[0]
        cache["primary_common_dir"] = str(primary_common)
        cache_dirty = True

    failed_dirs: set[Path] = set()
    for common_dir in resolved_externals:
        common_key = str(common_dir)
        bundle_path = session_lineage_bundle_path(
            session_root,
            common_dir=common_dir,
            primary_common_dir=primary_common,
        )
        refs_map = list_git_node_snapshot_refs(common_dir, namespace=session_namespace)
        if bundle_path.is_file() and not bundle_path.is_symlink():
            bundle_refs = list_git_bundle_node_refs(bundle_path, namespace=session_namespace)
            if any(node_id not in refs_map for node_id in bundle_refs):
                if fetch_git_snapshot_bundle_refs(
                    common_dir, bundle_path, namespace=session_namespace
                ):
                    refs_map = list_git_node_snapshot_refs(common_dir, namespace=session_namespace)
                else:
                    failed_dirs.add(common_dir)
                    continue
        if not refs_map:
            continue
        refs_digest = compute_refs_digest(refs_map)
        saved_entry = bundles_meta.get(common_key)
        if (
            bundle_path.is_file()
            and not bundle_path.is_symlink()
            and isinstance(saved_entry, dict)
            and saved_entry.get("refs_digest") == refs_digest
            and saved_entry.get("bundle_path") == str(bundle_path)
        ):
            if common_key in failed_meta:
                failed_meta.pop(common_key, None)
                cache_dirty = True
            continue

        if failed_meta.get(common_key) == refs_digest:
            failed_dirs.add(common_dir)
            continue

        if export_git_snapshot_bundle(common_dir, bundle_path, namespace=session_namespace):
            bundles_meta[common_key] = {
                "refs_digest": refs_digest,
                "bundle_path": str(bundle_path),
            }
            failed_meta.pop(common_key, None)
            cache_dirty = True
        else:
            failed_meta[common_key] = refs_digest
            failed_dirs.add(common_dir)
            cache_dirty = True
    return failed_dirs, cache_dirty


def snapshot_portable_git_lineage(session_root: Path) -> None:
    """Refresh Git snapshot refs and `<session>/runtime/git_lineage/lineage.bundle` for portability."""
    resolved_session = session_root.resolve()
    database_path = resolved_session / "explorations" / "lineage.sqlite3"
    if not database_path.is_file():
        return

    from forersi.workflow_runtimes.exploration_pool import ExplorationPool

    with (
        acquire_session_lineage_lock(resolved_session),
        suppress(OSError, sqlite3.Error, ValueError),
    ):
        pool = ExplorationPool(resolved_session, read_only=True)
        items = pool.list()
        if not items:
            return
        existing_checkout_by_id, git_common_by_id = collect_existing_checkouts(items)
        if not any(item_id != BASELINE_ID for item_id in git_common_by_id):
            return
        items_by_id = {
            item.exploration_id: item for item in items if item.exploration_id is not None
        }
        session_ns = ensure_session_snapshot_namespace(pool)
        existing_refs_by_common = {
            common_dir: list_git_node_snapshot_refs(common_dir, namespace=session_ns)
            for common_dir in dict.fromkeys(git_common_by_id.values())
        }
        cache = load_snapshot_cache(resolved_session)
        _, snap_dirty = snapshot_git_lineage_nodes(
            resolved_session,
            items,
            items_by_id=items_by_id,
            existing_checkout_by_id=existing_checkout_by_id,
            durable_git_common_by_id=git_common_by_id,
            existing_refs_by_common=existing_refs_by_common,
            session_namespace=session_ns,
            cache=cache,
        )
        bundle_commons = {
            common_dir
            for common_dir in git_common_by_id.values()
            if not inside_directory(common_dir, resolved_session)
        }
        if not bundle_commons and session_lineage_bundle_path(resolved_session).is_file():
            local_commons = [
                common_dir.resolve()
                for common_dir in dict.fromkeys(git_common_by_id.values())
                if inside_directory(common_dir, resolved_session)
            ]
            if local_commons:
                primary_local = local_commons[0]
                if cache.get("primary_common_dir") != str(primary_local):
                    cache["primary_common_dir"] = str(primary_local)
                    snap_dirty = True
                bundle_commons = {primary_local}
        _, bundle_dirty = sync_external_lineage_bundles(
            resolved_session,
            external_common_dirs=bundle_commons,
            session_namespace=session_ns,
            cache=cache,
        )
        if snap_dirty or bundle_dirty:
            save_snapshot_cache(resolved_session, cache)


def hydrate_relocated_git_lineage_refs(
    session_root: Path,
    target_common_dirs: Sequence[Path],
) -> None:
    """Import missing portable bundle refs into the primary standalone repo inside `session_root`."""
    resolved_session = session_root.resolve()
    bundles = iter_session_lineage_bundles(resolved_session)
    if not bundles or not target_common_dirs:
        return
    session_ns = read_session_snapshot_namespace_from_dir(resolved_session)
    if session_ns is None:
        return
    for raw_common in target_common_dirs:
        if not raw_common.is_dir() or raw_common.is_symlink():
            continue
        common_dir = raw_common.resolve()
        if not inside_directory(common_dir, resolved_session):
            continue
        for bundle_path in bundles:
            fetch_git_snapshot_bundle_refs(common_dir, bundle_path, namespace=session_ns)
        return


def rotate_isolated_session_lineage_namespace(
    session_root: Path,
    *,
    local_common_dirs: Sequence[Path] = (),
) -> str | None:
    """Rotate `session_root`'s Git lineage namespace and clear external cache entries on isolation.

    Called by `session_git_repair.repair_relocated_git_workspaces(..., isolate_external_worktrees=True)`
    so forked copies (`outputs/sessA -> outputs/sessB`) never share `<nsA>` or delete `sessA`'s
    external repository refs when `sessB` is later deleted.
    """
    resolved_session = session_root.resolve()
    lineage_dir = session_lineage_directory(resolved_session)
    old_ns = read_session_snapshot_namespace_from_dir(resolved_session)
    bundles = iter_session_lineage_bundles(resolved_session)
    if old_ns is None and not lineage_dir.is_dir() and not bundles:
        return None

    with acquire_session_lineage_lock(resolved_session):
        new_ns = uuid4().hex[:16]
        lineage_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(lineage_dir / SESSION_NAMESPACE_FILENAME, f"{new_ns}\n")

        if old_ns is not None and old_ns != new_ns:
            primary_local: Path | None = None
            for raw_common in local_common_dirs:
                if raw_common.is_dir() and not raw_common.is_symlink():
                    resolved_common = raw_common.resolve()
                    if inside_directory(resolved_common, resolved_session):
                        remap_repo_snapshot_namespace(
                            resolved_common, old_namespace=old_ns, new_namespace=new_ns
                        )
                        if primary_local is None:
                            primary_local = resolved_common

            if bundles:
                rewrite_session_bundles_namespace(
                    resolved_session,
                    bundles=bundles,
                    primary_local_common=primary_local,
                    old_namespace=old_ns,
                    new_namespace=new_ns,
                )
            rewrite_session_patch_namespaces(
                resolved_session, old_namespace=old_ns, new_namespace=new_ns
            )

        save_snapshot_cache(resolved_session, default_snapshot_cache(namespace=new_ns))
        return new_ns


def cleanup_deleted_session_git_refs(
    session_dirs: Sequence[Path],
    *,
    external_common_dirs: Collection[Path],
    cache_root: Path | None = None,
) -> int:
    """Remove session-scoped `refs/forersi/sessions/<ns>/*` from external and cache repos on delete."""
    namespaces: set[str] = set()
    candidate_commons: set[Path] = {
        path.resolve() for path in external_common_dirs if path.is_dir()
    }

    for target_dir in session_dirs:
        if not target_dir.is_dir():
            continue
        if (ns := read_session_snapshot_namespace_from_dir(target_dir)) is not None:
            namespaces.add(ns)
        cache = load_snapshot_cache(target_dir)
        cached_ns = cache.get("namespace")
        if isinstance(cached_ns, str) and cached_ns.strip():
            with suppress(ValueError):
                namespaces.add(validate_snapshot_ref_token(cached_ns, label="namespace"))
        for raw_common in cache.get("external_common_dirs", ()):
            common_path = Path(raw_common)
            if common_path.is_dir():
                candidate_commons.add(common_path.resolve())
        for node_entry in cache.get("nodes", {}).values():
            if isinstance(node_entry, dict) and isinstance(node_entry.get("common_dir"), str):
                common_path = Path(node_entry["common_dir"])
                if common_path.is_dir():
                    candidate_commons.add(common_path.resolve())

    if cache_root is not None:
        repos_root = cache_root / "repos"
        if repos_root.is_dir():
            with suppress(OSError):
                for repo_dir in repos_root.iterdir():
                    if not repo_dir.is_dir() or repo_dir.is_symlink():
                        continue
                    common = resolve_git_common_dir(repo_dir)
                    if common is not None and common.is_dir():
                        candidate_commons.add(common.resolve())

    if not namespaces or not candidate_commons:
        return 0

    resolved_session_roots = [path.resolve() for path in session_dirs if path.exists()]
    deleted_total = 0
    for common_dir in sorted(candidate_commons, key=str):
        if any(
            same_directory(common_dir, root) or inside_directory(common_dir, root)
            for root in resolved_session_roots
        ):
            continue
        for ns in sorted(namespaces):
            deleted_total += delete_session_snapshot_refs(common_dir, namespace=ns)
    return deleted_total


# ------------------------------------------------------------------
# Session lineage storage, locking, namespace, and cache helpers
# ------------------------------------------------------------------


def session_lineage_directory(session_root: Path) -> Path:
    """Return `<session>/runtime/git_lineage` storing namespace, cache, lock, and bundles."""
    return session_root.resolve() / WorkflowConfig.RUNTIME_DIR_NAME / GIT_LINEAGE_DIR_NAME


def session_lineage_bundle_path(
    session_root: Path,
    *,
    common_dir: Path | None = None,
    primary_common_dir: Path | None = None,
) -> Path:
    """Return the canonical bundle path under `<session>/runtime/git_lineage/`."""
    lineage_dir = session_lineage_directory(session_root)
    if (
        common_dir is not None
        and primary_common_dir is not None
        and not same_directory(common_dir, primary_common_dir)
    ):
        digest = hashlib.sha256(str(common_dir.resolve()).encode()).hexdigest()[:10]
        return lineage_dir / f"lineage-{digest}.bundle"
    return lineage_dir / LINEAGE_BUNDLE_FILENAME


def iter_session_lineage_bundles(session_root: Path) -> list[Path]:
    """Return existing portable `.bundle` files under `<session>/runtime/git_lineage/`."""
    lineage_dir = session_lineage_directory(session_root)
    if not lineage_dir.is_dir():
        return []
    bundles: list[Path] = []
    seen: set[Path] = set()
    primary = lineage_dir / LINEAGE_BUNDLE_FILENAME
    if primary.is_file() and not primary.is_symlink():
        resolved_primary = primary.resolve()
        bundles.append(resolved_primary)
        seen.add(resolved_primary)
    with suppress(OSError):
        for candidate in sorted(lineage_dir.glob("*.bundle")):
            if candidate.is_file() and not candidate.is_symlink():
                resolved = candidate.resolve()
                if resolved not in seen:
                    bundles.append(resolved)
                    seen.add(resolved)
    return bundles


@contextmanager
def acquire_session_lineage_lock(session_root: Path) -> Generator[None]:
    """Serialize Git lineage metadata, bundle export, and reclamation across threads and processes."""
    resolved_session = session_root.resolve()
    key = str(resolved_session)
    held: set[str] | None = getattr(HELD_SESSION_LINEAGE_LOCKS, "keys", None)
    if held is None:
        held = set()
        HELD_SESSION_LINEAGE_LOCKS.keys = held
    if key in held:
        yield
        return

    with SESSION_LINEAGE_LOCK_GUARD:
        thread_lock = SESSION_LINEAGE_THREAD_LOCKS.get(key)
        if thread_lock is None:
            thread_lock = threading.RLock()
            SESSION_LINEAGE_THREAD_LOCKS[key] = thread_lock

    with thread_lock:
        lineage_dir = session_lineage_directory(resolved_session)
        fd: int | None = None
        locked_os = False
        if resolved_session.is_dir():
            lock_file = lineage_dir / LINEAGE_LOCK_FILENAME
            with suppress(OSError):
                lineage_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                fd = os.open(lock_file, os.O_CREAT | os.O_RDWR, 0o600)
            if fd is not None:
                try:
                    if os.name == "nt":
                        import msvcrt

                        os.lseek(fd, 0, os.SEEK_SET)
                        deadline = time.monotonic() + LINEAGE_LOCK_TIMEOUT_SECONDS
                        while True:
                            try:
                                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
                                locked_os = True
                                break
                            except OSError:
                                if time.monotonic() >= deadline:
                                    raise TimeoutError(
                                        f"Timed out waiting for Git lineage lock: {lock_file}"
                                    ) from None
                                time.sleep(0.02)
                    else:
                        import fcntl

                        fcntl.flock(fd, fcntl.LOCK_EX)
                        locked_os = True
                except BaseException:
                    with suppress(OSError):
                        os.close(fd)
                    raise
        held.add(key)
        try:
            yield
        finally:
            held.discard(key)
            if fd is not None:
                if locked_os:
                    with suppress(OSError):
                        if os.name == "nt":
                            import msvcrt

                            os.lseek(fd, 0, os.SEEK_SET)
                            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]
                        else:
                            import fcntl

                            fcntl.flock(fd, fcntl.LOCK_UN)
                with suppress(OSError):
                    os.close(fd)


def read_session_snapshot_namespace_from_dir(session_root: Path) -> str | None:
    """Read a session's snapshot ref namespace without mutating disk."""
    resolved_session = session_root.resolve()
    marker_file = session_lineage_directory(resolved_session) / SESSION_NAMESPACE_FILENAME
    if marker_file.is_file() and not marker_file.is_symlink():
        with suppress(OSError, UnicodeError, ValueError):
            raw_ns = marker_file.read_text(encoding="utf-8").strip()
            if raw_ns:
                return validate_snapshot_ref_token(raw_ns, label="namespace")
    for bundle_path in iter_session_lineage_bundles(resolved_session):
        for full_ref, _ in list_git_bundle_node_refs(bundle_path).values():
            ns = extract_namespace_from_snapshot_ref(full_ref)
            if ns is not None:
                return ns
    return None


def read_session_snapshot_namespace(
    pool: ExplorationPool,
    *,
    fallback_item_id: str | None = None,
) -> str | None:
    """Read `pool`'s snapshot ref namespace from runtime metadata, bundles, or archived patches."""
    if (found := read_session_snapshot_namespace_from_dir(pool.workspace)) is not None:
        return found

    if fallback_item_id is not None:
        with suppress(FileNotFoundError, KeyError, OSError):
            item = pool.get(fallback_item_id)
            patch_ref = read_patch_snapshot_ref(
                pool.item_directory(fallback_item_id, item.name) / "workspace.patch"
            )
            if (ns := extract_namespace_from_snapshot_ref(patch_ref)) is not None:
                return ns

    for item in pool.list():
        if item.exploration_id is None:
            continue
        patch_ref = read_patch_snapshot_ref(
            pool.item_directory(item.exploration_id, item.name) / "workspace.patch"
        )
        if (ns := extract_namespace_from_snapshot_ref(patch_ref)) is not None:
            return ns
    return None


def ensure_session_snapshot_namespace(pool: ExplorationPool) -> str:
    """Return or atomically persist a unique snapshot ref namespace under `<session>/runtime/git_lineage/`."""
    session_root = pool.workspace.resolve()
    with acquire_session_lineage_lock(session_root):
        existing = read_session_snapshot_namespace(pool)
        lineage_dir = session_lineage_directory(session_root)
        marker_file = lineage_dir / SESSION_NAMESPACE_FILENAME
        if existing is not None:
            if not marker_file.is_file():
                with suppress(OSError):
                    lineage_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                    write_private_text(marker_file, f"{existing}\n")
            return existing
        new_ns = uuid4().hex[:16]
        with suppress(OSError):
            lineage_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            write_private_text(marker_file, f"{new_ns}\n")
        return new_ns


def default_snapshot_cache(*, namespace: str | None = None) -> dict[str, Any]:
    """Return a clean empty `snapshot-cache.json` payload."""
    return {
        "version": SNAPSHOT_CACHE_VERSION,
        "namespace": namespace,
        "primary_common_dir": None,
        "nodes": {},
        "skipped_nodes": {},
        "bundles": {},
        "failed_bundles": {},
        "external_common_dirs": [],
    }


def load_snapshot_cache(session_root: Path) -> dict[str, Any]:
    """Load `<session>/runtime/git_lineage/snapshot-cache.json`, returning a clean default on miss."""
    cache_path = session_lineage_directory(session_root) / SNAPSHOT_CACHE_FILENAME
    if not cache_path.is_file() or cache_path.is_symlink():
        return default_snapshot_cache()
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        parsed = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(parsed, dict) and parsed.get("version") == SNAPSHOT_CACHE_VERSION:
            return {
                "version": SNAPSHOT_CACHE_VERSION,
                "namespace": (
                    parsed.get("namespace") if isinstance(parsed.get("namespace"), str) else None
                ),
                "primary_common_dir": (
                    parsed.get("primary_common_dir")
                    if isinstance(parsed.get("primary_common_dir"), str)
                    else None
                ),
                "nodes": dict(parsed["nodes"]) if isinstance(parsed.get("nodes"), dict) else {},
                "skipped_nodes": (
                    dict(parsed["skipped_nodes"])
                    if isinstance(parsed.get("skipped_nodes"), dict)
                    else {}
                ),
                "bundles": (
                    dict(parsed["bundles"]) if isinstance(parsed.get("bundles"), dict) else {}
                ),
                "failed_bundles": (
                    dict(parsed["failed_bundles"])
                    if isinstance(parsed.get("failed_bundles"), dict)
                    else {}
                ),
                "external_common_dirs": (
                    [str(p) for p in parsed["external_common_dirs"] if isinstance(p, str)]
                    if isinstance(parsed.get("external_common_dirs"), list)
                    else []
                ),
            }
    return default_snapshot_cache()


def save_snapshot_cache(session_root: Path, cache: Mapping[str, Any]) -> None:
    """Atomically write `<session>/runtime/git_lineage/snapshot-cache.json`."""
    lineage_dir = session_lineage_directory(session_root)
    with suppress(OSError):
        lineage_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(
            lineage_dir / SNAPSHOT_CACHE_FILENAME,
            json.dumps(dict(cache), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        )


# ------------------------------------------------------------------
# Shared lineage topology, checkout discovery, and ancestor BFS helpers
# ------------------------------------------------------------------


def collect_existing_checkouts(
    items: Sequence[ExplorationItem],
) -> tuple[dict[str, Path], dict[str, Path]]:
    """Map live on-disk `exploration_id`s to resolved directories and durable Git `common_dir`s."""
    existing_checkout_by_id: dict[str, Path] = {}
    git_common_by_id: dict[str, Path] = {}
    for item in items:
        if item.exploration_id is None or not item.code_workspace_path:
            continue
        raw_path = Path(item.code_workspace_path)
        if raw_path.is_symlink() or not raw_path.is_dir():
            continue
        resolved = raw_path.resolve()
        existing_checkout_by_id[item.exploration_id] = resolved
        if (resolved / ".git").exists():
            common_dir = resolve_git_common_dir(resolved)
            if common_dir is not None and (
                item.exploration_id == BASELINE_ID
                or (
                    not same_directory(common_dir, resolved)
                    and not inside_directory(common_dir, resolved)
                )
            ):
                git_common_by_id[item.exploration_id] = common_dir
    return existing_checkout_by_id, git_common_by_id


def iter_lineage_ancestor_ids(
    start_id: str | None,
    initial_parent_ids: Sequence[str],
    get_parents: Callable[[str], Sequence[str]],
    *,
    include_baseline_fallback: bool = True,
) -> list[str]:
    """Return deduplicated breadth-first lineage ancestor IDs followed by optional `#0` fallback."""
    queue: deque[str] = deque(pid for pid in dict.fromkeys(initial_parent_ids) if pid)
    visited: set[str] = {start_id} if start_id is not None else set()
    ordered: list[str] = []
    while queue:
        ancestor_id = queue.popleft()
        if ancestor_id in visited:
            continue
        visited.add(ancestor_id)
        ordered.append(ancestor_id)
        for next_parent in get_parents(ancestor_id):
            if next_parent and next_parent not in visited:
                queue.append(next_parent)
    if include_baseline_fallback and BASELINE_ID not in visited:
        ordered.append(BASELINE_ID)
    return ordered


def resolve_parent_snapshot_for_item(
    item: ExplorationItem,
    *,
    items_by_id: Mapping[str, ExplorationItem],
    refs_map: Mapping[str, str],
    session_namespace: str,
) -> tuple[str | None, str | None, str | None]:
    """Return `(parent_ref_name, parent_id, parent_sha)` for the nearest snapshotted ancestor."""
    if item.exploration_id == BASELINE_ID:
        return None, None, None

    def item_parents(node: ExplorationItem) -> list[str]:
        return [
            *([node.provisioned_from_parent_id] if node.provisioned_from_parent_id else []),
            *node.parent_exploration_ids,
        ]

    for ancestor_id in iter_lineage_ancestor_ids(
        item.exploration_id,
        item_parents(item),
        lambda aid: item_parents(anc) if (anc := items_by_id.get(aid)) is not None else (),
    ):
        if ancestor_id in refs_map:
            return (
                node_snapshot_ref_name(ancestor_id, namespace=session_namespace),
                ancestor_id,
                refs_map[ancestor_id],
            )
    return None, None, None


def standalone_repo_holds_surviving_refs(
    repo_root: Path,
    *,
    owner_item_id: str,
    items_by_id: Mapping[str, ExplorationItem],
    existing_checkout_by_id: Mapping[str, Path],
    session_namespace: str | None,
    bundle_paths: Sequence[Path],
) -> bool:
    """Return True if standalone `repo_root/.git` holds snapshot refs still needed by other items."""
    if session_namespace is None:
        return False
    common_dir = resolve_git_common_dir(repo_root)
    if common_dir is None:
        return False
    refs_in_repo = list_git_node_snapshot_refs(common_dir, namespace=session_namespace)
    if not refs_in_repo:
        return False
    bundle_refs: dict[str, tuple[str, str]] = {}
    for bundle_path in bundle_paths:
        bundle_refs.update(list_git_bundle_node_refs(bundle_path, namespace=session_namespace))
    for node_id in refs_in_repo:
        if node_id == owner_item_id:
            continue
        other_item = items_by_id.get(node_id)
        if other_item is None:
            continue
        if other_item.status == "mature":
            return True
        if node_id not in existing_checkout_by_id and node_id not in bundle_refs:
            return True
    return False


def iter_pool_git_repositories(
    pool: ExplorationPool,
    *,
    preferred_item_id: str | None = None,
    exclude_workspace: Path | None = None,
) -> list[tuple[Path, Path]]:
    """Return deduplicated `(common_dir, repo_checkout)` pairs reachable from `pool`."""
    items = pool.list()
    ordered_ids: list[str] = []
    if preferred_item_id is not None:
        ordered_ids.append(preferred_item_id)
    if BASELINE_ID not in ordered_ids:
        ordered_ids.append(BASELINE_ID)
    for item in reversed(items):
        if item.exploration_id is not None and item.exploration_id not in ordered_ids:
            ordered_ids.append(item.exploration_id)

    items_by_id = {item.exploration_id: item for item in items if item.exploration_id is not None}
    seen_commons: set[Path] = set()
    repositories: list[tuple[Path, Path]] = []
    for item_id in ordered_ids:
        item = items_by_id.get(item_id)
        if item is None or not is_populated_checkout_directory(item.code_workspace_path):
            continue
        assert item.code_workspace_path is not None
        checkout = Path(item.code_workspace_path).resolve()
        if exclude_workspace is not None and same_directory(checkout, exclude_workspace):
            continue
        if not (checkout / ".git").exists():
            continue
        common_dir = resolve_git_common_dir(checkout)
        if common_dir is None or common_dir in seen_commons:
            continue
        seen_commons.add(common_dir)
        repositories.append((common_dir, checkout))
    return repositories


def sort_items_topologically(
    items: Sequence[ExplorationItem],
    items_by_id: Mapping[str, ExplorationItem],
) -> list[ExplorationItem]:
    """Return `items` ordered parents-before-children (`#0` first) while tolerating cycles."""
    depth_cache: dict[str, int] = {}

    def lineage_depth(node_id: str, visiting: set[str]) -> int:
        if node_id in depth_cache:
            return depth_cache[node_id]
        if node_id == BASELINE_ID:
            depth_cache[node_id] = 0
            return 0
        if node_id in visiting:
            return 1
        item = items_by_id.get(node_id)
        if item is None:
            return 0
        next_visiting = visiting | {node_id}
        parent_ids = [
            *([item.provisioned_from_parent_id] if item.provisioned_from_parent_id else []),
            *item.parent_exploration_ids,
        ]
        parent_depths = [
            lineage_depth(pid, next_visiting)
            for pid in dict.fromkeys(parent_ids)
            if pid and pid != node_id and pid in items_by_id
        ]
        depth = (max(parent_depths) + 1) if parent_depths else 1
        depth_cache[node_id] = depth
        return depth

    indexed = [
        (lineage_depth(item.exploration_id, set()), idx, item)
        for idx, item in enumerate(items)
        if item.exploration_id is not None
    ]
    indexed.sort(key=lambda entry: (entry[0], entry[1]))
    return [entry[2] for entry in indexed]


# ------------------------------------------------------------------
# Low-level Git ref, bundle, trailer, and working-tree safety helpers
# ------------------------------------------------------------------


def update_snapshot_refs(common_dir: Path, commands: Sequence[str]) -> bool:
    """Execute one atomic LF-delimited `git update-ref --stdin` transaction in `common_dir`."""
    if not commands:
        return True
    payload = "".join(f"{command}\n" for command in commands)
    return run_git(common_dir, ["update-ref", "--stdin"], input_text=payload).returncode == 0


def delete_session_snapshot_refs(common_dir: Path, *, namespace: str) -> int:
    """Delete every `refs/forersi/sessions/<namespace>/*` ref inside `common_dir`."""
    if common_dir.is_symlink() or not common_dir.is_dir():
        return 0
    try:
        cleaned_ns = validate_snapshot_ref_token(namespace, label="namespace")
    except ValueError:
        return 0
    resolved_common = common_dir.resolve()
    query_root = f"{SESSION_SNAPSHOT_REF_PREFIX}{cleaned_ns}"
    with acquire_git_worktree_lock(resolved_common), suppress(OSError, subprocess.SubprocessError):
        listed = run_git(
            resolved_common, ["for-each-ref", "--format=%(refname)", query_root], timeout=15
        )
        if listed.returncode != 0:
            return 0
        ref_names = [line.strip() for line in listed.stdout.splitlines() if line.strip()]
        if not ref_names:
            return 0
        commands = [f"delete {ref_name}" for ref_name in ref_names]
        return len(ref_names) if update_snapshot_refs(resolved_common, commands) else 0
    return 0


def validate_snapshot_ref_token(raw_token: str, *, label: str) -> str:
    """Validate one Git ref path segment (`exploration_id` or session namespace)."""
    cleaned = raw_token.strip()
    if (
        not cleaned
        or not SAFE_NODE_REF_ID_RE.match(cleaned)
        or ".." in cleaned
        or cleaned.endswith((".", ".lock"))
    ):
        raise ValueError(f"Invalid {label} for Git snapshot ref: {raw_token!r}")
    return cleaned


def node_snapshot_ref_name(exploration_id: str, *, namespace: str) -> str:
    """Return `refs/forersi/sessions/<namespace>/node-<id>`."""
    cleaned_id = validate_snapshot_ref_token(
        exploration_id.strip().lstrip("#"),
        label="exploration_id",
    )
    cleaned_ns = validate_snapshot_ref_token(namespace, label="namespace")
    return f"{SESSION_SNAPSHOT_REF_PREFIX}{cleaned_ns}/node-{cleaned_id}"


def extract_namespace_from_snapshot_ref(ref_name: str | None) -> str | None:
    """Extract `<namespace>` from `refs/forersi/sessions/<namespace>/node-<id>`, or return `None`."""
    if not ref_name or not ref_name.startswith(SESSION_SNAPSHOT_REF_PREFIX):
        return None
    tail = ref_name.removeprefix(SESSION_SNAPSHOT_REF_PREFIX)
    if "/node-" not in tail:
        return None
    raw_ns = tail.split("/node-", 1)[0].strip()
    with suppress(ValueError):
        return validate_snapshot_ref_token(raw_ns, label="namespace")
    return None


def resolve_git_ref_commit(repo_or_common_dir: Path, ref_name: str) -> str | None:
    """Return the resolved commit SHA for `ref_name` inside `repo_or_common_dir`, or `None`."""
    cleaned_ref = ref_name.strip()
    if not cleaned_ref or not repo_or_common_dir.exists():
        return None
    with suppress(OSError, subprocess.SubprocessError):
        proc = run_git(
            repo_or_common_dir,
            ["rev-parse", "--verify", f"{cleaned_ref}^{{commit}}"],
            timeout=10,
        )
        if proc.returncode == 0 and (sha := proc.stdout.strip()):
            return sha
    return None


def list_git_node_snapshot_refs(
    common_dir: Path,
    *,
    namespace: str,
) -> dict[str, str]:
    """Return `{exploration_id: commit_sha}` for snapshot refs in `common_dir` scoped to `namespace`."""
    if not common_dir.is_dir():
        return {}
    try:
        cleaned_ns = validate_snapshot_ref_token(namespace, label="namespace")
    except ValueError:
        return {}
    query_root = f"{SESSION_SNAPSHOT_REF_PREFIX}{cleaned_ns}"
    expected_prefix = f"{query_root}/node-"
    with suppress(OSError, subprocess.SubprocessError):
        proc = run_git(
            common_dir,
            ["for-each-ref", "--format=%(refname) %(objectname)", query_root],
            timeout=15,
        )
        if proc.returncode != 0:
            return {}
        refs: dict[str, str] = {}
        for line in proc.stdout.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) != 2:
                continue
            full_ref, commit_sha = parts
            if full_ref.startswith(expected_prefix) and commit_sha:
                node_id = full_ref.removeprefix(expected_prefix)
                if node_id and "/" not in node_id:
                    refs[node_id] = commit_sha
        return refs
    return {}


def export_git_snapshot_bundle(
    common_dir: Path,
    bundle_path: Path,
    *,
    namespace: str,
) -> bool:
    """Atomically export all `refs/forersi/sessions/<namespace>/node-*` commits into `bundle_path`."""
    if common_dir.is_symlink() or not common_dir.is_dir() or bundle_path.is_symlink():
        return False
    try:
        cleaned_ns = validate_snapshot_ref_token(namespace, label="namespace")
    except ValueError:
        return False
    resolved_common = common_dir.resolve()
    resolved_bundle = bundle_path.resolve()
    with acquire_git_worktree_lock(resolved_common):
        refs = list_git_node_snapshot_refs(resolved_common, namespace=cleaned_ns)
        if not refs:
            return False
        ref_names = [
            f"{SESSION_SNAPSHOT_REF_PREFIX}{cleaned_ns}/node-{node_id}" for node_id in sorted(refs)
        ]
        resolved_bundle.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix=".forersi-bundle-",
                suffix=".tmp",
                dir=resolved_bundle.parent,
                delete=False,
            ) as tmp:
                temp_path = Path(tmp.name)
            proc = run_git(
                resolved_common,
                ["bundle", "create", "--quiet", str(temp_path), *ref_names],
                timeout=120,
            )
            if proc.returncode != 0 or not temp_path.is_file() or temp_path.stat().st_size == 0:
                return False
            replace_path(temp_path, resolved_bundle)
            temp_path = None
            return True
        except (OSError, subprocess.SubprocessError):
            return False
        finally:
            if temp_path is not None:
                with suppress(OSError):
                    temp_path.unlink(missing_ok=True)


def list_git_bundle_node_refs(
    bundle_path: Path,
    *,
    namespace: str | None = None,
) -> dict[str, tuple[str, str]]:
    """Read `{exploration_id: (full_ref_name, commit_sha)}` from `bundle_path` without mutating disk."""
    if bundle_path.is_symlink() or not bundle_path.is_file():
        return {}
    expected_prefix: str | None = None
    if namespace is not None:
        try:
            cleaned_ns = validate_snapshot_ref_token(namespace, label="namespace")
        except ValueError:
            return {}
        expected_prefix = f"{SESSION_SNAPSHOT_REF_PREFIX}{cleaned_ns}/node-"
    with suppress(OSError, subprocess.SubprocessError):
        proc = run_git(None, ["bundle", "list-heads", str(bundle_path.resolve())], timeout=15)
        if proc.returncode != 0:
            return {}
        refs: dict[str, tuple[str, str]] = {}
        for line in proc.stdout.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) != 2:
                continue
            commit_sha, full_ref = parts
            if not commit_sha:
                continue
            if expected_prefix is not None:
                if full_ref.startswith(expected_prefix):
                    node_id = full_ref.removeprefix(expected_prefix)
                    if node_id and "/" not in node_id:
                        refs[node_id] = (full_ref, commit_sha)
                continue
            if full_ref.startswith(SESSION_SNAPSHOT_REF_PREFIX):
                tail = full_ref.removeprefix(SESSION_SNAPSHOT_REF_PREFIX)
                if "/node-" in tail:
                    _, node_id = tail.split("/node-", 1)
                    if node_id and "/" not in node_id:
                        refs[node_id] = (full_ref, commit_sha)
        return refs
    return {}


def fetch_git_snapshot_bundle_refs(
    common_dir: Path,
    bundle_path: Path,
    *,
    namespace: str,
) -> bool:
    """Fetch only missing `refs/forersi/sessions/<namespace>/node-*` refs from `bundle_path`."""
    if (
        common_dir.is_symlink()
        or not common_dir.is_dir()
        or bundle_path.is_symlink()
        or not bundle_path.is_file()
    ):
        return False
    try:
        cleaned_ns = validate_snapshot_ref_token(namespace, label="namespace")
    except ValueError:
        return False
    resolved_common = common_dir.resolve()
    resolved_bundle = bundle_path.resolve()
    with acquire_git_worktree_lock(resolved_common), suppress(OSError, subprocess.SubprocessError):
        bundle_refs = list_git_bundle_node_refs(resolved_bundle, namespace=cleaned_ns)
        if not bundle_refs:
            return False
        existing_refs = list_git_node_snapshot_refs(resolved_common, namespace=cleaned_ns)
        missing_refspecs = [
            f"{full_ref}:{full_ref}"
            for node_id, (full_ref, _) in sorted(bundle_refs.items())
            if node_id not in existing_refs
        ]
        if not missing_refspecs:
            return True
        proc = run_git(
            resolved_common,
            ["fetch", "--no-tags", "--quiet", str(resolved_bundle), *missing_refspecs],
            timeout=60,
        )
        return proc.returncode == 0
    return False


def remap_repo_snapshot_namespace(
    common_dir: Path,
    *,
    old_namespace: str,
    new_namespace: str,
) -> int:
    """Rename `refs/forersi/sessions/<old_namespace>/node-*` to `<new_namespace>` inside `common_dir`."""
    old_refs = list_git_node_snapshot_refs(common_dir, namespace=old_namespace)
    if not old_refs:
        return 0
    commands: list[str] = []
    for node_id, sha in sorted(old_refs.items()):
        old_ref = node_snapshot_ref_name(node_id, namespace=old_namespace)
        new_ref = node_snapshot_ref_name(node_id, namespace=new_namespace)
        commands.append(f"update {new_ref} {sha}")
        commands.append(f"delete {old_ref}")
    with acquire_git_worktree_lock(common_dir), suppress(OSError, subprocess.SubprocessError):
        return len(old_refs) if update_snapshot_refs(common_dir, commands) else 0
    return 0


def rewrite_session_bundles_namespace(
    session_root: Path,
    *,
    bundles: Sequence[Path],
    primary_local_common: Path | None,
    old_namespace: str,
    new_namespace: str,
) -> None:
    """Re-export portable `.bundle` files under `new_namespace` after isolating a relocated copy."""
    primary_bundle = session_lineage_bundle_path(session_root)
    if (
        primary_local_common is not None
        and list_git_node_snapshot_refs(primary_local_common, namespace=new_namespace)
        and export_git_snapshot_bundle(
            primary_local_common, primary_bundle, namespace=new_namespace
        )
    ):
        for extra in bundles:
            if not same_directory(extra, primary_bundle):
                with suppress(OSError):
                    extra.unlink(missing_ok=True)
        return

    with tempfile.TemporaryDirectory(prefix="forersi-ns-rotate-") as temp_dir:
        bare_repo = Path(temp_dir) / "repo.git"
        with suppress(OSError, subprocess.SubprocessError):
            run_git(None, ["init", "--bare", "--quiet", str(bare_repo)], timeout=30, check=True)
            for bundle_path in bundles:
                fetch_git_snapshot_bundle_refs(bare_repo, bundle_path, namespace=old_namespace)
            if remap_repo_snapshot_namespace(
                bare_repo, old_namespace=old_namespace, new_namespace=new_namespace
            ) and export_git_snapshot_bundle(bare_repo, primary_bundle, namespace=new_namespace):
                for extra in bundles:
                    if not same_directory(extra, primary_bundle):
                        with suppress(OSError):
                            extra.unlink(missing_ok=True)


def rewrite_session_patch_namespaces(
    session_root: Path,
    *,
    old_namespace: str,
    new_namespace: str,
) -> None:
    """Update `# git-snapshot-ref:` / `# git-parent-ref:` namespace prefixes inside `explorations/*/workspace.patch`."""
    explorations_root = session_root / "explorations"
    if not explorations_root.is_dir():
        return
    old_prefix = f"{SESSION_SNAPSHOT_REF_PREFIX}{old_namespace}/".encode()
    new_prefix = f"{SESSION_SNAPSHOT_REF_PREFIX}{new_namespace}/".encode()
    for patch_file in sorted(explorations_root.glob("*/workspace.patch")):
        if patch_file.is_symlink() or not patch_file.is_file():
            continue
        with suppress(OSError):
            raw = patch_file.read_bytes()
            if old_prefix not in raw:
                continue
            lines = raw.splitlines(keepends=True)
            changed = False
            for idx, line in enumerate(lines):
                if line.startswith(b"diff --git "):
                    break
                if line.startswith((b"# git-snapshot-ref:", b"# git-parent-ref:")) and (
                    old_prefix in line
                ):
                    lines[idx] = line.replace(old_prefix, new_prefix)
                    changed = True
            if changed:
                write_private_bytes(patch_file, b"".join(lines))


def compute_refs_digest(refs_map: Mapping[str, str]) -> str:
    """Return a deterministic SHA-256 digest over `{node_id: commit_sha}` entries."""
    hasher = hashlib.sha256()
    for node_id, commit_sha in sorted(refs_map.items()):
        hasher.update(f"{node_id}={commit_sha}\n".encode())
    return hasher.hexdigest()


def format_snapshot_commit_message(message: str, *, base_head: str | None) -> str:
    """Append the `Forersi-Base-Head` trailer when `base_head` is present."""
    clean_message = message.strip() or "ForeRSI workspace snapshot"
    if not base_head:
        return f"{clean_message}\n"
    return f"{clean_message}\n\n{SNAPSHOT_BASE_HEAD_TRAILER}: {base_head}\n"


def read_snapshot_base_head(repo_or_common_dir: Path, commit_sha: str) -> str | None:
    """Read `Forersi-Base-Head: <sha>` from `commit_sha`'s commit message, or return `None`."""
    with suppress(OSError, subprocess.SubprocessError):
        proc = run_git(repo_or_common_dir, ["show", "-s", "--format=%B", commit_sha], timeout=10)
        if proc.returncode != 0:
            return None
        prefix = f"{SNAPSHOT_BASE_HEAD_TRAILER}:"
        for line in reversed(proc.stdout.splitlines()):
            stripped = line.strip()
            if stripped.startswith(prefix) and (candidate := stripped.removeprefix(prefix).strip()):
                return candidate
    return None


def restore_snapshot_base_head(dest: Path, snapshot_sha: str) -> None:
    """Reset `dest`'s `HEAD` and index to `Forersi-Base-Head` without altering working-tree files."""
    base_head = read_snapshot_base_head(dest, snapshot_sha)
    if (
        base_head is None
        or base_head == snapshot_sha
        or resolve_git_ref_commit(dest, base_head) is None
    ):
        return
    run_git(dest, ["reset", "--mixed", "-q", base_head], timeout=30, check=True)


def write_temp_index_tree(
    resolved: Path,
    *,
    head_rev: str | None,
    extra_paths: Sequence[str],
    base_env: Mapping[str, str],
) -> str | None:
    """Populate a temporary `GIT_INDEX_FILE` from `resolved` and return `git write-tree` SHA."""
    with tempfile.TemporaryDirectory(prefix="forersi-git-index-") as temp_dir:
        index_env = {**base_env, "GIT_INDEX_FILE": str(Path(temp_dir) / "index")}
        if head_rev is not None:
            run_git(resolved, ["read-tree", head_rev], env=index_env, timeout=30, check=True)
            run_git(resolved, ["add", "-u"], env=index_env, timeout=60, check=True)
        else:
            run_git(resolved, ["read-tree", "--empty"], env=index_env, timeout=15, check=True)
        if extra_paths:
            encoded_paths = b"\x00".join(
                rel_path.encode("utf-8", errors="surrogateescape") for rel_path in extra_paths
            )
            run_git(
                resolved,
                ["add", "-f", "--pathspec-from-file=-", "--pathspec-file-nul"],
                git_flags=("--literal-pathspecs",),
                input_bytes=encoded_paths,
                env=index_env,
                timeout=60,
                check=True,
                binary=True,
            )
        tree_proc = run_git(resolved, ["write-tree"], env=index_env, timeout=30, check=True)
        return tree_proc.stdout.strip() or None


def find_first_gitignored_path(
    resolved: Path,
    rel_paths: Sequence[str],
    *,
    base_env: Mapping[str, str],
) -> str | None:
    """Return the first path in `rel_paths` matched by `.gitignore` (`check-ignore --no-index`)."""
    if not rel_paths:
        return None
    payload = (
        b"\x00".join(path.encode("utf-8", errors="surrogateescape") for path in rel_paths) + b"\x00"
    )
    proc = run_git(
        resolved,
        ["check-ignore", "--no-index", "-z", "--stdin"],
        input_bytes=payload,
        env=base_env,
        timeout=15,
        binary=True,
    )
    if proc.returncode == 0 and proc.stdout:
        for raw_hit in proc.stdout.split(b"\x00"):
            if raw_hit:
                return raw_hit.decode("utf-8", errors="surrogateescape")
    return None


def inspect_snapshot_working_tree(
    resolved: Path,
    *,
    has_head: bool,
    base_env: Mapping[str, str],
    max_untracked_file_bytes: int,
    max_untracked_total_bytes: int,
) -> SnapshotWorktreeInspection:
    """Validate dirty/untracked entries for symlinks, nested repos, force-staged ignores, and byte caps."""
    try:
        status_proc = run_git(
            resolved,
            ["status", "--porcelain=v1", "-z", "--untracked-files=all"],
            env=base_env,
            timeout=30,
            check=True,
            binary=True,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return SnapshotWorktreeInspection(
            extra_paths=(), rejection_reason=f"git status failed: {error}"
        )

    staged_added_paths: list[str] = []
    tokens = status_proc.stdout.split(b"\x00")
    idx = 0
    while idx < len(tokens):
        entry = tokens[idx]
        idx += 1
        if len(entry) < 4:
            continue
        xy = entry[:2].decode("ascii", errors="replace")
        is_untracked = xy == "??"
        decoded = entry[3:].decode("utf-8", errors="surrogateescape")
        if ("R" in xy or "C" in xy) and idx < len(tokens):
            idx += 1
        if decoded.endswith("/"):
            return SnapshotWorktreeInspection(
                extra_paths=(),
                rejection_reason=f"untracked nested directory or git repository `{decoded}`",
            )
        rel_posix = Path(decoded).as_posix()
        if xy == "AD":
            return SnapshotWorktreeInspection(
                extra_paths=(),
                rejection_reason=f"staged-and-deleted entry `{rel_posix}` cannot round-trip cleanly",
            )
        if xy[0] in ("A", "C", "R"):
            staged_added_paths.append(rel_posix)
        if is_ignored_fingerprint_rel_path(rel_posix, untracked=is_untracked):
            continue
        candidate = safe_checkout_entry(resolved, rel_posix)
        if candidate is None:
            return SnapshotWorktreeInspection(
                extra_paths=(), rejection_reason=f"unsafe checkout entry `{rel_posix}`"
            )
        if candidate.is_symlink() and not is_safe_snapshot_symlink(resolved, candidate):
            return SnapshotWorktreeInspection(
                extra_paths=(), rejection_reason=f"escaping or absolute symlink `{rel_posix}`"
            )

    if (
        ignored_staged := find_first_gitignored_path(
            resolved, staged_added_paths, base_env=base_env
        )
    ) is not None:
        return SnapshotWorktreeInspection(
            extra_paths=(),
            rejection_reason=f"force-staged ignored file `{ignored_staged}` breaks reset fingerprint parity",
        )

    return collect_validated_extra_paths(
        resolved,
        has_head=has_head,
        base_env=base_env,
        max_untracked_file_bytes=max_untracked_file_bytes,
        max_untracked_total_bytes=max_untracked_total_bytes,
    )


def collect_validated_extra_paths(
    resolved: Path,
    *,
    has_head: bool,
    base_env: Mapping[str, str],
    max_untracked_file_bytes: int,
    max_untracked_total_bytes: int,
) -> SnapshotWorktreeInspection:
    """Collect sorted non-ignored untracked and staged-new paths enforcing symlink and byte caps."""
    selected: list[str] = []
    seen: set[str] = set()
    total_extra_bytes = 0

    def register_extra(raw_entry: bytes, *, untracked: bool) -> str | None:
        nonlocal total_extra_bytes
        if not raw_entry:
            return None
        decoded = raw_entry.decode("utf-8", errors="surrogateescape")
        if decoded.endswith("/"):
            return f"nested directory or git repository `{decoded}`"
        rel_posix = Path(decoded).as_posix()
        if rel_posix in seen or is_ignored_fingerprint_rel_path(rel_posix, untracked=untracked):
            return None
        candidate = safe_checkout_entry(resolved, rel_posix)
        if candidate is None:
            return f"unsafe checkout entry `{rel_posix}`"
        if candidate.is_symlink():
            if not is_safe_snapshot_symlink(resolved, candidate):
                return f"escaping or absolute symlink `{rel_posix}`"
            seen.add(rel_posix)
            selected.append(rel_posix)
            return None
        if not candidate.is_file():
            return None
        try:
            file_size = candidate.stat().st_size
        except OSError as error:
            return f"unreadable file `{rel_posix}`: {error}"
        if file_size > max_untracked_file_bytes:
            return (
                f"untracked or staged file `{rel_posix}` ({file_size} bytes) exceeds "
                f"max_untracked_file_bytes ({max_untracked_file_bytes})"
            )
        total_extra_bytes += file_size
        if total_extra_bytes > max_untracked_total_bytes:
            return (
                f"total untracked/staged bytes ({total_extra_bytes}) exceed "
                f"max_untracked_total_bytes ({max_untracked_total_bytes})"
            )
        seen.add(rel_posix)
        selected.append(rel_posix)
        return None

    try:
        untracked_proc = run_git(
            resolved,
            ["ls-files", "--others", "--exclude-standard", "-z"],
            env=base_env,
            timeout=30,
            check=True,
            binary=True,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return SnapshotWorktreeInspection(
            extra_paths=(), rejection_reason=f"git ls-files failed: {error}"
        )

    for raw_entry in untracked_proc.stdout.split(b"\x00"):
        if (reason := register_extra(raw_entry, untracked=True)) is not None:
            return SnapshotWorktreeInspection(extra_paths=(), rejection_reason=reason)

    staged_args = (
        ["diff", "--cached", "--name-only", "--diff-filter=ACR", "-z"]
        if has_head
        else ["ls-files", "--cached", "-z"]
    )
    staged_proc = run_git(resolved, staged_args, env=base_env, timeout=30, binary=True)
    if staged_proc.returncode == 0 and staged_proc.stdout:
        for raw_entry in staged_proc.stdout.split(b"\x00"):
            if (reason := register_extra(raw_entry, untracked=False)) is not None:
                return SnapshotWorktreeInspection(extra_paths=(), rejection_reason=reason)

    selected.sort()
    return SnapshotWorktreeInspection(extra_paths=tuple(selected), rejection_reason=None)


def is_safe_snapshot_symlink(resolved_root: Path, link_path: Path) -> bool:
    """Return True only for relative symlinks whose target resolves inside `resolved_root`."""
    with suppress(OSError, ValueError):
        raw_target = os.readlink(link_path)
        if Path(raw_target).is_absolute():
            return False
        return (link_path.parent / raw_target).resolve(strict=False).is_relative_to(resolved_root)
    return False


def is_git_commit_ancestor_of(
    common_dir: Path,
    ancestor_commit: str,
    descendant_commit: str,
) -> bool:
    """Return True if `ancestor_commit` is an ancestor of `descendant_commit` in `common_dir`."""
    with suppress(OSError, subprocess.SubprocessError):
        proc = run_git(
            common_dir,
            ["merge-base", "--is-ancestor", ancestor_commit, descendant_commit],
            timeout=10,
        )
        return proc.returncode == 0
    return False


def git_commit_tree_sha(
    common_dir: Path,
    commit_sha: str,
    *,
    base_env: Mapping[str, str],
) -> str | None:
    """Return the root tree SHA of `commit_sha` in `common_dir`, or `None`."""
    proc = run_git(
        common_dir,
        ["rev-parse", "--verify", f"{commit_sha}^{{tree}}"],
        env=base_env,
        timeout=10,
    )
    return (proc.stdout.strip() or None) if proc.returncode == 0 else None


def git_commit_matches_snapshot(
    common_dir: Path,
    commit_sha: str,
    *,
    tree_sha: str,
    expected_parents: Sequence[str],
    expected_base_head: str | None,
    base_env: Mapping[str, str],
) -> bool:
    """Return True if `commit_sha` already matches `tree_sha`, `expected_parents`, and base head."""
    if git_commit_tree_sha(common_dir, commit_sha, base_env=base_env) != tree_sha:
        return False
    parents_proc = run_git(
        common_dir, ["rev-list", "--parents", "-n", "1", commit_sha], env=base_env, timeout=10
    )
    if parents_proc.returncode != 0:
        return False
    tokens = parents_proc.stdout.strip().split()
    existing_parents = tokens[1:] if len(tokens) > 1 else []
    if existing_parents != list(expected_parents):
        return False
    return read_snapshot_base_head(common_dir, commit_sha) == expected_base_head


def read_patch_snapshot_ref(patch_file: Path) -> str | None:
    """Read `# git-snapshot-ref:` from `patch_file` header lines without reading the full diff."""
    if not patch_file.is_file() or patch_file.is_symlink():
        return None
    with suppress(OSError, UnicodeError), patch_file.open("r", encoding="utf-8") as handle:
        for _ in range(16):
            line = handle.readline()
            if not line or line.startswith("diff --git "):
                break
            stripped = line.strip()
            if stripped.startswith("# git-snapshot-ref:"):
                return stripped.split(":", 1)[1].strip() or None
    return None

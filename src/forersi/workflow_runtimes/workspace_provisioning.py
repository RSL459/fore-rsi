# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Host-serialized Git worktree and CoW workspace provisioning primitives."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from forersi.reporting import BASELINE_ID
from forersi.utils.paths import remove_directory_tree
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool

__all__ = [
    "acquire_git_worktree_lock",
    "commit_dirty_git_checkout",
    "compute_workspace_fingerprint",
    "frontier_leader_exploration_ids",
    "inside_directory",
    "is_git_commit_ancestor",
    "is_git_working_tree_dirty",
    "is_ignored_fingerprint_rel_path",
    "is_populated_checkout_directory",
    "move_git_worktree",
    "provision_workspace_checkout",
    "prune_git_common_dir",
    "prune_git_worktrees",
    "read_git_worktree_admin_dir",
    "remove_provisioned_workspace",
    "repair_git_worktree",
    "resolve_git_common_dir",
    "resolve_git_head",
    "safe_regular_checkout_file",
    "same_directory",
    "validate_deliverable_workspace_fingerprint",
]

IGNORED_OVERLAY_PARTS = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    }
)
MAX_FINGERPRINT_FILE_BYTES = 16 * 1024 * 1024
LARGE_FILE_SAMPLE_BYTES = 64 * 1024
MAX_FINGERPRINT_FILES = 10_000
FINGERPRINT_IGNORED_SUFFIXES = (
    ".pyc",
    ".pyo",
    ".so",
    ".o",
    ".a",
    ".dll",
    ".pyd",
    ".dylib",
    ".exe",
    ".cubin",
    ".ptx",
)
FINGERPRINT_SKIPPED_DIRS = frozenset(
    {
        ".git",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "venv",
        "node_modules",
        "build",
        "dist",
        ".cache",
        ".torch_inductor",
        ".triton",
        "target",
    }
)


class BytesHasher(Protocol):
    """Minimal incremental digest interface satisfied by `hashlib.sha256()` objects."""

    def update(self, data: bytes, /) -> None:
        """Feed `data` bytes into the running digest."""
        ...


GIT_WORKTREE_GUARD = threading.Lock()
GIT_WORKTREE_LOCKS: dict[str, threading.Lock] = {}


def provision_workspace_checkout(
    source_workspace: Path,
    dest_workspace: Path,
    *,
    overwrite_non_empty: bool = False,
) -> bool:
    """Materialize an isolated checkout at `dest_workspace` from `source_workspace`.

    Provisioning flow:
        validate `source_workspace` & `dest_workspace` (non-overlapping; empty unless `overwrite_non_empty`)
            +-- `(src / ".git").exists()` --> `clone_git_worktree_with_overlay` (locked per `common_dir`)
            +-- plain directory / fallback --> APFS `cp -cR` / Linux `cp --reflink=auto` CoW clone
                                               --> fallback `shutil.copytree` (excluding `.git`/caches)
    """
    if (
        not source_workspace.is_dir()
        or source_workspace.is_symlink()
        or dest_workspace.is_symlink()
    ):
        return False
    src = source_workspace.resolve()
    dest = dest_workspace.resolve()
    if src == dest or dest.is_relative_to(src) or src.is_relative_to(dest):
        return False
    if dest.exists():
        if not dest.is_dir():
            return False
        if not overwrite_non_empty and any(dest.iterdir()):
            return False

    if (src / ".git").exists() and clone_git_worktree_with_overlay(src, dest):
        return True

    if dest.exists():
        remove_directory_tree(dest, ignore_errors=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not (src / ".git").exists() and clone_cow_directory(src, dest):
        return True
    if dest.exists():
        remove_directory_tree(dest, ignore_errors=True)
    shutil.copytree(
        src,
        dest,
        symlinks=False,
        ignore_dangling_symlinks=True,
        ignore=shutil.ignore_patterns(*IGNORED_OVERLAY_PARTS),
    )
    return True


def remove_provisioned_workspace(
    dest_workspace: Path,
    source_workspace: Path | None = None,
) -> None:
    """Remove `dest_workspace` and run locked `git worktree prune` on its shared repository."""
    common_dir = resolve_git_common_dir(dest_workspace)
    if common_dir is None and source_workspace is not None:
        common_dir = resolve_git_common_dir(source_workspace)
    remove_directory_tree(dest_workspace, ignore_errors=True)
    if common_dir is not None:
        prune_git_common_dir(common_dir)


def prune_git_worktrees(repo_or_worktree: Path) -> None:
    """Prune stale Git worktree entries for `repo_or_worktree` under its `common_dir` lock."""
    common_dir = resolve_git_common_dir(repo_or_worktree)
    if common_dir is not None:
        prune_git_common_dir(common_dir)


def prune_git_common_dir(common_dir: Path) -> None:
    """Execute `git worktree prune` while holding the per-repository lock for `common_dir`."""
    with acquire_git_worktree_lock(common_dir), suppress(OSError, subprocess.SubprocessError):
        subprocess.run(
            ["git", "-C", str(common_dir), "worktree", "prune"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=15,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )


def move_git_worktree(common_dir: Path, src: Path, dest: Path) -> bool:
    """Move a linked Git worktree from `src` to `dest` under `common_dir`'s worktree lock."""
    with acquire_git_worktree_lock(common_dir):
        try:
            proc = subprocess.run(
                ["git", "-C", str(common_dir), "worktree", "move", str(src), str(dest)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=30,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        return proc.returncode == 0


def read_git_worktree_admin_dir(checkout: Path, common_dir: Path) -> Path | None:
    """Return the `<common_dir>/worktrees/<name>` admin directory linked by `checkout / '.git'`."""
    git_pointer = checkout / ".git"
    if not git_pointer.is_file() or git_pointer.is_symlink():
        return None
    with suppress(OSError):
        raw_line = git_pointer.read_text(encoding="utf-8", errors="replace").strip()
        if not raw_line.lower().startswith("gitdir:"):
            return None
        target_raw = raw_line.split(":", 1)[1].strip()
        if not target_raw:
            return None
        admin_dir = (checkout / target_raw).resolve()
        worktrees_root = (common_dir / "worktrees").resolve()
        if admin_dir.is_dir() and inside_directory(admin_dir, worktrees_root):
            return admin_dir
    return None


def repair_git_worktree(common_dir: Path, checkout: Path) -> None:
    """Re-link a restored Git worktree at `checkout` with its repository under `common_dir`'s lock."""
    with acquire_git_worktree_lock(common_dir), suppress(OSError, subprocess.SubprocessError):
        subprocess.run(
            ["git", "-C", str(common_dir), "worktree", "repair", str(checkout)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=15,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )


@contextmanager
def acquire_git_worktree_lock(common_dir: Path) -> Generator[None]:
    """Serialize `git worktree` mutations per `common_dir` across threads and OS processes."""
    key = str(common_dir.resolve())
    with GIT_WORKTREE_GUARD:
        thread_lock = GIT_WORKTREE_LOCKS.get(key)
        if thread_lock is None:
            thread_lock = threading.Lock()
            GIT_WORKTREE_LOCKS[key] = thread_lock
    with thread_lock:
        lock_file = common_dir / "forersi-worktree.lock"
        fd: int | None = None
        if os.name != "nt" and common_dir.is_dir():
            import fcntl

            with suppress(OSError):
                fd = os.open(lock_file, os.O_CREAT | os.O_RDWR, 0o600)
                fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fd is not None:
                import fcntl

                with suppress(OSError):
                    fcntl.flock(fd, fcntl.LOCK_UN)
                with suppress(OSError):
                    os.close(fd)


def resolve_git_common_dir(checkout: Path) -> Path | None:
    """Return the resolved Git `common_dir` for `checkout`, or `None` if not a Git repository."""
    if not checkout.exists():
        return None
    with suppress(OSError, subprocess.SubprocessError):
        proc = subprocess.run(
            ["git", "-C", str(checkout), "rev-parse", "--git-common-dir"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
            check=True,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        if raw := proc.stdout.strip():
            return (checkout / raw).resolve()
    return None


def resolve_git_head(checkout: Path) -> str | None:
    """Return the resolved `HEAD` commit SHA for `checkout`, or `None` if unavailable."""
    if not (checkout / ".git").exists():
        return None
    with suppress(OSError, subprocess.SubprocessError):
        proc = subprocess.run(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
            check=True,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        if sha := proc.stdout.strip():
            return sha
    return None


def is_git_working_tree_dirty(checkout: Path) -> bool:
    """Return True if Git `checkout` has tracked modifications or untracked files."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(checkout), "status", "--porcelain", "--untracked-files=all"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
            check=True,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
    except (OSError, subprocess.SubprocessError):
        return True
    return bool(proc.stdout.strip())


def is_git_commit_ancestor(checkout: Path, base_commit: str) -> bool:
    """Return True if `base_commit` is an ancestor of `HEAD` inside Git `checkout`."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(checkout), "merge-base", "--is-ancestor", base_commit, "HEAD"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=10,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


def commit_dirty_git_checkout(checkout: Path, commit_message: str) -> None:
    """Commit any uncommitted changes on `checkout`'s detached HEAD so a seeded `#0` starts clean."""
    resolved = checkout.resolve()
    if not (resolved / ".git").exists():
        return
    with suppress(OSError, subprocess.SubprocessError):
        status = subprocess.run(
            ["git", "-C", str(resolved), "status", "--porcelain"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        if not status.stdout.strip():
            return
        subprocess.run(
            ["git", "-C", str(resolved), "add", "-A"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=15,
            check=True,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=ForeRSI",
                "-c",
                "user.email=forersi@local",
                "-C",
                str(resolved),
                "commit",
                "-q",
                "--no-gpg-sign",
                "-m",
                commit_message,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=15,
            check=True,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )


def frontier_leader_exploration_ids(
    pool: ExplorationPool,
    *,
    include_reference: bool = True,
) -> set[str]:
    """Return non-baseline `exploration_id`s holding unbeaten `best_source` (or `best_reference_source`) records."""
    source_keys = (
        ("best_source", "best_reference_source") if include_reference else ("best_source",)
    )
    leaders: set[str] = set()
    for row in pool.comparison_catalog():
        for key in source_keys:
            source = row.get(key)
            if isinstance(source, str):
                norm = source.strip().lstrip("#")
                if norm and norm != BASELINE_ID:
                    leaders.add(norm)
    return leaders


def is_populated_checkout_directory(raw_path: str | Path | None) -> bool:
    """Return True if `raw_path` is a non-symlink directory containing at least one non-`.git` entry."""
    if not raw_path:
        return False
    candidate = Path(raw_path)
    with suppress(OSError):
        return (
            not candidate.is_symlink()
            and candidate.is_dir()
            and any(entry.name != ".git" for entry in candidate.iterdir())
        )
    return False


def safe_regular_checkout_file(root: Path, rel_str: str) -> Path | None:
    """Return `root / rel_str` when every hop is symlink-free and ends at a regular file."""
    target = safe_checkout_entry(root, rel_str)
    if target is None or target.is_symlink() or not target.is_file():
        return None
    return target


def inside_directory(path: Path, directory: Path) -> bool:
    """Return True if `directory` is an ancestor of `path` (by string or `samefile` identity)."""
    return any(same_directory(parent, directory) for parent in path.parents)


def same_directory(left: Path, right: Path) -> bool:
    """Return True if `left` and `right` share the same path string or existing filesystem inode."""
    if str(left) == str(right):
        return True
    try:
        return left.samefile(right)
    except FileNotFoundError:
        return False


def compute_workspace_fingerprint(checkout: Path) -> str | None:
    """Return a deterministic content fingerprint for `checkout` (`git:<head>[+<sha>]` or `tree:<sha>`).

    Called via `asyncio.to_thread` from Explorer, Experimenter, and Checker boundaries to
    verify that a delivered checkout matches its submitted or measured code state while ignoring
    compiled/cache artifacts and `.gitignore`d outputs.
    """
    if checkout.is_symlink() or not checkout.is_dir():
        return None
    resolved = checkout.resolve()
    if (resolved / ".git").exists():
        head_rev = resolve_git_head(resolved)
        if head_rev is not None:
            return compute_git_workspace_fingerprint(resolved, head_rev)
    return compute_tree_workspace_fingerprint(resolved)


def validate_deliverable_workspace_fingerprint(
    item: ExplorationItem,
    checkout: Path | None,
    current_fp: str | None,
) -> None:
    """Reject publication when `checkout` drifted during measurement, vanished, or diverged."""
    if item.drifted_during_measurement():
        raise ValueError(
            f"Deliverable checkout `{checkout or '(none)'}` lacks a verified measurement "
            "fingerprint because the workspace drifted during evaluation. Re-measure on the "
            "clean checkout before publishing."
        )
    expected_fp = item.verified_workspace_fingerprint or item.submitted_workspace_fingerprint
    if expected_fp is None:
        return
    fp_kind = (
        "verified measurement" if item.verified_workspace_fingerprint is not None else "submitted"
    )
    if checkout is None or not checkout.is_dir():
        raise ValueError(
            f"Deliverable checkout `{checkout or '(none)'}` is missing after {fp_kind} "
            f"(`{expected_fp}`). Restore the expected tree or re-measure before publishing."
        )
    if current_fp is None:
        raise ValueError(
            f"Deliverable checkout `{checkout}` could not be fingerprinted against its {fp_kind} "
            f"fingerprint (`{expected_fp}`). Restore a valid checkout or re-measure before publishing."
        )
    if current_fp != expected_fp:
        raise ValueError(
            f"Deliverable checkout `{checkout}` (`{current_fp}`) drifted from its {fp_kind} "
            f"fingerprint (`{expected_fp}`). Restore the expected tree or re-measure before publishing."
        )


def is_ignored_fingerprint_rel_path(rel_str: str, *, untracked: bool = True) -> bool:
    """Return True if `rel_str` is unsafe, or (when `untracked`) an ignored build/runtime artifact."""
    if not rel_str:
        return True
    parts = rel_str.split("/")
    if any(part in ("", ".", "..", ".git") for part in parts):
        return True
    if not untracked:
        return False
    if rel_str.lower().endswith(FINGERPRINT_IGNORED_SUFFIXES):
        return True
    return any(
        part in FINGERPRINT_SKIPPED_DIRS or part.lower().endswith(".egg-info") for part in parts
    )


# ------------------------------------------------------------------
# Git worktree overlay, CoW cloning, fingerprinting, and path helpers
# ------------------------------------------------------------------


def clone_git_worktree_with_overlay(src: Path, dest: Path) -> bool:
    """Create a locked detached `git worktree` at `dest` and replay dirty/untracked files from `src`."""
    try:
        rev_proc = subprocess.run(
            ["git", "-C", str(src), "rev-parse", "HEAD", "--git-common-dir"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            check=True,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        lines = [line.strip() for line in rev_proc.stdout.splitlines() if line.strip()]
        if len(lines) < 2:
            return False
        head_rev = lines[0]
        common_dir = (src / lines[1]).resolve()
    except (OSError, subprocess.SubprocessError):
        return False

    try:
        if clone_cow_git_worktree(src, dest, common_dir, head_rev):
            return True
        with acquire_git_worktree_lock(common_dir):
            if dest.exists():
                remove_directory_tree(dest, ignore_errors=True)
            dest.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "-C", str(common_dir), "worktree", "prune"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=15,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(common_dir),
                    "worktree",
                    "add",
                    "--detach",
                    str(dest),
                    head_rev,
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=60,
                check=True,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
        status_proc = subprocess.run(
            ["git", "-C", str(src), "status", "--porcelain=v1", "-z", "--untracked-files=all"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=30,
            check=True,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
    except (OSError, subprocess.SubprocessError):
        remove_provisioned_workspace(dest, src)
        return False

    tokens = status_proc.stdout.split(b"\x00")
    idx = 0
    while idx < len(tokens):
        entry = tokens[idx]
        idx += 1
        if len(entry) < 4:
            continue
        xy = entry[:2].decode("ascii", errors="replace")
        rel_str = entry[3:].decode("utf-8", errors="surrogateescape")
        # In `-z` porcelain v1, renames/copies emit `XY new_path\0orig_path\0`.
        if ("R" in xy or "C" in xy) and idx < len(tokens):
            orig_str = tokens[idx].decode("utf-8", errors="surrogateescape")
            idx += 1
            orig_target = safe_checkout_entry(dest, orig_str)
            if orig_target is not None and (orig_target.is_symlink() or orig_target.is_file()):
                orig_target.unlink(missing_ok=True)
        rel_parts = Path(rel_str).parts
        if any(part in IGNORED_OVERLAY_PARTS for part in rel_parts):
            continue
        src_entry = safe_checkout_entry(src, rel_str)
        dest_entry = safe_checkout_entry(dest, rel_str)
        if src_entry is None or dest_entry is None:
            continue
        if src_entry.is_symlink():
            if dest_entry.is_symlink() or dest_entry.is_file():
                dest_entry.unlink(missing_ok=True)
            with suppress(OSError, ValueError):
                raw_target = os.readlink(src_entry)
                resolved_src = (src_entry.parent / raw_target).resolve(strict=False)
                if resolved_src.is_relative_to(src):
                    link_target = (
                        str(dest / resolved_src.relative_to(src))
                        if Path(raw_target).is_absolute()
                        else raw_target
                    )
                    dest_entry.parent.mkdir(parents=True, exist_ok=True)
                    os.symlink(link_target, dest_entry)
        elif src_entry.is_file():
            if dest_entry.is_symlink():
                dest_entry.unlink(missing_ok=True)
            dest_entry.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_entry, dest_entry)
        elif not src_entry.exists() and (dest_entry.is_symlink() or dest_entry.is_file()):
            dest_entry.unlink(missing_ok=True)
    return True


def clone_cow_git_worktree(
    src: Path,
    dest: Path,
    common_dir: Path,
    head_rev: str,
) -> bool:
    """Provision a detached `git worktree` at `dest` via APFS `clonefile` / Linux `reflink` CoW."""
    if not (sys.platform == "darwin" or sys.platform.startswith("linux")):
        return False
    if has_nested_git_marker(src):
        return False
    entries = [str(entry) for entry in src.iterdir() if entry.name not in IGNORED_OVERLAY_PARTS]
    try:
        with acquire_git_worktree_lock(common_dir):
            if dest.exists():
                remove_directory_tree(dest, ignore_errors=True)
            dest.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "-C", str(common_dir), "worktree", "prune"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=15,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(common_dir),
                    "worktree",
                    "add",
                    "--no-checkout",
                    "--detach",
                    str(dest),
                    head_rev,
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=30,
                check=True,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
        if entries:
            cp_cmd = (
                ["cp", "-cR", *entries, f"{dest}/"]
                if sys.platform == "darwin"
                else ["cp", "--reflink=auto", "-R", "-p", *entries, f"{dest}/"]
            )
            subprocess.run(
                cp_cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=60,
                check=True,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
        sanitize_cow_worktree_tree(src, dest)
        subprocess.run(
            ["git", "-C", str(dest), "reset", "--mixed", "-q", "HEAD"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=30,
            check=True,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        return True
    except (OSError, subprocess.SubprocessError):
        remove_provisioned_workspace(dest, src)
        return False


def clone_cow_directory(src: Path, dest: Path) -> bool:
    """Clone `src` to `dest` via APFS `cp -cR` or Linux `cp --reflink=auto` when supported."""
    if dest.exists() or (src / ".git").exists() or has_nested_git_marker(src):
        return False
    cmd: list[str] | None = None
    if sys.platform == "darwin":
        cmd = ["cp", "-cR", str(src), str(dest)]
    elif sys.platform.startswith("linux"):
        cmd = ["cp", "--reflink=auto", "-R", "-p", str(src), str(dest)]
    if cmd is None:
        return False
    try:
        subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=60,
            check=True,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    sanitize_cow_worktree_tree(src, dest)
    return dest.is_dir()


def has_nested_git_marker(root: Path) -> bool:
    """Return True if `root` has any `.git` entry below its top-level directory."""
    with suppress(OSError):
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            if Path(dirpath) != root and (".git" in dirnames or ".git" in filenames):
                return True
            dirnames[:] = [d for d in dirnames if d not in IGNORED_OVERLAY_PARTS]
    return False


def sanitize_cow_worktree_tree(src: Path, dest: Path) -> None:
    """Prune ignored cache dirs and drop or rewrite symlinks escaping `src` after a CoW clone."""
    for dirpath, dirnames, filenames in os.walk(dest, followlinks=False):
        parent = Path(dirpath)
        kept_dirs: list[str] = []
        for dname in dirnames:
            dpath = parent / dname
            if dname == ".git" and parent == dest:
                continue
            if dname in IGNORED_OVERLAY_PARTS and not dpath.is_symlink():
                shutil.rmtree(dpath, ignore_errors=True)
                continue
            if dpath.is_symlink():
                sanitize_cloned_symlink(src, dest, dpath)
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        for fname in filenames:
            if fname == ".git" and parent == dest:
                continue
            fpath = parent / fname
            if fpath.is_symlink():
                sanitize_cloned_symlink(src, dest, fpath)


def sanitize_cloned_symlink(src: Path, dest: Path, link_path: Path) -> None:
    """Keep intra-tree symlinks (rewriting absolute `src` targets to `dest`) and drop external links."""
    with suppress(OSError, ValueError):
        rel_parent = link_path.parent.relative_to(dest)
        raw_target = os.readlink(link_path)
        resolved_src = ((src / rel_parent) / raw_target).resolve(strict=False)
        if resolved_src.is_relative_to(src):
            if Path(raw_target).is_absolute():
                link_path.unlink(missing_ok=True)
                os.symlink(str(dest / resolved_src.relative_to(src)), link_path)
            return
    link_path.unlink(missing_ok=True)


def safe_checkout_entry(root: Path, rel_str: str) -> Path | None:
    """Return `root / rel_str` without resolving a leaf symlink when no parent escapes `root`."""
    rel = Path(rel_str)
    if rel.is_absolute() or not rel.parts:
        return None
    current = root
    for part in rel.parts[:-1]:
        if part in ("", ".", ".."):
            return None
        current = current / part
        if current.is_symlink():
            return None
    leaf = rel.parts[-1]
    if leaf in ("", ".", ".."):
        return None
    candidate = current / leaf
    try:
        if not candidate.parent.resolve().is_relative_to(root):
            return None
    except OSError:
        return None
    return candidate


def compute_git_workspace_fingerprint(resolved: Path, head_rev: str) -> str | None:
    """Hash Git `head_rev` plus non-ignored dirty, deleted, and untracked entries under `resolved`."""
    try:
        status_proc = subprocess.run(
            ["git", "-C", str(resolved), "status", "--porcelain=v1", "-z", "--untracked-files=all"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=30,
            check=True,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    dirty_paths: set[str] = set()
    tokens = status_proc.stdout.split(b"\x00")
    idx = 0
    while idx < len(tokens):
        entry = tokens[idx]
        idx += 1
        if len(entry) < 4:
            continue
        xy = entry[:2].decode("ascii", errors="replace")
        is_untracked = xy == "??"
        rel_posix = Path(entry[3:].decode("utf-8", errors="surrogateescape")).as_posix()
        if not is_ignored_fingerprint_rel_path(rel_posix, untracked=is_untracked):
            dirty_paths.add(rel_posix)
        if ("R" in xy or "C" in xy) and idx < len(tokens):
            orig_posix = Path(tokens[idx].decode("utf-8", errors="surrogateescape")).as_posix()
            idx += 1
            if not is_ignored_fingerprint_rel_path(orig_posix, untracked=False):
                dirty_paths.add(orig_posix)

    if not dirty_paths:
        return f"git:{head_rev[:12]}"
    if len(dirty_paths) > MAX_FINGERPRINT_FILES:
        return None

    hasher = hashlib.sha256()
    hasher.update(head_rev.encode("ascii"))
    hasher.update(b"\x00")
    for rel_posix in sorted(dirty_paths):
        hash_workspace_entry(hasher, resolved, rel_posix)
    return f"git:{head_rev[:12]}+{hasher.hexdigest()[:16]}"


def compute_tree_workspace_fingerprint(resolved: Path) -> str | None:
    """Hash non-ignored regular files under a non-Git workspace directory `resolved`."""
    rel_paths: list[str] = []
    with suppress(OSError):
        for dirpath, dirnames, filenames in os.walk(resolved, followlinks=False):
            current_dir = Path(dirpath)
            dirnames[:] = sorted(
                name
                for name in dirnames
                if name not in FINGERPRINT_SKIPPED_DIRS
                and not name.lower().endswith(".egg-info")
                and not (current_dir / name).is_symlink()
            )
            for filename in sorted(filenames):
                candidate = current_dir / filename
                if candidate.is_symlink():
                    continue
                rel = candidate.relative_to(resolved).as_posix()
                if is_ignored_fingerprint_rel_path(rel):
                    continue
                rel_paths.append(rel)
                if len(rel_paths) > MAX_FINGERPRINT_FILES:
                    return None
    hasher = hashlib.sha256()
    for rel_posix in sorted(rel_paths):
        hash_workspace_entry(hasher, resolved, rel_posix)
    return f"tree:{hasher.hexdigest()[:16]}"


def hash_workspace_entry(hasher: BytesHasher, root: Path, rel_posix: str) -> None:
    """Feed one normalized `(path, kind, mode, content-or-stat)` record into `hasher`."""
    hasher.update(rel_posix.encode("utf-8", errors="surrogateescape"))
    hasher.update(b"\x00")
    entry = safe_checkout_entry(root, rel_posix)
    if entry is None or (not entry.exists() and not entry.is_symlink()):
        hasher.update(b"D\x00")
        return
    if entry.is_symlink():
        hasher.update(b"L\x00")
        with suppress(OSError):
            hasher.update(os.readlink(entry).encode("utf-8", errors="surrogateescape"))
        hasher.update(b"\x00")
        return
    if not entry.is_file():
        hasher.update(b"O\x00")
        return
    try:
        st = entry.stat()
        executable = b"1" if (os.name != "nt" and bool(st.st_mode & 0o111)) else b"0"
        if st.st_size > MAX_FINGERPRINT_FILE_BYTES:
            hasher.update(b"B")
            hasher.update(executable)
            hasher.update(f":{st.st_size}\x00".encode("ascii"))
            with entry.open("rb") as stream:
                hasher.update(stream.read(LARGE_FILE_SAMPLE_BYTES))
                hasher.update(b"\x00")
                stream.seek(-LARGE_FILE_SAMPLE_BYTES, os.SEEK_END)
                hasher.update(stream.read(LARGE_FILE_SAMPLE_BYTES))
            hasher.update(b"\x00")
            return
        hasher.update(b"F")
        hasher.update(executable)
        hasher.update(b"\x00")
        with entry.open("rb") as stream:
            while chunk := stream.read(65536):
                hasher.update(chunk)
        hasher.update(b"\x00")
    except OSError:
        hasher.update(b"E\x00")

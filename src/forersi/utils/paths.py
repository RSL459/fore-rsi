# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Git-root path resolution and atomic owner-only (`0700`) UTF-8 file writes."""

import errno
import os
import shutil
import stat
import time
from collections.abc import Callable, Iterable, Sequence
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO

__all__ = [
    "append_unique_lines",
    "is_link_or_junction",
    "link_directory",
    "prune_covered_directories",
    "read_unique_lines",
    "remove_directory_tree",
    "replace_path",
    "resolve_project_path",
    "stage_runtime_asset",
    "try_lock_file_nonblocking",
    "unlink_link_or_junction",
    "unlock_file",
    "write_private_bytes",
    "write_private_text",
]

WINDOWS_TRANSIENT_REPLACE_WINERRORS = frozenset({5, 32})
WINDOWS_REPLACE_RETRY_DELAYS_SECONDS = (0.01, 0.02, 0.04, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3)


def resolve_project_path(path: Path) -> Path:
    """Resolve relative `path` against the enclosing `.git` root, or `Path.cwd()` outside Git.

    Called by `forersi.main`, `sessions.host`, and `workflow_runtimes.loader` when normalizing `--cache-dir`
    and local workflow module paths so commands invoked from repository subdirectories address the
    same project root. Absolute paths (after `~` expansion) are returned unchanged.
    """
    path = path.expanduser()
    if path.is_absolute():
        return path
    startup_dir = Path.cwd()
    project_root = next(
        (
            directory
            for directory in (startup_dir, *startup_dir.parents)
            if (directory / ".git").exists()
        ),
        startup_dir,
    )
    return (project_root / path).resolve()


def prune_covered_directories(directories: Sequence[Path]) -> tuple[Path, ...]:
    """Deduplicate resolved directories and drop entries already covered by an ancestor in `directories`."""
    unique: list[Path] = []
    for directory in directories:
        resolved = Path(directory).expanduser().resolve()
        if resolved not in unique:
            unique.append(resolved)
    kept: list[Path] = []
    for candidate in unique:
        if any(other != candidate and candidate.is_relative_to(other) for other in unique):
            continue
        kept.append(candidate)
    return tuple(kept)


def replace_path(source: Path, destination: Path) -> None:
    """Atomically replace `destination` with `source`, retrying transient Windows sharing locks.

    Called by `write_private_text`, `write_private_bytes`, and runtime, reporting, or session
    callers that overwrite files read concurrently by sibling processes (such as `Work progress`
    viewers or Windows file scanners).

    Replacement flow:
        source.replace(destination)
            +-- succeeds                          --> return
            +-- POSIX, type mismatch, or other    --> re-raise immediately
            +-- Windows WinError 5 / WinError 32  --> bounded backoff sleep --> retry
                +-- retries exhausted             --> re-raise last OSError
    """
    for retry_delay in (*WINDOWS_REPLACE_RETRY_DELAYS_SECONDS, None):
        try:
            source.replace(destination)
            return
        except OSError as error:
            if (
                os.name != "nt"
                or getattr(error, "winerror", None) not in WINDOWS_TRANSIENT_REPLACE_WINERRORS
                or retry_delay is None
            ):
                raise
            try:
                is_type_mismatch = stat.S_ISDIR(source.stat().st_mode) != stat.S_ISDIR(
                    destination.stat().st_mode
                )
            except OSError:
                is_type_mismatch = False
            if is_type_mismatch:
                raise
            time.sleep(retry_delay)


def write_private_text(path: Path, text: str, *, newline: str | None = "\n") -> None:
    """Atomically write UTF-8 `text` with LF (`\\n`) line endings by default inside a `0700` parent directory.

    Used across `agent_runtimes` (`.mcp-url`, `.session`, `.instructions.md`, staged helper assets),
    `workflow_runtimes` (`workflow.json`, `activity.jsonl`, task/pool/Watchdog files), `reporting`
    (`report.md`), and `config` (`ui-language`). Stages a sibling `NamedTemporaryFile` in
    `path.parent` before calling `replace_path` so concurrent readers never observe truncated JSON
    or capability URLs, and writes byte-consistent LF across POSIX and Windows so incremental byte
    mirrors and `stage_runtime_asset` content checks match identically on every platform.
    """
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline=newline, dir=path.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(text)
        replace_path(temporary_path, path)
    finally:
        if temporary_path is not None:
            with suppress(OSError):
                temporary_path.unlink(missing_ok=True)


def write_private_bytes(path: Path, data: bytes) -> None:
    """Atomically write raw `data` bytes to `path` inside a `0700` parent directory."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(data)
        replace_path(temporary_path, path)
    finally:
        if temporary_path is not None:
            with suppress(OSError):
                temporary_path.unlink(missing_ok=True)


def read_unique_lines(path: Path) -> list[str]:
    """Return stripped non-empty lines from UTF-8 `path` in first-seen order, or `[]` if absent."""
    if not path.is_file():
        return []
    seen: list[str] = []
    with suppress(OSError):
        for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            cleaned = raw_line.strip()
            if cleaned and cleaned not in seen:
                seen.append(cleaned)
    return seen


def append_unique_lines(path: Path, values: Iterable[str]) -> bool:
    """Atomically append any new stripped non-empty `values` into `path`, returning `True` if changed."""
    existing = read_unique_lines(path)
    changed = False
    for raw_value in values:
        cleaned = raw_value.strip()
        if cleaned and cleaned not in existing:
            existing.append(cleaned)
            changed = True
    if changed:
        write_private_text(path, "\n".join(existing) + "\n")
    return changed


def is_link_or_junction(path: Path) -> bool:
    """Return whether `path` is a symbolic link or Windows directory junction."""
    if path.is_symlink():
        return True
    checker = getattr(path, "is_junction", None)
    return bool(callable(checker) and checker())


def unlink_link_or_junction(path: Path) -> None:
    """Remove a directory symlink or Windows junction `path` without descending into its target."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        with suppress(OSError):
            os.rmdir(path)


def link_directory(
    link_path: Path,
    target_dir: Path,
    *,
    replace_stale: bool = False,
) -> None:
    """Create directory symlink `link_path -> target_dir`, falling back to a Windows junction on `1314`."""
    resolved_target = target_dir.resolve()
    if is_link_or_junction(link_path):
        with suppress(OSError):
            if link_path.resolve() == resolved_target:
                return
        if replace_stale:
            unlink_link_or_junction(link_path)
    if replace_stale and link_path.exists():
        return
    try:
        link_path.symlink_to(resolved_target, target_is_directory=True)
    except FileExistsError:
        if not is_link_or_junction(link_path) or link_path.resolve() != resolved_target:
            raise
    except OSError as error:
        if os.name != "nt" or getattr(error, "winerror", None) != 1314:
            raise
        import _winapi

        if not is_link_or_junction(link_path) and not link_path.exists():
            _winapi.CreateJunction(str(resolved_target), str(link_path))


def stage_runtime_asset(source: Path, namespace: str) -> Path:
    """Mirror helper script or plugin `source` under `user_state_dir()/runtime-assets/<namespace>/`.

    Called by `agent_runtimes` when building pane/hook commands so detached subprocesses on macOS
    never traverse TCC-protected editable checkouts (`~/Desktop`, `~/Documents`, `~/Downloads`)
    while still picking up live local edits automatically. Falls back to an already-staged copy or
    `libexec/forersi/<name>` when called from an unprivileged subprocess.
    """
    target: Path | None = None
    try:
        # Break import cycle with forersi.config.
        from forersi.config import user_state_dir

        target = user_state_dir() / "runtime-assets" / namespace / source.name
        if source.is_dir():
            expected_files: set[Path] = set()
            for child in source.rglob("*"):
                if "__pycache__" in child.parts or not child.is_file():
                    continue
                dest = target / child.relative_to(source)
                expected_files.add(dest.resolve())
                content = child.read_text(encoding="utf-8")
                encoded = content.encode("utf-8")
                if not dest.is_file() or dest.read_bytes() != encoded:
                    write_private_text(dest, content)
            if target.is_dir():
                for existing in sorted(target.rglob("*"), reverse=True):
                    if existing.is_file() and existing.resolve() not in expected_files:
                        existing.unlink(missing_ok=True)
                    elif existing.is_dir():
                        with suppress(OSError):
                            existing.rmdir()
            return target.resolve()

        content = source.read_text(encoding="utf-8")
        encoded = content.encode("utf-8")
        if not target.is_file() or target.read_bytes() != encoded:
            write_private_text(target, content)
        return target.resolve()
    except (ImportError, OSError, UnicodeError):
        if target is not None and target.exists():
            return target.resolve()
        try:
            # Break import cycle with forersi.utils.terminal.
            from forersi.utils.terminal import terminal_executable

            installed = terminal_executable().with_name(source.name)
            if installed.exists():
                return installed.resolve()
        except (ImportError, OSError):
            pass
        return source


def remove_directory_tree(path: Path, *, ignore_errors: bool = False) -> None:
    """Recursively remove `path`, clearing read-only file bits (such as Windows `.git/objects`).

    Called by `WorkflowRunner.delete_workflow_session`, `reclaim_retired_workspaces`, and
    `workspace_provisioning` so read-only Git packfiles on Windows never trigger `PermissionError`
    or survive best-effort `rmtree` passes. Missing `path` is treated as a no-op.
    """

    def handle_remove_error(
        func: Callable[[str], object],
        failed_path: str,
        exc: BaseException,
    ) -> None:
        if isinstance(exc, FileNotFoundError):
            return
        if isinstance(exc, PermissionError):
            parent = os.path.dirname(failed_path)
            if parent:
                with suppress(OSError):
                    os.chmod(parent, stat.S_IRWXU)
            with suppress(OSError):
                mode = stat.S_IRWXU if os.path.isdir(failed_path) else stat.S_IWRITE | stat.S_IREAD
                os.chmod(failed_path, mode)
            try:
                func(failed_path)
                return
            except FileNotFoundError:
                return
            except OSError:
                if ignore_errors:
                    return
                raise
        if ignore_errors:
            return
        raise exc

    try:
        shutil.rmtree(path, onexc=handle_remove_error)
    except FileNotFoundError:
        return
    except OSError:
        if not ignore_errors:
            raise


def try_lock_file_nonblocking(handle: BinaryIO) -> bool:
    """Attempt a non-blocking exclusive OS lock on `handle`, returning `False` when contended."""
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError as error:
        if error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            return False
        if os.name == "nt":
            return False
        raise


def unlock_file(handle: BinaryIO) -> None:
    """Release an exclusive OS lock previously acquired by `try_lock_file_nonblocking`."""
    with suppress(OSError):
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_UN)

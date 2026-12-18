# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cross-process singleflight authentication gate for headless `agy --print` turns.

When Antigravity (`agy`) is signed out or an OAuth session expires mid-run, launching concurrent
`agy --print` subprocesses triggers interactive OAuth browser tabs from every worker on every retry.
`ensure_agy_headless_auth` coordinates headless turns across all coroutines and OS processes via a
lightweight `agy models` probe (which never opens a browser):
- While signed in, a short cross-process stamp (`AGY_AUTH_STAMP_TTL_SECONDS`) avoids redundant
  probes while still letting every `agy --print` subprocess load the latest OS Keychain account on
  each turn (so switching Google accounts elsewhere takes effect immediately).
- While signed out, one singleflight coordinator holds the cross-process lock and polls `agy models`
  quietly (zero browser tabs) until a fresh sign-in appears or the wait window expires, then wakes
  all waiting turns onto the newly signed-in account.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Literal
from weakref import WeakKeyDictionary

from loguru import logger

from forersi.agent_runtimes.authentication import (
    AUTH_PROBE_CACHE_FILENAME,
    run_auth_probe,
)
from forersi.config import user_state_dir
from forersi.utils.paths import try_lock_file_nonblocking, unlock_file, write_private_text

__all__ = [
    "AGY_AUTH_POLL_INTERVAL_SECONDS",
    "AGY_AUTH_PROBE_TIMEOUT_SECONDS",
    "AGY_AUTH_STAMP_TTL_SECONDS",
    "AGY_AUTH_WAIT_TIMEOUT_SECONDS",
    "AGY_HEADLESS_AUTH_LOCK_FILENAME",
    "AGY_HEADLESS_AUTH_STATE_FILENAME",
    "agy_probe_environment",
    "ensure_agy_headless_auth",
    "has_fresh_agy_auth_stamp",
    "has_unauthenticated_agy_auth_stamp",
    "invalidate_agy_headless_auth",
    "is_agy_models_table_output",
    "is_agy_session_auth_error",
    "probe_agy_account_models",
    "write_agy_auth_stamp",
]

AGY_HEADLESS_AUTH_STATE_FILENAME = "agy_headless_auth.json"
AGY_HEADLESS_AUTH_LOCK_FILENAME = "agy_headless_auth.lock"
AGY_AUTH_STAMP_TTL_SECONDS = 15.0
AGY_AUTH_POLL_INTERVAL_SECONDS = 4.0
AGY_AUTH_PROBE_TIMEOUT_SECONDS = 30.0
AGY_AUTH_WAIT_TIMEOUT_SECONDS = 180.0

AGY_SESSION_AUTH_ERROR_RE = re.compile(
    r"authentication[_ ](?:error|failed(?:\s+or\s+timed\s+out)?|required|unavailable)"
    r"|\bauth\s+timed\s+out\b"
    r"|token[_ ]expired"
    r"|not logged in(?:to)?"
    r"|\b(?:unauthorized|unauthenticated)\b"
    r"|re-authenticate"
    r"|please sign in"
    r"|sign in again",
    re.IGNORECASE,
)

AGY_MODELS_TABLE_ROW_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._/-]*)(?:\t|\s{2,})\S")
AGY_MODELS_HEADER_TOKENS: frozenset[str] = frozenset({"id", "model", "models", "name", "display"})

LOOP_AUTH_LOCKS: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = WeakKeyDictionary()


async def ensure_agy_headless_auth(
    executable: Path,
    environment: Mapping[str, str],
    *,
    cancel_check: Callable[[], bool] | None = None,
    wait_timeout_seconds: float | None = None,
    poll_interval_seconds: float | None = None,
    on_auth_state_change: Callable[[bool], None] | None = None,
) -> None:
    """Coordinate non-browser `agy models` verification across processes before spawning `agy --print`.

    Called by `run_agy_headless_turn_loop` and `run_agy_ephemeral_subagent` before launching
    `agy --print`. Bypasses immediately for `AGY_ADC_AUTH=true` and `GEMINI_API_KEY` modes or when
    a recent verified stamp exists; otherwise serializes `agy models` under a single cross-process
    lock and waits quietly for fresh credentials when logged out so concurrent workers never pop
    duplicate OAuth browser tabs.
    """
    notified_state: bool | None = None

    def notify(authenticated: bool) -> None:
        nonlocal notified_state
        if on_auth_state_change is not None and notified_state is not authenticated:
            notified_state = authenticated
            on_auth_state_change(authenticated)

    if environment.get("AGY_ADC_AUTH", "").lower() == "true" or environment.get("GEMINI_API_KEY"):
        notify(True)
        return
    if has_fresh_agy_auth_stamp(executable):
        notify(True)
        return

    effective_wait = (
        AGY_AUTH_WAIT_TIMEOUT_SECONDS if wait_timeout_seconds is None else wait_timeout_seconds
    )
    effective_poll = (
        AGY_AUTH_POLL_INTERVAL_SECONDS if poll_interval_seconds is None else poll_interval_seconds
    )
    bounded_wait = max(1.0, float(effective_wait))
    bounded_poll = max(0.1, float(effective_poll))
    deadline = time.monotonic() + bounded_wait

    async with acquire_agy_auth_singleflight(
        executable=executable,
        cancel_check=cancel_check,
        deadline=deadline,
        on_unauthenticated_peer=lambda: notify(False),
    ) as already_verified:
        if already_verified or has_fresh_agy_auth_stamp(executable):
            notify(True)
            return
        probe_status = await probe_agy_account_status(executable, environment)
        if probe_status == "timeout" and time.monotonic() < deadline:
            probe_status = await probe_agy_account_status(executable, environment)
        if probe_status == "ok":
            write_agy_auth_stamp(executable, status="ok")
            notify(True)
            return
        if probe_status == "timeout":
            logger.warning(
                "Antigravity 'agy models' probe timed out twice ({:.0f}s each); proceeding without "
                "marking session unauthenticated so transient backend latency does not stall turns.",
                AGY_AUTH_PROBE_TIMEOUT_SECONDS,
            )
            return

        write_agy_auth_stamp(executable, status="unauthenticated")
        clear_stale_agy_auth_probe_cache()
        notify(False)
        remaining = max(1.0, deadline - time.monotonic())
        logger.warning(
            "Antigravity is not signed in; holding headless turns under singleflight auth gate "
            "for up to {:.0f}s until a fresh account login is detected "
            "(sign in via Antigravity or 'agy acp --login')...",
            remaining,
        )
        while time.monotonic() < deadline:
            await sleep_until_next_poll(
                min(bounded_poll, max(0.05, deadline - time.monotonic())),
                cancel_check=cancel_check,
            )
            if await probe_agy_account_status(executable, environment) == "ok":
                write_agy_auth_stamp(executable, status="ok")
                notify(True)
                logger.info("Antigravity fresh account login detected; resuming headless turns.")
                return

        raise RuntimeError(
            "Antigravity authentication unavailable: not signed in after waiting for fresh login "
            "(sign in via Antigravity or 'agy acp --login')."
        )


def invalidate_agy_headless_auth(executable: Path) -> None:
    """Mark `executable`'s headless auth stamp unauthenticated after a mid-turn auth failure."""
    write_agy_auth_stamp(executable, status="unauthenticated")
    clear_stale_agy_auth_probe_cache()


def is_agy_session_auth_error(detail: str | None) -> bool:
    """Return whether `detail` indicates an expired or missing interactive Antigravity sign-in."""
    return bool(detail and AGY_SESSION_AUTH_ERROR_RE.search(detail))


def is_agy_models_table_output(returncode: int, stdout: str, stderr: str) -> bool:
    """Return whether `agy models` exited cleanly with at least one model ID + display-name row."""
    if returncode != 0 or "Error:" in stdout or "Error:" in stderr:
        return False
    for raw_line in stdout.splitlines():
        row_match = AGY_MODELS_TABLE_ROW_RE.match(raw_line.strip())
        if row_match is None:
            continue
        model_id = row_match.group(1)
        if model_id.lower() in AGY_MODELS_HEADER_TOKENS:
            continue
        if any(ch in model_id for ch in "-./0123456789"):
            return True
    return False


def agy_probe_environment(environment: Mapping[str, str]) -> dict[str, str]:
    """Keep inherited IDE servers and workflow hooks out of standalone account queries."""
    return {
        key: value
        for key, value in environment.items()
        if not key.startswith(("ANTIGRAVITY_", "FORERSI_AGY_"))
    }


async def probe_agy_account_status(
    executable: Path,
    environment: Mapping[str, str],
) -> Literal["ok", "unauthenticated", "timeout"]:
    """Run `agy models` non-interactively and distinguish sign-in status from RPC timeouts."""
    try:
        returncode, stdout, stderr = await run_auth_probe(
            [str(executable), "models"],
            environment=agy_probe_environment(environment),
            timeout_seconds=AGY_AUTH_PROBE_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        return "timeout"
    except OSError:
        return "unauthenticated"
    return "ok" if is_agy_models_table_output(returncode, stdout, stderr) else "unauthenticated"


async def probe_agy_account_models(
    executable: Path,
    environment: Mapping[str, str],
) -> bool:
    """Run `agy models` non-interactively (zero browser popups) and return whether signed in."""
    return await probe_agy_account_status(executable, environment) == "ok"


@asynccontextmanager
async def acquire_agy_auth_singleflight(
    *,
    executable: Path,
    cancel_check: Callable[[], bool] | None,
    deadline: float,
    on_unauthenticated_peer: Callable[[], None] | None = None,
) -> AsyncGenerator[bool]:
    """Acquire in-process and OS file locks, yielding `True` early if a peer already verified auth."""
    loop = asyncio.get_running_loop()
    async_lock = LOOP_AUTH_LOCKS.get(loop)
    if async_lock is None:
        async_lock = asyncio.Lock()
        LOOP_AUTH_LOCKS[loop] = async_lock

    if on_unauthenticated_peer is not None and has_unauthenticated_agy_auth_stamp(executable):
        on_unauthenticated_peer()

    async with async_lock:
        if cancel_check is not None and cancel_check():
            raise RuntimeError("Antigravity headless turn cancelled while waiting for sign-in.")
        if has_fresh_agy_auth_stamp(executable):
            yield True
            return

        lock_path = user_state_dir() / AGY_HEADLESS_AUTH_LOCK_FILENAME
        lock_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        handle = lock_path.open("a+b")
        locked = False
        try:
            while True:
                if cancel_check is not None and cancel_check():
                    raise RuntimeError(
                        "Antigravity headless turn cancelled while waiting for sign-in."
                    )
                if has_fresh_agy_auth_stamp(executable):
                    yield True
                    return
                if try_lock_file_nonblocking(handle):
                    locked = True
                    break
                if on_unauthenticated_peer is not None and has_unauthenticated_agy_auth_stamp(
                    executable
                ):
                    on_unauthenticated_peer()
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        "Antigravity authentication unavailable: timed out waiting for "
                        "singleflight sign-in check."
                    )
                await asyncio.sleep(min(0.25, max(0.05, deadline - time.monotonic())))
            yield has_fresh_agy_auth_stamp(executable)
        finally:
            if locked:
                unlock_file(handle)
            with suppress(OSError):
                handle.close()


async def sleep_until_next_poll(
    seconds: float,
    *,
    cancel_check: Callable[[], bool] | None,
) -> None:
    """Sleep for `seconds` in short slices so stop/cancel signals abort immediately."""
    end = time.monotonic() + max(0.05, seconds)
    while True:
        if cancel_check is not None and cancel_check():
            raise RuntimeError("Antigravity headless turn cancelled while waiting for sign-in.")
        remaining = end - time.monotonic()
        if remaining <= 0:
            return
        await asyncio.sleep(min(0.25, remaining))


def has_fresh_agy_auth_stamp(
    executable: Path,
    *,
    ttl_seconds: float = AGY_AUTH_STAMP_TTL_SECONDS,
) -> bool:
    """Return whether `agy_headless_auth.json` has a verified `status == 'ok'` within `ttl_seconds`."""
    state = read_agy_auth_state()
    entry = state.get(agy_auth_key(executable))
    if not isinstance(entry, dict) or entry.get("status") != "ok":
        return False
    verified_at = entry.get("verified_at")
    if not isinstance(verified_at, (int, float)):
        return False
    age = time.time() - float(verified_at)
    return 0.0 <= age <= ttl_seconds


def has_unauthenticated_agy_auth_stamp(executable: Path) -> bool:
    """Return whether `agy_headless_auth.json` currently records `executable` as unauthenticated."""
    entry = read_agy_auth_state().get(agy_auth_key(executable))
    return isinstance(entry, dict) and entry.get("status") == "unauthenticated"


def write_agy_auth_stamp(executable: Path, *, status: str) -> None:
    """Persist `status` (`'ok'` or `'unauthenticated'`) for `executable` in `agy_headless_auth.json`."""
    state_file = user_state_dir() / AGY_HEADLESS_AUTH_STATE_FILENAME
    state = read_agy_auth_state()
    now = time.time()
    state[agy_auth_key(executable)] = (
        {"status": "ok", "verified_at": now}
        if status == "ok"
        else {"status": status, "checked_at": now}
    )
    with suppress(OSError):
        write_private_text(state_file, json.dumps(state, separators=(",", ":")) + "\n")


def read_agy_auth_state() -> dict[str, object]:
    """Read `agy_headless_auth.json` from `user_state_dir()`, returning `{}` when absent or corrupt."""
    state_file = user_state_dir() / AGY_HEADLESS_AUTH_STATE_FILENAME
    if not state_file.is_file():
        return {}
    try:
        parsed = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def agy_auth_key(executable: Path) -> str:
    """Return the canonical cross-process cache key for `executable`."""
    with suppress(OSError):
        return os.path.normcase(str(executable.resolve()))
    return os.path.normcase(str(executable))


def clear_stale_agy_auth_probe_cache() -> None:
    """Evict `auth_probe_cache.json` when an expired or logged-out `agy` session is detected."""
    with suppress(OSError):
        (user_state_dir() / AUTH_PROBE_CACHE_FILENAME).unlink(missing_ok=True)

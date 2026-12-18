# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""On-demand account quota for the local budget panel, isolated from session usage."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
from collections.abc import Callable, Iterator
from contextlib import suppress
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from time import time
from typing import Any, BinaryIO, Literal

from loguru import logger
from pydantic import BaseModel, Field

from forersi.agent_runtimes.account_profiles import account_key, find_pi_cli, read_json_dict
from forersi.agent_runtimes.antigravity.auth_gate import agy_probe_environment
from forersi.agent_runtimes.ephemeral import run_headless_cli
from forersi.agent_runtimes.installation import find_installed_cli
from forersi.agent_runtimes.pi.quota import pi_balance_keys, query_pi_balances
from forersi.config import WorkflowConfig, user_state_dir
from forersi.utils.paths import try_lock_file_nonblocking, unlock_file, write_private_text
from forersi.workflow_runtimes.session_location import owns_native_harness_storage

__all__ = ["AccountQuota", "parse_account_windows", "refresh_account"]

CACHE_SECONDS = 300
QUERY_TIMEOUT = 25


class QuotaReading(BaseModel, frozen=True, allow_inf_nan=False):
    """One native plan window or Pi balance, in the provider's units."""

    pool: str = Field(pattern=r"^[A-Za-z0-9_./-]+$")
    remaining: float
    unit: Literal["%", "USD", "CNY"] = "%"
    minutes: int | None = Field(default=None, gt=0)
    resets_at: int | None = None


class AccountQuota(BaseModel, frozen=True, allow_inf_nan=False):
    """The private cache stores only a login digest, time and numeric readings."""

    account: str
    checked: float
    readings: list[QuotaReading]


async def refresh_account(
    directory: Path,
    harness: str,
    *,
    root_session_directory: Path | None = None,
    requested: float = 0,
    on_checking: Callable[[], None] | None = None,
) -> AccountQuota | None:
    """Check a signed-in account on demand, sharing results across local budget panels.

    Execution flow:
        verify session and login --> reuse private cache or wait for writer
            --> recheck after locking --> query --> discard results if the login changed
    """
    if not await asyncio.to_thread(local_session, directory, root_session_directory):
        return None
    key, credentials = await asyncio.to_thread(quota_login, harness)
    if not key:
        return None
    path = user_state_dir() / "subscription_quota" / f"{harness}.json"
    if cached := await asyncio.to_thread(read_snapshot, path, key, requested):
        return cached
    if on_checking:
        on_checking()
    handle = await asyncio.to_thread(open_account_lock, path)
    locked = False
    try:
        waited = False
        async with asyncio.timeout(QUERY_TIMEOUT + 10):
            while not (locked := await asyncio.to_thread(try_lock_file_nonblocking, handle)):
                waited = True
                await asyncio.sleep(0.1)
        if waited and key != (await asyncio.to_thread(quota_login, harness))[0]:
            return None
        if cached := await asyncio.to_thread(read_snapshot, path, key, requested):
            return cached
        try:
            if harness == "pi":
                readings = [
                    QuotaReading(pool=label, remaining=amount, unit=unit)
                    for label, amount, unit in await query_pi_balances(credentials)
                ]
            else:
                readings = await query_account_windows(harness)
        except Exception as error:
            logger.debug("Quota query for {} failed ({})", harness, type(error).__name__)
            readings = []
        if key != (await asyncio.to_thread(quota_login, harness))[0]:
            return None
        now = time()
        result = AccountQuota(
            account=key,
            checked=now,
            readings=[row for row in readings if row.resets_at is None or row.resets_at > now],
        )
        await asyncio.to_thread(write_private_text, path, result.model_dump_json())
        return result
    finally:
        await asyncio.to_thread(close_account_lock, handle, locked)


def close_account_lock(handle: BinaryIO, locked: bool) -> None:
    """Release the writer lock and close the file even after cancellation or timeout."""
    try:
        if locked:
            unlock_file(handle)
    finally:
        handle.close()


def quota_login(harness: str) -> tuple[str, dict[str, str]]:
    """Only Pi needs API keys. Native CLIs handle their own authentication."""
    if harness != "pi":
        return account_key(harness), {}
    if find_pi_cli(Path.home()) is None:
        return "", {}
    keys = pi_balance_keys()
    return sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest() if keys else "", keys


def open_account_lock(path: Path) -> BinaryIO:
    """Keep the writer lock separate from the atomically replaced cache."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path.with_suffix(".lock").open("a+b")


def read_snapshot(path: Path, key: str, requested: float) -> AccountQuota | None:
    """Reuse a fresh result, including a recent empty response from an unsupported CLI."""
    with suppress(OSError, ValueError):
        snapshot = AccountQuota.model_validate_json(path.read_bytes())
        now = time()
        if (
            snapshot.account == key
            and requested <= snapshot.checked <= now
            and now - snapshot.checked < CACHE_SECONDS
            and all(row.resets_at is None or row.resets_at > now for row in snapshot.readings)
        ):
            return snapshot
    return None


def local_session(directory: Path, root_session_directory: Path | None = None) -> bool:
    """Use the enclosing run's state while keeping both views local to this host."""
    directory = directory.resolve()
    root = root_session_directory.resolve() if root_session_directory else directory
    if root == directory and directory.parent.name == WorkflowConfig.SUBWORKFLOWS_DIR_NAME:
        root = directory.parent.parent
    record = read_json_dict(
        root / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )
    if record.get("state") not in ("running", "stopped", "failed", "interrupted"):
        return False
    mirrors = (user_state_dir() / "remote_sessions").resolve()
    return all(
        not path.is_relative_to(mirrors) and owns_native_harness_storage(path)
        for path in {root, directory}
    )


async def query_account_windows(harness: str) -> list[QuotaReading]:
    """Use the installed login, with no installer, interactive sign-in or transcript persistence.

    Execution flow:
        Codex --> app-server account/rateLimits/read --> parse_account_windows
        Antigravity --> usage --json --> parse_account_windows
        Claude Code --> version check --> /usage stream --> parse_account_windows
    """
    if harness == "codex":
        from forersi.agent_runtimes.codex.app_server import CodexAppServer
        from forersi.agent_runtimes.codex.runtime import CodexAgentRuntime

        executable = await asyncio.to_thread(CodexAgentRuntime.find_executable)
        if executable is None:
            return []
        server = CodexAppServer()
        try:
            async with asyncio.timeout(QUERY_TIMEOUT):
                await server.start(executable, [])
                payload = await server.request("account/rateLimits/read", {})
                return parse_account_windows(harness, payload)
        finally:
            await server.close()
    if harness == "antigravity":
        from forersi.agent_runtimes.antigravity.runtime import AntigravityAgentRuntime

        executable = await asyncio.to_thread(
            find_installed_cli, "agy", AntigravityAgentRuntime.default_installed_path()
        )
        arguments = ["usage", "--json"]
    elif harness == "claude":
        if not await asyncio.to_thread(account_key, "claude"):
            return []
        executable = await asyncio.to_thread(
            find_installed_cli,
            "claude",
            Path.home() / ".local/bin" / ("claude.exe" if os.name == "nt" else "claude"),
        )
        arguments = [
            "-p",
            "/usage",
            "--output-format",
            "stream-json",
            "--verbose",
            "--no-session-persistence",
            "--tools",
            "",
            "--strict-mcp-config",
            "--setting-sources",
            "",
        ]
    else:
        return []
    if executable is None:
        return []
    if harness == "claude":
        # Older releases cannot return the SDK usage_report for a headless /usage command.
        version, _, code, timed_out = await run_headless_cli(
            [str(executable), "--version"], cwd=Path.home(), stdin_text=None, timeout_seconds=10
        )
        match = re.match(r"v?(\d+)\.(\d+)\.(\d+)\b", version.strip())
        if timed_out or code or not match or tuple(map(int, match.groups())) < (2, 1, 273):
            return []
    stdout, _, code, timed_out = await run_headless_cli(
        [str(executable), *arguments],
        cwd=Path.home(),
        stdin_text=None,
        env=agy_probe_environment(os.environ) if harness == "antigravity" else None,
        timeout_seconds=QUERY_TIMEOUT,
    )
    if timed_out or code:
        return []
    for message in stdout.splitlines() if harness == "claude" else [stdout]:
        with suppress(ValueError, RecursionError):
            payload = json.loads(message)
            if isinstance(payload, dict) and (windows := parse_account_windows(harness, payload)):
                return windows
    return []


def parse_account_windows(harness: str, payload: dict[str, Any]) -> list[QuotaReading]:
    """Normalize native percentages without guessing missing windows or reset times."""
    windows: list[QuotaReading] = []

    def rows(value: object) -> Iterator[dict[str, Any]]:
        if isinstance(value, list):
            yield from (row for row in value if isinstance(row, dict))

    def record(pool: object, minutes: object, value: object, reset: object) -> None:
        fraction = harness == "antigravity"
        if not isinstance(pool, str) or type(minutes) is not int or minutes <= 0:
            return
        if (
            isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not math.isfinite(value)
            or value < 0
            or (fraction and value > 1)
        ):
            return
        with suppress(ValueError):
            windows.append(
                QuotaReading(
                    pool=pool,
                    minutes=minutes,
                    remaining=value * 100 if fraction else max(0, 100 - value),
                    resets_at=reset_timestamp(reset),
                )
            )

    if harness == "codex":
        pools = payload.get("rateLimitsByLimitId")
        if not isinstance(pools, dict) or not pools:
            pools = {"codex": payload.get("rateLimits")}
        for key, pool in pools.items():
            if not isinstance(pool, dict):
                continue
            for name in ("primary", "secondary"):
                window = pool.get(name)
                if isinstance(window, dict):
                    record(
                        pool.get("limitId") or key,
                        window.get("windowDurationMins"),
                        window.get("usedPercent"),
                        window.get("resetsAt"),
                    )
    elif harness == "antigravity" and payload.get("status") == "SUCCESS":
        command = payload.get("command")
        data = command.get("data") if isinstance(command, dict) else None
        for group in rows(data.get("groups") if isinstance(data, dict) else None):
            for bucket in rows(group.get("buckets")):
                minutes = {"weekly": 10080, "5h": 300, "daily": 1440}.get(str(bucket.get("window")))
                record(
                    bucket.get("id"),
                    minutes,
                    bucket.get("remaining_fraction"),
                    bucket.get("reset_time"),
                )
    elif harness == "claude":
        report = payload.get("usage_report")
        rates = report.get("rate_limits") if isinstance(report, dict) else None
        for row in rows(rates.get("limits") if isinstance(rates, dict) else None):
            kind = str(row.get("kind"))
            minutes = {"session": 300, "weekly_all": 10080, "weekly_scoped": 10080}.get(kind)
            pool_id = "claude"
            if kind == "weekly_scoped":
                scope = row.get("scope")
                if not isinstance(scope, dict):
                    continue
                labels = [
                    str(part["display_name"])
                    for part in (scope.get("model"), scope.get("surface"))
                    if isinstance(part, dict) and part.get("display_name")
                ]
                pool_id = re.sub(r"[^A-Za-z0-9_.-]+", "-", "-".join(labels)).strip("-")
            record(pool_id, minutes, row.get("percent"), row.get("resets_at"))
    return windows


def reset_timestamp(value: object) -> int | None:
    """An unrecognized reset does not invalidate a reported balance."""
    with suppress(ValueError, OSError, OverflowError):
        if type(value) is int and value > 0:
            datetime.fromtimestamp(value)
            return value
        if isinstance(value, str):
            stamp = datetime.fromisoformat(value)
            if stamp.tzinfo is not None:
                return int(stamp.timestamp())
    return None

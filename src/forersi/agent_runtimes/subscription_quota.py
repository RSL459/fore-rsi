# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read subscription windows through signed-in CLIs without starting workflow turns."""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import Iterator
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from time import time
from typing import Any

from pydantic import ValidationError

from forersi.agent_runtimes.ephemeral import run_headless_cli
from forersi.agent_runtimes.installation import find_installed_cli, resolve_cli_executable
from forersi.agent_runtimes.quota_pools import codex_login_tokens
from forersi.agent_runtimes.usage_store import SubscriptionWindow, latest_subscription_windows

__all__ = ["parse_account_windows", "query_account_windows"]

QUERY_TIMEOUT = 25


async def query_account_windows(harness: str) -> tuple[SubscriptionWindow, ...]:
    """Use the installed login, with no installer, interactive sign-in or transcript persistence.

    Execution flow:
        Codex --> app-server account/rateLimits/read --> parse_account_windows
        Antigravity --> usage --json --> parse_account_windows
        Claude Code --> version check --> /usage stream --> parse_account_windows
    """
    if harness == "codex":
        from forersi.agent_runtimes.codex.app_server import CodexAppServer
        from forersi.agent_runtimes.codex.runtime import CodexAgentRuntime

        executable = CodexAgentRuntime.find_executable()
        if executable is None:
            return ()
        server = CodexAppServer()
        try:
            async with asyncio.timeout(QUERY_TIMEOUT):
                await server.start(executable, [])
                payload = await server.request("account/rateLimits/read", {})
                workspace = codex_login_tokens().get("account_id")
                if workspace and payload.get("accountId") not in (None, workspace):
                    return ()
                return parse_account_windows(harness, payload, time())
        finally:
            await server.close()
    if harness == "antigravity":
        from forersi.agent_runtimes.antigravity.runtime import AntigravityAgentRuntime

        executable = find_installed_cli("agy", AntigravityAgentRuntime.default_installed_path())
        arguments = ["usage", "--json"]
    elif harness == "claude":
        launcher = os.environ.get("FORERSI_CLAUDE_EXECUTABLE")
        executable = (
            resolve_cli_executable(os.path.expanduser(launcher))
            if launcher
            else find_installed_cli(
                "claude",
                Path.home() / ".local/bin" / ("claude.exe" if os.name == "nt" else "claude"),
            )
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
        return ()
    if executable is None:
        return ()
    if harness == "claude":
        # Older releases cannot return the SDK usage_report for a headless /usage command.
        version, _, code, timed_out = await run_headless_cli(
            [str(executable), "--version"], cwd=Path.home(), stdin_text=None, timeout_seconds=10
        )
        match = re.match(r"v?(\d+)\.(\d+)\.(\d+)\b", version.strip())
        if timed_out or code or not match or tuple(map(int, match.groups())) < (2, 1, 273):
            return ()
    stdout, _, code, timed_out = await run_headless_cli(
        [str(executable), *arguments],
        cwd=Path.home(),
        stdin_text=None,
        timeout_seconds=QUERY_TIMEOUT,
    )
    if timed_out or code:
        return ()
    for message in stdout.splitlines() if harness == "claude" else [stdout]:
        with suppress(ValueError, RecursionError):
            payload = json.loads(message)
            if isinstance(payload, dict) and (
                windows := parse_account_windows(harness, payload, time())
            ):
                return windows
    return ()


def parse_account_windows(
    harness: str, payload: dict[str, Any], observed_at: float
) -> tuple[SubscriptionWindow, ...]:
    """Normalize account RPCs, agy usage groups and Claude Code SDK usage reports."""
    windows: list[SubscriptionWindow] = []

    def record(pool: object, minutes: object, value: object, reset: object) -> None:
        """Accept only bounded provider numbers and well-formed timestamps."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return
        if not isinstance(pool, str) or not isinstance(minutes, int):
            return
        fraction = harness == "antigravity"
        if not 0 <= value <= (1 if fraction else 100):
            return
        if harness == "codex" and reset is not None and not isinstance(reset, int):
            return
        with suppress(ValidationError, ValueError, OverflowError, OSError):
            windows.append(
                SubscriptionWindow(
                    source=f"{harness}.account",
                    limit_id=pool,
                    window_minutes=minutes,
                    remaining_percent=value * 100 if fraction else 100 - value,
                    observed_at=observed_at,
                    resets_at=reset
                    if harness == "codex" and isinstance(reset, int)
                    else reset_timestamp(reset),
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
                if pool_id and (scope.get("surface") or pool_id.casefold() == "claude"):
                    pool_id = f"scoped-{pool_id}"
            record(pool_id, minutes, row.get("percent"), row.get("resets_at"))
    return latest_subscription_windows(windows)


def rows(value: object) -> Iterator[dict[str, Any]]:
    """Ignore malformed rows without discarding valid sibling pools."""
    if isinstance(value, list):
        yield from (row for row in value if isinstance(row, dict))


def reset_timestamp(value: object) -> int | None:
    """Convert an optional timezone-aware provider timestamp to Unix seconds."""
    if value is None:
        return None
    if isinstance(value, str):
        stamp = datetime.fromisoformat(value)
        if stamp.tzinfo is not None:
            return int(stamp.timestamp())
    raise ValueError("Invalid quota reset time")

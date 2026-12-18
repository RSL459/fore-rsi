# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Share short-lived account readings across local viewers and detached workflows."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import suppress
from hashlib import sha256
from pathlib import Path
from time import time

from loguru import logger

from forersi.agent_runtimes.account_profiles import (
    inspect_local_harness_account,
    read_json_dict,
)
from forersi.agent_runtimes.pi.quota import configured_pi_providers, pi_account_key, query_pi_quota
from forersi.agent_runtimes.quota_pools import (
    SEAT_PREFIX,
    AccountSnapshot,
    account_owner,
    codex_login_tokens,
    codex_owner,
)
from forersi.agent_runtimes.subscription_quota import query_account_windows
from forersi.agent_runtimes.usage_store import QuotaAmount, QuotaObservation, QuotaReading
from forersi.config import WorkflowConfig, user_state_dir
from forersi.utils.paths import try_lock_file_nonblocking, write_private_text

__all__ = ["QuotaMonitor", "cached_account_windows", "visible_windows"]

NATIVE_HARNESSES = ("codex", "antigravity", "claude")
REFRESH_SECONDS = 300
POLL_SECONDS = 10
Windows = tuple[QuotaReading, ...]


class QuotaMonitor:
    """Poll each provider independently. Manual refreshes coalesce with in-flight queries."""

    def __init__(self, *, include_pi: bool = False) -> None:
        self.include_pi = include_pi
        self.task: asyncio.Task[None] | None = None
        self.wakeup = asyncio.Event()
        self.readings: dict[str, AccountSnapshot] = {}
        self.requested: dict[str, float] = {}
        self.statuses: dict[str, str] = {}

    @property
    def windows(self) -> Windows:
        """Return readings in a stable order regardless of request latency."""
        providers = sorted(name for name in self.readings if name.startswith("pi."))
        return tuple(
            w
            for name in (*NATIVE_HARNESSES, *providers)
            if name in self.readings
            for w in self.readings[name].windows
        )

    @property
    def owners(self) -> dict[str, str]:
        """Pair current readings with their local account fingerprints for display only."""
        return {
            name: snapshot.owner
            for name, snapshot in self.readings.items()
            if snapshot.windows and snapshot.owner.startswith(SEAT_PREFIX)
        }

    def start(self, directory: Path) -> None:
        """Start once for the local root session."""
        if self.task is None and local_session(directory):
            self.task = asyncio.create_task(self.poll())

    def account_sources(self) -> tuple[str, ...]:
        """Discover Pi logins only for the local account viewer."""
        if not self.include_pi:
            return NATIVE_HARNESSES
        return (*NATIVE_HARNESSES, *(f"pi.{provider}" for provider in configured_pi_providers()))

    def refresh(self, harness: str | None = None) -> None:
        """Clear old logins immediately, including all providers in a changed Pi profile."""
        if self.task is None:
            return
        for name in set(self.account_sources()) | self.readings.keys() | self.statuses.keys():
            if harness is None or name == harness or name.startswith(f"{harness}."):
                self.readings.pop(name, None)
                self.statuses.pop(name, None)
                self.requested[name] = time()
        self.wakeup.set()

    async def poll(self) -> None:
        """Run independent queries for configured accounts only.

        Execution flow:
            discover configured accounts --> retire old logins --> refresh idle providers
                --> wait for a login change, manual refresh or next poll
        """
        active: dict[str, asyncio.Task[None]] = {}
        keys: dict[str, str] = {}
        async with asyncio.TaskGroup() as group:
            while True:
                self.wakeup.clear()
                sources = self.account_sources()
                for name in set(keys) - set(sources):
                    keys.pop(name)
                    self.readings.pop(name, None)
                    self.statuses.pop(name, None)
                    self.requested.pop(name, None)
                    if retiring := active.pop(name, None):
                        retiring.cancel()
                for name in sources:
                    try:
                        key = account_key(name)
                    except (OSError, ValueError):
                        key = ""
                    if key != keys.get(name):
                        keys[name] = key
                        self.readings.pop(name, None)
                        self.statuses.pop(name, None)
                        if previous := active.pop(name, None):
                            previous.cancel()
                    if not key or (name in active and not active[name].done()):
                        continue
                    active[name] = group.create_task(self.update_account(name, key))
                with suppress(TimeoutError):
                    async with asyncio.timeout(POLL_SECONDS):
                        await self.wakeup.wait()

    async def update_account(self, name: str, key: str) -> None:
        """Publish an independent result unless a newer manual refresh superseded it."""
        self.statuses[name] = "checking"
        try:
            readings = await refresh_account(name, key, self.requested.pop(name, 0))
        except Exception as error:
            logger.debug("Quota unavailable for {} ({})", name, type(error).__name__)
            readings = AccountSnapshot()
        if name in self.requested:
            self.wakeup.set()
            return
        self.readings[name] = readings
        if readings.windows:
            self.statuses.pop(name, None)
        else:
            self.statuses[name] = "unknown"

    async def close(self) -> None:
        """Stop pending queries and let each CLI release its process tree."""
        if self.task is not None:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            self.task = None


def cached_account_windows(directory: Path, harnesses: set[str]) -> Windows:
    """Keep Pi logins private to the viewer and limit prompts to native harnesses in use.

    A Pi model name can include another provider's name. Only Pi's own session
    events identify what the member actually observed.
    """
    if not local_session(directory):
        return ()
    result = []
    for harness in NATIVE_HARNESSES:
        if harness not in harnesses:
            continue
        try:
            result.extend(read_snapshot(harness, account_key(harness)).windows)
        except (OSError, ValueError):
            continue
    return tuple(result)


def visible_windows(history: Windows, accounts: Windows) -> Windows:
    """Prefer the signed-in provider over session history, which may span several logins."""
    now = time()
    current = tuple(
        w for w in accounts if not w.expired(now) and 0 <= now - w.observed_at < REFRESH_SECONDS
    )
    covered = {w.source.removesuffix(".account") for w in current}
    return current + tuple(
        w
        for w in history
        if isinstance(w, QuotaAmount)
        or (f"pi.{w.limit_id}" if w.harness == "pi" else w.harness) not in covered
    )


async def refresh_account(harness: str, key: str, requested: float) -> AccountSnapshot:
    """Elect one process to issue a native request. Followers pick up its atomic result.

    Execution flow:
        read matching cache --> on miss, try exclusive file lock --> recheck cache
            --> query native CLI --> verify unchanged login --> atomically replace snapshot
    """
    if not key:
        return AccountSnapshot()
    snapshot = read_snapshot(harness, key)
    if snapshot.checked and snapshot.checked >= requested:
        return snapshot
    path = cache_path(harness)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a+b") as handle:
        if not try_lock_file_nonblocking(handle):
            return snapshot
        snapshot = read_snapshot(harness, key)
        if snapshot.checked and snapshot.checked >= requested:
            return snapshot
        try:
            if harness.startswith("pi."):
                snapshot = await query_pi_quota(harness.removeprefix("pi."), key)
            else:
                windows = await query_account_windows(harness)
                snapshot = AccountSnapshot(windows, key)
        except Exception as error:
            logger.debug("Quota query for {} failed ({})", harness, type(error).__name__)
            snapshot = AccountSnapshot()
        if key != account_key(harness):
            return AccountSnapshot()
        now = time()
        windows = tuple(w for w in snapshot.windows if not w.expired(now))
        payload = {"account": key, "checked": now, "windows": [w.model_dump() for w in windows]}
        if windows and snapshot.owner and harness.startswith("pi."):
            payload["owner"] = snapshot.owner
        write_private_text(path, json.dumps(payload))
        return AccountSnapshot(windows, snapshot.owner, now)


def read_snapshot(harness: str, key: str) -> AccountSnapshot:
    """Read a matching result, including a recent failed attempt to prevent a retry storm."""
    if not key:
        return AccountSnapshot()
    data = read_json_dict(cache_path(harness))
    checked = data.get("checked")
    now = time()
    if (
        data.get("account") != key
        or not isinstance(checked, (int, float))
        or not 0 <= now - checked < REFRESH_SECONDS
    ):
        return AccountSnapshot()
    windows = QuotaObservation.read_saved(data.get("windows"))
    if not windows and now - checked >= 60:
        return AccountSnapshot()
    valid = tuple(w for w in windows if w.source == f"{harness}.account" and not w.expired(now))
    owner = data.get("owner") if harness.startswith("pi.") else key
    return AccountSnapshot(
        valid, owner if isinstance(owner, str) else "", checked if len(valid) == len(windows) else 0
    )


def cache_path(harness: str) -> Path:
    """Keep the latest account snapshot outside session and workflow state."""
    return user_state_dir() / "subscription_quota" / f"{harness}.json"


def account_key(harness: str) -> str:
    """Invalidate cached observations when the native login or active account changes."""
    if harness.startswith("pi."):
        return pi_account_key(harness.removeprefix("pi."))
    account = inspect_local_harness_account(harness)
    if not account.has_oauth or (harness != "codex" and account.has_api_key):
        return ""
    identity = account.identity.strip()
    if harness == "codex":
        tokens = codex_login_tokens()
        workspace = tokens.get("account_id")
        access = tokens.get("access_token")
        if owner := codex_owner(workspace, access, tokens.get("id_token")):
            return owner
        # An opaque token isolates logins even if several users share a workspace.
        if not isinstance(access, str) or not access.strip():
            return ""
        identity = json.dumps([workspace, access])
    elif harness == "claude":
        if os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
            return ""
        path = (
            Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home()).expanduser() / ".claude.json"
        )
        oauth = read_json_dict(path).get("oauthAccount")
        if not isinstance(oauth, dict):
            return ""
        organization, member = oauth.get("organizationUuid"), oauth.get("accountUuid")
        if owner := account_owner("claude", organization, member):
            return owner
        if isinstance(member, str) and member.strip():
            identity = member.strip()
        if not identity:
            return ""
        identity = json.dumps([organization, identity])
    return sha256(identity.encode()).hexdigest() if identity else ""


def local_session(directory: Path) -> bool:
    """Never bind the viewer's login to an SSH mirror, including a nested session."""
    if (user_state_dir() / "remote_sessions") in directory.resolve().parents:
        return False
    record = directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    return not read_json_dict(record).get("remote_ssh_target")

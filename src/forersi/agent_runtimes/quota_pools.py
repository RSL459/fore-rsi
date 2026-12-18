# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Recognize shared subscription pools without changing the original accounting records."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256

from forersi.agent_runtimes.account_profiles import (
    active_credential_file,
    read_json_dict,
    token_claims,
)
from forersi.agent_runtimes.usage_store import QuotaReading, SubscriptionWindow

__all__ = [
    "SEAT_PREFIX",
    "AccountSnapshot",
    "QuotaPool",
    "account_owner",
    "codex_login_tokens",
    "codex_owner",
    "quota_pools",
]


@dataclass(frozen=True)
class AccountSnapshot:
    """One local query. Only the private account cache retains the owner fingerprint."""

    windows: tuple[QuotaReading, ...] = ()
    owner: str = field(default="", repr=False)
    checked: float = 0


@dataclass(frozen=True)
class QuotaPool:
    """One display row with the latest reading and its confirmed access paths."""

    reading: QuotaReading
    routes: tuple[str, ...]
    scope: str = ""


# Separate verified seat keys from local-only login fingerprints.
SEAT_PREFIX = "seat:"

# Only native and Pi meters with equivalent provider semantics belong here.
# The first two entries are the native and Pi names of the plan-wide meter.
SHARED_PLANS = {
    "codex": ("openai-codex", frozenset[str]()),
    "claude": ("anthropic", frozenset({"opus", "sonnet"})),
}


def quota_pools(
    windows: tuple[QuotaReading, ...], owners: Mapping[str, str]
) -> tuple[QuotaPool, ...]:
    """Group current readings by service, organization, member, scope and period.

    Execution flow:
        retain independent readings --> match only known equivalent plan meters
            --> reject conflicting reset times --> select the newest observation
    """
    result: list[QuotaPool] = []
    positions: dict[tuple[str, str, str, int], int] = {}
    for window in windows:
        route = window.source.removesuffix(".account")
        single = QuotaPool(window, (route,))
        owner = owners.get(route)
        if (
            not owner
            or not isinstance(window, SubscriptionWindow)
            or not window.source.endswith(".account")
        ):
            result.append(single)
            continue
        for service, (provider, scopes) in SHARED_PLANS.items():
            if route not in (service, f"pi.{provider}"):
                continue
            limit = window.limit_id.casefold()
            if limit == (service if route == service else provider):
                scope = ""
            elif limit in scopes:
                scope = limit
            else:
                break
            key = (service, owner, scope, window.window_minutes)
            if key not in positions:
                positions[key] = len(result)
                break
            index = positions[key]
            prior = result[index]
            previous = prior.reading
            if route in prior.routes or (
                previous.resets_at is not None
                and window.resets_at is not None
                and previous.resets_at != window.resets_at
            ):
                break
            newest = window if window.observed_at > previous.observed_at else previous
            result[index] = QuotaPool(newest, (service, f"pi.{provider}"), scope)
            single = None
            break
        if single is not None:
            result.append(single)
    return tuple(result)


def account_owner(service: str, workspace: object, member: object) -> str:
    """Hash both stable identifiers. A shared workspace alone never identifies a seat."""
    for value in (workspace, member):
        if not isinstance(value, str) or not value or value.strip() != value:
            return ""
    return SEAT_PREFIX + sha256(json.dumps([service, workspace, member]).encode()).hexdigest()


def codex_login_tokens() -> dict[str, object]:
    """Read the workspace and identity claims from the active Codex profile."""
    path = active_credential_file("codex")
    tokens = read_json_dict(path).get("tokens") if path else None
    return tokens if isinstance(tokens, dict) else {}


def codex_owner(workspace: object, access_token: object, id_token: object = None) -> str:
    """Compare Codex and Pi using the ChatGPT workspace and user from the active OAuth login."""
    identities = set()
    for token in (access_token, id_token):
        if not isinstance(token, str) or token.count(".") != 2:
            continue
        auth = token_claims(token).get("https://api.openai.com/auth")
        if not isinstance(auth, dict):
            continue
        if auth.get("chatgpt_account_id") != workspace:
            return ""
        member = auth.get("chatgpt_user_id") or auth.get("user_id")
        if identity := account_owner("codex", workspace, member):
            identities.add(identity)
    return identities.pop() if len(identities) == 1 else ""

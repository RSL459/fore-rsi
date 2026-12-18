# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Recognize shared subscription pools without changing the original accounting records."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256

from forersi.agent_runtimes.account_profiles import (
    active_credential_file,
    read_claude_oauth_account,
    read_json_dict,
    token_claims,
)
from forersi.agent_runtimes.usage_store import QuotaReading, SubscriptionWindow

__all__ = [
    "SEAT_PREFIX",
    "AccountSnapshot",
    "QuotaPool",
    "account_owner",
    "claude_account_key",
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
    shared_routes: tuple[str, str] | None = None
    scope: str = ""


# Separate verified seat keys from local-only login fingerprints.
SEAT_PREFIX = "seat:"

# Empty scope denotes the plan-wide meter. Other scopes must match by model.
SHARED_PLANS = {
    ("codex", "pi.openai-codex"): ("",),
    ("claude", "pi.anthropic"): ("", "opus", "sonnet"),
}


def quota_pools(
    windows: tuple[QuotaReading, ...], owners: Mapping[str, str]
) -> tuple[QuotaPool, ...]:
    """Group current readings by service, organization, member, scope and period.

    Execution flow:
        retain independent readings --> match only known equivalent plan meters
            --> reject conflicting reset times --> select the newest observation
    """
    meters = {}
    for routes, scopes in SHARED_PLANS.items():
        native, pi = routes
        owner = owners.get(native)
        if not owner or owner != owners.get(pi):
            continue
        for route in routes:
            for scope in scopes:
                limit = scope or route.removeprefix("pi.")
                meters[f"{route}.account", limit] = (routes, scope)

    result: list[QuotaPool] = []
    positions: dict[tuple[str, str, int], int] = {}
    for window in windows:
        meter = meters.get((window.source, window.limit_id.casefold()))
        if meter and isinstance(window, SubscriptionWindow):
            routes, scope = meter
            key = (routes[0], scope, window.window_minutes)
            index = positions.setdefault(key, len(result))
            if index < len(result):
                prior = result[index].reading
                same_reset = (
                    prior.resets_at is None
                    or window.resets_at is None
                    or prior.resets_at == window.resets_at
                )
                if prior.source != window.source and same_reset and not result[index].shared_routes:
                    newest = max(prior, window, key=lambda reading: reading.observed_at)
                    result[index] = QuotaPool(newest, routes, scope)
                    continue
        result.append(QuotaPool(window))
    return tuple(result)


def account_owner(service: str, workspace: object, member: object) -> str:
    """Hash both stable identifiers. A shared workspace alone never identifies a seat."""
    for value in (workspace, member):
        if not isinstance(value, str) or not value or value.strip() != value:
            return ""
    return SEAT_PREFIX + sha256(json.dumps([service, workspace, member]).encode()).hexdigest()


def claude_account_key() -> str:
    """Only a direct Claude Code login with both stable IDs can match Pi's OAuth profile."""
    overrides = ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY")
    if any(os.environ.get(name) for name in overrides):
        return ""
    oauth = read_claude_oauth_account()
    organization, member = oauth.get("organizationUuid"), oauth.get("accountUuid")
    if owner := account_owner("claude", organization, member):
        return owner
    user = member if isinstance(member, str) and member.strip() else oauth.get("emailAddress")
    if not isinstance(user, str) or not user.strip():
        return ""
    return sha256(json.dumps([organization, user.strip()]).encode()).hexdigest()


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

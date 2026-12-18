# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only Pi provider queries. Only built-in HTTPS destinations receive credentials."""

from __future__ import annotations

import asyncio
import json
import os
import re
from contextlib import suppress
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from time import time
from typing import Any

import httpx2

from forersi.agent_runtimes.account_profiles import (
    active_credential_file,
    inspect_local_harness_account,
    read_json_dict,
)
from forersi.agent_runtimes.pi.quota_formats import parse_pi_quota
from forersi.agent_runtimes.quota_pools import AccountSnapshot, account_owner, codex_owner

__all__ = ["ENDPOINTS", "configured_pi_providers", "pi_account_key", "query_pi_quota"]


@dataclass(frozen=True)
class Endpoint:
    """The exact Pi provider ID selects one region, credential type and native read API."""

    url: str
    environment: str = ""
    oauth: bool = False


ENDPOINTS = {
    "radius": Endpoint("https://radius.pi.dev/v1/context", "RADIUS_API_KEY", oauth=True),
    "openrouter": Endpoint("https://openrouter.ai/api/v1/key", "OPENROUTER_API_KEY"),
    "deepseek": Endpoint("https://api.deepseek.com/user/balance", "DEEPSEEK_API_KEY"),
    "vercel-ai-gateway": Endpoint("https://ai-gateway.vercel.sh/v1/credits", "AI_GATEWAY_API_KEY"),
    "moonshotai": Endpoint("https://api.moonshot.ai/v1/users/me/balance", "MOONSHOT_API_KEY"),
    "moonshotai-cn": Endpoint("https://api.moonshot.cn/v1/users/me/balance", "MOONSHOT_API_KEY"),
    "opencode-go": Endpoint("https://opencode.ai/inference/go/v1/usage", "OPENCODE_API_KEY"),
    "kimi-coding": Endpoint("https://api.kimi.com/coding/v1/usages", "KIMI_API_KEY", oauth=True),
    "zai": Endpoint("https://api.z.ai/api/monitor/usage/quota/limit", "ZAI_API_KEY"),
    "zai-coding-cn": Endpoint(
        "https://open.bigmodel.cn/api/monitor/usage/quota/limit", "ZAI_CODING_CN_API_KEY"
    ),
    "minimax": Endpoint("https://api.minimax.io/v1/token_plan/remains", "MINIMAX_API_KEY"),
    "minimax-cn": Endpoint("https://api.minimaxi.com/v1/token_plan/remains", "MINIMAX_CN_API_KEY"),
    "xiaomi": Endpoint("https://api.xiaomimimo.com/v1/platform/balance", "XIAOMI_API_KEY"),
    **{
        f"xiaomi-token-plan-{region}": Endpoint(
            f"https://token-plan-{region}.xiaomimimo.com/v1/platform/token_plan",
            f"XIAOMI_TOKEN_PLAN_{region.upper()}_API_KEY",
        )
        for region in ("ams", "sgp", "cn")
    },
    "github-copilot": Endpoint(
        "https://api.github.com/copilot_internal/user", "COPILOT_GITHUB_TOKEN"
    ),
    "google-ai-ultra": Endpoint(
        "https://generativelanguage.googleapis.com/v1alpha:getUsagePerUserQuota", oauth=True
    ),
    "openai-codex": Endpoint("https://chatgpt.com/backend-api/wham/usage", oauth=True),
    "anthropic": Endpoint("https://api.anthropic.com/api/oauth/usage", oauth=True),
}


@dataclass(frozen=True)
class PiLogin:
    """In-memory credential for a single provider. Only its fingerprint may enter the cache."""

    token: str = field(repr=False)
    account: str = field(default="", repr=False)

    @property
    def fingerprint(self) -> str:
        """Detect login changes even when credentials are provided through the environment."""
        return sha256(f"{self.account}\0{self.token}".encode()).hexdigest()


def configured_pi_providers() -> tuple[str, ...]:
    """Discover eligible Pi providers once per poll, without retaining their secrets."""
    path = active_credential_file("pi")
    if not path or not path.parent.is_dir():
        return ()
    credentials = read_json_dict(path)
    return tuple(
        provider
        for provider, endpoint in ENDPOINTS.items()
        if provider in credentials
        or (endpoint.environment and os.environ.get(endpoint.environment))
    )


def pi_account_key(provider: str) -> str:
    """Identify the current Pi credential without retaining it in the monitor."""
    login = pi_login(provider)
    return login.fingerprint if login else ""


async def query_pi_quota(provider: str, fingerprint: str) -> AccountSnapshot:
    """Query the configured provider without executing Pi extensions or refreshing OAuth tokens.

    Execution flow:
        confirm login --> native GET --> optional organization or key lookup
            --> normalize allowed numeric fields --> discard response and credentials
    """
    login = pi_login(provider)
    if not login or login.fingerprint != fingerprint:
        return AccountSnapshot()
    endpoint = ENDPOINTS[provider]
    headers = {"Authorization": f"Bearer {login.token}", "Accept": "application/json"}
    if provider == "github-copilot":
        headers["Authorization"] = f"token {login.token}"
    if provider == "openai-codex" and login.account:
        headers["ChatGPT-Account-Id"] = login.account
    if provider == "anthropic":
        headers["anthropic-beta"] = "oauth-2025-04-20"

    async with (
        asyncio.timeout(20),
        httpx2.AsyncClient(headers=headers, follow_redirects=False, timeout=8) as client,
    ):
        payload = await fetch_json(client, endpoint.url)
        if provider == "radius":
            organization = payload.get("organization")
            identifier = organization.get("id") if isinstance(organization, dict) else None
            if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", identifier):
                return AccountSnapshot()
            payload = await fetch_json(
                client, f"https://radius.pi.dev/v1/organizations/{identifier}/billing/balance"
            )
        result = parse_pi_quota(provider, payload, time())
        if provider == "openrouter" and not result and isinstance(payload.get("data"), dict):
            # Uncapped keys may have permission to read the separate credit balance.
            credits = await fetch_json(client, "https://openrouter.ai/api/v1/credits")
            result = parse_pi_quota(provider, credits, time())
        owner = ""
        if result and provider == "openai-codex":
            if payload.get("account_id") not in (None, login.account):
                return AccountSnapshot()
            owner = codex_owner(login.account, login.token)
        elif (
            result and provider == "anthropic" and inspect_local_harness_account("claude").has_oauth
        ):
            # Pi stores an opaque access token. Read only the two IDs needed to match the seat.
            with suppress(httpx2.HTTPError, ValueError, OSError, RecursionError):
                async with asyncio.timeout(3):
                    profile = await fetch_json(
                        client, "https://api.anthropic.com/api/oauth/profile"
                    )
                    organization, member = profile.get("organization"), profile.get("account")
                    if isinstance(organization, dict) and isinstance(member, dict):
                        owner = account_owner(
                            "claude", organization.get("uuid"), member.get("uuid")
                        )
        return AccountSnapshot(result, owner)


async def fetch_json(client: httpx2.AsyncClient, url: str) -> dict[str, Any]:
    """Read a bounded response and ignore redirects, sign-in pages and API errors."""
    async with client.stream("GET", url) as response:
        if response.status_code != 200:
            return {}
        data = bytearray()
        async for chunk in response.aiter_bytes():
            data.extend(chunk)
            if len(data) > 1_048_576:
                return {}
        payload = json.loads(data)
        return payload if isinstance(payload, dict) else {}


def pi_login(provider: str) -> PiLogin | None:
    """Resolve Pi's own credentials, skipping commands, custom routes and ambiguous regions.

    Execution flow:
        active Pi profile --> reject overridden routes --> saved API key or current OAuth
            --> provider-specific environment fallback only when no credential is saved
    """
    endpoint = ENDPOINTS[provider]
    path = active_credential_file("pi")
    if not path or not path.parent.is_dir():
        return None
    credentials = profile_config(path)
    models = profile_config(path.with_name("models.json"))
    if credentials is None or models is None:
        return None
    entry = credentials.get(provider)
    if entry is None and not (endpoint.environment and os.environ.get(endpoint.environment)):
        return None
    overrides = models.get("providers", {})
    if not isinstance(overrides, dict) or provider in overrides:
        return None
    if provider == "radius" and any(
        os.environ.get(name) for name in ("PI_RADIUS_GATEWAY", "PI_GATEWAY", "PI_DEV_GATEWAY")
    ):
        return None
    if provider == "kimi-coding" and (
        os.environ.get("KIMI_CODE_OAUTH_HOST") or os.environ.get("KIMI_OAUTH_HOST")
    ):
        return None
    if provider == "vercel-ai-gateway" and os.environ.get("AI_GATEWAY_URL"):
        return None
    if provider == "anthropic" and os.environ.get("ANTHROPIC_BASE_URL"):
        return None
    if provider == "github-copilot" and (
        os.environ.get("GITHUB_ENTERPRISE_HOST")
        or (isinstance(entry, dict) and entry.get("enterpriseUrl"))
    ):
        return None
    if endpoint.environment and os.environ.get(
        endpoint.environment.removesuffix("_API_KEY") + "_BASE_URL"
    ):
        return None
    account = ""
    references = ("$" + endpoint.environment, "${" + endpoint.environment + "}")
    uses_shared_key = entry is None or (isinstance(entry, dict) and entry.get("key") in references)
    if provider in ("moonshotai", "moonshotai-cn") and uses_shared_key:
        # Never send a shared key to both regional APIs.
        default = read_json_dict(path.with_name("settings.json")).get("defaultProvider")
        if default != provider or (
            entry is None and any(name in credentials for name in ("moonshotai", "moonshotai-cn"))
        ):
            return None
    if entry is None:
        if provider in credentials:
            return None
        token = os.environ.get(endpoint.environment)
    elif not isinstance(entry, dict):
        return None
    elif entry.get("type") == "oauth" and endpoint.oauth:
        expires = entry.get("expires")
        if not isinstance(expires, (int, float)) or not time() * 1000 < expires < float("inf"):
            return None
        if provider == "radius":
            config = entry.get("gatewayConfig")
            if isinstance(config, dict) and not re.match(
                r"^https://radius[.]pi[.]dev(?:/|$)", str(config.get("baseUrl"))
            ):
                return None
        if provider == "openai-codex":
            account = str(entry.get("accountId") or "")
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", account):
                return None
        token = entry.get("access")
    elif entry.get("type") == "api_key" and endpoint.environment:
        token = entry.get("key")
        if token in references:
            env = entry.get("env")
            token = (
                env.get(endpoint.environment) if isinstance(env, dict) else None
            ) or os.environ.get(endpoint.environment)
    else:
        return None
    if (
        not isinstance(token, str)
        or not token.isascii()
        or not token.isprintable()
        or not token
        or token.startswith("!")
        or "$" in token
        or " " in token
    ):
        return None
    return PiLogin(token, account)


def profile_config(path: Path) -> dict[str, Any] | None:
    """Only an absent Pi file permits defaults. Unreadable overrides disable active queries."""
    try:
        profile = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return None if path.is_symlink() else {}
    except (OSError, ValueError, RecursionError):
        return None
    return profile if isinstance(profile, dict) else None

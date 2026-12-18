# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only Pi provider queries. Only built-in HTTPS destinations receive credentials."""

from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
from typing import Any, Literal

import httpx2

from forersi.agent_runtimes.account_profiles import active_credential_file

__all__ = ["parse_balances", "pi_balance_keys", "query_pi_balances"]

type Balance = tuple[str, float, Literal["USD", "CNY"]]

# Only documented public balance APIs with a fixed destination for each Pi provider.
ENDPOINTS = {
    "deepseek": ("https://api.deepseek.com/user/balance", "DEEPSEEK_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1/key", "OPENROUTER_API_KEY"),
    "moonshotai": ("https://api.moonshot.ai/v1/users/me/balance", "MOONSHOT_API_KEY"),
    "moonshotai-cn": ("https://api.moonshot.cn/v1/users/me/balance", "MOONSHOT_API_KEY"),
}


def pi_balance_keys() -> dict[str, str]:
    """Resolve API keys once per profile, without running commands or guessing a region."""
    path = active_credential_file("pi")
    if not path or not path.parent.is_dir():
        return {}
    credentials = profile_config(path)
    models = profile_config(path.with_name("models.json"))
    if credentials is None or models is None:
        return {}
    overrides = models.get("providers", {})
    if not isinstance(overrides, dict):
        return {}
    default = (profile_config(path.with_name("settings.json")) or {}).get("defaultProvider")
    keys = {}
    for provider, (_, env) in ENDPOINTS.items():
        if provider in overrides or os.environ.get(env.removesuffix("_API_KEY") + "_BASE_URL"):
            continue
        entry = credentials.get(provider)
        if provider in credentials and (
            not isinstance(entry, dict) or entry.get("type") != "api_key"
        ):
            continue
        key = entry.get("key") if entry else None
        if not entry or key in ("$" + env, "${" + env + "}"):
            if env == "MOONSHOT_API_KEY" and (
                provider != default
                or (
                    not entry
                    and any(name in credentials for name in ("moonshotai", "moonshotai-cn"))
                )
            ):
                continue
            saved = entry.get("env") if entry else None
            key = (saved.get(env) if isinstance(saved, dict) else None) or os.environ.get(env)
        if (
            isinstance(key, str)
            and key
            and key.isascii()
            and key.isprintable()
            and not key.startswith("!")
            and "$" not in key
            and " " not in key
        ):
            keys[provider] = key
    return keys


async def query_pi_balances(keys: dict[str, str]) -> list[Balance]:
    """Fetch each public balance independently, retaining the provider and currency."""

    async def balances(provider: str, key: str) -> list[Balance]:
        """Keep a single provider failure from hiding the other balances."""
        try:
            async with (
                asyncio.timeout(15),
                httpx2.AsyncClient(
                    headers={"Authorization": f"Bearer {key}"}, follow_redirects=False, timeout=8
                ) as client,
            ):
                payload = await fetch_json(client, ENDPOINTS[provider][0])
                if (
                    provider == "openrouter"
                    and isinstance(payload.get("data"), dict)
                    and payload["data"].get("limit_remaining") is None
                ):
                    payload = await fetch_json(client, "https://openrouter.ai/api/v1/credits")
                return parse_balances(provider, payload)
        except (httpx2.HTTPError, ValueError, OSError, RecursionError):
            return []

    results = await asyncio.gather(*(balances(provider, key) for provider, key in keys.items()))
    return [row for group in results for row in group]


def parse_balances(provider: str, payload: dict[str, Any]) -> list[Balance]:
    """Preserve native amounts including zero and distinguish key caps from account credit."""

    def number(value: object) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            return None
        try:
            amount = float(value)
            return amount if math.isfinite(amount) else None
        except (ValueError, OverflowError):
            return None

    data = payload.get("data")
    if provider == "deepseek":
        rows = payload.get("balance_infos")
        if isinstance(rows, list):
            return [
                (provider, amount, row["currency"])
                for row in rows
                if isinstance(row, dict)
                and row.get("currency") in ("CNY", "USD")
                and (amount := number(row.get("total_balance"))) is not None
            ]
    elif isinstance(data, dict):
        if provider == "openrouter":
            if (limit := number(data.get("limit_remaining"))) is not None:
                return [("openrouter/key", limit, "USD")]
            credits, used = number(data.get("total_credits")), number(data.get("total_usage"))
            if credits is not None and used is not None:
                return [(provider, credits - used, "USD")]
        elif (amount := number(data.get("available_balance"))) is not None:
            return [(provider, amount, "CNY" if provider.endswith("-cn") else "USD")]
    return []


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


def profile_config(path: Path) -> dict[str, Any] | None:
    """Only an absent Pi file permits defaults. Unreadable overrides disable active queries."""
    try:
        profile = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return None if path.is_symlink() else {}
    except (OSError, ValueError, RecursionError):
        return None
    return profile if isinstance(profile, dict) else None

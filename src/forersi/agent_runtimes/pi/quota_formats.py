# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Translate native Pi provider response fields without estimating prices or plan capacity."""

from __future__ import annotations

import math
import re
from contextlib import suppress
from typing import Any, Literal

from forersi.agent_runtimes.subscription_quota import reset_timestamp, rows
from forersi.agent_runtimes.usage_store import (
    QuotaAmount,
    QuotaReading,
    SubscriptionWindow,
    latest_subscription_windows,
)

__all__ = ["parse_pi_quota"]


def parse_pi_quota(
    provider: str, payload: dict[str, Any], observed_at: float
) -> tuple[QuotaReading, ...]:
    """Convert only recognized fields, keeping distinct account and model pools separate.

    Execution flow:
        identify native response --> decode each meter independently
            --> validate units and reset timestamps --> retain one reading per pool
    """
    source = f"pi.{provider}.account"
    readings: list[QuotaReading] = []

    def amount(
        value: object,
        unit: object,
        kind: Literal["balance", "organization", "key", "plan"] = "balance",
        pool: str = "",
        reset: object = None,
    ) -> None:
        """Record a native balance with its original currency or allowance unit."""
        remaining = number(value)
        if remaining is None or not isinstance(unit, str):
            return
        with suppress(ValueError, OSError, OverflowError):
            readings.append(
                QuotaAmount(
                    source=source,
                    limit_id=pool or provider,
                    observed_at=observed_at,
                    kind=kind,
                    unit=unit,
                    remaining=remaining,
                    resets_at=timestamp(reset),
                )
            )

    def window(minutes: int, used: object, reset: object, pool: str = "") -> None:
        """Record a reported percentage, independent of elapsed time or local spend."""
        value = number(used)
        if value is None or not 0 <= value <= 100:
            return
        with suppress(ValueError, OSError, OverflowError):
            readings.append(
                SubscriptionWindow(
                    source=source,
                    limit_id=pool or provider,
                    observed_at=observed_at,
                    window_minutes=minutes,
                    remaining_percent=100 - value,
                    resets_at=timestamp(reset),
                )
            )

    if payload.get("error") or payload.get("success") is False or payload.get("ok") is False:
        return ()
    data = mapping(payload.get("data"))
    if provider == "radius":
        amount(
            mapping(payload.get("balance")).get("available"),
            payload.get("currency"),
            "organization",
        )
    elif provider == "openrouter":
        amount(data.get("limit_remaining"), "USD", "key")
        credits, used = number(data.get("total_credits")), number(data.get("total_usage"))
        if credits is not None and used is not None:
            amount(credits - used, "USD")
    elif provider == "deepseek":
        for row in rows(payload.get("balance_infos")):
            amount(row.get("total_balance"), row.get("currency"))
    elif provider == "vercel-ai-gateway":
        amount(payload.get("balance"), "USD", "organization")
    elif provider in ("moonshotai", "moonshotai-cn"):
        amount(data.get("available_balance"), "CNY" if provider.endswith("-cn") else "USD")
    elif provider == "xiaomi":
        for row in rows(payload.get("balance_infos")):
            available, frozen = (
                number(row.get("total_available")),
                number(row.get("frozen_balance", 0)),
            )
            if available is not None and frozen is not None:
                amount(available - frozen, row.get("currency"))
    elif provider.startswith("xiaomi-token-plan-"):
        amount(mapping(payload.get("quota")).get("remaining_credits"), "credits", "plan")
    elif provider == "opencode-go":
        usage = mapping(payload.get("usage"))
        for period, duration in (("rolling", 300), ("weekly", 10080)):
            row = mapping(usage.get(period))
            window(duration, row.get("percent"), row.get("resetsAt"))
        month = mapping(usage.get("monthly"))
        if (percent := number(month.get("percent"))) is not None:
            amount(100 - percent, "percent", "plan", "monthly", month.get("resetsAt"))
    elif provider.startswith("zai"):
        for row in rows(data.get("limits")):
            if row.get("type") not in ("TOKENS_LIMIT", "CREDIT_LIMIT"):
                continue
            length = (row.get("unit"), row.get("number"))
            if length in ((3, 5), (6, 1)):
                window(
                    300 if length == (3, 5) else 10080,
                    row.get("percentage"),
                    row.get("nextResetTime"),
                    str(row["type"]).lower(),
                )
    elif provider.startswith("minimax"):
        if mapping(payload.get("base_resp")).get("status_code", 0) != 0:
            return ()
        for row in rows(payload.get("model_remains", [payload])):
            model = str(row.get("model_name") or provider)
            for period, duration, end in (
                ("interval", 300, "end_time"),
                ("weekly", 10080, "weekly_end_time"),
            ):
                remaining = number(row.get(f"current_{period}_remaining_percent"))
                if remaining is not None:
                    window(duration, 100 - remaining, row.get(end), model)
    elif provider == "kimi-coding":
        usage = mapping(payload.get("usage"))
        for item in [
            *rows(payload.get("limits")),
            {"detail": usage, "window": {"duration": 7, "timeUnit": "TIME_UNIT_DAY"}},
        ]:
            detail = mapping(item.get("detail"))
            duration_spec = mapping(item.get("window"))
            factor = {"TIME_UNIT_MINUTE": 1, "TIME_UNIT_HOUR": 60, "TIME_UNIT_DAY": 1440}.get(
                str(duration_spec.get("timeUnit"))
            )
            length_value = number(duration_spec.get("duration"))
            total, remaining = number(detail.get("limit")), number(detail.get("remaining"))
            if not factor or not length_value or not (length_value * factor).is_integer():
                continue
            used = number(detail.get("used"))
            if remaining is None and total is not None and used is not None:
                remaining = total - used
            if total and total > 0 and remaining is not None and 0 <= remaining <= total:
                window(
                    int(length_value * factor),
                    100 * (1 - remaining / total),
                    detail.get("resetTime") or detail.get("resetAt"),
                )
    elif provider == "google-ai-ultra":
        amount(
            payload.get("remainingPercentage"),
            "percent",
            "plan",
            "monthly",
            payload.get("resetTime"),
        )
    elif provider == "github-copilot":
        snapshots = mapping(payload.get("quota_snapshots"))
        for name in ("premium_interactions", "chat", "completions"):
            quota = mapping(snapshots.get(name))
            if quota.get("unlimited") is True:
                continue
            amount(
                quota.get("percent_remaining"),
                "percent",
                "plan",
                name,
                payload.get("quota_reset_date_utc"),
            )
    elif provider == "anthropic":
        for name, duration in (
            ("five_hour", 300),
            ("seven_day", 10080),
            ("seven_day_opus", 10080),
            ("seven_day_sonnet", 10080),
        ):
            row = mapping(payload.get(name))
            window(
                duration,
                row.get("utilization"),
                row.get("resets_at"),
                name.removeprefix("seven_day_") if name.startswith("seven_day_") else provider,
            )
    elif provider == "openai-codex":
        for entry in [payload, *rows(payload.get("additional_rate_limits"))]:
            rate = mapping(entry.get("rate_limit"))
            pool = provider if entry is payload else str(entry.get("limit_name") or "")
            if not pool:
                continue
            if entry is not payload and pool.casefold() == provider:
                pool = f"additional-{pool}"
            for key in ("primary_window", "secondary_window"):
                row = mapping(rate.get(key))
                seconds = number(row.get("limit_window_seconds"))
                if seconds and seconds > 0 and seconds % 60 == 0:
                    window(int(seconds / 60), row.get("used_percent"), row.get("reset_at"), pool)
    return latest_subscription_windows(readings)


def mapping(value: object) -> dict[str, Any]:
    """Treat absent or malformed optional response objects as empty."""
    return value if isinstance(value, dict) else {}


def number(value: object) -> float | None:
    """Accept finite JSON numbers and decimal strings, excluding booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    if isinstance(value, str) and not re.fullmatch(r"-?[0-9]+(?:[.][0-9]+)?", value):
        return None
    with suppress(ValueError, OverflowError):
        result = float(value)
        if math.isfinite(result):
            return result
    return None


def timestamp(value: object) -> int | None:
    """Parse Unix seconds, milliseconds, or an ISO timestamp with a timezone."""
    raw = number(value)
    if raw is None:
        return reset_timestamp(value)
    return int(raw / 1000 if raw >= 1_000_000_000_000 else raw)

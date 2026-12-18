# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Backend account probing, interactive sign-in launcher, and budget/role spec parsers."""

from __future__ import annotations

import re
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, cast

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.account_profiles import (
    FILE_PROFILE_HARNESSES,
    auto_snapshot_current_profile,
    inspect_local_harness_account,
)
from forersi.agent_runtimes.quota_monitor import visible_windows
from forersi.agent_runtimes.quota_pools import quota_pools
from forersi.agent_runtimes.usage import SessionUsageSummary
from forersi.agent_runtimes.usage_store import QuotaAmount, QuotaReading, SubscriptionWindow
from forersi.config import AgentHarness, ReasoningEffort
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.exploration_pool import format_seconds
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.task_state import normalize_budget_harness_key

from .agent_team_graph import QuotaNoticeSnapshot
from .i18n import COLOR_AMBER, COLOR_GREEN, PauseDiagnostic, display_harness_badge

COLOR_SLATE = "#64748b"

__all__ = [
    "ALL_HARNESS_KEYS",
    "DEFAULT_HARNESS_MODELS",
    "LEAD_REVIEW_ROLES",
    "HarnessAccountStatus",
    "build_interactive_login_script",
    "count_active_role_slots",
    "format_allocation_spec",
    "format_duration_input",
    "format_subscription_quota",
    "format_token_input",
    "mask_email_short",
    "parse_duration_input",
    "parse_role_allocations_spec",
    "parse_token_input",
    "parse_usd_input",
    "probe_harness_account_status",
    "resolve_paused_quota_harnesses",
]

ALL_HARNESS_KEYS: tuple[str, ...] = ("antigravity", "codex", "claude", "pi")
HARNESS_PROVIDER_LABELS: dict[str, tuple[str, str]] = {
    "antigravity": ("Google Antigravity (agy)", "Google Antigravity (agy)"),
    "codex": ("OpenAI Codex", "OpenAI Codex"),
    "claude": ("Claude Code", "Claude Code"),
    "pi": ("Pi Agent", "Pi Agent"),
}
DEFAULT_HARNESS_MODELS: dict[str, str] = {
    "antigravity": "gemini-4-neon",
    "codex": "gpt-5.4",
    "claude": "claude-sonnet-4-6",
    "pi": "gpt-5.4",
}
LEAD_REVIEW_ROLES: frozenset[str] = frozenset(
    {"coordinator", "supervisor", "maintainer", "checker", "watchdog", "auditor"}
)
VALID_EFFORTS: frozenset[str] = frozenset(
    {"off", "minimal", "low", "medium", "high", "xhigh", "max"}
)
UNLIMITED_TOKENS: frozenset[str] = frozenset(
    {"", "none", "null", "unlimited", "inf", "∞", "不限", "无", "无限"}
)
DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([dhms]?)", flags=re.IGNORECASE)
ALLOC_TOKEN_RE = re.compile(
    r"^\s*(?:([a-zA-Z0-9_-]+)\s*[/:\s]\s*)?([^\s@x×*]+)"
    r"(?:\s*@\s*([a-zA-Z0-9_-]+))?"
    r"(?:\s*(?:[x×*]\s*)?(unlimited|∞|\d+))?\s*$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class HarnessAccountStatus:
    """Fast local CLI installation and sign-in snapshot for one agent backend."""

    harness: str
    provider_title: str
    status_badge: str
    status_color: str
    cli_installed: bool
    signed_in: bool


def probe_harness_account_status(
    harness_key: str,
    *,
    is_zh: bool,
    quota_notice: QuotaNoticeSnapshot | None = None,
    pause_diag: PauseDiagnostic | None = None,
    paused_on_quota: bool | None = None,
) -> HarnessAccountStatus:
    """Inspect local CLI binary and credential metadata in `<3ms` without spawning subprocesses.

    Flow:
        normalize `harness_key` --> `inspect_local_harness_account`
          +-- neither CLI nor credentials --> `Not installed`
          +-- signed in -------------------> snapshot profile + combine identity with quota badge
          +--------------------------------> `Not signed in`
    """
    normalized_harness = normalize_budget_harness_key(harness_key)
    en_title, zh_title = HARNESS_PROVIDER_LABELS.get(
        normalized_harness,
        (normalized_harness, normalized_harness),
    )
    provider_title = zh_title if is_zh else en_title
    effective_paused_on_quota = (
        paused_on_quota
        if paused_on_quota is not None
        else (normalized_harness in resolve_paused_quota_harnesses(pause_diag=pause_diag))
    )
    snapshot = inspect_local_harness_account(normalized_harness)

    if not snapshot.cli_installed and not snapshot.signed_in:
        return HarnessAccountStatus(
            normalized_harness,
            provider_title,
            "○ 未安装" if is_zh else "○ Not installed",
            COLOR_SLATE,
            False,
            False,
        )

    if snapshot.signed_in:
        if normalized_harness in FILE_PROFILE_HARNESSES:
            auto_snapshot_current_profile(normalized_harness)
        uses_api_key_label = (
            normalized_harness != "pi" and snapshot.has_api_key and not snapshot.has_oauth
        )
        base_label = (
            ("✓ API Key" if uses_api_key_label else "✓ 已登录")
            if is_zh
            else ("✓ API key" if uses_api_key_label else "✓ Signed in")
        )
        status_badge, status_color = format_signed_in_badge(
            is_zh=is_zh,
            base_label=base_label,
            email=snapshot.identity,
            quota_notice=quota_notice,
            paused_on_quota=effective_paused_on_quota,
        )
        return HarnessAccountStatus(
            normalized_harness,
            provider_title,
            status_badge,
            status_color,
            snapshot.cli_installed,
            True,
        )

    return HarnessAccountStatus(
        normalized_harness,
        provider_title,
        "○ 未登录" if is_zh else "○ Not signed in",
        COLOR_AMBER,
        snapshot.cli_installed,
        False,
    )


def resolve_paused_quota_harnesses(
    *,
    pause_diag: PauseDiagnostic | None,
    latest_revision: TaskRevision | None = None,
    default_harness: str = "agy",
    stop_reason: str | None = None,
) -> set[str]:
    """Resolve which normalized harness key(s) currently have an active (`quota != 0`) quota block."""
    if pause_diag is None or pause_diag.kind != "quota" or pause_diag.quota_reset_due:
        return set()
    matched: set[str] = set()
    combined = " ".join(
        part
        for part in (
            stop_reason or "",
            pause_diag.title,
            pause_diag.detail,
            pause_diag.exhausted_model or "",
        )
        if part
    ).lower()
    exhausted_model = (pause_diag.exhausted_model or "").strip().lower()
    fallback_harness = normalize_budget_harness_key(default_harness)

    saw_zeroed_match = False
    if latest_revision is not None:
        for allocations in latest_revision.task_submission.agent_team.roles.values():
            for allocation in allocations:
                alloc_harness = normalize_budget_harness_key(allocation.harness or fallback_harness)
                alloc_model = (allocation.model or "").strip().lower()
                if (
                    exhausted_model
                    and alloc_model
                    and (
                        alloc_model == exhausted_model
                        or alloc_model.endswith(f"/{exhausted_model}")
                        or exhausted_model.endswith(f"/{alloc_model}")
                    )
                ):
                    if allocation.quota != 0:
                        matched.add(alloc_harness)
                    else:
                        saw_zeroed_match = True
    if saw_zeroed_match and not matched:
        return set()

    if any(token in combined for token in ("antigravity", "agy/", " agy ")):
        matched.add("antigravity")
    if any(token in combined for token in ("codex", "chatgpt")):
        matched.add("codex")
    if any(token in combined for token in ("claude code", "claude_code", "anthropic")):
        matched.add("claude")
    if any(token in combined for token in ("pi agent", "pi/")):
        matched.add("pi")

    if not matched:
        if any(token in combined for token in ("gemini", "claude-sonnet-5", "claude-opus-5")):
            matched.add("antigravity")
        elif any(token in combined for token in ("gpt-", "o3", "o4")):
            matched.add(fallback_harness if fallback_harness in ("codex", "pi") else "codex")
        elif "claude-" in combined:
            matched.add(
                fallback_harness
                if fallback_harness in ("claude", "pi", "antigravity")
                else "claude"
            )
        else:
            matched.add(fallback_harness)
    return matched


def build_interactive_login_script(
    harness_key: str,
    *,
    is_zh: bool,
    term_session: str | None = None,
    pane_key: str | None = None,
) -> list[str]:
    """Build a self-contained interactive login command that auto-returns to `Work progress`."""
    normalized_harness = normalize_budget_harness_key(harness_key)
    badge = display_harness_badge(normalized_harness)
    banner_msg = (
        f"── 账号登录 / 切换 ({badge}) ──\n按 Ctrl+C 可随时取消并自动返回工作进展。\n"
        if is_zh
        else f"── Account Sign-In / Switch ({badge}) ──\n"
        "Press Ctrl+C anytime to cancel and return automatically to Work progress.\n"
    )
    done_msg = (
        "\n✓ 已完成登录，按回车返回工作进展…"
        if is_zh
        else "\n✓ Sign-in finished. Press Enter to return to Work progress…"
    )
    code = f"""
import asyncio, json, subprocess, sys
from pathlib import Path
from tempfile import TemporaryDirectory
from forersi.config import user_state_dir
from forersi.agent_runtimes import get_agent_runtime_class
from forersi.agent_runtimes.account_profiles import (
    AUTH_PROBE_CACHE_FILENAME,
    auto_snapshot_current_profile,
)
from forersi.utils.paths import stage_runtime_asset
from forersi.utils.terminal import call_terminal_rpc

harness_name = {normalized_harness!r}
term_session = {term_session!r}
pane_key = {pane_key!r}

async def return_to_progress() -> None:
    if not term_session:
        return
    try:
        listing = await call_terminal_rpc(term_session, "pane.list", {{}})
        panes = (listing or {{}}).get("panes", []) if isinstance(listing, dict) else []
        work_progress_id = None
        self_pane_id = None
        for pane_entry in panes:
            if not isinstance(pane_entry, dict):
                continue
            pane_id = pane_entry.get("pane_id")
            managed_key = str(pane_entry.get("managed_key") or pane_entry.get("key") or "")
            if managed_key == "forersi.work-progress":
                work_progress_id = pane_id
            elif pane_key and managed_key == pane_key:
                self_pane_id = pane_id
        if work_progress_id:
            await call_terminal_rpc(term_session, "pane.focus", {{"pane_id": work_progress_id}})
        if self_pane_id:
            await call_terminal_rpc(term_session, "pane.close", {{"pane_id": self_pane_id}})
    except Exception:
        pass

async def main() -> None:
    print({banner_msg!r}, flush=True)
    cancelled = False
    try:
        runtime_class = get_agent_runtime_class(harness_name)
        executable = await runtime_class.ensure_installed()
        if harness_name == "antigravity":
            return_code = subprocess.call([str(executable), "acp", "--login"])
            if return_code == 0:
                try:
                    subprocess.run(
                        [str(executable), "models"],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=8,
                        check=False,
                    )
                except Exception:
                    pass
        elif harness_name == "codex":
            return_code = subprocess.call([str(executable), "login"])
        elif harness_name == "claude":
            return_code = subprocess.call([str(executable), "auth", "login"])
        else:
            from forersi.agent_runtimes.pi import runtime as pi_module
            return_code = 0
            with TemporaryDirectory(prefix="forersi-pi-login-") as temp_dir:
                choice_file = Path(temp_dir) / "choice.json"
                selector_command = [
                    str(executable), "--offline", "--no-session", "--no-approve", "--no-tools",
                    "--no-mcp", "--no-skills", "--no-prompt-templates", "--no-context-files",
                    "--no-extensions", "--extension",
                    str(stage_runtime_asset(Path(pi_module.__file__).resolve().with_name("login.ts"), "pi")),
                    "--forersi-login-output", str(choice_file),
                ]
                if subprocess.call(selector_command) == 0 and choice_file.is_file():
                    choice_payload = json.loads(choice_file.read_bytes())
                    login_command = [str(executable), "auth", "login", str(choice_payload["provider"])]
                    if choice_payload.get("api_key"):
                        login_command.append("--api-key")
                    return_code = subprocess.call(login_command)
                else:
                    cancelled = True
        if return_code in (-2, 130):
            cancelled = True
        if return_code == 0:
            auto_snapshot_current_profile(harness_name)
        state_directory = user_state_dir()
        for filename in (AUTH_PROBE_CACHE_FILENAME, "agy_headless_auth.json"):
            try:
                (state_directory / filename).unlink(missing_ok=True)
            except OSError:
                pass
        if not cancelled and (not term_session or return_code != 0):
            prompt_msg = (
                (
                    f"\\n! 登录未完成 (退出码 {{return_code}})，按回车返回工作进展…"
                    if {is_zh!r}
                    else f"\\n! Sign-in exited with code {{return_code}}. Press Enter to return to Work progress…"
                )
                if return_code != 0
                else {done_msg!r}
            )
            try:
                input(prompt_msg)
            except (EOFError, KeyboardInterrupt):
                pass
    except KeyboardInterrupt:
        pass
    finally:
        await return_to_progress()

try:
    asyncio.run(main())
except KeyboardInterrupt:
    pass
"""
    return [sys.executable, "-P", "-c", code.strip()]


def parse_role_allocations_spec(
    raw: str,
    *,
    default_harness: str,
    prior_allocations: list[AgentAllocation],
) -> list[AgentAllocation]:
    """Parse `harness/model@effort x quota, ...` back into validated `AgentAllocation` entries."""
    chunks = [chunk.strip() for chunk in re.split(r"[,;]+", raw) if chunk.strip()]
    if not chunks:
        raise ValueError("Each role requires at least one model allocation.")
    default_effort: ReasoningEffort = prior_allocations[0].effort if prior_allocations else "high"
    default_subagents = prior_allocations[0].max_subagents if prior_allocations else None
    parsed_allocations: list[AgentAllocation] = []
    for chunk in chunks:
        match = ALLOC_TOKEN_RE.match(chunk)
        if match is None:
            raise ValueError(
                f"Cannot parse allocation {chunk!r} (expected e.g. agy/gemini-4-neon@high x 3)"
            )
        raw_harness, raw_model, raw_effort, raw_quota = match.groups()
        harness_badge = display_harness_badge(raw_harness or default_harness)
        canonical_harness = canonical_harness_name(
            "agy" if harness_badge == "agy" else harness_badge
        )
        harness_value: AgentHarness = (
            "agy" if canonical_harness == "antigravity" else canonical_harness
        )
        effort_text = (raw_effort or default_effort).strip().lower()
        if effort_text not in VALID_EFFORTS:
            raise ValueError(
                f"Unknown effort {effort_text!r} in {chunk!r} (valid: {', '.join(sorted(VALID_EFFORTS))})"
            )
        quota_value: int | str
        if raw_quota is None:
            quota_value = 1
        elif raw_quota.lower() in ("unlimited", "∞"):
            quota_value = "unlimited"
        else:
            quota_value = int(raw_quota)
        subagent_cap = next(
            (prior.max_subagents for prior in prior_allocations if prior.model == raw_model),
            default_subagents,
        )
        parsed_allocations.append(
            AgentAllocation(
                harness=harness_value,
                model=raw_model.strip(),
                effort=cast("ReasoningEffort", effort_text),
                quota=cast("Any", quota_value),
                max_subagents=subagent_cap,
            )
        )
    return parsed_allocations


def format_allocation_spec(
    allocations: list[AgentAllocation],
    *,
    default_harness: str,
) -> str:
    """Format role `AgentAllocation` list into concise human syntax (`agy/model@high x 3`)."""
    parts: list[str] = []
    for allocation in allocations:
        harness_display = display_harness_badge(allocation.harness or default_harness)
        quota_display = "∞" if allocation.quota == "unlimited" else str(allocation.quota)
        parts.append(f"{harness_display}/{allocation.model}@{allocation.effort} x {quota_display}")
    return ", ".join(parts)


def count_active_role_slots(allocations: Sequence[AgentAllocation]) -> str:
    """Return total active (`quota != 0`) concurrency across `allocations` (`'4'` or `'∞'`)."""
    total_slots = 0
    for allocation in allocations:
        if allocation.quota == "unlimited":
            return "∞"
        total_slots += max(0, int(allocation.quota))
    return str(total_slots)


def parse_duration_input(raw: str) -> float | None:
    """Parse human duration text (`6h`, `90m`, `1h30m`, `21600`, or blank/`不限`) into seconds."""
    cleaned = raw.strip().lower()
    if cleaned in UNLIMITED_TOKENS:
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", cleaned):
        numeric_value = float(cleaned)
        if numeric_value <= 0:
            raise ValueError("Time budget must be positive or blank.")
        return numeric_value
    total_seconds = 0.0
    position = 0
    for match in DURATION_PART_RE.finditer(cleaned):
        if cleaned[position : match.start()].strip():
            raise ValueError(f"Invalid duration format: {raw!r} (examples: 6h, 90m, 1h30m)")
        position = match.end()
        amount = float(match.group(1))
        unit = (match.group(2) or "s").lower()
        multiplier = {"d": 86400.0, "h": 3600.0, "m": 60.0, "s": 1.0}[unit]
        total_seconds += amount * multiplier
    if cleaned[position:].strip() or total_seconds <= 0:
        raise ValueError(f"Invalid duration format: {raw!r} (examples: 6h, 90m, 1h30m)")
    return round(total_seconds, 1)


def parse_usd_input(raw: str) -> float | None:
    """Parse USD amount (`800`, `$800`, `1250.5`, or blank/`不限`) into a positive float."""
    cleaned = raw.strip().lower().lstrip("$").replace(",", "").strip()
    if cleaned in UNLIMITED_TOKENS:
        return None
    try:
        numeric_value = float(cleaned)
    except ValueError as exc:
        raise ValueError(f"Invalid USD budget: {raw!r}") from exc
    if numeric_value <= 0:
        raise ValueError("USD budget must be greater than 0 or blank.")
    return round(numeric_value, 4)


def parse_token_input(raw: str) -> int | None:
    """Parse token cap (`500M`, `2B`, `800K`, `500000000`, or blank/`不限`) into an integer."""
    cleaned = raw.strip().lower().replace(",", "").strip()
    if cleaned in UNLIMITED_TOKENS:
        return None
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([kmb]?)", cleaned)
    if match is None:
        raise ValueError(f"Invalid token budget: {raw!r} (examples: 500M, 2B)")
    amount = float(match.group(1))
    suffix = match.group(2)
    multiplier = {"": 1, "k": 1_000, "m": 1_000_000, "b": 1_000_000_000}[suffix]
    total_tokens = round(amount * multiplier)
    if total_tokens <= 0:
        raise ValueError("Token budget must be greater than 0 or blank.")
    return total_tokens


def format_duration_input(seconds: float | None) -> str:
    """Format seconds into compact editable text (`6h`, `1h30m`, or empty string when unlimited)."""
    if seconds is None or seconds <= 0:
        return ""
    rounded_seconds = round(seconds)
    if rounded_seconds % 3600 == 0:
        return f"{rounded_seconds // 3600}h"
    if rounded_seconds % 60 == 0:
        hours, remaining_minutes = divmod(rounded_seconds // 60, 60)
        return f"{hours}h{remaining_minutes}m" if hours > 0 else f"{remaining_minutes}m"
    return format_seconds(rounded_seconds)


def format_token_input(tokens: int | None) -> str:
    """Format token budget into compact editable text (`500M`, `2B`, or empty string)."""
    if tokens is None or tokens <= 0:
        return ""
    if tokens % 1_000_000_000 == 0:
        return f"{tokens // 1_000_000_000}B"
    if tokens % 1_000_000 == 0:
        return f"{tokens // 1_000_000}M"
    if tokens % 1_000 == 0:
        return f"{tokens // 1_000}K"
    return str(tokens)


def mask_email_short(email: str) -> str:
    """Format account email without hiding distinguishing prefixes (`<= 34` chars shown in full)."""
    cleaned = email.strip()
    if len(cleaned) <= 34:
        return cleaned
    if "@" not in cleaned:
        return cleaned[:31] + "…"
    local_part, domain_part = cleaned.split("@", 1)
    keep_length = max(8, 33 - len(domain_part) - 2)
    prefix = local_part[:keep_length] + "…" if len(local_part) > keep_length else local_part
    return f"{prefix}@{domain_part}"


def format_subscription_quota(
    summary: SessionUsageSummary,
    *,
    is_zh: bool,
    accounts: tuple[QuotaReading, ...] = (),
    statuses: Mapping[str, str] | None = None,
    owners: Mapping[str, str] | None = None,
) -> str:
    """Show session observations separately from the current login and task spending caps."""
    now = time.time()
    lines = []
    for harness, status in sorted((statuses or {}).items()):
        if status == "checking":
            label = "正在查询当前账号…" if is_zh else "checking current account…"
        else:
            label = "当前账号余量未知" if is_zh else "current account quota unknown"
        lines.append(f"{harness.replace('.', '/', 1)}  {label}")
    windows = visible_windows(summary.subscription_windows, accounts)
    for group in quota_pools(windows, owners or {}):
        window = group.reading
        source = window.harness
        pool = source if window.limit_id == source else f"{source}/{window.limit_id}"
        origin = ""
        if group.shared_routes:
            native, pi = group.shared_routes
            title = "Codex" if native == "codex" else "Claude Code"
            origin = "Pi" if source == "pi" else title
            paths = f"{title} + Pi/{pi.removeprefix('pi.')}"
            if group.scope:
                paths += f" ({group.scope.title()})"
            pool = f"共享额度池 · {paths}" if is_zh else f"Shared pool · {paths}"
        elif window.source.startswith("pi.") and window.source.endswith(".account"):
            provider = window.source[3:-8]
            pool = (
                f"pi/{provider}"
                if window.limit_id == provider
                else f"pi/{provider}/{window.limit_id}"
            )
        if isinstance(window, SubscriptionWindow):
            minutes = window.window_minutes
            if minutes % 1440 == 0:
                duration = f"{minutes // 1440}d"
            elif minutes % 60 == 0:
                duration = f"{minutes // 60}h"
            else:
                duration = f"{minutes}m"
        else:
            duration = {
                "balance": "账户余额" if is_zh else "balance",
                "organization": "组织余额" if is_zh else "organization balance",
                "key": "密钥上限" if is_zh else "key allowance",
                "rate": "速率限制" if is_zh else "rate limit",
                "plan": "套餐" if is_zh else "plan",
            }[window.kind]
        if source == "antigravity":
            family = window.limit_id.rsplit("-", 1)[0]
            label = {"3p": "Claude/GPT", "gemini": "Gemini"}.get(family, window.limit_id)
            pool = f"{source}/{label}"
        observed = datetime.fromtimestamp(window.observed_at).strftime("%m-%d %H:%M")
        if window.expired(now):
            balance = "已过期，余量未知" if is_zh else "expired, quota unknown"
        else:
            if isinstance(window, QuotaAmount) and window.unit != "percent":
                unit = window.unit
                if is_zh:
                    unit = {
                        "requests": "次请求",
                        "input-tokens": "输入 Token",
                        "output-tokens": "输出 Token",
                        "tokens": "Token",
                        "credits": "点数",
                    }.get(unit, unit)
                label = f"{window.remaining:,.8f}".rstrip("0").rstrip(".")
                if 0 < abs(window.remaining) < 0.00000001:
                    label = f"{window.remaining:g}"
                amount = f"{label} {unit}"
            else:
                percent = (
                    window.remaining_percent
                    if isinstance(window, SubscriptionWindow)
                    else window.remaining
                )
                amount = f"{round(percent, 2):g}%"
                if 0 < percent < 0.01:
                    amount = "<0.01%"
                elif 99.99 < percent < 100:
                    amount = ">99.99%"
            balance = f"剩余 {amount}" if is_zh else f"{amount} left"
        if window.resets_at is not None:
            reset = datetime.fromtimestamp(window.resets_at).strftime("%m-%d %H:%M")
            reset_label = f"{reset} 重置" if is_zh else f"reset {reset}"
        elif isinstance(window, QuotaAmount) and window.kind in ("balance", "organization", "key"):
            reset_label = ""
        else:
            reset_label = "重置时间未知" if is_zh else "reset unknown"
        if origin:
            stamp = f"{origin} 查询于 {observed}" if is_zh else f"{origin} checked {observed}"
        elif window.source.endswith(".account"):
            stamp = f"当前账号查询于 {observed}" if is_zh else f"current account checked {observed}"
        else:
            stamp = f"会话记录于 {observed}" if is_zh else f"session observed {observed}"
        lines.append(
            "    ".join(filter(None, (f"{pool}  {duration} {balance}", reset_label, stamp)))
        )
    return "\n".join(lines)


def format_signed_in_badge(
    *,
    is_zh: bool,
    base_label: str,
    email: str,
    quota_notice: QuotaNoticeSnapshot | None,
    paused_on_quota: bool,
) -> tuple[str, str]:
    """Build a clear status badge preserving both login identity and active quota state."""
    email_suffix = f" ({mask_email_short(email)})" if email else ""
    if quota_notice is None and not paused_on_quota:
        return (f"{base_label}{email_suffix}", COLOR_GREEN)
    has_healthy_fallback = (
        quota_notice is not None
        and not quota_notice.whole_harness
        and bool(quota_notice.active_fallbacks)
        and not paused_on_quota
    )
    if has_healthy_fallback:
        tag = "部分限流，已接力" if is_zh else "partial quota, failover active"
        detail = f" ({mask_email_short(email)} · {tag})" if email else f" ({tag})"
        return (f"{base_label}{detail}", COLOR_GREEN)
    tag = "额度用尽，需处理" if is_zh else "quota out, action needed"
    return (f"{base_label}{email_suffix} ({tag})", COLOR_AMBER)

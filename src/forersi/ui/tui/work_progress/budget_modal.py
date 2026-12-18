# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-LLM modal hub for backend accounts, multi-subscription profiles, role models, and budgets."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from time import time
from typing import ClassVar

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, ItemGrid, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, Static

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.account_profiles import (
    AUTH_PROBE_CACHE_FILENAME,
    FILE_PROFILE_HARNESSES,
    SavedAccountProfile,
    activate_account_profile,
    auto_snapshot_current_profile,
    claude_account_path,
    list_account_profiles,
    read_json_dict,
    save_current_account_profile,
)
from forersi.agent_runtimes.installation import find_installed_cli
from forersi.agent_runtimes.quota_monitor import refresh_account
from forersi.agent_runtimes.usage import (
    SessionUsageSummary,
    TokenUsage,
    collect_session_usage,
    format_token_count,
    format_usd,
)
from forersi.config import (
    AgentConfig,
    UiLanguage,
    WorkflowConfig,
    user_state_dir,
)
from forersi.utils.paths import write_private_text
from forersi.utils.terminal import call_terminal_rpc, ensure_terminal_pane, run_terminal
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.exploration_pool import format_seconds
from forersi.workflow_runtimes.quota_recovery import (
    is_quota_auto_resume_enabled,
    spawn_detached_host_guardian,
    spawn_detached_quota_resume_watcher,
    stop_detached_recovery_helpers,
)
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.task import HarnessBudget, Task
from forersi.workflow_runtimes.task_state import normalize_budget_harness_key
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

from .agent_team_graph import QuotaNoticeSnapshot
from .budget_specs import (
    ALL_HARNESS_KEYS,
    DEFAULT_HARNESS_MODELS,
    LEAD_REVIEW_ROLES,
    HarnessAccountStatus,
    build_interactive_login_script,
    count_active_role_slots,
    format_account_quota,
    format_allocation_spec,
    format_duration_input,
    format_token_input,
    mask_email_short,
    parse_duration_input,
    parse_role_allocations_spec,
    parse_token_input,
    parse_usd_input,
    probe_harness_account_status,
    resolve_paused_quota_harnesses,
)
from .i18n import (
    COLOR_AMBER,
    COLOR_ROSE,
    PauseDiagnostic,
    display_harness_badge,
    localize_role_noun,
)

__all__ = [
    "BudgetHarnessModal",
    "BudgetModalOutcome",
    "HarnessAccountStatus",
    "SavedProfileButton",
    "format_allocation_spec",
    "mask_email_short",
    "parse_duration_input",
    "parse_role_allocations_spec",
    "parse_token_input",
    "parse_usd_input",
    "probe_harness_account_status",
    "resolve_paused_quota_harnesses",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class BudgetModalOutcome:
    """Result returned to `WorkProgressApp` when `BudgetHarnessModal` closes."""

    saved: bool
    resume_requested: bool
    message: str = ""
    target_session_dir: Path | None = None
    switch_session_dir: Path | None = None


class BudgetHarnessModal(ModalScreen[BudgetModalOutcome | None]):
    """Zero-LLM modal hub for backend accounts, saved subscription profiles, role models, and budgets."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel", "Cancel", show=False),
        Binding("b", "cancel", "Cancel", show=False),
    ]

    DEFAULT_CSS = """
    BudgetHarnessModal {
        align: center middle;
        background: transparent;
    }
    #budget-dialog {
        width: 116;
        max-width: 98%;
        height: auto;
        max-height: 92%;
        background: $background;
        color: $text;
        border: round #cbd5e1;
        padding: 1 2;
    }
    #budget-title-row {
        height: 1;
        margin-bottom: 1;
        align-vertical: middle;
    }
    #budget-title {
        width: 1fr;
        min-width: 0;
        overflow: hidden;
        text-wrap: nowrap;
        text-overflow: ellipsis;
        text-style: bold;
    }
    #budget-banner {
        margin-bottom: 1;
    }
    #budget-scroll {
        height: auto;
        max-height: 36;
    }
    .section-header-row {
        height: 1;
        margin-top: 1;
        margin-bottom: 1;
        align-vertical: middle;
    }
    .section-title {
        width: 1fr;
        min-width: 0;
        overflow: hidden;
        text-wrap: nowrap;
        text-overflow: ellipsis;
        text-style: bold;
    }
    .field-row {
        height: 1;
        margin-bottom: 1;
        align-vertical: middle;
    }
    .account-row {
        height: 1;
        margin-bottom: 1;
        align-vertical: middle;
    }
    .profile-row {
        height: auto;
        margin-bottom: 1;
    }
    .account-provider {
        width: 22;
        min-width: 0;
        overflow: hidden;
        text-wrap: nowrap;
        text-overflow: ellipsis;
        height: 1;
        text-style: bold;
        content-align: left middle;
    }
    .account-status {
        width: 1fr;
        min-width: 0;
        height: 1;
        overflow: hidden;
        content-align: left middle;
    }
    .field-label {
        width: 16;
        color: $text-muted;
        content-align: left middle;
        height: 1;
    }
    .cap-row {
        height: 1;
        margin-bottom: 1;
        align-vertical: middle;
    }
    .cap-label {
        width: 26;
        color: $text-muted;
        height: 1;
        content-align: left middle;
    }
    .account-quota {
        display: none;
        margin: 0 0 1 2;
    }

    #per-backend-caps-box {
        height: auto;
        margin-bottom: 1;
    }
    BudgetHarnessModal Input,
    BudgetHarnessModal Input:hover,
    BudgetHarnessModal Input:focus,
    BudgetHarnessModal Input.-invalid,
    BudgetHarnessModal Input.-invalid:focus {
        height: 1;
        min-height: 1;
        border: none !important;
        padding: 0 1;
        background: #f1f5f9 !important;
        color: #0f172a !important;
        text-style: none;
    }
    BudgetHarnessModal Input:hover {
        background: #e2e8f0 !important;
        color: #0f172a !important;
    }
    BudgetHarnessModal Input:focus,
    BudgetHarnessModal Input.-invalid:focus {
        background: #dbeafe !important;
        color: #1e3a8a !important;
        text-style: bold;
    }
    BudgetHarnessModal Input > .input--placeholder {
        color: #64748b !important;
    }
    BudgetHarnessModal Button,
    BudgetHarnessModal Button:hover,
    BudgetHarnessModal Button:focus,
    BudgetHarnessModal Button.-active,
    BudgetHarnessModal Button.-default,
    BudgetHarnessModal Button:disabled {
        height: 1;
        min-height: 1;
        border: none !important;
        tint: transparent;
    }
    .compact-input {
        width: 18;
    }
    .harness-input {
        width: 16;
        margin-right: 1;
    }
    .role-input {
        width: 1fr;
    }
    .role-count {
        width: 4;
        height: 1;
        content-align: center middle;
        color: #1e3a8a;
        text-style: bold;
    }
    .quick-btn {
        min-width: 6;
        padding: 0 1;
        margin-left: 1;
        background: #f1f5f9 !important;
        color: #334155 !important;
        text-style: none;
    }
    .quick-btn:hover,
    .quick-btn:focus,
    .quick-btn.-active {
        background: #dbeafe !important;
        color: #1d4ed8 !important;
        text-style: bold;
    }
    .step-btn {
        width: 3;
        min-width: 3;
        padding: 0;
        margin-left: 1;
        background: #f1f5f9 !important;
        color: #334155 !important;
        text-style: bold;
    }
    .step-btn:hover,
    .step-btn:focus,
    .step-btn.-active {
        background: #dbeafe !important;
        color: #1d4ed8 !important;
    }
    .login-btn {
        width: 10;
        min-width: 10;
        padding: 0 1;
        margin-left: 1;
        background: #eff6ff !important;
        color: #1d4ed8 !important;
        text-style: bold;
    }
    .login-btn:hover,
    .login-btn:focus,
    .login-btn.-active {
        background: #2563eb !important;
        color: #ffffff !important;
    }
    .logout-slot {
        width: 10;
        min-width: 10;
        padding: 0 1;
        margin-left: 1;
        background: #f1f5f9 !important;
        color: #475569 !important;
    }
    .logout-slot:hover,
    .logout-slot:focus,
    .logout-slot.-active {
        background: #fee2e2 !important;
        color: #be123c !important;
        text-style: bold;
    }
    .logout-spacer {
        width: 10;
        min-width: 10;
        height: 1;
        margin-left: 1;
    }
    #budget-error {
        color: #e11d48;
        height: auto;
    }
    #budget-footer {
        height: 1;
        margin-top: 1;
        align-horizontal: right;
    }
    #budget-footer > Button {
        margin-left: 1;
        height: 1;
        padding: 0 2;
        border: none !important;
    }
    #btn-save-resume,
    #btn-save-live {
        background: #2563eb !important;
        color: #ffffff !important;
        text-style: bold;
    }
    #btn-save-resume:hover,
    #btn-save-resume:focus,
    #btn-save-resume.-active,
    #btn-save-live:hover,
    #btn-save-live:focus,
    #btn-save-live.-active {
        background: #1d4ed8 !important;
        color: #ffffff !important;
    }
    #btn-save-only {
        background: #f1f5f9 !important;
        color: #1e293b !important;
        text-style: bold;
    }
    #btn-save-only:hover,
    #btn-save-only:focus,
    #btn-save-only.-active {
        background: #dbeafe !important;
        color: #1d4ed8 !important;
    }
    #btn-cancel {
        background: transparent !important;
        color: #64748b !important;
    }
    #btn-cancel:hover,
    #btn-cancel:focus,
    #btn-cancel.-active {
        background: #f1f5f9 !important;
        color: #1e293b !important;
    }
    """

    def __init__(
        self,
        *,
        session_directory: Path,
        output_dir: Path,
        language: UiLanguage,
        usage_summary: SessionUsageSummary,
        workflow_state: WorkflowState | None,
        pause_diag: PauseDiagnostic | None,
        quota_notices: tuple[QuotaNoticeSnapshot, ...] = (),
        root_session_directory: Path | None = None,
        child_session_directories: Sequence[Path] = (),
    ) -> None:
        """Load task revision, account statuses, and saved subscription profiles for `session_directory`."""
        super().__init__()
        self.session_directory = session_directory.resolve()
        self.root_session_directory = (root_session_directory or session_directory).resolve()
        self.child_session_directories = tuple(path.resolve() for path in child_session_directories)
        self.output_dir = output_dir
        self.language = language
        self.usage_summary = usage_summary
        self.workflow_state = workflow_state
        self.pause_diag = pause_diag
        self.quota_notices = quota_notices
        self.task_store = Task(self.session_directory, auto_start_clock=False)
        self.latest_revision = self.task_store.current_task
        self.auto_resume_on_quota = is_quota_auto_resume_enabled(self.session_directory)
        self.default_harness = self.read_default_harness()
        self.role_keys: list[str] = (
            list(self.latest_revision.task_submission.agent_team.roles.keys())
            if self.latest_revision is not None
            else []
        )
        self.caps_expanded = bool(
            self.latest_revision is not None
            and self.latest_revision.task_submission.constraints.harness_budgets
        )
        paused_harnesses = self.current_paused_quota_harnesses()
        self.account_statuses: dict[str, HarnessAccountStatus] = {
            harness_key: probe_harness_account_status(
                harness_key,
                is_zh=(language == "zh"),
                quota_notice=next(
                    (notice for notice in quota_notices if notice.harness == harness_key),
                    None,
                ),
                pause_diag=pause_diag,
                paused_on_quota=(harness_key in paused_harnesses),
            )
            for harness_key in ALL_HARNESS_KEYS
        }

    def current_paused_quota_harnesses(self) -> set[str]:
        """Return the set of normalized harness keys currently paused on rolling quota."""
        workflow_record = WorkflowRunner.read_workflow_session(self.session_directory) or {}
        raw_stop_reason = str(workflow_record.get("stop_reason") or "").strip() or None
        return resolve_paused_quota_harnesses(
            pause_diag=self.pause_diag,
            latest_revision=self.latest_revision,
            default_harness=self.default_harness,
            stop_reason=raw_stop_reason,
        )

    @property
    def is_zh(self) -> bool:
        """Return `True` when the modal is rendering Simplified Chinese labels."""
        return self.language == "zh"

    def read_default_harness(self) -> str:
        """Read the session's primary `harness` key from `runtime/workflow.json`."""
        workflow_record = read_json_dict(
            WorkflowRunner.runtime_directory(self.session_directory)
            / WorkflowConfig.SESSION_RECORD_NAME
        )
        return str(workflow_record.get("harness") or AgentConfig.harness)

    def alternate_session_target(self) -> Path | None:
        """Return the active child session (when on outer RSI) or root session (when on child)."""
        if self.session_directory != self.root_session_directory:
            return self.root_session_directory
        for child_directory in self.child_session_directories:
            if child_directory != self.session_directory and child_directory.is_dir():
                return child_directory
        return None

    def render_account_status(self, harness_key: str) -> Text:
        """Render signed-in badge, email/provider identity, and cumulative spend for `harness_key`."""
        account_status = self.account_statuses[harness_key]
        harness_usage = self.usage_summary.by_harness.get(harness_key, TokenUsage())
        status_text = Text(no_wrap=True)
        status_text.append(
            account_status.status_badge,
            style=f"bold {account_status.status_color}",
        )
        if harness_usage.total_tokens > 0 or harness_usage.cost_usd > 0:
            status_text.append(
                f"   {format_usd(harness_usage.cost_usd)} · {format_token_count(harness_usage.total_tokens)}",
                style="dim",
            )
        return status_text

    def on_mount(self) -> None:
        """Consult the quota cache only when this panel is opened."""
        self.query_subscription_quota()

    def query_subscription_quota(self, *, force: bool = False) -> None:
        """Include signed-in alternatives even before the first task revision."""
        for harness in ALL_HARNESS_KEYS:
            self.query_account_quota(harness, force=force)

    def query_account_quota(self, harness: str, *, force: bool) -> None:
        """A profile change supersedes only this account's in-flight request."""
        status = self.account_statuses[harness]
        if not status.cli_installed or not status.signed_in:
            self.clear_account_quota(harness)
            return
        self.run_worker(
            self.show_account_quota(harness, time() if force else 0),
            group=f"account-quota-{harness}",
            exclusive=True,
        )

    def clear_account_quota(self, harness: str) -> None:
        """Cancel old queries and clear the row when a login disappears."""
        self.workers.cancel_group(self, f"account-quota-{harness}")
        self.query_one(f"#quota-{harness}", Static).display = False

    async def show_account_quota(self, harness: str, requested: float) -> None:
        """Show the account's own readings, without changing the task's usage or limits."""
        label = self.query_one(f"#quota-{harness}", Static)
        label.display = False

        def checking() -> None:
            label.update("正在查询额度…" if self.is_zh else "Checking quota…")
            label.display = True

        try:
            quota = await refresh_account(
                self.session_directory,
                harness,
                root_session_directory=self.root_session_directory,
                requested=requested,
                on_checking=checking,
            )
            if quota is None:
                label.display = False
                return
            text = format_account_quota(quota, is_zh=self.is_zh)
        except (OSError, ValueError, OverflowError):
            text = ""
        label.update(Text(text or ("额度未知" if self.is_zh else "Quota unknown")))
        label.display = True

    def caps_toggle_label(self) -> str:
        """Return the localized label for the collapsible per-backend cap section toggle."""
        if self.is_zh:
            return "− 收起分项限额" if self.caps_expanded else "+ 分项限额"
        return "− Hide per-backend caps" if self.caps_expanded else "+ Per-backend caps"

    def compose(self) -> ComposeResult:
        """Build the centered account, multi-subscription, role allocation, and budget dialog."""
        is_zh = self.is_zh
        session_label = WorkflowRunner.display_session_name(self.session_directory)
        title = (
            f"账号、模型与预算 ({session_label})"
            if is_zh
            else f"Accounts, Models & Budgets ({session_label})"
        )
        alternate_target = self.alternate_session_target()
        with Vertical(id="budget-dialog"):
            with Horizontal(id="budget-title-row"):
                yield Static(title, id="budget-title")
                if alternate_target is not None:
                    is_to_root = alternate_target == self.root_session_directory
                    alternate_label = WorkflowRunner.display_session_name(alternate_target)
                    switch_label = (
                        (
                            f"⇄ 父会话 {alternate_label}"
                            if is_to_root
                            else f"⇄ 子会话 {alternate_label}"
                        )
                        if is_zh
                        else (
                            f"⇄ Parent {alternate_label}"
                            if is_to_root
                            else f"⇄ Child {alternate_label}"
                        )
                    )
                    yield Button(switch_label, id="btn-switch-target-session", classes="quick-btn")
                yield Button(
                    "↻ 刷新状态" if is_zh else "↻ Refresh",
                    id="btn-refresh-auth",
                    classes="quick-btn",
                )
            if self.pause_diag is not None and self.pause_diag.kind in (
                "fault",
                "deadline",
                "budget",
            ):
                banner_color = COLOR_ROSE if self.pause_diag.kind == "fault" else COLOR_AMBER
                banner = Text()
                headline = self.pause_diag.short_masthead or self.pause_diag.title
                banner.append(f"! {headline}", style=f"bold {banner_color}")
                if self.pause_diag.kind == "fault" and self.pause_diag.detail:
                    separator = "：" if is_zh else ": "
                    banner.append(f"{separator}{self.pause_diag.detail}")
                yield Static(banner, id="budget-banner")

            submission = (
                self.latest_revision.task_submission if self.latest_revision is not None else None
            )
            normalized_harness_budgets: dict[str, HarnessBudget] = (
                {
                    normalize_budget_harness_key(raw_key): budget
                    for raw_key, budget in submission.constraints.harness_budgets.items()
                }
                if submission is not None
                else {}
            )

            with VerticalScroll(id="budget-scroll"):
                with Horizontal(classes="section-header-row"):
                    yield Static(
                        "1. 后端账号与多订阅切换"
                        if is_zh
                        else "1. Backend accounts & subscriptions",
                        classes="section-title",
                    )
                    if submission is not None:
                        yield Button(
                            self.caps_toggle_label(),
                            id="btn-toggle-backend-caps",
                            classes="quick-btn",
                        )

                for harness_key in ALL_HARNESS_KEYS:
                    account_status = self.account_statuses[harness_key]
                    login_label = (
                        ("换号" if account_status.signed_in else "登录")
                        if is_zh
                        else ("Switch" if account_status.signed_in else "Sign in")
                    )
                    logout_button = Button(
                        "退出" if is_zh else "Sign out",
                        id=f"btn-logout-{harness_key}",
                        classes="logout-slot",
                    )
                    logout_button.display = account_status.signed_in
                    logout_spacer = Static(
                        "",
                        id=f"spacer-logout-{harness_key}",
                        classes="logout-spacer",
                    )
                    logout_spacer.display = not account_status.signed_in
                    with Horizontal(classes="account-row"):
                        yield Static(
                            account_status.provider_title,
                            classes="account-provider",
                        )
                        yield Static(
                            self.render_account_status(harness_key),
                            id=f"acct-head-{harness_key}",
                            classes="account-status",
                        )
                        if harness_key in FILE_PROFILE_HARNESSES:
                            save_profile_button = Button(
                                "存为备选号" if is_zh else "Save profile",
                                id=f"btn-saveprof-{harness_key}",
                                classes="quick-btn",
                            )
                            save_profile_button.display = account_status.signed_in
                            yield save_profile_button
                        yield Button(
                            login_label,
                            id=f"btn-login-{harness_key}",
                            classes="login-btn",
                        )
                        yield logout_button
                        yield logout_spacer

                    yield Static(id=f"quota-{harness_key}", classes="account-quota")
                    if harness_key in FILE_PROFILE_HARNESSES:
                        yield SavedProfileRow(harness_key, is_zh=is_zh)

                if submission is not None:
                    caps_box = Vertical(id="per-backend-caps-box")
                    caps_box.display = self.caps_expanded
                    with caps_box:
                        for harness_key in ALL_HARNESS_KEYS:
                            harness_budget = normalized_harness_budgets.get(harness_key)
                            account_status = self.account_statuses[harness_key]
                            with Horizontal(classes="cap-row"):
                                yield Static(
                                    f"  {account_status.provider_title}",
                                    classes="cap-label",
                                )
                                cost_input = Input(
                                    value=f"{harness_budget.cost_budget:g}"
                                    if (harness_budget and harness_budget.cost_budget is not None)
                                    else "",
                                    placeholder="USD 不限" if is_zh else "USD unlimited",
                                    id=f"in-hcost-{harness_key}",
                                    classes="harness-input",
                                )
                                cost_input.display = self.caps_expanded
                                yield cost_input
                                token_input = Input(
                                    value=format_token_input(
                                        harness_budget.token_budget if harness_budget else None
                                    ),
                                    placeholder="Token 不限" if is_zh else "Tokens unlimited",
                                    id=f"in-htok-{harness_key}",
                                    classes="harness-input",
                                )
                                token_input.display = self.caps_expanded
                                yield token_input

                if submission is None:
                    empty_message = (
                        "完成上方账号登录后返回即可启动任务。"
                        if is_zh
                        else "Sign in above and return to start the session."
                    )
                    yield Static(empty_message, classes="field-label")
                else:
                    with Horizontal(classes="section-header-row"):
                        yield Static(
                            "2. 角色并发与模型" if is_zh else "2. Role concurrency & models",
                            classes="section-title",
                        )
                    with Horizontal(classes="field-row"):
                        yield Button(
                            "用 agy" if is_zh else "Use agy",
                            id="preset-switch-agy",
                            classes="quick-btn",
                        )
                        yield Button(
                            "1C+Neon",
                            id="preset-agy-hybrid",
                            classes="quick-btn",
                        )
                        yield Button(
                            "用 Codex" if is_zh else "Use Codex",
                            id="preset-switch-codex",
                            classes="quick-btn",
                        )
                        yield Button(
                            "用 Claude" if is_zh else "Use Claude",
                            id="preset-switch-claude",
                            classes="quick-btn",
                        )
                        yield Button(
                            "+Codex",
                            id="quick-standby-codex",
                            classes="quick-btn",
                        )
                        yield Button(
                            "+Claude",
                            id="quick-standby-claude",
                            classes="quick-btn",
                        )
                        yield Button(
                            "清 x0" if is_zh else "Drop x0",
                            id="quick-prune-zero",
                            classes="quick-btn",
                        )

                    for role_index, role_name in enumerate(self.role_keys):
                        allocations = submission.agent_team.roles[role_name]
                        display_role = localize_role_noun(role_name, "zh") if is_zh else role_name
                        with Horizontal(classes="field-row"):
                            yield Label(display_role, classes="field-label")
                            yield Input(
                                value=format_allocation_spec(
                                    allocations,
                                    default_harness=self.default_harness,
                                ),
                                id=f"in-role-{role_index}",
                                classes="role-input",
                            )
                            yield Button("−", id=f"role-dec-{role_index}", classes="step-btn")
                            yield Static(
                                count_active_role_slots(allocations),
                                id=f"role-count-{role_index}",
                                classes="role-count",
                            )
                            yield Button("+", id=f"role-inc-{role_index}", classes="step-btn")

                    constraints = submission.constraints
                    total_usage = self.usage_summary.total
                    elapsed_str = format_seconds(round(self.task_store.elapsed_seconds))
                    spent_str = format_usd(total_usage.cost_usd)
                    token_str = format_token_count(total_usage.total_tokens)
                    with Horizontal(classes="section-header-row"):
                        yield Static(
                            (
                                f"3. 时长与总预算（已运行 {elapsed_str}，{spent_str} · {token_str} Token）"
                                if is_zh
                                else f"3. Session limits ({elapsed_str}, {spent_str} · {token_str} tokens)"
                            ),
                            classes="section-title",
                        )

                    with Horizontal(classes="field-row"):
                        yield Label(
                            "运行时间上限" if is_zh else "Time limit",
                            classes="field-label",
                        )
                        yield Input(
                            value=format_duration_input(constraints.time_budget),
                            placeholder="不限" if is_zh else "Unlimited",
                            id="in-time-budget",
                            classes="compact-input",
                        )
                        yield Button("+2h", id="bump-time-2h", classes="quick-btn")
                        yield Button("+6h", id="bump-time-6h", classes="quick-btn")
                        yield Button(
                            "不限" if is_zh else "None",
                            id="clear-time",
                            classes="quick-btn",
                        )

                    with Horizontal(classes="field-row"):
                        yield Label(
                            "总费用上限 (USD)" if is_zh else "Total USD cap",
                            classes="field-label",
                        )
                        yield Input(
                            value=f"{constraints.cost_budget:g}"
                            if constraints.cost_budget is not None
                            else "",
                            placeholder="不限" if is_zh else "Unlimited",
                            id="in-cost-budget",
                            classes="compact-input",
                        )
                        yield Button("+$200", id="bump-cost-200", classes="quick-btn")
                        yield Button("+$500", id="bump-cost-500", classes="quick-btn")
                        yield Button(
                            "不限" if is_zh else "None",
                            id="clear-cost",
                            classes="quick-btn",
                        )

                    with Horizontal(classes="field-row"):
                        yield Label(
                            "总 Token 上限" if is_zh else "Total token cap",
                            classes="field-label",
                        )
                        yield Input(
                            value=format_token_input(constraints.token_budget),
                            placeholder="不限" if is_zh else "Unlimited",
                            id="in-token-budget",
                            classes="compact-input",
                        )
                        yield Button("+500M", id="bump-token-500m", classes="quick-btn")
                        yield Button("+2B", id="bump-token-2b", classes="quick-btn")
                        yield Button(
                            "不限" if is_zh else "None",
                            id="clear-token",
                            classes="quick-btn",
                        )

                    with Horizontal(classes="field-row"):
                        yield Label(
                            "额度重置自动续跑" if is_zh else "Quota auto-resume",
                            classes="field-label",
                        )
                        yield Button(
                            self.auto_resume_toggle_label(),
                            id="toggle-quota-autoresume",
                            classes="quick-btn",
                        )

            yield Static("", id="budget-error")
            with Horizontal(id="budget-footer"):
                if self.latest_revision is None:
                    yield Button("关闭 (Esc)" if is_zh else "Close (Esc)", id="btn-cancel")
                else:
                    yield Button("取消 (Esc)" if is_zh else "Cancel (Esc)", id="btn-cancel")
                    if self.workflow_state == WorkflowState.RUNNING:
                        yield Button(
                            "保存并热生效" if is_zh else "Save & Apply Live",
                            id="btn-save-live",
                        )
                    else:
                        yield Button("仅保存" if is_zh else "Save Only", id="btn-save-only")
                        yield Button(
                            "▶ 保存并恢复运行" if is_zh else "▶ Save & Resume",
                            id="btn-save-resume",
                        )

    def action_cancel(self) -> None:
        """Dismiss the modal without persisting changes."""
        self.dismiss(None)

    @on(Input.Changed)
    def handle_role_input_changed(self, event: Input.Changed) -> None:
        """Live-update the active slot counter when a role allocation input changes."""
        input_id = event.input.id or ""
        if not input_id.startswith("in-role-") or self.latest_revision is None:
            return
        with suppress(ValueError, Exception):
            role_index = int(input_id.removeprefix("in-role-"))
            role_name = self.role_keys[role_index]
            parsed_allocations = parse_role_allocations_spec(
                event.value,
                default_harness=self.default_harness,
                prior_allocations=self.latest_revision.task_submission.agent_team.roles[role_name],
            )
            self.query_one(f"#role-count-{role_index}", Static).update(
                count_active_role_slots(parsed_allocations)
            )

    @on(Button.Pressed)
    async def handle_button(self, event: Button.Pressed) -> None:
        """Dispatch account, subscription profile, role preset, budget, and save button actions."""
        button_id = event.button.id or ""
        if button_id == "btn-cancel":
            self.dismiss(None)
            return
        if button_id == "btn-switch-target-session":
            alternate_target = self.alternate_session_target()
            if alternate_target is not None:
                self.dismiss(
                    BudgetModalOutcome(
                        saved=False,
                        resume_requested=False,
                        switch_session_dir=alternate_target,
                    )
                )
            return
        if button_id == "btn-refresh-auth":
            await self.refresh_account_statuses()
            self.query_subscription_quota(force=True)
            return
        if button_id == "btn-toggle-backend-caps":
            self.caps_expanded = not self.caps_expanded
            self.query_one("#per-backend-caps-box", Vertical).display = self.caps_expanded
            for harness_key in ALL_HARNESS_KEYS:
                self.query_one(f"#in-hcost-{harness_key}", Input).display = self.caps_expanded
                self.query_one(f"#in-htok-{harness_key}", Input).display = self.caps_expanded
            self.query_one("#btn-toggle-backend-caps", Button).label = self.caps_toggle_label()
            return
        if button_id.startswith("btn-saveprof-"):
            harness_key = button_id.removeprefix("btn-saveprof-")
            saved_profile = await asyncio.to_thread(save_current_account_profile, harness_key)
            await self.query_one(f"#profiles-{harness_key}", SavedProfileRow).reload_profiles()
            if saved_profile is not None:
                notice_text = (
                    f"已保存 {saved_profile.label} 订阅快照"
                    if self.is_zh
                    else f"Saved profile {saved_profile.label}"
                )
                self.app.notify(notice_text, timeout=4.0, markup=False)
            return
        if isinstance(event.button, SavedProfileButton):
            profile = event.button.profile
            harness_key = profile.harness
            activated = await asyncio.to_thread(
                activate_account_profile, harness_key, profile.profile_id
            )
            if activated:
                self.clear_account_quota(harness_key)
                await self.refresh_account_statuses()
                self.query_account_quota(harness_key, force=True)
                notice_text = (
                    f"已切换 {display_harness_badge(harness_key)} 订阅账号 ({profile.label})"
                    if self.is_zh
                    else f"Switched {display_harness_badge(harness_key)} account to {profile.label}"
                )
                self.app.notify(notice_text, timeout=4.0, markup=False)
            return
        if button_id.startswith("btn-login-"):
            harness_key = button_id.removeprefix("btn-login-")
            await self.launch_harness_login(harness_key)
            return
        if button_id.startswith("btn-logout-"):
            harness_key = button_id.removeprefix("btn-logout-")
            await self.logout_harness(harness_key)
            return
        if button_id.startswith("role-dec-"):
            self.adjust_role_concurrency(int(button_id.removeprefix("role-dec-")), -1)
            return
        if button_id.startswith("role-inc-"):
            self.adjust_role_concurrency(int(button_id.removeprefix("role-inc-")), 1)
            return
        if button_id == "bump-time-2h":
            self.bump_time_hours(2.0)
            return
        if button_id == "bump-time-6h":
            self.bump_time_hours(6.0)
            return
        if button_id == "clear-time":
            self.query_one("#in-time-budget", Input).value = ""
            return
        if button_id == "bump-cost-200":
            self.bump_cost_usd(200.0)
            return
        if button_id == "bump-cost-500":
            self.bump_cost_usd(500.0)
            return
        if button_id == "clear-cost":
            self.query_one("#in-cost-budget", Input).value = ""
            return
        if button_id == "bump-token-500m":
            self.bump_tokens(500_000_000)
            return
        if button_id == "bump-token-2b":
            self.bump_tokens(2_000_000_000)
            return
        if button_id == "clear-token":
            self.query_one("#in-token-budget", Input).value = ""
            return
        if button_id == "toggle-quota-autoresume":
            self.auto_resume_on_quota = not self.auto_resume_on_quota
            self.query_one(
                "#toggle-quota-autoresume", Button
            ).label = self.auto_resume_toggle_label()
            return
        if button_id.startswith("quick-standby-"):
            target_harness = button_id.removeprefix("quick-standby-")
            self.append_standby_harness(target_harness)
            return
        if button_id == "quick-prune-zero":
            self.prune_zero_quota_slots()
            return
        if button_id == "preset-switch-agy":
            depleted_agy_models = {
                model_name
                for notice in self.quota_notices
                if notice.harness == "antigravity"
                for model_name in notice.models
            }
            self.apply_backend_preset(
                "antigravity",
                lead_model=(
                    "gemini-4-neon"
                    if "gemini-4-carbon" in depleted_agy_models
                    else "gemini-4-carbon"
                ),
                pool_model="gemini-4-neon",
                lead_effort="medium",
            )
            return
        if button_id == "preset-agy-hybrid":
            self.apply_agy_hybrid_preset()
            return
        if button_id == "preset-switch-codex":
            self.apply_backend_preset("codex", lead_model="gpt-5.4", pool_model="gpt-5.4")
            return
        if button_id == "preset-switch-claude":
            self.apply_backend_preset(
                "claude",
                lead_model="claude-opus-4-6",
                pool_model="claude-sonnet-4-6",
            )
            return
        if button_id in ("btn-save-only", "btn-save-live"):
            self.commit_changes(resume_after=False)
            return
        if button_id == "btn-save-resume":
            self.commit_changes(resume_after=True)

    def adjust_role_concurrency(self, role_index: int, delta: int) -> None:
        """Increment or decrement total active concurrency on `role_index` (`min = 1`)."""
        if self.latest_revision is None or role_index < 0 or role_index >= len(self.role_keys):
            return
        role_name = self.role_keys[role_index]
        input_widget = self.query_one(f"#in-role-{role_index}", Input)
        prior_allocations = self.latest_revision.task_submission.agent_team.roles[role_name]
        try:
            allocations = parse_role_allocations_spec(
                input_widget.value,
                default_harness=self.default_harness,
                prior_allocations=prior_allocations,
            )
        except ValueError:
            return
        if any(allocation.quota == "unlimited" for allocation in allocations):
            return
        active_indices = [
            index for index, allocation in enumerate(allocations) if int(allocation.quota) > 0
        ]
        total_active = sum(int(allocations[index].quota) for index in active_indices)
        if delta < 0 and total_active <= 1:
            return
        target_index = active_indices[-1] if active_indices else 0
        next_quota = max(0, int(allocations[target_index].quota) + delta)
        if next_quota == 0 and len(active_indices) <= 1:
            next_quota = 1
        allocations[target_index] = allocations[target_index].model_copy(
            update={"quota": next_quota}
        )
        input_widget.value = format_allocation_spec(
            allocations,
            default_harness=self.default_harness,
        )
        self.query_one(f"#role-count-{role_index}", Static).update(
            count_active_role_slots(allocations)
        )

    def prune_zero_quota_slots(self) -> None:
        """Remove inactive `x 0` standby/tombstone entries across all role inputs."""
        if self.latest_revision is None:
            return
        submission = self.latest_revision.task_submission
        for role_index, role_name in enumerate(self.role_keys):
            input_widget = self.query_one(f"#in-role-{role_index}", Input)
            try:
                allocations = parse_role_allocations_spec(
                    input_widget.value,
                    default_harness=self.default_harness,
                    prior_allocations=submission.agent_team.roles[role_name],
                )
            except ValueError:
                continue
            kept_allocations = [allocation for allocation in allocations if allocation.quota != 0]
            if not kept_allocations and allocations:
                kept_allocations = [allocations[0].model_copy(update={"quota": 1})]
            input_widget.value = format_allocation_spec(
                kept_allocations,
                default_harness=self.default_harness,
            )
            self.query_one(f"#role-count-{role_index}", Static).update(
                count_active_role_slots(kept_allocations)
            )

    def apply_agy_hybrid_preset(self) -> None:
        """Configure Explorers as `1 Carbon@medium + (N-1) Neon@high` and other roles on `agy` Gemini."""
        if self.latest_revision is None:
            return
        submission = self.latest_revision.task_submission
        for role_index, role_name in enumerate(self.role_keys):
            input_widget = self.query_one(f"#in-role-{role_index}", Input)
            try:
                current_allocations = parse_role_allocations_spec(
                    input_widget.value,
                    default_harness=self.default_harness,
                    prior_allocations=submission.agent_team.roles[role_name],
                )
            except ValueError:
                current_allocations = submission.agent_team.roles[role_name]
            total_slots = sum(
                1 if allocation.quota == "unlimited" else max(0, int(allocation.quota))
                for allocation in current_allocations
            )
            total_slots = max(1, total_slots)
            lowered_role = role_name.strip().lower()
            if lowered_role == "explorer" and total_slots >= 2:
                input_widget.value = (
                    f"agy/gemini-4-carbon@medium x 1, agy/gemini-4-neon@high x {total_slots - 1}"
                )
            elif lowered_role in ("supervisor", "maintainer"):
                input_widget.value = f"agy/gemini-4-carbon@medium x {total_slots}"
            else:
                input_widget.value = f"agy/gemini-4-neon@high x {total_slots}"
            self.query_one(f"#role-count-{role_index}", Static).update(str(total_slots))

    async def refresh_account_statuses(self) -> None:
        """Re-probe local CLI auth status in place without closing the modal."""
        is_zh = self.is_zh
        paused_harnesses = self.current_paused_quota_harnesses()
        for harness_key in ALL_HARNESS_KEYS:
            account_status = await asyncio.to_thread(
                probe_harness_account_status,
                harness_key,
                is_zh=is_zh,
                quota_notice=next(
                    (notice for notice in self.quota_notices if notice.harness == harness_key),
                    None,
                ),
                pause_diag=self.pause_diag,
                paused_on_quota=(harness_key in paused_harnesses),
            )
            self.account_statuses[harness_key] = account_status
            self.query_one(f"#acct-head-{harness_key}", Static).update(
                self.render_account_status(harness_key)
            )
            self.query_one(f"#btn-login-{harness_key}", Button).label = (
                ("换号" if account_status.signed_in else "登录")
                if is_zh
                else ("Switch" if account_status.signed_in else "Sign in")
            )
            self.query_one(f"#btn-logout-{harness_key}", Button).display = account_status.signed_in
            self.query_one(
                f"#spacer-logout-{harness_key}", Static
            ).display = not account_status.signed_in
            if harness_key in FILE_PROFILE_HARNESSES:
                self.query_one(
                    f"#btn-saveprof-{harness_key}", Button
                ).display = account_status.signed_in
        for row in self.query(SavedProfileRow):
            await row.reload_profiles()

    async def logout_harness(self, harness_key: str) -> None:
        """Sign out local OAuth/session credentials for `harness_key` and refresh the modal row."""
        normalized_harness = normalize_budget_harness_key(harness_key)
        home = Path.home()
        state_directory = user_state_dir()

        def run_logout_io() -> None:
            if normalized_harness == "antigravity":
                for credential_path in (
                    home / ".gemini" / "jetski-standalone-oauth-token-unified",
                    home / ".gemini" / "antigravity-cli" / "antigravity_state.pbtxt",
                    home / ".gemini" / "antigravity" / "antigravity_state.pbtxt",
                    state_directory / "agy_headless_auth.json",
                ):
                    with suppress(OSError):
                        credential_path.unlink(missing_ok=True)
            elif normalized_harness == "codex":
                from forersi.agent_runtimes.codex.runtime import CodexAgentRuntime

                auto_snapshot_current_profile("codex", home=home)
                executable = CodexAgentRuntime.find_executable()
                if executable is not None:
                    with suppress(OSError, subprocess.SubprocessError):
                        subprocess.run(
                            [str(executable), "logout"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=5,
                            check=False,
                        )
                codex_home = Path(os.environ.get("CODEX_HOME") or (home / ".codex")).expanduser()
                with suppress(OSError):
                    (codex_home / "auth.json").unlink(missing_ok=True)
            elif normalized_harness == "claude":
                executable = find_installed_cli(
                    "claude",
                    home / ".local" / "bin" / ("claude.exe" if os.name == "nt" else "claude"),
                )
                if executable is not None:
                    with suppress(OSError, subprocess.SubprocessError):
                        subprocess.run(
                            [str(executable), "auth", "logout"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=5,
                            check=False,
                        )
                claude_config_path = claude_account_path(home)
                claude_data = read_json_dict(claude_config_path)
                if "oauthAccount" in claude_data:
                    claude_data.pop("oauthAccount", None)
                    with suppress(OSError):
                        write_private_text(
                            claude_config_path,
                            json.dumps(claude_data, indent=2, ensure_ascii=False) + "\n",
                        )
            else:
                auto_snapshot_current_profile("pi", home=home)
                pi_directory = Path(
                    os.environ.get("PI_CODING_AGENT_DIR") or (home / ".pi" / "agent")
                ).expanduser()
                with suppress(OSError):
                    (pi_directory / "auth.json").unlink(missing_ok=True)
            with suppress(OSError):
                (state_directory / AUTH_PROBE_CACHE_FILENAME).unlink(missing_ok=True)

        await asyncio.to_thread(run_logout_io)
        self.clear_account_quota(normalized_harness)
        await self.refresh_account_statuses()

    async def launch_harness_login(self, harness_key: str) -> None:
        """Open and focus an interactive sign-in / account-switch terminal pane for `harness_key`."""
        normalized_harness = normalize_budget_harness_key(harness_key)
        badge = display_harness_badge(normalized_harness)
        term_session = os.environ.get("HERDR_SESSION") or self.root_session_directory.name
        workspace_id = os.environ.get("HERDR_WORKSPACE_ID") or None
        pane_label = f"登录 {badge}" if self.is_zh else f"login-{badge}"
        pane_key = f"forersi.login.{badge}"
        entry_archive = (
            Path(sys.argv[0]).resolve() if sys.argv and sys.argv[0].endswith(".pyz") else None
        )
        login_env = {"PYTHONPATH": str(entry_archive)} if entry_archive is not None else None
        login_argv = build_interactive_login_script(
            normalized_harness,
            is_zh=self.is_zh,
            term_session=term_session,
            pane_key=pane_key,
        )

        try:
            listing = await call_terminal_rpc(term_session, "pane.list", {})
            raw_panes = listing.get("panes") if isinstance(listing, dict) else None
            existing_panes = raw_panes if isinstance(raw_panes, list) else []
            for existing_pane in existing_panes:
                if not isinstance(existing_pane, dict):
                    continue
                managed_key = str(
                    existing_pane.get("managed_key") or existing_pane.get("key") or ""
                )
                existing_id = existing_pane.get("pane_id")
                if existing_id and (
                    managed_key == pane_key or managed_key.startswith(f"{pane_key}.")
                ):
                    await call_terminal_rpc(term_session, "pane.close", {"pane_id": existing_id})
            pane = await ensure_terminal_pane(
                term_session,
                key=pane_key,
                working_directory=Path(tempfile.gettempdir()),
                workspace_id=workspace_id,
                label=pane_label,
                command=login_argv,
                environment=login_env,
                tokens={
                    "forersi_group": "global",
                    "forersi_group_order": "0",
                    "forersi_member": pane_label,
                    "forersi_state": "running",
                },
            )
            focused = await call_terminal_rpc(
                term_session,
                "pane.focus",
                {"pane_id": pane["pane_id"]},
            )
            if focused is None:
                await run_terminal(
                    ["pane", "focus", pane["pane_id"]],
                    term_session,
                    capture_output=True,
                )
            notice_text = (
                f"已打开 {badge} 登录窗格，完成后将自动返回工作进展。"
                if self.is_zh
                else f"Opened {badge} sign-in pane; returns automatically when done."
            )
            self.dismiss(
                BudgetModalOutcome(saved=False, resume_requested=False, message=notice_text)
            )
            return
        except Exception:
            pass

        if sys.platform == "darwin":
            env_prefix = (
                f"PYTHONPATH={shlex.quote(str(entry_archive))} "
                if entry_archive is not None
                else ""
            )
            quoted_command = env_prefix + shlex.join(login_argv)
            ghostty_app = Path("/Applications/Ghostty.app")
            try:
                if ghostty_app.is_dir():
                    await asyncio.to_thread(
                        subprocess.Popen,
                        [
                            "open",
                            "-na",
                            str(ghostty_app),
                            "--args",
                            "-e",
                            "/bin/zsh",
                            "-lc",
                            quoted_command,
                        ],
                    )
                else:
                    applescript = (
                        f'tell application "Terminal" to do script {json.dumps(quoted_command)}\n'
                        'tell application "Terminal" to activate'
                    )
                    await asyncio.to_thread(subprocess.Popen, ["osascript", "-e", applescript])
                notice_text = (
                    f"已在新终端窗口打开 {badge} 登录流程。"
                    if self.is_zh
                    else f"Opened {badge} sign-in in a new terminal window."
                )
                self.dismiss(
                    BudgetModalOutcome(saved=False, resume_requested=False, message=notice_text)
                )
                return
            except OSError as exc:
                self.query_one("#budget-error", Static).update(str(exc))
                return

        error_message = (
            f"请在终端运行授权命令：{badge} login"
            if self.is_zh
            else f"Run `{badge} login` in a terminal to sign in."
        )
        self.query_one("#budget-error", Static).update(error_message)

    def auto_resume_toggle_label(self) -> str:
        """Render the current state of the rolling-quota reset auto-resume toggle button."""
        if self.is_zh:
            return "✓ 已开启" if self.auto_resume_on_quota else "○ 已关闭"
        return "✓ Enabled" if self.auto_resume_on_quota else "○ Disabled"

    def bump_time_hours(self, delta_hours: float) -> None:
        """Increase the session time limit input by `delta_hours` above elapsed time."""
        input_widget = self.query_one("#in-time-budget", Input)
        try:
            current_seconds = parse_duration_input(input_widget.value)
        except ValueError:
            current_seconds = None
        base_seconds = max(current_seconds or 0.0, self.task_store.elapsed_seconds)
        input_widget.value = format_duration_input(base_seconds + delta_hours * 3600.0)

    def bump_cost_usd(self, delta_usd: float) -> None:
        """Increase the session USD budget input by `delta_usd` above cumulative spend."""
        input_widget = self.query_one("#in-cost-budget", Input)
        try:
            current_usd = parse_usd_input(input_widget.value)
        except ValueError:
            current_usd = None
        base_usd = max(current_usd or 0.0, self.usage_summary.total.cost_usd)
        input_widget.value = f"{round(base_usd + delta_usd, 2):g}"

    def bump_tokens(self, delta_tokens: int) -> None:
        """Increase the session token cap input by `delta_tokens` above cumulative usage."""
        input_widget = self.query_one("#in-token-budget", Input)
        try:
            current_tokens = parse_token_input(input_widget.value)
        except ValueError:
            current_tokens = None
        base_tokens = max(current_tokens or 0, self.usage_summary.total.total_tokens)
        input_widget.value = format_token_input(base_tokens + delta_tokens)

    def append_standby_harness(self, harness_alias: str) -> None:
        """Append an `x 0` standby failover slot for `harness_alias` across all role rows."""
        canonical_harness = normalize_budget_harness_key(harness_alias)
        model_name = DEFAULT_HARNESS_MODELS.get(canonical_harness, "gpt-5.4")
        badge = display_harness_badge(canonical_harness)
        standby_spec = f"{badge}/{model_name}@high x 0"
        for role_index in range(len(self.role_keys)):
            input_widget = self.query_one(f"#in-role-{role_index}", Input)
            if f"{badge}/" not in input_widget.value:
                existing_value = input_widget.value.strip()
                input_widget.value = (
                    f"{existing_value}, {standby_spec}" if existing_value else standby_spec
                )

    def apply_backend_preset(
        self,
        harness_alias: str,
        *,
        lead_model: str,
        pool_model: str,
        lead_effort: str | None = None,
    ) -> None:
        """Rebind every role row onto `harness_alias` while preserving active concurrency totals."""
        if self.latest_revision is None:
            return
        canonical_harness = normalize_budget_harness_key(harness_alias)
        badge = display_harness_badge(canonical_harness)
        submission = self.latest_revision.task_submission
        for role_index, role_name in enumerate(self.role_keys):
            input_widget = self.query_one(f"#in-role-{role_index}", Input)
            try:
                current_allocations = parse_role_allocations_spec(
                    input_widget.value,
                    default_harness=self.default_harness,
                    prior_allocations=submission.agent_team.roles[role_name],
                )
            except ValueError:
                current_allocations = submission.agent_team.roles[role_name]
            total_quota: int | str = 0
            effort = current_allocations[0].effort if current_allocations else "high"
            for allocation in current_allocations:
                if allocation.quota == "unlimited":
                    total_quota = "unlimited"
                    break
                total_quota = int(total_quota) + int(allocation.quota)
            quota_label = "∞" if total_quota == "unlimited" else str(max(1, int(total_quota)))
            is_lead = role_name.strip().lower() in LEAD_REVIEW_ROLES
            chosen_model = lead_model if is_lead else pool_model
            chosen_effort = lead_effort if (is_lead and lead_effort) else effort
            input_widget.value = f"{badge}/{chosen_model}@{chosen_effort} x {quota_label}"
            self.query_one(f"#role-count-{role_index}", Static).update(quota_label)

    def commit_changes(self, *, resume_after: bool) -> None:
        """Validate form inputs, publish a new `TaskRevision`, and dismiss the modal."""
        error_widget = self.query_one("#budget-error", Static)
        if self.latest_revision is None:
            self.dismiss(None)
            return
        try:
            new_time = parse_duration_input(self.query_one("#in-time-budget", Input).value)
            new_cost = parse_usd_input(self.query_one("#in-cost-budget", Input).value)
            new_tokens = parse_token_input(self.query_one("#in-token-budget", Input).value)

            new_harness_budgets: dict[str, HarnessBudget] = {}
            for harness_key in ALL_HARNESS_KEYS:
                harness_cost = parse_usd_input(
                    self.query_one(f"#in-hcost-{harness_key}", Input).value
                )
                harness_tokens = parse_token_input(
                    self.query_one(f"#in-htok-{harness_key}", Input).value
                )
                if harness_cost is not None or harness_tokens is not None:
                    new_harness_budgets[display_harness_badge(harness_key)] = HarnessBudget(
                        token_budget=harness_tokens,
                        cost_budget=harness_cost,
                    )

            submission = self.latest_revision.task_submission
            new_roles: dict[str, list[AgentAllocation]] = {}
            for role_index, role_name in enumerate(self.role_keys):
                raw_spec = self.query_one(f"#in-role-{role_index}", Input).value
                new_roles[role_name] = parse_role_allocations_spec(
                    raw_spec,
                    default_harness=self.default_harness,
                    prior_allocations=submission.agent_team.roles[role_name],
                )

            updated_constraints = submission.constraints.model_copy(
                update={
                    "time_budget": new_time,
                    "cost_budget": new_cost,
                    "token_budget": new_tokens,
                    "harness_budgets": new_harness_budgets,
                    "auto_resume_on_quota_reset": self.auto_resume_on_quota,
                }
            )
            updated_team = submission.agent_team.model_copy(update={"roles": new_roles})
            updated_submission = submission.model_copy(
                update={
                    "constraints": updated_constraints,
                    "agent_team": updated_team,
                }
            )

            fresh_task = Task(self.session_directory, auto_start_clock=False)
            fresh_usage = collect_session_usage(self.session_directory)
            fresh_task.sync_usage(
                total_tokens=fresh_usage.total.total_tokens,
                cost_usd=fresh_usage.total.cost_usd,
                by_harness=fresh_usage.by_harness,
            )
            revision = fresh_task.publish_task(updated_submission, allow_clear_stop=True)
            self.sync_session_record_flags()
            self.sync_entry_harness_if_migrated(new_roles)
            if self.auto_resume_on_quota:
                if self.workflow_state == WorkflowState.RUNNING:
                    spawn_detached_host_guardian(
                        self.session_directory.name,
                        self.session_directory,
                    )
                elif (
                    not resume_after
                    and self.pause_diag is not None
                    and self.pause_diag.kind == "quota"
                ):
                    spawn_detached_quota_resume_watcher(
                        self.session_directory.name,
                        self.session_directory,
                    )
            else:
                stop_detached_recovery_helpers(self.session_directory)
        except Exception as exc:
            error_widget.update(str(exc))
            return

        session_label = WorkflowRunner.display_session_name(self.session_directory)
        notice_text = (
            f"已保存 {session_label} 第 {revision.revision_number} 版配置"
            if self.is_zh
            else f"Saved {session_label} revision {revision.revision_number}"
        )
        self.dismiss(
            BudgetModalOutcome(
                saved=True,
                resume_requested=resume_after,
                message=notice_text,
                target_session_dir=self.session_directory,
            )
        )

    def sync_session_record_flags(self) -> None:
        """Persist `auto_resume_on_quota_reset` into `runtime/workflow.json` preserving pause `mtime`."""
        preserve_mtime = self.workflow_state != WorkflowState.RUNNING
        seen_paths: set[Path] = set()
        for candidate in (
            WorkflowRunner.runtime_directory(self.session_directory)
            / WorkflowConfig.SESSION_RECORD_NAME,
            WorkflowRunner.session_record_path(self.output_dir, self.session_directory.name),
        ):
            if not candidate.is_file():
                continue
            resolved_path = candidate.resolve()
            if resolved_path in seen_paths:
                continue
            seen_paths.add(resolved_path)
            try:
                original_stat = resolved_path.stat()
                record_payload = json.loads(resolved_path.read_text(encoding="utf-8"))
                if not isinstance(record_payload, dict):
                    continue
                if record_payload.get("auto_resume_on_quota_reset") == self.auto_resume_on_quota:
                    continue
                record_payload["auto_resume_on_quota_reset"] = self.auto_resume_on_quota
                write_private_text(
                    resolved_path,
                    json.dumps(record_payload, indent=2, ensure_ascii=False) + "\n",
                )
                if preserve_mtime:
                    os.utime(
                        resolved_path,
                        ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
                    )
            except (OSError, ValueError):
                continue

    def sync_entry_harness_if_migrated(
        self,
        new_roles: Mapping[str, list[AgentAllocation]],
    ) -> None:
        """Update saved `harness`/`entry_model` on stopped sessions when all active roles migrated."""
        if self.workflow_state == WorkflowState.RUNNING:
            return
        active_pairs = [
            (
                canonical_harness_name(allocation.harness or self.default_harness),
                allocation.model,
            )
            for allocations in new_roles.values()
            for allocation in allocations
            if allocation.quota != 0
        ]
        if not active_pairs:
            return
        current_canonical = canonical_harness_name(self.default_harness)
        if any(harness_name == current_canonical for harness_name, _ in active_pairs):
            return
        next_canonical, next_model = active_pairs[0]
        next_harness = "agy" if next_canonical == "antigravity" else next_canonical
        seen_paths: set[Path] = set()
        for candidate in (
            WorkflowRunner.runtime_directory(self.session_directory)
            / WorkflowConfig.SESSION_RECORD_NAME,
            WorkflowRunner.session_record_path(self.output_dir, self.session_directory.name),
        ):
            if not candidate.is_file():
                continue
            resolved_path = candidate.resolve()
            if resolved_path in seen_paths:
                continue
            seen_paths.add(resolved_path)
            try:
                original_stat = resolved_path.stat()
                record_payload = json.loads(resolved_path.read_text(encoding="utf-8"))
                if not isinstance(record_payload, dict):
                    continue
                record_payload["harness"] = next_harness
                record_payload["entry_model"] = next_model
                write_private_text(
                    resolved_path,
                    json.dumps(record_payload, indent=2, ensure_ascii=False) + "\n",
                )
                os.utime(
                    resolved_path,
                    ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
                )
            except (OSError, ValueError):
                continue


class SavedProfileButton(Button):
    """Keep the selected profile independent of Textual identifiers and label markup."""

    def __init__(self, profile: SavedAccountProfile) -> None:
        label = Text(f"⇄ {mask_email_short(profile.label)}")
        super().__init__(label, classes="quick-btn")
        self.column_width = label.cell_len + 3  # Horizontal padding and left margin.
        self.profile = profile


class SavedProfileRow(Horizontal):
    """Update saved account choices without replacing unsaved form inputs."""

    def __init__(self, harness: str, *, is_zh: bool) -> None:
        super().__init__(id=f"profiles-{harness}", classes="profile-row")
        self.harness = harness
        self.is_zh = is_zh
        self.profiles = list_account_profiles(harness)

    def compose(self) -> ComposeResult:
        """Display up to four alternative accounts, wrapping on narrow terminals."""
        inactive = [profile for profile in self.profiles if not profile.is_active]
        self.display = bool(inactive)
        if inactive:
            yield Static(
                Text("已存订阅：" if self.is_zh else "Saved:", style="dim"),
                classes="account-provider",
            )
            buttons = [SavedProfileButton(profile) for profile in inactive[:4]]
            width = max(24, max(button.column_width for button in buttons))
            with ItemGrid(min_column_width=width):
                yield from buttons

    async def reload_profiles(self) -> None:
        """Rebuild only this row when the active account or available choices change."""
        profiles = await asyncio.to_thread(list_account_profiles, self.harness)
        if profiles != self.profiles:
            self.profiles = profiles
            await self.recompose()

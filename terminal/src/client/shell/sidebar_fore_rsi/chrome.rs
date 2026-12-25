// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the Herdr and ForeRSI projects

//! ForeRSI sidebar bottom chrome, status/budget/control bars, and cross-page global alert pill.

use std::borrow::Cow;

use super::super::*;
use super::controls::{
    budget_button_target, is_confirming_finish, is_session_resuming, progress_pane,
    resumable_session_dir, root_session_dir_for, session_controls, session_stopping_mode, token,
    ui_language_is_chinese, workflow_status_token, ForeRsiControlBar, AGENT_STATE_METADATA_KEY,
    ALERT_KIND_TOKEN, ALERT_TEXT_TOKEN, BUDGET_ATTENTION_TOKEN,
};

const NEW_WORKSPACE_LABEL: &str = "new";
const RESUME_LABEL: &str = "▶ Resume";
const RESUME_COMPACT_LABEL: &str = "▶ Run";
const RESUME_LABEL_ZH: &str = "▶ 恢复运行";
const RESUME_COMPACT_LABEL_ZH: &str = "▶ 恢复";
const RESUMING_LABEL: &str = "↻ Resuming…";
const RESUMING_LABEL_ZH: &str = "↻ 恢复中…";
const PAUSE_LABEL: &str = "|| Pause";
const PAUSE_COMPACT_LABEL: &str = "Pause";
const PAUSE_LABEL_ZH: &str = "|| 暂停";
const PAUSE_COMPACT_LABEL_ZH: &str = "||暂停";
const PAUSING_LABEL: &str = "↻ Pausing…";
const PAUSING_LABEL_ZH: &str = "↻ 暂停中…";
const FINISH_LABEL: &str = "■ Terminate";
const FINISH_COMPACT_LABEL: &str = "■ Stop";
const FINISH_LABEL_ZH: &str = "■ 终止";
const CONFIRM_FINISH_LABEL: &str = "■ Confirm";
const CONFIRM_FINISH_COMPACT_LABEL: &str = "■ Sure?";
const CONFIRM_FINISH_LABEL_ZH: &str = "■ 确认终止";
const CONFIRM_FINISH_COMPACT_LABEL_ZH: &str = "■ 确认";
const FINISHING_LABEL: &str = "↻ Terminating…";
const FINISHING_LABEL_ZH: &str = "↻ 终止中…";
const DETACH_LABEL: &str = "detach";
const DETACH_LABEL_ZH: &str = "后台运行";
const DETACH_COMPACT_LABEL_ZH: &str = "后台";
const BUDGET_LABEL: &str = "⚙ Accounts & Budgets";
const BUDGET_COMPACT_LABEL: &str = "⚙ Quota & Auth";
const BUDGET_AUTH_LABEL: &str = "! Accounts & Budgets (sign in)";
const BUDGET_AUTH_COMPACT_LABEL: &str = "! Accounts (sign in)";
const BUDGET_AUTH_MINI_LABEL: &str = "! Sign in";
const BUDGET_ACTION_LABEL: &str = "! Accounts & Budgets (action)";
const BUDGET_ACTION_COMPACT_LABEL: &str = "! Accounts (action)";
const BUDGET_ACTION_MINI_LABEL: &str = "! Budgets";
const BUDGET_READY_LABEL: &str = "! Accounts & Budgets (ready)";
const BUDGET_READY_COMPACT_LABEL: &str = "! Accounts (ready)";
const BUDGET_READY_MINI_LABEL: &str = "! Quota ready";
const BUDGET_LABEL_ZH: &str = "⚙ 账号与预算";
const BUDGET_COMPACT_LABEL_ZH: &str = "⚙ 账号与预算";
const BUDGET_AUTH_LABEL_ZH: &str = "! 账号与预算 (需登录)";
const BUDGET_AUTH_COMPACT_LABEL_ZH: &str = "! 账号 (需登录)";
const BUDGET_ACTION_LABEL_ZH: &str = "! 账号与预算 (需处理)";
const BUDGET_ACTION_COMPACT_LABEL_ZH: &str = "! 账号 (需处理)";
const BUDGET_READY_LABEL_ZH: &str = "! 账号与预算 (可恢复)";
const BUDGET_READY_COMPACT_LABEL_ZH: &str = "! 账号 (可恢复)";
const MENU_LABEL: &str = "menu";
const MENU_LABEL_ZH: &str = "菜单";
pub(super) struct SidebarBottomChrome<'a> {
    pub(super) controls: Option<ForeRsiControlBar<'a>>,
    pub(super) has_budget_target: bool,
    pub(super) workflow_status: Option<&'a str>,
    pub(super) rows: u16,
}

pub(super) fn prepare_sidebar_bottom_chrome<'a>(
    area: Rect,
    active_snapshot: Option<&'a ClientShellSnapshot>,
    config: &ClientShellConfig,
) -> SidebarBottomChrome<'a> {
    let controls = if config.fore_rsi && config.mouse_capture && area.height >= 3 {
        active_snapshot.and_then(session_controls)
    } else {
        None
    };
    let has_budget_target = if config.fore_rsi && config.mouse_capture && area.height >= 5 {
        active_snapshot.and_then(budget_button_target).is_some()
    } else {
        false
    };
    let workflow_status = if config.fore_rsi && area.height >= 4 {
        active_snapshot.and_then(workflow_status_token)
    } else {
        None
    };
    let rows = 1
        + u16::from(controls.is_some())
        + u16::from(has_budget_target)
        + u16::from(workflow_status.is_some());
    SidebarBottomChrome {
        controls,
        has_budget_target,
        workflow_status,
        rows,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_sidebar_bottom_chrome(
    buffer: &mut Buffer,
    area: Rect,
    body_width: u16,
    active_snapshot: Option<&ClientShellSnapshot>,
    chrome: SidebarBottomChrome<'_>,
    sidebar_is_light: bool,
    config: &ClientShellConfig,
    hits: &mut ShellHitMap,
) {
    let footer_y = area.bottom() - 1;
    let mut next_chrome_y = footer_y;
    if let Some(ctrl) = chrome.controls {
        next_chrome_y = next_chrome_y.saturating_sub(1);
        render_fore_rsi_control_bar(
            buffer,
            Rect::new(area.x, next_chrome_y, body_width, 1),
            ctrl,
            sidebar_is_light,
            config,
            hits,
        );
    }
    let budget_attention = active_snapshot
        .and_then(progress_pane)
        .and_then(|p| token(&p.tokens, BUDGET_ATTENTION_TOKEN));
    let auth_needed = matches!(chrome.workflow_status, Some("paused_auth"))
        || budget_attention == Some("auth")
        || active_snapshot.is_some_and(|snap| {
            snap.panes
                .iter()
                .any(|p| token(&p.tokens, AGENT_STATE_METADATA_KEY) == Some("auth_required"))
        });
    if chrome.has_budget_target {
        next_chrome_y = next_chrome_y.saturating_sub(1);
        render_fore_rsi_budget_bar(
            buffer,
            Rect::new(area.x, next_chrome_y, body_width, 1),
            chrome.workflow_status,
            budget_attention,
            auth_needed,
            sidebar_is_light,
            config,
            hits,
        );
    }
    if let Some(status) = chrome.workflow_status {
        next_chrome_y = next_chrome_y.saturating_sub(1);
        render_fore_rsi_workflow_status(
            buffer,
            Rect::new(area.x, next_chrome_y, body_width, 1),
            status,
            sidebar_is_light,
            config,
        );
    }
    render_footer(
        buffer,
        Rect::new(area.x, footer_y, body_width.saturating_sub(1), 1),
        sidebar_is_light,
        config,
        active_snapshot.is_some_and(crate::client::shell::global_menu::global_menu_attention),
        hits,
    );
    hits.sidebar_toggle = Rect::new(
        area.right().saturating_sub(2),
        footer_y,
        u16::from(area.width > 1),
        u16::from(area.height > 0),
    );
    put_text(
        buffer,
        hits.sidebar_toggle.x,
        hits.sidebar_toggle.y,
        hits.sidebar_toggle.width,
        "«",
        Style::default().fg(config.palette.overlay0),
    );
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GlobalAlertKind {
    QuotaReady,
    Quota,
    Auth,
    Budget,
    Deadline,
    Fault,
}

/// Return `true` when an actionable session/child alert should float on a non-`progress` pane.
pub(in crate::client::shell) fn has_non_progress_global_alert(
    snapshot: &ClientShellSnapshot,
) -> bool {
    let Some(progress) = progress_pane(snapshot) else {
        super::controls::clear_resuming_alert();
        return false;
    };
    if super::controls::active_alert_kind_token(snapshot).is_none() {
        super::controls::clear_resuming_alert();
    }
    if progress.focused {
        return false;
    }
    resolve_global_alert(snapshot).is_some()
}

/// Return `true` when the active global alert comes from `forersi_alert_kind` (`resume_alert` RPC).
pub(in crate::client::shell) fn global_alert_uses_view_request(
    snapshot: &ClientShellSnapshot,
) -> bool {
    resolve_global_alert(snapshot).is_some_and(|(_, _, from_explicit)| from_explicit)
}

/// Render a 1-row clickable global alert pill at the top-right of non-`progress` terminal panes.
///
/// Suppressed automatically whenever `Work progress` is focused so `#pause-bar` is never duplicated.
#[allow(clippy::too_many_arguments)]
pub(in crate::client::shell) fn render_fore_rsi_global_alert_bar(
    buffer: &mut Buffer,
    pane_surface: Rect,
    snapshot: &ClientShellSnapshot,
    light_theme: bool,
    config: &ClientShellConfig,
    top_offset: u16,
    hits: &mut ShellHitMap,
) -> Rect {
    use ratatui::style::Color;
    use ratatui::widgets::{Clear, Widget as _};

    hits.fore_rsi_alert_resume = Rect::default();
    hits.fore_rsi_alert_budget = Rect::default();
    let explicit_kind = super::controls::active_alert_kind_token(snapshot);
    if explicit_kind.is_none() {
        super::controls::clear_resuming_alert();
    }
    if pane_surface.width < 22
        || pane_surface.height == 0
        || !has_non_progress_global_alert(snapshot)
    {
        return Rect::default();
    }
    let Some((kind, headline, from_explicit)) = resolve_global_alert(snapshot) else {
        return Rect::default();
    };
    let is_zh = ui_language_is_chinese();
    let root_dir = root_session_dir_for(snapshot).unwrap_or(Cow::Borrowed(""));
    let resuming = !root_dir.is_empty()
        && (super::controls::is_alert_resuming(root_dir.as_ref(), explicit_kind)
            || is_session_resuming(root_dir.as_ref()));

    let (glyph, pill_bg, pill_fg, primary_bg, secondary_bg, secondary_fg) =
        match (kind, light_theme) {
            (GlobalAlertKind::QuotaReady, true) => (
                "●",
                Color::Rgb(236, 253, 245),
                Color::Rgb(6, 95, 70),
                Color::Rgb(5, 150, 105),
                Color::Rgb(209, 250, 229),
                Color::Rgb(6, 95, 70),
            ),
            (GlobalAlertKind::QuotaReady, false) => (
                "●",
                Color::Rgb(16, 48, 38),
                Color::Rgb(110, 231, 183),
                Color::Rgb(5, 150, 105),
                Color::Rgb(22, 68, 54),
                Color::Rgb(167, 243, 208),
            ),
            (GlobalAlertKind::Fault, true) => (
                "!",
                Color::Rgb(255, 241, 242),
                Color::Rgb(159, 18, 57),
                Color::Rgb(225, 29, 72),
                Color::Rgb(255, 228, 230),
                Color::Rgb(136, 19, 55),
            ),
            (GlobalAlertKind::Fault, false) => (
                "!",
                Color::Rgb(62, 20, 32),
                Color::Rgb(253, 164, 175),
                Color::Rgb(225, 29, 72),
                Color::Rgb(88, 28, 45),
                Color::Rgb(254, 205, 211),
            ),
            (GlobalAlertKind::Budget | GlobalAlertKind::Deadline, true) => (
                "■",
                Color::Rgb(255, 251, 235),
                Color::Rgb(146, 64, 14),
                Color::Rgb(37, 99, 235),
                Color::Rgb(254, 243, 199),
                Color::Rgb(120, 53, 15),
            ),
            (GlobalAlertKind::Budget | GlobalAlertKind::Deadline, false) => (
                "■",
                Color::Rgb(56, 38, 14),
                Color::Rgb(252, 211, 77),
                Color::Rgb(37, 99, 235),
                Color::Rgb(78, 53, 18),
                Color::Rgb(253, 230, 138),
            ),
            (_, true) => (
                "!",
                Color::Rgb(255, 251, 235),
                Color::Rgb(146, 64, 14),
                Color::Rgb(37, 99, 235),
                Color::Rgb(254, 243, 199),
                Color::Rgb(120, 53, 15),
            ),
            (_, false) => (
                "!",
                Color::Rgb(56, 38, 14),
                Color::Rgb(252, 211, 77),
                Color::Rgb(37, 99, 235),
                Color::Rgb(78, 53, 18),
                Color::Rgb(253, 230, 138),
            ),
        };

    let can_show_primary = config.mouse_capture
        && kind != GlobalAlertKind::Auth
        && (from_explicit || resumable_session_dir(snapshot).is_some());
    let primary_label = if !can_show_primary {
        None
    } else if resuming {
        Some(if is_zh {
            "[↻ 恢复中…]"
        } else {
            "[↻ Resuming…]"
        })
    } else {
        Some(match (kind, is_zh) {
            (GlobalAlertKind::Deadline, true) => "[+2h 并恢复]",
            (GlobalAlertKind::Deadline, false) => "[+2h & Resume]",
            (GlobalAlertKind::Budget, true) => "[+预算并恢复]",
            (GlobalAlertKind::Budget, false) => "[+Budget & Resume]",
            (_, true) => "[▶ 恢复运行]",
            (_, false) => "[▶ Resume]",
        })
    };
    let secondary_label = if config.mouse_capture && budget_button_target(snapshot).is_some() {
        Some(match (kind, is_zh) {
            (GlobalAlertKind::Auth, true) => "[去登录]",
            (GlobalAlertKind::Auth, false) => "[Sign in]",
            (_, true) => "[账号与预算]",
            (_, false) => "[Accounts]",
        })
    } else {
        None
    };

    let primary_w = primary_label.map_or(0, display_width);
    let secondary_w = secondary_label.map_or(0, display_width);
    let buttons_w = primary_w
        .saturating_add(u16::from(primary_w > 0) * 2)
        .saturating_add(secondary_w)
        .saturating_add(u16::from(secondary_w > 0));
    let max_pill_w = pane_surface.width.saturating_sub(1).min(88);
    let prefix = format!(" {glyph} ");
    let prefix_w = display_width(&prefix);
    let avail_headline_w = max_pill_w
        .saturating_sub(prefix_w)
        .saturating_sub(buttons_w)
        .saturating_sub(1);
    if avail_headline_w < 6 {
        return Rect::default();
    }
    let headline_w = display_width(headline.as_ref()).min(avail_headline_w);
    let total_w = prefix_w
        .saturating_add(headline_w)
        .saturating_add(buttons_w)
        .saturating_add(1)
        .min(pane_surface.width);
    let y = pane_surface
        .y
        .saturating_add(top_offset)
        .min(pane_surface.bottom().saturating_sub(1));
    let x = pane_surface
        .right()
        .saturating_sub(total_w)
        .saturating_sub(u16::from(pane_surface.width > total_w));
    let rect = Rect::new(x, y, total_w, 1);

    Clear.render(rect, buffer);
    let base_style = Style::default()
        .fg(pill_fg)
        .bg(pill_bg)
        .add_modifier(Modifier::BOLD);
    buffer.set_style(rect, Style::default().bg(pill_bg));

    let right = rect.right();
    let after_prefix = put_segment(buffer, rect.x, rect.y, right, &prefix, base_style);
    let headline_limit = after_prefix.saturating_add(headline_w).min(right);
    put_text(
        buffer,
        after_prefix,
        rect.y,
        headline_limit.saturating_sub(after_prefix),
        headline.as_ref(),
        base_style,
    );

    let mut cursor_x = headline_limit;
    if let Some(p_lbl) = primary_label {
        cursor_x = cursor_x.saturating_add(2).min(right);
        let btn_w = primary_w.min(right.saturating_sub(cursor_x));
        if btn_w > 0 {
            let btn_rect = Rect::new(cursor_x, rect.y, btn_w, 1);
            let p_style = Style::default()
                .fg(Color::Rgb(255, 255, 255))
                .bg(primary_bg)
                .add_modifier(Modifier::BOLD);
            buffer.set_style(btn_rect, p_style);
            put_text(
                buffer,
                btn_rect.x,
                btn_rect.y,
                btn_rect.width,
                p_lbl,
                p_style,
            );
            if !resuming {
                hits.fore_rsi_alert_resume = btn_rect;
            }
            cursor_x = btn_rect.right();
        }
    }
    if let Some(s_lbl) = secondary_label {
        cursor_x = cursor_x.saturating_add(1).min(right);
        let btn_w = secondary_w.min(right.saturating_sub(cursor_x));
        if btn_w > 0 {
            let btn_rect = Rect::new(cursor_x, rect.y, btn_w, 1);
            let s_style = if kind == GlobalAlertKind::Auth {
                Style::default()
                    .fg(Color::Rgb(255, 255, 255))
                    .bg(primary_bg)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default()
                    .fg(secondary_fg)
                    .bg(secondary_bg)
                    .add_modifier(Modifier::BOLD)
            };
            buffer.set_style(btn_rect, s_style);
            put_text(
                buffer,
                btn_rect.x,
                btn_rect.y,
                btn_rect.width,
                s_lbl,
                s_style,
            );
            hits.fore_rsi_alert_budget = btn_rect;
        }
    }
    rect
}

fn resolve_global_alert(
    snapshot: &ClientShellSnapshot,
) -> Option<(GlobalAlertKind, Cow<'_, str>, bool)> {
    let pane = progress_pane(snapshot)?;
    let is_zh = ui_language_is_chinese();
    let explicit_kind = token(&pane.tokens, ALERT_KIND_TOKEN).unwrap_or("");
    let explicit_text = token(&pane.tokens, ALERT_TEXT_TOKEN).unwrap_or("").trim();
    let (kind, from_explicit) = match explicit_kind {
        "quota_ready" => (GlobalAlertKind::QuotaReady, true),
        "quota" => (GlobalAlertKind::Quota, true),
        "auth" => (GlobalAlertKind::Auth, true),
        "budget" => (GlobalAlertKind::Budget, true),
        "deadline" => (GlobalAlertKind::Deadline, true),
        "fault" => (GlobalAlertKind::Fault, true),
        _ => match workflow_status_token(snapshot) {
            Some("paused_quota_ready") => (GlobalAlertKind::QuotaReady, false),
            Some("paused_quota") => (GlobalAlertKind::Quota, false),
            Some("paused_auth") => (GlobalAlertKind::Auth, false),
            Some("stopped_budget") => (GlobalAlertKind::Budget, false),
            Some("stopped_deadline") => (GlobalAlertKind::Deadline, false),
            Some("paused_fault") => (GlobalAlertKind::Fault, false),
            _ => return None,
        },
    };
    let text = if !explicit_text.is_empty() {
        if explicit_text.contains(['\n', '\r', '\t']) {
            Cow::Owned(
                explicit_text
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" "),
            )
        } else {
            Cow::Borrowed(explicit_text)
        }
    } else {
        let fallback = match (kind, is_zh) {
            (GlobalAlertKind::QuotaReady, true) => "额度预计已重置",
            (GlobalAlertKind::QuotaReady, false) => "Quota reset ready",
            (GlobalAlertKind::Quota, true) => "当前模型额度已用尽",
            (GlobalAlertKind::Quota, false) => "Model quota reached",
            (GlobalAlertKind::Auth, true) => "需要完成账号登录",
            (GlobalAlertKind::Auth, false) => "Sign-in required",
            (GlobalAlertKind::Budget, true) => "已达到预算上限",
            (GlobalAlertKind::Budget, false) => "Budget limit reached",
            (GlobalAlertKind::Deadline, true) => "已达到运行时间上限",
            (GlobalAlertKind::Deadline, false) => "Time limit reached",
            (GlobalAlertKind::Fault, true) => "运行异常暂停",
            (GlobalAlertKind::Fault, false) => "Paused on runtime error",
        };
        Cow::Borrowed(fallback)
    };
    Some((kind, text, from_explicit))
}

fn render_footer(
    buffer: &mut Buffer,
    area: Rect,
    light_theme: bool,
    config: &ClientShellConfig,
    attention: bool,
    hits: &mut ShellHitMap,
) {
    if area.width == 0 || !config.mouse_capture {
        return;
    }
    if config.fore_rsi {
        render_fore_rsi_footer(buffer, area, light_theme, config, attention, hits);
        return;
    }
    hits.new_workspace = Rect::new(area.x, area.y, 5.min(area.width), 1);
    put_text(
        buffer,
        area.x + 1,
        area.y,
        area.width.saturating_sub(1),
        NEW_WORKSPACE_LABEL,
        Style::default().fg(config.palette.overlay0),
    );
    let menu_width = display_width(MENU_LABEL)
        .saturating_add(if attention { 4 } else { 2 })
        .min(area.width);
    hits.global_launcher = Rect::new(
        area.right().saturating_sub(menu_width),
        area.y,
        menu_width,
        1,
    );
    if attention {
        put_text(
            buffer,
            hits.global_launcher.x + 1,
            area.y,
            2.min(menu_width.saturating_sub(1)),
            "● ",
            Style::default()
                .fg(config.palette.accent)
                .add_modifier(Modifier::BOLD),
        );
        put_text(
            buffer,
            hits.global_launcher.x + 3,
            area.y,
            menu_width.saturating_sub(3),
            MENU_LABEL,
            Style::default().fg(config.palette.overlay0),
        );
    } else {
        put_text(
            buffer,
            hits.global_launcher.x + 1,
            area.y,
            menu_width.saturating_sub(1),
            MENU_LABEL,
            Style::default().fg(config.palette.overlay0),
        );
    }
}

/// Wrap `raw` in `[...]` when `max_width` fits the bracketed button label.
fn bracket_button_if_fits(raw: &str, max_width: u16) -> Cow<'_, str> {
    if display_width(raw).saturating_add(2) <= max_width {
        Cow::Owned(format!("[{raw}]"))
    } else {
        Cow::Borrowed(raw)
    }
}

/// Inherit `config.palette.sidebar_bg` so bracketed sidebar buttons blend seamlessly into the sidebar surface without gray boxes.
fn sidebar_pill_bg(_light_theme: bool, config: &ClientShellConfig) -> ratatui::style::Color {
    config.palette.sidebar_bg
}

fn sidebar_pill_text_fg(light_theme: bool, config: &ClientShellConfig) -> ratatui::style::Color {
    use crate::terminal_theme::{HostAppearance, RgbColor};
    use ratatui::style::Color;

    if light_theme {
        if let Color::Rgb(r, g, b) = config.palette.text {
            if (RgbColor { r, g, b }).inferred_appearance() == HostAppearance::Dark {
                return Color::Rgb(r, g, b);
            }
        }
        Color::Rgb(30, 41, 59)
    } else {
        if let Color::Rgb(r, g, b) = config.palette.subtext0 {
            if (RgbColor { r, g, b }).inferred_appearance() == HostAppearance::Light {
                return Color::Rgb(r, g, b);
            }
        }
        Color::Rgb(203, 213, 225)
    }
}

fn sidebar_pill_separator_fg(
    light_theme: bool,
    config: &ClientShellConfig,
) -> ratatui::style::Color {
    use crate::terminal_theme::{HostAppearance, RgbColor};
    use ratatui::style::Color;

    if light_theme {
        if let Color::Rgb(r, g, b) = config.palette.subtext0 {
            if (RgbColor { r, g, b }).inferred_appearance() == HostAppearance::Dark {
                return Color::Rgb(r, g, b);
            }
        }
        Color::Rgb(100, 116, 139)
    } else if let Color::Rgb(r, g, b) = config.palette.overlay0 {
        Color::Rgb(r, g, b)
    } else {
        Color::Rgb(148, 163, 184)
    }
}

/// Lay out `EN/中文`, `detach` (`后台运行`), and `menu` (`菜单`) on the bottom sidebar row.
fn render_fore_rsi_footer(
    buffer: &mut Buffer,
    area: Rect,
    light_theme: bool,
    config: &ClientShellConfig,
    attention: bool,
    hits: &mut ShellHitMap,
) {
    use ratatui::style::Color;

    let is_zh = ui_language_is_chinese();
    let raw_menu = if is_zh { MENU_LABEL_ZH } else { MENU_LABEL };
    let raw_menu_w = display_width(raw_menu).saturating_add(if attention { 2 } else { 0 });
    let candidates: &[(Option<&str>, &str, bool)] = if is_zh {
        &[
            (Some("中文"), DETACH_LABEL_ZH, true),
            (Some("中文"), DETACH_COMPACT_LABEL_ZH, true),
            (Some("中"), DETACH_COMPACT_LABEL_ZH, true),
            (None, DETACH_COMPACT_LABEL_ZH, true),
            (Some("中文"), DETACH_COMPACT_LABEL_ZH, false),
            (Some("中"), DETACH_COMPACT_LABEL_ZH, false),
        ]
    } else {
        &[
            (Some("中文"), DETACH_LABEL, true),
            (Some("中"), DETACH_LABEL, true),
            (None, DETACH_LABEL, true),
            (Some("中文"), DETACH_LABEL, false),
            (Some("中"), DETACH_LABEL, false),
        ]
    };
    let (zh_part, raw_detach, bracket_footer) = candidates
        .iter()
        .copied()
        .find(|&(cand_zh, cand_detach, cand_bracket)| {
            let cand_lang_w = match cand_zh {
                Some(zh) => 3_u16.saturating_add(display_width(zh)),
                None => 2,
            };
            let extra = if cand_bracket { 8 } else { 2 };
            area.width
                >= cand_lang_w
                    .saturating_add(display_width(cand_detach))
                    .saturating_add(raw_menu_w)
                    .saturating_add(extra)
        })
        .unwrap_or((
            None,
            if is_zh {
                DETACH_COMPACT_LABEL_ZH
            } else {
                DETACH_LABEL
            },
            false,
        ));
    let raw_lang_w = match zh_part {
        Some(zh) => 3_u16.saturating_add(display_width(zh)),
        None => 2,
    };
    let detach_text: Cow<'_, str> = if bracket_footer {
        Cow::Owned(format!("[{raw_detach}]"))
    } else {
        Cow::Borrowed(raw_detach)
    };
    let menu_text: Cow<'_, str> = if bracket_footer {
        Cow::Owned(format!("[{raw_menu}]"))
    } else {
        Cow::Borrowed(raw_menu)
    };
    let detach_w = display_width(&detach_text);
    let menu_w = raw_menu_w.saturating_add(if bracket_footer { 2 } else { 0 });
    let lang_w = raw_lang_w.saturating_add(if bracket_footer { 2 } else { 0 });
    let total_text = lang_w.saturating_add(detach_w).saturating_add(menu_w);
    let left_pad = u16::from(area.width >= total_text.saturating_add(3));
    let right_pad = u16::from(area.width >= total_text.saturating_add(4));
    let pill_bg = sidebar_pill_bg(light_theme, config);
    let button_fg = sidebar_pill_text_fg(light_theme, config);
    let active_lang_fg = if light_theme {
        Color::Rgb(29, 78, 216)
    } else if let Color::Rgb(r, g, b) = config.palette.text {
        Color::Rgb(r, g, b)
    } else {
        Color::Rgb(241, 245, 249)
    };
    let separator_fg = sidebar_pill_separator_fg(light_theme, config);
    let button_style = Style::default().fg(button_fg).bg(pill_bg);
    let active_lang_style = Style::default()
        .fg(active_lang_fg)
        .bg(pill_bg)
        .add_modifier(Modifier::BOLD);
    let separator_style = Style::default().fg(separator_fg).bg(pill_bg);

    let menu_slot_w = menu_w.saturating_add(right_pad).min(area.width);
    let menu_x = area.right().saturating_sub(menu_slot_w);
    hits.global_launcher = Rect::new(menu_x, area.y, menu_slot_w, 1);
    let menu_pill_w = menu_w.min(hits.global_launcher.width);
    if menu_pill_w > 0 {
        buffer.set_style(
            Rect::new(menu_x, area.y, menu_pill_w, 1),
            Style::default().bg(pill_bg),
        );
    }
    if attention {
        let menu_right = hits.global_launcher.right();
        let mut cur_x = menu_x;
        if bracket_footer {
            cur_x = put_segment(buffer, cur_x, area.y, menu_right, "[", separator_style);
        }
        cur_x = put_segment(
            buffer,
            cur_x,
            area.y,
            menu_right,
            "● ",
            Style::default()
                .fg(config.palette.accent)
                .bg(pill_bg)
                .add_modifier(Modifier::BOLD),
        );
        cur_x = put_segment(buffer, cur_x, area.y, menu_right, raw_menu, button_style);
        if bracket_footer {
            let _ = put_segment(buffer, cur_x, area.y, menu_right, "]", separator_style);
        }
    } else {
        put_text(
            buffer,
            menu_x,
            area.y,
            hits.global_launcher.width,
            &menu_text,
            button_style,
        );
    }

    let left_span = menu_x.saturating_sub(area.x);
    if left_span > lang_w {
        let lang_x = area
            .x
            .saturating_add(left_pad)
            .min(menu_x.saturating_sub(lang_w + 1));
        hits.language_toggle = Rect::new(
            area.x,
            area.y,
            lang_x.saturating_sub(area.x).saturating_add(lang_w),
            1,
        );
        let lang_right = lang_x.saturating_add(lang_w);
        buffer.set_style(
            Rect::new(lang_x, area.y, lang_w, 1),
            Style::default().bg(pill_bg),
        );
        if let Some(zh) = zh_part {
            let mut cur_x = lang_x;
            if bracket_footer {
                cur_x = put_segment(buffer, cur_x, area.y, lang_right, "[", separator_style);
            }
            let en_end = put_segment(
                buffer,
                cur_x,
                area.y,
                lang_right,
                "EN",
                if is_zh {
                    button_style
                } else {
                    active_lang_style
                },
            );
            let slash_end = put_segment(buffer, en_end, area.y, lang_right, "/", separator_style);
            let zh_end = put_segment(
                buffer,
                slash_end,
                area.y,
                lang_right,
                zh,
                if is_zh {
                    active_lang_style
                } else {
                    button_style
                },
            );
            if bracket_footer {
                let _ = put_segment(buffer, zh_end, area.y, lang_right, "]", separator_style);
            }
        } else {
            let compact_lang = if is_zh { "EN" } else { "中" };
            let compact_btn = if bracket_footer {
                Cow::Owned(format!("[{compact_lang}]"))
            } else {
                Cow::Borrowed(compact_lang)
            };
            put_text(buffer, lang_x, area.y, lang_w, &compact_btn, button_style);
        }

        let lang_end = hits.language_toggle.right();
        let mid_span = menu_x.saturating_sub(lang_end);
        if mid_span >= detach_w.saturating_add(2) {
            let detach_x = lang_end.saturating_add((mid_span - detach_w) / 2);
            hits.sidebar_detach = Rect::new(detach_x, area.y, detach_w, 1);
            buffer.set_style(hits.sidebar_detach, Style::default().bg(pill_bg));
            put_text(
                buffer,
                detach_x,
                area.y,
                detach_w,
                &detach_text,
                button_style,
            );
        }
    }
}

/// Render the pinned workflow lifecycle row (`● Status: Running` / `● 当前状态：运行中`, etc.)
/// directly above the left-sidebar control bar.
fn render_fore_rsi_workflow_status(
    buffer: &mut Buffer,
    area: Rect,
    status: &str,
    light_theme: bool,
    config: &ClientShellConfig,
) {
    use ratatui::style::Color;

    if area.width == 0 || area.height == 0 {
        return;
    }
    let is_zh = ui_language_is_chinese();
    let (glyph, label, color, row_bg) = match status {
        "running" => (
            "●",
            if is_zh { "运行中" } else { "Running" },
            config.palette.green,
            None,
        ),
        "pausing" => (
            "||",
            if is_zh { "暂停中…" } else { "Pausing…" },
            config.palette.yellow,
            None,
        ),
        "stopping" => (
            "■",
            if is_zh { "终止中…" } else { "Stopping…" },
            config.palette.red,
            None,
        ),
        "paused" => (
            "||",
            if is_zh { "已暂停" } else { "Paused" },
            config.palette.yellow,
            None,
        ),
        "paused_quota" => (
            "!",
            if is_zh { "额度用尽" } else { "Quota out" },
            if light_theme {
                Color::Rgb(146, 64, 14)
            } else {
                Color::Rgb(252, 211, 77)
            },
            Some(if light_theme {
                Color::Rgb(255, 251, 235)
            } else {
                Color::Rgb(56, 38, 14)
            }),
        ),
        "paused_quota_ready" => (
            "●",
            if is_zh {
                "额度已恢复"
            } else {
                "Quota ready"
            },
            if light_theme {
                Color::Rgb(6, 95, 70)
            } else {
                Color::Rgb(110, 231, 183)
            },
            Some(if light_theme {
                Color::Rgb(236, 253, 245)
            } else {
                Color::Rgb(16, 48, 38)
            }),
        ),
        "paused_auth" => (
            "!",
            if is_zh { "需要登录" } else { "Sign in" },
            if light_theme {
                Color::Rgb(146, 64, 14)
            } else {
                Color::Rgb(252, 211, 77)
            },
            Some(if light_theme {
                Color::Rgb(255, 251, 235)
            } else {
                Color::Rgb(56, 38, 14)
            }),
        ),
        "paused_fault" => (
            "!",
            if is_zh { "异常暂停" } else { "Fault pause" },
            if light_theme {
                Color::Rgb(159, 18, 57)
            } else {
                Color::Rgb(253, 164, 175)
            },
            Some(if light_theme {
                Color::Rgb(255, 241, 242)
            } else {
                Color::Rgb(62, 20, 32)
            }),
        ),
        "stopped_deadline" => (
            "■",
            if is_zh { "时限已到" } else { "Time up" },
            if light_theme {
                Color::Rgb(146, 64, 14)
            } else {
                Color::Rgb(252, 211, 77)
            },
            Some(if light_theme {
                Color::Rgb(255, 251, 235)
            } else {
                Color::Rgb(56, 38, 14)
            }),
        ),
        "stopped_budget" => (
            "■",
            if is_zh { "预算用尽" } else { "Budget up" },
            if light_theme {
                Color::Rgb(146, 64, 14)
            } else {
                Color::Rgb(252, 211, 77)
            },
            Some(if light_theme {
                Color::Rgb(255, 251, 235)
            } else {
                Color::Rgb(56, 38, 14)
            }),
        ),
        "stopped_condition" => (
            "■",
            if is_zh { "达标停止" } else { "Goal met" },
            config.palette.green,
            None,
        ),
        "stopped" => (
            "■",
            if is_zh { "已停止" } else { "Stopped" },
            config.palette.red,
            None,
        ),
        "completed" => (
            "✓",
            if is_zh { "已完成" } else { "Completed" },
            config.palette.green,
            None,
        ),
        "failed" => (
            "✕",
            if is_zh { "运行失败" } else { "Failed" },
            config.palette.red,
            None,
        ),
        "interrupted" => (
            "!",
            if is_zh { "已中断" } else { "Interrupted" },
            config.palette.yellow,
            None,
        ),
        _ => ("·", status, config.palette.subtext0, None),
    };
    if let Some(bg) = row_bg {
        buffer.set_style(area, Style::default().bg(bg));
    }
    let prefix = if is_zh { "当前状态：" } else { "Status: " };
    let full_width = display_width(glyph)
        .saturating_add(1)
        .saturating_add(display_width(prefix))
        .saturating_add(display_width(label));
    let mut status_style = Style::default().fg(color).add_modifier(Modifier::BOLD);
    let mut prefix_style = Style::default().fg(if row_bg.is_some() {
        color
    } else {
        config.palette.subtext0
    });
    if let Some(bg) = row_bg {
        status_style = status_style.bg(bg);
        prefix_style = prefix_style.bg(bg);
    }
    if area.width >= full_width {
        let pad = u16::from(area.width > full_width);
        let right = area.right();
        let glyph_prefix = format!("{glyph} ");
        let prefix_x = put_segment(
            buffer,
            area.x.saturating_add(pad),
            area.y,
            right,
            &glyph_prefix,
            status_style,
        );
        let label_x = put_segment(buffer, prefix_x, area.y, right, prefix, prefix_style);
        put_text(
            buffer,
            label_x,
            area.y,
            right.saturating_sub(label_x),
            label,
            status_style,
        );
        return;
    }
    let compact = format!("{glyph} {label}");
    let pad = u16::from(area.width > display_width(&compact));
    put_text(
        buffer,
        area.x.saturating_add(pad),
        area.y,
        area.width.saturating_sub(pad),
        &compact,
        status_style,
    );
}

/// Render the pinned `⚙ 账号与预算` / `! 账号与预算 (需登录)` button row in the left sidebar.
#[allow(clippy::too_many_arguments)]
fn render_fore_rsi_budget_bar(
    buffer: &mut Buffer,
    area: Rect,
    workflow_status: Option<&str>,
    budget_attention: Option<&str>,
    auth_needed: bool,
    light_theme: bool,
    config: &ClientShellConfig,
    hits: &mut ShellHitMap,
) {
    use ratatui::style::Color;

    if area.width == 0 || area.height == 0 {
        return;
    }
    let is_zh = ui_language_is_chinese();
    let quota_ready =
        matches!(workflow_status, Some("paused_quota_ready")) || budget_attention == Some("ready");
    let action_needed = !auth_needed
        && !quota_ready
        && (budget_attention == Some("action")
            || matches!(
                workflow_status,
                Some("paused_quota" | "stopped_budget" | "stopped_deadline")
            ));
    let pick_budget_label =
        |full: &'static str, compact: &'static str, mini: &'static str| -> &'static str {
            if area.width >= display_width(full).saturating_add(3) {
                full
            } else if area.width >= display_width(compact).saturating_add(2) {
                compact
            } else {
                mini
            }
        };
    let raw_label = if auth_needed {
        if is_zh {
            pick_budget_label(
                BUDGET_AUTH_LABEL_ZH,
                BUDGET_AUTH_COMPACT_LABEL_ZH,
                BUDGET_AUTH_COMPACT_LABEL_ZH,
            )
        } else {
            pick_budget_label(
                BUDGET_AUTH_LABEL,
                BUDGET_AUTH_COMPACT_LABEL,
                BUDGET_AUTH_MINI_LABEL,
            )
        }
    } else if quota_ready {
        if is_zh {
            pick_budget_label(
                BUDGET_READY_LABEL_ZH,
                BUDGET_READY_COMPACT_LABEL_ZH,
                BUDGET_READY_COMPACT_LABEL_ZH,
            )
        } else {
            pick_budget_label(
                BUDGET_READY_LABEL,
                BUDGET_READY_COMPACT_LABEL,
                BUDGET_READY_MINI_LABEL,
            )
        }
    } else if action_needed {
        if is_zh {
            pick_budget_label(
                BUDGET_ACTION_LABEL_ZH,
                BUDGET_ACTION_COMPACT_LABEL_ZH,
                BUDGET_ACTION_COMPACT_LABEL_ZH,
            )
        } else {
            pick_budget_label(
                BUDGET_ACTION_LABEL,
                BUDGET_ACTION_COMPACT_LABEL,
                BUDGET_ACTION_MINI_LABEL,
            )
        }
    } else if is_zh {
        pick_budget_label(
            BUDGET_LABEL_ZH,
            BUDGET_COMPACT_LABEL_ZH,
            BUDGET_COMPACT_LABEL_ZH,
        )
    } else {
        pick_budget_label(BUDGET_LABEL, BUDGET_COMPACT_LABEL, BUDGET_COMPACT_LABEL)
    };
    let label = bracket_button_if_fits(raw_label, area.width);
    let label_w = display_width(&label);
    let pad = u16::from(area.width > label_w.saturating_add(1));
    let btn_x = area.x.saturating_add(pad);
    let btn_w = label_w.min(area.width.saturating_sub(pad));
    let style = if auth_needed || action_needed {
        let (fg, bg) = if light_theme {
            (Color::Rgb(146, 64, 14), Color::Rgb(255, 251, 235))
        } else {
            (Color::Rgb(252, 211, 77), Color::Rgb(56, 38, 14))
        };
        buffer.set_style(area, Style::default().bg(bg));
        Style::default().fg(fg).bg(bg).add_modifier(Modifier::BOLD)
    } else if quota_ready {
        let (fg, bg) = if light_theme {
            (Color::Rgb(6, 95, 70), Color::Rgb(236, 253, 245))
        } else {
            (Color::Rgb(110, 231, 183), Color::Rgb(16, 48, 38))
        };
        buffer.set_style(area, Style::default().bg(bg));
        Style::default().fg(fg).bg(bg).add_modifier(Modifier::BOLD)
    } else {
        let pill_bg = sidebar_pill_bg(light_theme, config);
        let accent_fg = if light_theme {
            Color::Rgb(29, 78, 216)
        } else {
            config.palette.accent
        };
        if btn_w > 0 {
            buffer.set_style(
                Rect::new(btn_x, area.y, btn_w, 1),
                Style::default().bg(pill_bg),
            );
        }
        Style::default()
            .fg(accent_fg)
            .bg(pill_bg)
            .add_modifier(Modifier::BOLD)
    };
    hits.sidebar_budget = area;
    put_text(
        buffer,
        btn_x,
        area.y,
        area.width.saturating_sub(pad),
        &label,
        style,
    );
}

/// Render the pinned `▶ Resume` / `|| Pause` / `■ Terminate` row above the left-sidebar footer.
fn render_fore_rsi_control_bar(
    buffer: &mut Buffer,
    area: Rect,
    ctrl: ForeRsiControlBar<'_>,
    light_theme: bool,
    config: &ClientShellConfig,
    hits: &mut ShellHitMap,
) {
    use ratatui::style::Color;

    if area.width == 0 || area.height == 0 {
        return;
    }
    let is_zh = ui_language_is_chinese();
    let pill_bg = sidebar_pill_bg(light_theme, config);
    let muted_fg = sidebar_pill_text_fg(light_theme, config);
    let resume_fg = if light_theme {
        Color::Rgb(6, 95, 70)
    } else {
        config.palette.green
    };
    let pause_fg = if light_theme {
        Color::Rgb(146, 64, 14)
    } else {
        config.palette.yellow
    };
    let finish_fg = if light_theme {
        Color::Rgb(159, 18, 57)
    } else {
        config.palette.red
    };
    if is_session_resuming(ctrl.session_dir.as_ref()) {
        let raw_label = if is_zh {
            RESUMING_LABEL_ZH
        } else {
            RESUMING_LABEL
        };
        let label = bracket_button_if_fits(raw_label, area.width);
        let label_w = display_width(&label);
        let pad = u16::from(area.width > label_w.saturating_add(1));
        let btn_x = area.x.saturating_add(pad);
        let btn_w = label_w.min(area.width.saturating_sub(pad));
        if btn_w > 0 {
            buffer.set_style(
                Rect::new(btn_x, area.y, btn_w, 1),
                Style::default().bg(pill_bg),
            );
        }
        hits.sidebar_resume = area;
        put_text(
            buffer,
            btn_x,
            area.y,
            area.width.saturating_sub(pad),
            &label,
            Style::default().fg(muted_fg).bg(pill_bg),
        );
        return;
    }
    if let Some(finishing) = ctrl
        .stopping_status
        .or_else(|| session_stopping_mode(ctrl.session_dir.as_ref()))
    {
        let raw_label = match (finishing, is_zh) {
            (true, true) => FINISHING_LABEL_ZH,
            (true, false) => FINISHING_LABEL,
            (false, true) => PAUSING_LABEL_ZH,
            (false, false) => PAUSING_LABEL,
        };
        let label = bracket_button_if_fits(raw_label, area.width);
        let label_w = display_width(&label);
        let pad = u16::from(area.width > label_w.saturating_add(1));
        let btn_x = area.x.saturating_add(pad);
        let btn_w = label_w.min(area.width.saturating_sub(pad));
        if btn_w > 0 {
            buffer.set_style(
                Rect::new(btn_x, area.y, btn_w, 1),
                Style::default().bg(pill_bg),
            );
        }
        put_text(
            buffer,
            btn_x,
            area.y,
            area.width.saturating_sub(pad),
            &label,
            Style::default().fg(muted_fg).bg(pill_bg),
        );
        return;
    }

    let left_btn = if ctrl.can_resume {
        Some((
            if is_zh { RESUME_LABEL_ZH } else { RESUME_LABEL },
            Style::default()
                .fg(resume_fg)
                .bg(pill_bg)
                .add_modifier(Modifier::BOLD),
            true,
        ))
    } else if ctrl.can_pause {
        Some((
            if is_zh { PAUSE_LABEL_ZH } else { PAUSE_LABEL },
            Style::default()
                .fg(pause_fg)
                .bg(pill_bg)
                .add_modifier(Modifier::BOLD),
            false,
        ))
    } else {
        None
    };

    let confirming = ctrl.can_finish && is_confirming_finish(ctrl.session_dir.as_ref());
    let right_btn = if ctrl.can_finish {
        let label = match (confirming, is_zh) {
            (true, true) => CONFIRM_FINISH_LABEL_ZH,
            (true, false) => CONFIRM_FINISH_LABEL,
            (false, true) => FINISH_LABEL_ZH,
            (false, false) => FINISH_LABEL,
        };
        let mut style = Style::default().fg(finish_fg).bg(pill_bg);
        if confirming {
            style = style
                .add_modifier(Modifier::BOLD)
                .add_modifier(Modifier::UNDERLINED);
        }
        Some((label, style))
    } else {
        None
    };

    match (left_btn, right_btn) {
        (Some((raw_label, style, is_resume)), None) => {
            let label = bracket_button_if_fits(raw_label, area.width);
            let label_w = display_width(&label);
            let pad = u16::from(area.width > label_w.saturating_add(1));
            let btn_x = area.x.saturating_add(pad);
            let btn_w = label_w.min(area.width.saturating_sub(pad));
            if btn_w > 0 {
                buffer.set_style(
                    Rect::new(btn_x, area.y, btn_w, 1),
                    Style::default().bg(pill_bg),
                );
            }
            if is_resume {
                hits.sidebar_resume = area;
            } else {
                hits.sidebar_pause = area;
            }
            put_text(
                buffer,
                btn_x,
                area.y,
                area.width.saturating_sub(pad),
                &label,
                style,
            );
        }
        (None, Some((raw_label, style))) => {
            let label = bracket_button_if_fits(raw_label, area.width);
            let label_w = display_width(&label);
            let pad = u16::from(area.width > label_w.saturating_add(1));
            let btn_x = area.x.saturating_add(pad);
            let btn_w = label_w.min(area.width.saturating_sub(pad));
            if btn_w > 0 {
                buffer.set_style(
                    Rect::new(btn_x, area.y, btn_w, 1),
                    Style::default().bg(pill_bg),
                );
            }
            hits.sidebar_finish = area;
            put_text(
                buffer,
                btn_x,
                area.y,
                area.width.saturating_sub(pad),
                &label,
                style,
            );
        }
        (Some((_l_default, l_style, is_resume)), Some((_r_default, r_style))) => {
            let pair_candidates: &[(&str, &str, &str)] = match (is_zh, is_resume) {
                (true, true) => &[
                    (RESUME_LABEL_ZH, FINISH_LABEL_ZH, CONFIRM_FINISH_LABEL_ZH),
                    (
                        RESUME_LABEL_ZH,
                        FINISH_LABEL_ZH,
                        CONFIRM_FINISH_COMPACT_LABEL_ZH,
                    ),
                    (
                        RESUME_COMPACT_LABEL_ZH,
                        FINISH_LABEL_ZH,
                        CONFIRM_FINISH_COMPACT_LABEL_ZH,
                    ),
                ],
                (true, false) => &[
                    (PAUSE_LABEL_ZH, FINISH_LABEL_ZH, CONFIRM_FINISH_LABEL_ZH),
                    (
                        PAUSE_LABEL_ZH,
                        FINISH_LABEL_ZH,
                        CONFIRM_FINISH_COMPACT_LABEL_ZH,
                    ),
                    (
                        PAUSE_COMPACT_LABEL_ZH,
                        FINISH_LABEL_ZH,
                        CONFIRM_FINISH_COMPACT_LABEL_ZH,
                    ),
                ],
                (false, true) => &[
                    (RESUME_LABEL, FINISH_LABEL, CONFIRM_FINISH_LABEL),
                    (RESUME_LABEL, FINISH_COMPACT_LABEL, CONFIRM_FINISH_LABEL),
                    (
                        RESUME_LABEL,
                        FINISH_COMPACT_LABEL,
                        CONFIRM_FINISH_COMPACT_LABEL,
                    ),
                    (
                        RESUME_COMPACT_LABEL,
                        FINISH_COMPACT_LABEL,
                        CONFIRM_FINISH_COMPACT_LABEL,
                    ),
                ],
                (false, false) => &[
                    (PAUSE_LABEL, FINISH_LABEL, CONFIRM_FINISH_LABEL),
                    (PAUSE_LABEL, FINISH_COMPACT_LABEL, CONFIRM_FINISH_LABEL),
                    (
                        PAUSE_LABEL,
                        FINISH_COMPACT_LABEL,
                        CONFIRM_FINISH_COMPACT_LABEL,
                    ),
                    (
                        PAUSE_COMPACT_LABEL,
                        FINISH_COMPACT_LABEL,
                        CONFIRM_FINISH_COMPACT_LABEL,
                    ),
                ],
            };
            let (l_raw, r_normal, r_confirm) = pair_candidates
                .iter()
                .copied()
                .find(|&(cand_l, cand_rn, cand_rc)| {
                    let max_r = display_width(cand_rn).max(display_width(cand_rc));
                    area.width
                        >= display_width(cand_l)
                            .saturating_add(max_r)
                            .saturating_add(5)
                })
                .unwrap_or_else(|| pair_candidates[pair_candidates.len() - 1]);
            let r_raw = if confirming { r_confirm } else { r_normal };
            let raw_pair_w = display_width(l_raw).saturating_add(display_width(r_raw));
            let both_bracketed = area.width >= raw_pair_w.saturating_add(5);
            let min_gap: u16 = if both_bracketed && area.width < raw_pair_w.saturating_add(6) {
                1
            } else {
                2
            };
            let (l_label, r_label): (Cow<'_, str>, Cow<'_, str>) = if both_bracketed {
                (
                    Cow::Owned(format!("[{l_raw}]")),
                    Cow::Owned(format!("[{r_raw}]")),
                )
            } else {
                (Cow::Borrowed(l_raw), Cow::Borrowed(r_raw))
            };
            let pair_w = display_width(&l_label)
                .saturating_add(display_width(&r_label))
                .saturating_add(min_gap);
            let pad = u16::from(area.width > 16 && area.width >= pair_w.saturating_add(2));
            let l_w = display_width(&l_label).min(area.width.saturating_sub(pad));
            let l_x = area.x.saturating_add(pad);
            if l_w > 0 {
                buffer.set_style(Rect::new(l_x, area.y, l_w, 1), Style::default().bg(pill_bg));
            }
            put_text(buffer, l_x, area.y, l_w, &l_label, l_style);

            let r_w = display_width(&r_label);
            let avail_after_left = area
                .right()
                .saturating_sub(l_x.saturating_add(l_w).saturating_add(min_gap));
            let mut l_hit_right = l_x
                .saturating_add(l_w)
                .saturating_add(u16::from(min_gap >= 2))
                .min(area.right());
            if avail_after_left >= r_w && r_w > 0 {
                let r_x = area
                    .right()
                    .saturating_sub(r_w.saturating_add(pad))
                    .max(l_x + l_w + min_gap);
                let r_hit_x = r_x
                    .saturating_sub(u16::from(min_gap >= 2))
                    .max(l_x.saturating_add(l_w));
                l_hit_right = l_hit_right.min(r_hit_x);
                hits.sidebar_finish =
                    Rect::new(r_hit_x, area.y, area.right().saturating_sub(r_hit_x), 1);
                buffer.set_style(Rect::new(r_x, area.y, r_w, 1), Style::default().bg(pill_bg));
                put_text(buffer, r_x, area.y, r_w, &r_label, r_style);
            }
            let l_rect = Rect::new(area.x, area.y, l_hit_right.saturating_sub(area.x), 1);
            if is_resume {
                hits.sidebar_resume = l_rect;
            } else {
                hits.sidebar_pause = l_rect;
            }
        }
        (None, None) => {}
    }
}

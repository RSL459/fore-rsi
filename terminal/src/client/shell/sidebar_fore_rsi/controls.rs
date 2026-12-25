// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the Herdr and ForeRSI projects

//! ForeRSI UI language state, pane metadata token queries, and atomic runtime control IPC.

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    sync::atomic::{AtomicU64, Ordering},
};

use crate::protocol::{ClientShellPane, ClientShellSnapshot};

pub(super) const GROUP_TOKEN: &str = "forersi_group";
pub(super) const GROUP_ORDER_TOKEN: &str = "forersi_group_order";
pub(super) const MEMBER_TOKEN: &str = "forersi_member";
pub(super) const ENTRY_TOKEN: &str = "forersi_entry";
pub(super) const VIEW_TOKEN: &str = "forersi_view";
pub(super) const CAN_RESUME_TOKEN: &str = "forersi_can_resume";
pub(super) const CAN_PAUSE_TOKEN: &str = "forersi_can_pause";
pub(super) const CAN_FINISH_TOKEN: &str = "forersi_can_finish";
pub(super) const WORKFLOW_STATUS_TOKEN: &str = "forersi_workflow_status";
pub(super) const SESSION_DIR_TOKEN: &str = "forersi_session_dir";
pub(super) const ROOT_SESSION_DIR_TOKEN: &str = "forersi_root_session_dir";
pub(super) const VIEWED_INNER_SESSION_TOKEN: &str = "forersi_viewed_inner_session";
pub(super) const INNER_CATALOG_TOKEN: &str = "forersi_inner_catalog";
pub(super) const INNER_SESSION_TOKEN: &str = "forersi_inner_session";
pub(super) const INNER_SESSIONS_GROUP_KEY: &str = "forersi_inner_sessions";
pub(super) const AGENT_STATE_METADATA_KEY: &str = "forersi_state";
pub(super) const BUDGET_ATTENTION_TOKEN: &str = "forersi_budget_attention";
pub(super) const ALERT_KIND_TOKEN: &str = "forersi_alert_kind";
pub(super) const ALERT_TEXT_TOKEN: &str = "forersi_alert_text";

const UI_LANGUAGE_CACHE_TTL: std::time::Duration = std::time::Duration::from_millis(500);
const RESUME_OPTIMISTIC_TTL: std::time::Duration = std::time::Duration::from_secs(6);
const CONFIRM_FINISH_TTL: std::time::Duration = std::time::Duration::from_secs(4);
pub(super) const LEGACY_TRUNCATED_TOKEN_VALUE_LEN: usize = 80;

static NEXT_UI_LANGUAGE_TEMP: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static UI_LANGUAGE_CACHE: std::cell::Cell<Option<(std::time::Instant, bool)>> =
        const { std::cell::Cell::new(None) };
    static RESUMING_SESSION: std::cell::RefCell<Option<(String, std::time::Instant)>> =
        const { std::cell::RefCell::new(None) };
    static RESUMING_ALERT: std::cell::RefCell<Option<(String, String, std::time::Instant)>> =
        const { std::cell::RefCell::new(None) };
    static STOPPING_SESSION: std::cell::RefCell<Option<(String, bool, std::time::Instant)>> =
        const { std::cell::RefCell::new(None) };
    static CONFIRM_FINISH_SESSION: std::cell::RefCell<Option<(String, std::time::Instant)>> =
        const { std::cell::RefCell::new(None) };
    static OPTIMISTIC_VIEWED_INNER: std::cell::RefCell<Option<(String, String, std::time::Instant)>> =
        const { std::cell::RefCell::new(None) };
    static RESOLVED_SESSION_DIRS: std::cell::RefCell<HashMap<String, String>> =
        std::cell::RefCell::new(HashMap::new());
    #[cfg(test)]
    static TEST_UI_LANGUAGE_PATH: std::cell::RefCell<Option<std::path::PathBuf>> =
        const { std::cell::RefCell::new(None) };
}

#[derive(Clone)]
pub(in crate::client::shell) struct ForeRsiControlBar<'a> {
    pub(in crate::client::shell) session_dir: Cow<'a, str>,
    pub(in crate::client::shell) can_resume: bool,
    pub(in crate::client::shell) can_pause: bool,
    pub(in crate::client::shell) can_finish: bool,
    pub(in crate::client::shell) stopping_status: Option<bool>,
}

/// Return whether the shared ForeRSI UI language preference is set to Chinese (`"zh"`).
///
/// Called by ForeRSI sidebar, menu, overlay, mode-bar, and confirmation renderers. Caches the
/// file check per thread for `UI_LANGUAGE_CACHE_TTL` so 60 FPS frame composition avoids per-frame
/// filesystem reads while still syncing external `Work progress` toggles within 500 ms.
pub(in crate::client::shell) fn ui_language_is_chinese() -> bool {
    let Some(path) = ui_language_path() else {
        return false;
    };
    let now = std::time::Instant::now();
    if let Some((checked_at, is_zh)) = UI_LANGUAGE_CACHE.with(|cache| cache.get()) {
        if now.saturating_duration_since(checked_at) < UI_LANGUAGE_CACHE_TTL {
            return is_zh;
        }
    }
    let is_zh = std::fs::read(path).is_ok_and(|value| value.trim_ascii() == b"zh");
    UI_LANGUAGE_CACHE.with(|cache| cache.set(Some((now, is_zh))));
    is_zh
}

/// Toggle the shared ForeRSI UI language (`"en"` <-> `"zh"`) atomically on disk and refresh cache.
///
/// Called by `ClientShellState::handle_mouse` when clicking the sidebar footer language button.
/// Writes `<config_dir>/ui-language` via a private (`0o600`) sibling staging file in a `0o700`
/// parent directory and returns whether the newly persisted preference is Chinese.
pub(in crate::client::shell) fn toggle_ui_language() -> std::io::Result<bool> {
    use std::io::Write as _;

    let path = ui_language_path().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "ui-language path is not configured",
        )
    })?;
    let next_is_zh = !std::fs::read(&path).is_ok_and(|value| value.trim_ascii() == b"zh");
    let parent = path.parent().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "ui-language path has no parent directory",
        )
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        let mut builder = std::fs::DirBuilder::new();
        builder.recursive(true).mode(0o700);
        builder.create(parent)?;
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(parent)?;
    }
    let sequence = NEXT_UI_LANGUAGE_TEMP.fetch_add(1, Ordering::Relaxed);
    let temp_path = parent.join(format!(
        ".ui-language.tmp-{}-{sequence}",
        std::process::id()
    ));
    let write_result = (|| -> std::io::Result<()> {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        let mut file = options.open(&temp_path)?;
        file.write_all(if next_is_zh { b"zh\n" } else { b"en\n" })?;
        file.flush()?;
        drop(file);
        std::fs::rename(&temp_path, &path)
    })();
    if write_result.is_err() {
        let _ = std::fs::remove_file(&temp_path);
        return write_result.map(|()| next_is_zh);
    }
    UI_LANGUAGE_CACHE.with(|cache| cache.set(Some((std::time::Instant::now(), next_is_zh))));
    Ok(next_is_zh)
}

pub(super) fn token<'a>(tokens: &'a [(String, String)], key: &str) -> Option<&'a str> {
    tokens
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value.as_str())
}

/// Return whether the snapshot contains any workflow-managed agent pane (including standby).
pub(in crate::client::shell) fn has_workflow_agent_panes(snapshot: &ClientShellSnapshot) -> bool {
    snapshot.panes.iter().any(|pane| {
        token(&pane.tokens, GROUP_TOKEN).is_some() || token(&pane.tokens, MEMBER_TOKEN).is_some()
    })
}

/// Return whether any workflow-managed pane owns a live agent in an active execution state.
pub(in crate::client::shell) fn has_active_workflow_agents(snapshot: &ClientShellSnapshot) -> bool {
    match workflow_status_token(snapshot) {
        Some("running" | "pausing" | "stopping") => return true,
        Some(
            "paused" | "stopped" | "stopped_budget" | "stopped_deadline" | "stopped_condition"
            | "completed" | "failed" | "interrupted",
        ) => return false,
        _ => {}
    }
    snapshot.panes.iter().any(|pane| {
        if token(&pane.tokens, INNER_SESSION_TOKEN).is_some() {
            return false;
        }
        let is_workflow_member = token(&pane.tokens, GROUP_TOKEN).is_some()
            || token(&pane.tokens, MEMBER_TOKEN).is_some();
        let state = token(&pane.tokens, AGENT_STATE_METADATA_KEY);
        is_workflow_member
            && matches!(
                state,
                Some("queued" | "running" | "waiting" | "sleeping" | "pausing")
            )
    })
}

/// Return the workflow lifecycle status token advertised by `Work progress`, if any.
pub(in crate::client::shell) fn workflow_status_token(
    snapshot: &ClientShellSnapshot,
) -> Option<&str> {
    let pane = progress_pane(snapshot)?;
    token(&pane.tokens, WORKFLOW_STATUS_TOKEN).filter(|value| !value.is_empty())
}

/// Return `<session_dir>` and active control flags advertised by `Work progress`.
pub(in crate::client::shell) fn session_controls(
    snapshot: &ClientShellSnapshot,
) -> Option<ForeRsiControlBar<'_>> {
    let pane = progress_pane(snapshot)?;
    if token(&pane.tokens, ALERT_KIND_TOKEN)
        .filter(|value| !value.is_empty())
        .is_none()
    {
        clear_resuming_alert();
    }
    let session_dir = resolve_session_dir_token(token(&pane.tokens, SESSION_DIR_TOKEN)?);
    let can_resume = progress_flag(pane, CAN_RESUME_TOKEN);
    let can_pause = progress_flag(pane, CAN_PAUSE_TOKEN);
    let can_finish = progress_flag(pane, CAN_FINISH_TOKEN);
    let stopping_status = match token(&pane.tokens, WORKFLOW_STATUS_TOKEN) {
        Some("pausing") => Some(false),
        Some("stopping") => Some(true),
        _ => None,
    };
    if !can_resume {
        RESUMING_SESSION.with(|slot| {
            *slot.borrow_mut() = None;
        });
    }
    if !can_pause && !can_finish && stopping_status.is_none() {
        STOPPING_SESSION.with(|slot| {
            *slot.borrow_mut() = None;
        });
    } else if can_resume && stopping_status.is_none() {
        STOPPING_SESSION.with(|slot| {
            if matches!(slot.borrow().as_ref(), Some((_, false, _))) {
                *slot.borrow_mut() = None;
            }
        });
    }
    if !can_finish {
        CONFIRM_FINISH_SESSION.with(|slot| {
            *slot.borrow_mut() = None;
        });
    }
    if !can_resume && !can_pause && !can_finish && stopping_status.is_none() {
        return None;
    }
    Some(ForeRsiControlBar {
        session_dir,
        can_resume,
        can_pause,
        can_finish,
        stopping_status,
    })
}

/// Return `<session_dir>` when `Work progress` advertises a resumable stopped/failed session.
pub(in crate::client::shell) fn resumable_session_dir(
    snapshot: &ClientShellSnapshot,
) -> Option<Cow<'_, str>> {
    session_controls(snapshot)
        .filter(|ctrl| ctrl.can_resume)
        .map(|ctrl| ctrl.session_dir)
}

pub(super) fn write_runtime_request(
    session_dir: &str,
    filename: &str,
    payload: &[u8],
) -> std::io::Result<()> {
    use std::io::Write as _;

    let runtime_dir = std::path::Path::new(session_dir).join("runtime");
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        let mut builder = std::fs::DirBuilder::new();
        builder.recursive(true).mode(0o700);
        builder.create(&runtime_dir)?;
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(&runtime_dir)?;
    }
    let sequence = NEXT_UI_LANGUAGE_TEMP.fetch_add(1, Ordering::Relaxed);
    let temp_path = runtime_dir.join(format!("{filename}.tmp-{}-{sequence}", std::process::id()));
    let target_path = runtime_dir.join(filename);
    let write_result = (|| -> std::io::Result<()> {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        let mut file = options.open(&temp_path)?;
        file.write_all(payload)?;
        file.flush()?;
        drop(file);
        std::fs::rename(&temp_path, &target_path)
    })();
    if write_result.is_err() {
        let _ = std::fs::remove_file(&temp_path);
    }
    write_result
}

/// Atomically write `<session_dir>/runtime/.resume-request` when `▶ Resume` is clicked.
pub(in crate::client::shell) fn request_workflow_resume(session_dir: &str) -> std::io::Result<()> {
    write_runtime_request(session_dir, ".resume-request", b"resume\n")?;
    CONFIRM_FINISH_SESSION.with(|slot| {
        *slot.borrow_mut() = None;
    });
    RESUMING_SESSION.with(|slot| {
        *slot.borrow_mut() = Some((
            session_dir.to_owned(),
            std::time::Instant::now() + RESUME_OPTIMISTIC_TTL,
        ));
    });
    Ok(())
}

/// Atomically write `<session_dir>/runtime/.stop-request` (`pause` or `finish`).
pub(in crate::client::shell) fn request_workflow_stop(
    session_dir: &str,
    finish: bool,
) -> std::io::Result<()> {
    let payload: &[u8] = if finish { b"finish\n" } else { b"pause\n" };
    write_runtime_request(session_dir, ".stop-request", payload)?;
    CONFIRM_FINISH_SESSION.with(|slot| {
        *slot.borrow_mut() = None;
    });
    STOPPING_SESSION.with(|slot| {
        *slot.borrow_mut() = Some((
            session_dir.to_owned(),
            finish,
            std::time::Instant::now() + RESUME_OPTIMISTIC_TTL,
        ));
    });
    Ok(())
}

/// Arm a 4-second inline confirmation on 1st click; return `true` on 2nd click within TTL.
pub(in crate::client::shell) fn arm_or_confirm_workflow_finish(session_dir: &str) -> bool {
    CONFIRM_FINISH_SESSION.with(|slot| {
        let now = std::time::Instant::now();
        let mut active = slot.borrow_mut();
        if let Some((dir, until)) = active.as_ref() {
            if dir == session_dir && now < *until {
                *active = None;
                return true;
            }
        }
        *active = Some((session_dir.to_owned(), now + CONFIRM_FINISH_TTL));
        false
    })
}

pub(super) fn is_session_resuming(session_dir: &str) -> bool {
    RESUMING_SESSION.with(|slot| {
        let mut active = slot.borrow_mut();
        match active.as_ref() {
            Some((dir, until)) if dir == session_dir && std::time::Instant::now() < *until => true,
            Some(_) => {
                *active = None;
                false
            }
            None => false,
        }
    })
}

pub(super) fn session_stopping_mode(session_dir: &str) -> Option<bool> {
    STOPPING_SESSION.with(|slot| {
        let mut active = slot.borrow_mut();
        match active.as_ref() {
            Some((dir, finish, until))
                if dir == session_dir && std::time::Instant::now() < *until =>
            {
                Some(*finish)
            }
            Some(_) => {
                *active = None;
                None
            }
            None => None,
        }
    })
}

pub(super) fn is_confirming_finish(session_dir: &str) -> bool {
    CONFIRM_FINISH_SESSION.with(|slot| {
        let mut active = slot.borrow_mut();
        match active.as_ref() {
            Some((dir, until)) if dir == session_dir && std::time::Instant::now() < *until => true,
            Some(_) => {
                *active = None;
                false
            }
            None => false,
        }
    })
}

/// Return the explicit `forersi_alert_kind` metadata token advertised by `Work progress`, if any.
pub(in crate::client::shell) fn active_alert_kind_token(
    snapshot: &ClientShellSnapshot,
) -> Option<&str> {
    let pane = progress_pane(snapshot)?;
    token(&pane.tokens, ALERT_KIND_TOKEN).filter(|value| !value.is_empty())
}

pub(super) fn clear_resuming_alert() {
    RESUMING_ALERT.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

pub(super) fn is_alert_resuming(root_session_dir: &str, current_alert_kind: Option<&str>) -> bool {
    let Some(expected_kind) = current_alert_kind.filter(|value| !value.is_empty()) else {
        clear_resuming_alert();
        return false;
    };
    RESUMING_ALERT.with(|slot| {
        let mut active = slot.borrow_mut();
        match active.as_ref() {
            Some((dir, kind, until))
                if dir == root_session_dir
                    && kind == expected_kind
                    && std::time::Instant::now() < *until =>
            {
                true
            }
            Some(_) => {
                *active = None;
                false
            }
            None => false,
        }
    })
}

/// Return the earliest optimistic sidebar badge deadline (`Confirm`, `Resuming…`, `Pausing…`, view switch).
pub(in crate::client::shell) fn next_optimistic_deadline() -> Option<std::time::Instant> {
    let mut earliest: Option<std::time::Instant> = None;
    let mut consider = |candidate: Option<std::time::Instant>| {
        if let Some(deadline) = candidate {
            earliest = Some(earliest.map_or(deadline, |cur| cur.min(deadline)));
        }
    };
    consider(RESUMING_SESSION.with(|s| s.borrow().as_ref().map(|(_, u)| *u)));
    consider(RESUMING_ALERT.with(|s| s.borrow().as_ref().map(|(_, _, u)| *u)));
    consider(STOPPING_SESSION.with(|s| s.borrow().as_ref().map(|(_, _, u)| *u)));
    consider(CONFIRM_FINISH_SESSION.with(|s| s.borrow().as_ref().map(|(_, u)| *u)));
    consider(OPTIMISTIC_VIEWED_INNER.with(|s| s.borrow().as_ref().map(|(_, _, u)| *u)));
    earliest
}

/// Clear expired optimistic sidebar badge deadlines and return `true` when any expired.
pub(in crate::client::shell) fn expire_optimistic_deadlines(now: std::time::Instant) -> bool {
    let mut expired = false;
    RESUMING_SESSION.with(|slot| {
        let mut guard = slot.borrow_mut();
        if guard.as_ref().is_some_and(|(_, u)| now >= *u) {
            *guard = None;
            expired = true;
        }
    });
    RESUMING_ALERT.with(|slot| {
        let mut guard = slot.borrow_mut();
        if guard.as_ref().is_some_and(|(_, _, u)| now >= *u) {
            *guard = None;
            expired = true;
        }
    });
    STOPPING_SESSION.with(|slot| {
        let mut guard = slot.borrow_mut();
        if guard.as_ref().is_some_and(|(_, _, u)| now >= *u) {
            *guard = None;
            expired = true;
        }
    });
    CONFIRM_FINISH_SESSION.with(|slot| {
        let mut guard = slot.borrow_mut();
        if guard.as_ref().is_some_and(|(_, u)| now >= *u) {
            *guard = None;
            expired = true;
        }
    });
    OPTIMISTIC_VIEWED_INNER.with(|slot| {
        let mut guard = slot.borrow_mut();
        if guard.as_ref().is_some_and(|(_, _, u)| now >= *u) {
            *guard = None;
            expired = true;
        }
    });
    expired
}

#[derive(Clone, Copy)]
pub(super) struct InnerCatalogEntry<'a> {
    pub(super) name: &'a str,
    pub(super) node_badge: &'a str,
    pub(super) live: bool,
}

pub(super) fn root_session_dir_for(snapshot: &ClientShellSnapshot) -> Option<Cow<'_, str>> {
    let pane = progress_pane(snapshot)?;
    token(&pane.tokens, ROOT_SESSION_DIR_TOKEN)
        .filter(|s| !s.is_empty())
        .or_else(|| token(&pane.tokens, SESSION_DIR_TOKEN).filter(|s| !s.is_empty()))
        .map(resolve_session_dir_token)
}

pub(super) fn effective_viewed_inner_session(snapshot: &ClientShellSnapshot) -> Option<String> {
    let pane = progress_pane(snapshot)?;
    let reported = token(&pane.tokens, VIEWED_INNER_SESSION_TOKEN).unwrap_or("");
    let root_dir = root_session_dir_for(snapshot).unwrap_or(Cow::Borrowed(""));
    let optimistic = OPTIMISTIC_VIEWED_INNER.with(|slot| {
        let mut guard = slot.borrow_mut();
        match guard.as_ref() {
            Some((dir, target, until))
                if dir == root_dir.as_ref() && std::time::Instant::now() < *until =>
            {
                if target == reported {
                    *guard = None;
                    None
                } else {
                    Some(target.clone())
                }
            }
            Some(_) => {
                *guard = None;
                None
            }
            None => None,
        }
    });
    let resolved = optimistic.unwrap_or_else(|| reported.to_owned());
    (!resolved.is_empty()).then_some(resolved)
}

/// Return `(progress_pane_id, root_session_dir)` for the left-sidebar `账号与预算` / `Accounts & budgets` button.
pub(in crate::client::shell) fn budget_button_target(
    snapshot: &ClientShellSnapshot,
) -> Option<(&str, Cow<'_, str>)> {
    let pane = progress_pane(snapshot)?;
    let root_dir = root_session_dir_for(snapshot)?;
    Some((pane.pane_id.as_str(), root_dir))
}

/// Write `<root_session_dir>/runtime/.view-request` (`open_budget`) to pop open `BudgetHarnessModal`.
pub(in crate::client::shell) fn request_fore_rsi_open_budget(
    root_session_dir: &str,
) -> std::io::Result<()> {
    write_runtime_request(root_session_dir, ".view-request", b"open_budget\n")
}

/// Write `<root_session_dir>/runtime/.view-request` (`resume_alert`) to trigger 1-click alert recovery.
pub(in crate::client::shell) fn request_fore_rsi_resume_alert(
    root_session_dir: &str,
    alert_kind: &str,
) -> std::io::Result<()> {
    write_runtime_request(root_session_dir, ".view-request", b"resume_alert\n")?;
    if !alert_kind.is_empty() {
        RESUMING_ALERT.with(|slot| {
            *slot.borrow_mut() = Some((
                root_session_dir.to_owned(),
                alert_kind.to_owned(),
                std::time::Instant::now() + RESUME_OPTIMISTIC_TTL,
            ));
        });
    }
    Ok(())
}

/// Write `<root_session_dir>/runtime/.view-request` (`root` or `inner:<name>`) on sidebar click.
pub(in crate::client::shell) fn request_fore_rsi_view_switch(
    root_session_dir: &str,
    inner_session: Option<&str>,
) -> std::io::Result<()> {
    let payload = match inner_session {
        Some(name) if !name.is_empty() => format!("inner:{name}\n"),
        _ => "root\n".to_owned(),
    };
    write_runtime_request(root_session_dir, ".view-request", payload.as_bytes())?;
    OPTIMISTIC_VIEWED_INNER.with(|slot| {
        *slot.borrow_mut() = Some((
            root_session_dir.to_owned(),
            inner_session.unwrap_or("").to_owned(),
            std::time::Instant::now() + std::time::Duration::from_millis(2500),
        ));
    });
    Ok(())
}

pub(in crate::client::shell) fn is_inner_session_expanded(
    collapsed_groups: &HashSet<String>,
    name: &str,
    default_open: bool,
) -> bool {
    if default_open {
        !collapsed_groups.contains(&inner_closed_key(name))
    } else {
        collapsed_groups.contains(&inner_open_key(name))
    }
}

pub(in crate::client::shell) fn toggle_inner_session_expanded(
    collapsed_groups: &mut HashSet<String>,
    name: &str,
    default_open: bool,
) {
    let currently_open = is_inner_session_expanded(collapsed_groups, name, default_open);
    collapsed_groups.remove(&inner_open_key(name));
    collapsed_groups.remove(&inner_closed_key(name));
    if currently_open && default_open {
        collapsed_groups.insert(inner_closed_key(name));
    } else if !currently_open && !default_open {
        collapsed_groups.insert(inner_open_key(name));
    }
}

pub(in crate::client::shell) fn expand_inner_session(
    collapsed_groups: &mut HashSet<String>,
    name: &str,
    default_open: bool,
) {
    collapsed_groups.remove(&inner_closed_key(name));
    if !default_open {
        collapsed_groups.insert(inner_open_key(name));
    }
}

pub(super) fn parse_inner_catalog(snapshot: &ClientShellSnapshot) -> Vec<InnerCatalogEntry<'_>> {
    let Some(pane) = progress_pane(snapshot) else {
        return Vec::new();
    };
    let Some(raw) = token(&pane.tokens, INNER_CATALOG_TOKEN).filter(|s| !s.is_empty()) else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for chunk in raw.split(';') {
        if chunk.is_empty() {
            continue;
        }
        let mut fields = chunk.splitn(3, '|');
        let (Some(raw_name), Some(raw_badge), Some(raw_live)) =
            (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        let name = raw_name.trim();
        let live_flag = raw_live.trim();
        if name.is_empty() || !matches!(live_flag, "0" | "1") {
            continue;
        }
        let node_badge = raw_badge.trim();
        let live = live_flag == "1";
        entries.push(InnerCatalogEntry {
            name,
            node_badge,
            live,
        });
    }
    entries
}

/// Find the progress view independently of whether a harness is detected in its pane.
pub(in crate::client::shell) fn progress_pane(
    snapshot: &ClientShellSnapshot,
) -> Option<&ClientShellPane> {
    snapshot
        .panes
        .iter()
        .find(|pane| token(&pane.tokens, VIEW_TOKEN) == Some("progress"))
}

/// Identify the workspace hosting a ForeRSI workflow even if the progress pane is restarting.
pub(in crate::client::shell) fn workflow_workspace_id(
    snapshot: &ClientShellSnapshot,
) -> Option<&str> {
    if let Some(pane) = progress_pane(snapshot) {
        return Some(pane.workspace_id.as_str());
    }
    snapshot
        .workspaces
        .iter()
        .find(|w| token(&w.tokens, ENTRY_TOKEN).is_some())
        .map(|w| w.workspace_id.as_str())
        .or_else(|| {
            snapshot
                .panes
                .iter()
                .find(|p| {
                    token(&p.tokens, GROUP_TOKEN).is_some()
                        || token(&p.tokens, MEMBER_TOKEN).is_some()
                })
                .map(|p| p.workspace_id.as_str())
        })
}

fn progress_flag(pane: &ClientShellPane, key: &str) -> bool {
    token(&pane.tokens, key) == Some("1")
}

/// Recover a full session directory path when a legacy running terminal server clamped tokens at 80 chars.
fn resolve_session_dir_token(raw: &str) -> Cow<'_, str> {
    if raw.chars().count() != LEGACY_TRUNCATED_TOKEN_VALUE_LEN {
        return Cow::Borrowed(raw);
    }
    if let Some(cached) = RESOLVED_SESSION_DIRS.with(|slot| slot.borrow().get(raw).cloned()) {
        return Cow::Owned(cached);
    }
    let raw_path = std::path::Path::new(raw);
    if raw_path.join("runtime").join("workflow.json").is_file() {
        RESOLVED_SESSION_DIRS.with(|slot| {
            slot.borrow_mut().insert(raw.to_owned(), raw.to_owned());
        });
        return Cow::Borrowed(raw);
    }
    let mut ancestor = raw_path.parent();
    for _ in 0..8 {
        if ancestor.is_some_and(std::path::Path::is_dir) {
            break;
        }
        ancestor = ancestor.and_then(std::path::Path::parent);
    }
    let mut resolved: Option<String> = None;
    if let Some(root_anc) = ancestor.filter(|p| p.is_dir()) {
        let mut matches: Vec<(std::path::PathBuf, bool)> = Vec::new();
        collect_truncated_session_matches(root_anc, raw, 8, &mut matches);
        matches.sort_by(|a, b| a.0.cmp(&b.0));
        if matches.len() == 1 {
            resolved = Some(matches[0].0.to_string_lossy().into_owned());
        } else if matches.len() > 1 {
            let mut running = matches.iter().filter(|(_, live)| *live);
            if let (Some((only_live, _)), None) = (running.next(), running.next()) {
                resolved = Some(only_live.to_string_lossy().into_owned());
            }
        }
    }
    if let Some(found) = resolved {
        RESOLVED_SESSION_DIRS.with(|slot| {
            slot.borrow_mut().insert(raw.to_owned(), found.clone());
        });
        return Cow::Owned(found);
    }
    Cow::Borrowed(raw)
}

fn collect_truncated_session_matches(
    dir: &std::path::Path,
    raw_prefix: &str,
    remaining_depth: usize,
    out: &mut Vec<(std::path::PathBuf, bool)>,
) {
    if remaining_depth == 0 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let candidate = entry.path();
        if !candidate.is_dir() {
            continue;
        }
        let cand_str = candidate.to_string_lossy();
        // Prune branches that already diverge from `raw_prefix`.
        if cand_str.len() <= raw_prefix.len() {
            if !raw_prefix.starts_with(cand_str.as_ref()) {
                continue;
            }
        } else if !cand_str.starts_with(raw_prefix) {
            continue;
        }
        let wf_file = candidate.join("runtime").join("workflow.json");
        if cand_str.len() > raw_prefix.len() && wf_file.is_file() {
            let is_running = std::fs::read_to_string(&wf_file).ok().is_some_and(|body| {
                body.contains("\"state\": \"running\"") || body.contains("\"state\":\"running\"")
            });
            out.push((candidate, is_running));
        } else {
            collect_truncated_session_matches(&candidate, raw_prefix, remaining_depth - 1, out);
        }
    }
}

fn inner_open_key(name: &str) -> String {
    format!("forersi:inner:open:{name}")
}

fn inner_closed_key(name: &str) -> String {
    format!("forersi:inner:closed:{name}")
}

fn ui_language_path() -> Option<std::path::PathBuf> {
    #[cfg(test)]
    {
        TEST_UI_LANGUAGE_PATH.with(|slot| slot.borrow().clone())
    }
    #[cfg(not(test))]
    {
        // Matches the preference written by forersi.config, not the session or daemon locale.
        Some(crate::config::config_dir().join("ui-language"))
    }
}

#[cfg(test)]
pub(in crate::client::shell) fn with_test_ui_language_path<T>(
    path: &std::path::Path,
    run: impl FnOnce() -> T,
) -> T {
    struct ResetGuard(Option<std::path::PathBuf>);
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            TEST_UI_LANGUAGE_PATH.with(|slot| *slot.borrow_mut() = self.0.take());
            UI_LANGUAGE_CACHE.with(|cache| cache.set(None));
        }
    }
    let previous = TEST_UI_LANGUAGE_PATH.with(|slot| slot.borrow_mut().replace(path.to_path_buf()));
    UI_LANGUAGE_CACHE.with(|cache| cache.set(None));
    let _guard = ResetGuard(previous);
    run()
}

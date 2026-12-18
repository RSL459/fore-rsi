// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the Herdr and ForeRSI projects

//! Workspace, workflow-group, and pane navigation for the ForeRSI terminal.
//!
//! The workflow supplies group metadata; this client only arranges existing panes.
//! A progress view is an ordinary pane, so selecting it uses the same focus path
//! as selecting an agent.

mod chrome;
mod controls;
mod graphics;

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap, HashSet},
};

pub(in crate::client::shell) use chrome::{
    global_alert_uses_view_request, has_non_progress_global_alert, render_fore_rsi_global_alert_bar,
};
use chrome::{prepare_sidebar_bottom_chrome, render_sidebar_bottom_chrome};
#[cfg(test)]
pub(in crate::client::shell) use controls::with_test_ui_language_path;
pub(in crate::client::shell) use controls::{
    arm_or_confirm_workflow_finish, budget_button_target, expand_inner_session,
    expire_optimistic_deadlines, has_active_workflow_agents, has_workflow_agent_panes,
    is_inner_session_expanded, next_optimistic_deadline, progress_pane,
    request_fore_rsi_open_budget, request_fore_rsi_resume_alert, request_fore_rsi_view_switch,
    request_workflow_resume, request_workflow_stop, resumable_session_dir, session_controls,
    toggle_inner_session_expanded, toggle_ui_language, ui_language_is_chinese,
    workflow_status_token, workflow_workspace_id,
};
use controls::{
    effective_viewed_inner_session, parse_inner_catalog, root_session_dir_for, token,
    InnerCatalogEntry, AGENT_STATE_METADATA_KEY, ENTRY_TOKEN, GROUP_ORDER_TOKEN, GROUP_TOKEN,
    INNER_CATALOG_TOKEN, INNER_SESSIONS_GROUP_KEY, INNER_SESSION_TOKEN,
    LEGACY_TRUNCATED_TOKEN_VALUE_LEN, MEMBER_TOKEN, VIEW_TOKEN,
};
pub(in crate::client::shell) use graphics::{
    brand_logo_placement, sync_and_collect_chart_placements,
};
use graphics::{render_brand_header_cells, BRAND_HEADER_ROWS};

use super::super::agent_sidebar::ordered_agent_pane_ids;
use super::sidebar::{
    displayed_workspace_status, render_parent_group_toggle, render_workspace_rows,
    workspace_entries, workspace_rows,
};
use super::*;
use crate::protocol::{ClientShellAgent, ClientShellPane};

const WORK_PROGRESS_LABEL: &str = "Work progress";
const WORK_PROGRESS_LABEL_ZH: &str = "工作进展";
const TERMINAL_LABEL: &str = "Terminal";
const TERMINAL_LABEL_ZH: &str = "终端";

/// Pane identity is available before the harness has been detected as an agent.
#[derive(Clone, Copy)]
struct Member<'a> {
    pane: &'a ClientShellPane,
    agent: Option<&'a ClientShellAgent>,
    tab_label: Option<&'a str>,
}

impl<'a> Member<'a> {
    fn token(self, key: &str) -> Option<&'a str> {
        token(&self.pane.tokens, key)
    }
}

#[derive(Default)]
struct ForeRsiGroup<'a> {
    order: Option<u64>,
    has_entry: bool,
    members: Vec<Member<'a>>,
}

/// Rows in the unified workspace → group → pane tree.
enum NavigationRow<'a> {
    Workspace {
        entry: WorkspaceEntry,
        workspace: &'a ClientShellWorkspace,
    },
    Group {
        label: &'a str,
        depth: u16,
        inner_rail: bool,
    },
    Member {
        member: Member<'a>,
        depth: u16,
        inner_rail: bool,
    },
    InnerSession {
        name: &'a str,
        node_badge: &'a str,
        live: bool,
        expanded: bool,
        default_open: bool,
        active: bool,
    },
    InnerProgress {
        session_name: &'a str,
        default_open: bool,
        focused: bool,
    },
}

enum EndpointNavigationRow<'a> {
    Endpoint {
        endpoint: &'a ClientShellEndpoint,
    },
    Content {
        endpoint: &'a ClientShellEndpoint,
        row: NavigationRow<'a>,
    },
}

/// Render the unified tree and keep Herdr's existing pane and workspace hit paths.
pub(crate) fn render_sidebar(
    buffer: &mut Buffer,
    area: Rect,
    snapshot: &ClientShellSnapshot,
    config: &ClientShellConfig,
    state: &mut ShellRenderState<'_>,
    hits: &mut ShellHitMap,
    workflow_sidebar: bool,
) {
    render_sidebar_background(buffer, area, &config.palette);
    if area.height == 0 || area.width <= 1 {
        return;
    }
    let palette = &config.palette;
    let bottom_chrome = prepare_sidebar_bottom_chrome(area, Some(snapshot), config);
    hits.sidebar_divider = Rect::new(area.right() - 1, area.y, 1, area.height);
    hits.sidebar_section_divider = Rect::default();
    hits.sidebar_resume = Rect::default();
    hits.sidebar_pause = Rect::default();
    hits.sidebar_finish = Rect::default();
    hits.sidebar_budget = Rect::default();
    let body = Rect::new(
        area.x,
        area.y,
        area.width - 1,
        area.height.saturating_sub(bottom_chrome.rows),
    );
    hits.workspace_body = body;
    hits.agent_body = Rect::default();
    hits.workspace_scrollbar = Rect::default();
    hits.agent_scrollbar = Rect::default();
    hits.workspace_scroll_metrics = None;
    hits.agent_scroll_metrics = None;
    hits.workspace_max_scroll = 0;

    let rows = navigation_rows(snapshot, config, state.collapsed_groups, workflow_sidebar);
    let heights = rows
        .iter()
        .map(|row| match row {
            NavigationRow::Workspace { entry, workspace } => workspace_rows(
                workspace,
                displayed_workspace_status(snapshot, workspace, state.collapsed_groups),
                entry.indented,
                &config.spaces,
            )
            .len()
            .max(1),
            NavigationRow::Group { .. }
            | NavigationRow::Member { .. }
            | NavigationRow::InnerSession { .. }
            | NavigationRow::InnerProgress { .. } => 1,
        })
        .map(|height| height.min(u16::MAX as usize) as u16)
        .collect::<Vec<_>>();
    let gaps = rows
        .iter()
        .enumerate()
        .map(|(index, cur)| {
            let cur_in_inner = matches!(
                cur,
                NavigationRow::InnerProgress { .. }
                    | NavigationRow::Group {
                        inner_rail: true,
                        ..
                    }
                    | NavigationRow::Member {
                        inner_rail: true,
                        ..
                    }
            );
            u16::from(match rows.get(index + 1) {
                Some(
                    NavigationRow::Workspace { .. }
                    | NavigationRow::Group {
                        depth: 0,
                        inner_rail: false,
                        ..
                    },
                ) => true,
                Some(NavigationRow::InnerSession { .. }) if cur_in_inner => true,
                _ => false,
            })
        })
        .collect::<Vec<_>>();
    let can_reveal = body.height > 1;
    let reveal_focused = can_reveal && std::mem::take(state.reveal_focused_workspace);
    let reveal_navigation = can_reveal && std::mem::take(state.reveal_navigation_workspace);
    if reveal_focused || reveal_navigation {
        let target = rows.iter().position(|row| match row {
            NavigationRow::Workspace { workspace, .. } => {
                if reveal_navigation {
                    state.selected_workspace_id.is_some_and(|target| {
                        target.matches(state.active_endpoint_id, &workspace.workspace_id)
                    })
                } else {
                    workspace.focused && !workflow_sidebar
                }
            }
            NavigationRow::Member { member, .. } => reveal_focused && member.pane.focused,
            NavigationRow::InnerProgress { focused, .. } => reveal_focused && *focused,
            NavigationRow::InnerSession { active, .. } => reveal_focused && *active,
            NavigationRow::Group { .. } => false,
        });
        if let Some(target) = target {
            *state.workspace_scroll = super::scroll::list_scroll_start_to_reveal(
                &heights,
                &gaps,
                body.height,
                *state.workspace_scroll,
                target,
            );
        }
    }
    let metrics =
        super::scroll::list_scroll_metrics(&heights, &gaps, body.height, *state.workspace_scroll);
    *state.workspace_scroll = metrics
        .max_offset_from_bottom
        .saturating_sub(metrics.offset_from_bottom);
    *state.agent_scroll = 0;
    hits.workspace_scroll_metrics = Some(metrics);
    hits.workspace_max_scroll = metrics.max_offset_from_bottom;
    let show_scrollbar = metrics.max_offset_from_bottom > 0 && body.width > 1;
    let content_width = body.width.saturating_sub(u16::from(show_scrollbar));
    let mut y = body.y;
    for (index, row) in rows.iter().enumerate().skip(*state.workspace_scroll) {
        let height = heights[index].min(body.height);
        if y >= body.bottom() || y.saturating_add(height) > body.bottom() {
            break;
        }
        let (selected_workspace, dragged_workspace) = match row {
            NavigationRow::Workspace { workspace, .. } => (
                state.selected_workspace_id.is_some_and(|target| {
                    target.matches(state.active_endpoint_id, &workspace.workspace_id)
                }),
                state.dragged_workspace_id == Some(workspace.workspace_id.as_str()),
            ),
            NavigationRow::Group { .. }
            | NavigationRow::Member { .. }
            | NavigationRow::InnerSession { .. }
            | NavigationRow::InnerProgress { .. } => (false, false),
        };
        let context = RowRenderContext {
            endpoint_id: &ClientEndpointId::Local,
            endpoint_active: true,
            multi_endpoint: false,
            snapshot,
            config,
            collapsed_groups: state.collapsed_groups,
            navigating: state.selected_workspace_id.is_some(),
            selected_workspace,
            dragged_workspace,
        };
        render_row(
            buffer,
            Rect::new(body.x, y, content_width, height),
            row,
            &context,
            hits,
            palette,
        );
        y = y.saturating_add(height).saturating_add(gaps[index]);
    }
    if show_scrollbar {
        hits.workspace_scrollbar = Rect::new(body.right() - 1, body.y, 1, body.height);
        super::scroll::render_list_scrollbar(buffer, hits.workspace_scrollbar, metrics, palette);
    }
    if let Some(row) = state
        .workspace_drop_indicator_row
        .filter(|row| *row >= body.y && *row < body.bottom())
    {
        put_text(
            buffer,
            body.x,
            row,
            content_width,
            &"─".repeat(content_width as usize),
            Style::default().fg(palette.accent),
        );
    }
    render_sidebar_bottom_chrome(
        buffer,
        area,
        body.width,
        Some(snapshot),
        bottom_chrome,
        state.sidebar_is_light,
        config,
        hits,
    );
}

/// Render all endpoint roots, workspaces, workflow groups, and Agent panes in one tree.
pub(crate) fn render_endpoint_sidebar(
    buffer: &mut Buffer,
    area: Rect,
    config: &ClientShellConfig,
    state: &mut ShellRenderState<'_>,
    hits: &mut ShellHitMap,
) {
    render_sidebar_background(buffer, area, &config.palette);
    if area.height == 0 || area.width <= 1 {
        return;
    }
    let palette = &config.palette;
    let empty_collapsed_groups = HashSet::new();
    let rows = endpoint_navigation_rows(
        state.endpoints,
        state.collapsed_endpoints,
        state.collapsed_groups,
        state.remote_collapsed_groups,
        config,
    );
    let active_snapshot = state
        .endpoints
        .iter()
        .find(|endpoint| &endpoint.endpoint_id == state.active_endpoint_id)
        .and_then(|endpoint| endpoint.snapshot.as_deref());
    let bottom_chrome = prepare_sidebar_bottom_chrome(area, active_snapshot, config);
    hits.sidebar_divider = Rect::new(area.right() - 1, area.y, 1, area.height);
    hits.sidebar_section_divider = Rect::default();
    hits.sidebar_resume = Rect::default();
    hits.sidebar_pause = Rect::default();
    hits.sidebar_finish = Rect::default();
    hits.sidebar_budget = Rect::default();
    hits.workspace_body = Rect::new(
        area.x,
        area.y,
        area.width - 1,
        area.height.saturating_sub(bottom_chrome.rows),
    );
    hits.agent_body = Rect::default();
    hits.workspace_scrollbar = Rect::default();
    hits.agent_scrollbar = Rect::default();
    hits.workspace_scroll_metrics = None;
    hits.agent_scroll_metrics = None;
    hits.workspace_max_scroll = 0;

    let heights = rows
        .iter()
        .map(|row| match row {
            EndpointNavigationRow::Endpoint { .. } => 1,
            EndpointNavigationRow::Content { endpoint, row } => match row {
                NavigationRow::Workspace { entry, workspace } => {
                    let collapsed_groups =
                        super::super::endpoint_sidebar::collapsed_groups_for_endpoint(
                            state,
                            &endpoint.endpoint_id,
                        )
                        .unwrap_or(&empty_collapsed_groups);
                    workspace_rows(
                        workspace,
                        displayed_workspace_status(
                            snapshot_for(endpoint),
                            workspace,
                            collapsed_groups,
                        ),
                        entry.indented,
                        &config.spaces,
                    )
                    .len()
                    .max(1)
                    .min(u16::MAX as usize) as u16
                }
                NavigationRow::Group { .. }
                | NavigationRow::Member { .. }
                | NavigationRow::InnerSession { .. }
                | NavigationRow::InnerProgress { .. } => 1,
            },
        })
        .collect::<Vec<_>>();
    let gaps = rows
        .iter()
        .enumerate()
        .map(|(index, row)| match (row, rows.get(index + 1)) {
            (
                EndpointNavigationRow::Content {
                    endpoint,
                    row: NavigationRow::Workspace { .. },
                },
                Some(EndpointNavigationRow::Content {
                    endpoint: next_endpoint,
                    row: NavigationRow::Workspace { entry, .. },
                }),
            ) if endpoint.endpoint_id == next_endpoint.endpoint_id => {
                u16::from(!entry.indented) * config.spaces.row_gap
            }
            _ => 0,
        })
        .collect::<Vec<_>>();
    let body = hits.workspace_body;
    let can_reveal = body.height > 1;
    let reveal_focused = can_reveal && std::mem::take(state.reveal_focused_workspace);
    let reveal_navigation = can_reveal && std::mem::take(state.reveal_navigation_workspace);
    if reveal_focused || reveal_navigation {
        let target = rows.iter().position(|row| match row {
            EndpointNavigationRow::Endpoint { .. } => false,
            EndpointNavigationRow::Content { endpoint, row } => match row {
                NavigationRow::Workspace { workspace, .. } => {
                    if reveal_navigation {
                        state.selected_workspace_id.is_some_and(|target| {
                            target.matches(&endpoint.endpoint_id, &workspace.workspace_id)
                        })
                    } else {
                        endpoint.endpoint_id == *state.active_endpoint_id && workspace.focused
                    }
                }
                NavigationRow::Group { .. }
                | NavigationRow::Member { .. }
                | NavigationRow::InnerSession { .. }
                | NavigationRow::InnerProgress { .. } => false,
            },
        });
        if let Some(target) = target {
            *state.workspace_scroll = super::scroll::list_scroll_start_to_reveal(
                &heights,
                &gaps,
                body.height,
                *state.workspace_scroll,
                target,
            );
        }
    }
    let metrics =
        super::scroll::list_scroll_metrics(&heights, &gaps, body.height, *state.workspace_scroll);
    *state.workspace_scroll = metrics
        .max_offset_from_bottom
        .saturating_sub(metrics.offset_from_bottom);
    *state.agent_scroll = 0;
    hits.workspace_scroll_metrics = Some(metrics);
    hits.workspace_max_scroll = metrics.max_offset_from_bottom;
    let show_scrollbar = metrics.max_offset_from_bottom > 0 && body.width > 1;
    let content_width = body.width.saturating_sub(u16::from(show_scrollbar));
    let mut y = body.y;
    for (index, row) in rows.iter().enumerate().skip(*state.workspace_scroll) {
        let height = heights[index].min(body.height);
        if y >= body.bottom() || y.saturating_add(height) > body.bottom() {
            break;
        }
        match row {
            EndpointNavigationRow::Endpoint { endpoint } => {
                let rect = Rect::new(body.x, y, content_width, height);
                let collapsed = state.collapsed_endpoints.contains(&endpoint.endpoint_id);
                let status_badge = super::super::endpoint_sidebar::render_endpoint_row(
                    buffer,
                    rect,
                    if collapsed { "▸" } else { "▾" },
                    endpoint,
                    &endpoint.endpoint_id == state.active_endpoint_id && collapsed,
                    state.machine_diagnostics,
                    palette,
                );
                hits.machines.push(MachineHit {
                    rect,
                    status_badge,
                    collapse_toggle: Rect::new(
                        rect.x.saturating_add(1),
                        rect.y,
                        u16::from(rect.width > 1),
                        1,
                    ),
                    endpoint_id: endpoint.endpoint_id.clone(),
                });
            }
            EndpointNavigationRow::Content { endpoint, row } => {
                let Some(snapshot) = endpoint.snapshot.as_deref() else {
                    continue;
                };
                let collapsed_groups =
                    super::super::endpoint_sidebar::collapsed_groups_for_endpoint(
                        state,
                        &endpoint.endpoint_id,
                    )
                    .unwrap_or(&empty_collapsed_groups);
                let selected = match row {
                    NavigationRow::Workspace { workspace, .. } => {
                        state.selected_workspace_id.is_some_and(|target| {
                            target.matches(&endpoint.endpoint_id, &workspace.workspace_id)
                        })
                    }
                    NavigationRow::Group { .. }
                    | NavigationRow::Member { .. }
                    | NavigationRow::InnerSession { .. }
                    | NavigationRow::InnerProgress { .. } => false,
                };
                let context = RowRenderContext {
                    endpoint_id: &endpoint.endpoint_id,
                    endpoint_active: &endpoint.endpoint_id == state.active_endpoint_id,
                    multi_endpoint: true,
                    snapshot,
                    config,
                    collapsed_groups,
                    navigating: state.selected_workspace_id.is_some(),
                    selected_workspace: selected,
                    dragged_workspace: false,
                };
                render_row(
                    buffer,
                    Rect::new(body.x, y, content_width, height),
                    row,
                    &context,
                    hits,
                    palette,
                );
                if endpoint.status != ClientEndpointStatus::Online {
                    buffer.set_style(
                        Rect::new(body.x, y, content_width, height),
                        Style::default()
                            .fg(palette.overlay0)
                            .add_modifier(Modifier::DIM),
                    );
                }
            }
        }
        y = y.saturating_add(height).saturating_add(gaps[index]);
    }
    if show_scrollbar {
        hits.workspace_scrollbar = Rect::new(body.right() - 1, body.y, 1, body.height);
        super::scroll::render_list_scrollbar(buffer, hits.workspace_scrollbar, metrics, palette);
    }
    render_sidebar_bottom_chrome(
        buffer,
        area,
        body.width,
        active_snapshot,
        bottom_chrome,
        state.sidebar_is_light,
        config,
        hits,
    );
}

/// Expand the owning navigation scopes and return a pane's row in the unified tree.
///
/// Focus actions use this same projection path as rendering so a pane hidden by a
/// collapsed endpoint or worktree group becomes visible before its row is revealed.
pub(crate) fn reveal_endpoint_pane(
    endpoints: &[ClientShellEndpoint],
    collapsed_endpoints: &mut HashSet<ClientEndpointId>,
    collapsed_groups: &mut HashSet<String>,
    remote_collapsed_groups: &mut HashMap<ClientEndpointId, HashSet<String>>,
    config: &ClientShellConfig,
    endpoint_id: &ClientEndpointId,
    pane_id: &str,
) -> Option<usize> {
    collapsed_endpoints.remove(endpoint_id);
    let worktree_key = endpoints
        .iter()
        .find(|endpoint| &endpoint.endpoint_id == endpoint_id)
        .and_then(|endpoint| endpoint.snapshot.as_deref())
        .and_then(|snapshot| {
            let pane = snapshot.panes.iter().find(|pane| pane.pane_id == pane_id)?;
            let workspace = snapshot
                .workspaces
                .iter()
                .find(|workspace| workspace.workspace_id == pane.workspace_id)?;
            workspace
                .worktree
                .as_ref()
                .filter(|worktree| worktree.is_linked_worktree)
                .map(|worktree| worktree.key.clone())
        });
    if let Some(worktree_key) = worktree_key {
        if endpoint_id.is_local() {
            collapsed_groups.remove(&worktree_key);
        } else {
            remote_collapsed_groups
                .entry(endpoint_id.clone())
                .or_default()
                .remove(&worktree_key);
        }
    }
    endpoint_navigation_rows(
        endpoints,
        collapsed_endpoints,
        collapsed_groups,
        remote_collapsed_groups,
        config,
    )
    .iter()
    .position(|row| {
        matches!(
            row,
            EndpointNavigationRow::Content {
                endpoint,
                row: NavigationRow::Member { member, .. },
            } if &endpoint.endpoint_id == endpoint_id && member.pane.pane_id == pane_id
        )
    })
}
/// Pin the ForeRSI brand header, progress shortcut, and terminal creation above the scrollable tree.
pub(super) fn render_progress_shortcuts(
    buffer: &mut Buffer,
    mut area: Rect,
    snapshot: &ClientShellSnapshot,
    config: &ClientShellConfig,
    state: &ShellRenderState<'_>,
    hits: &mut ShellHitMap,
    workflow_sidebar: bool,
) -> Rect {
    let pane = progress_pane(snapshot);
    let viewed_inner = effective_viewed_inner_session(snapshot);
    let root_dir = root_session_dir_for(snapshot);
    if config.fore_rsi && !state.sidebar_collapsed && area.width >= 16 && area.height >= 10 {
        render_sidebar_background(
            buffer,
            Rect::new(area.x, area.y, area.width, BRAND_HEADER_ROWS),
            &config.palette,
        );
        let brand_rect = Rect::new(area.x, area.y, area.width - 1, BRAND_HEADER_ROWS);
        hits.sidebar_brand = brand_rect;
        if !state.kitty_brand_logo {
            render_brand_header_cells(buffer, brand_rect, &config.palette, state.sidebar_is_light);
        }
        if config.mouse_capture {
            if let Some(progress) = pane {
                if let Some(ref rdir) = root_dir {
                    hits.fore_rsi_view_switches.push(ForeRsiViewSwitchHit {
                        rect: brand_rect,
                        progress_pane_id: progress.pane_id.clone(),
                        root_session_dir: rdir.as_ref().to_owned(),
                        inner_session: None,
                        default_open: false,
                    });
                } else if state.endpoints.len() > 1 {
                    hits.endpoint_agents.push((
                        brand_rect,
                        state.active_endpoint_id.clone(),
                        progress.pane_id.clone(),
                    ));
                } else {
                    hits.agents.push((brand_rect, progress.pane_id.clone()));
                }
            }
        }
        area = Rect::new(
            area.x,
            area.y + BRAND_HEADER_ROWS,
            area.width,
            area.height - BRAND_HEADER_ROWS,
        );
    }
    let Some(pane) = pane else {
        return area;
    };
    if area.width <= 1 || area.height <= 1 {
        return area;
    }
    let height = if area.height >= 4 { 2 } else { 1 };
    render_sidebar_background(
        buffer,
        Rect::new(area.x, area.y, area.width, height),
        &config.palette,
    );
    let row = Rect::new(area.x, area.y, area.width - 1, 1);
    let label = if config.fore_rsi && ui_language_is_chinese() {
        WORK_PROGRESS_LABEL_ZH
    } else {
        WORK_PROGRESS_LABEL
    };
    let outer_progress_focused = pane.focused && viewed_inner.is_none();
    if outer_progress_focused {
        buffer.set_style(row, Style::default().bg(config.palette.active_row_bg));
        let marker_end = put_segment(
            buffer,
            row.x,
            row.y,
            row.right(),
            " ◉ ",
            Style::default()
                .fg(config.palette.accent)
                .add_modifier(Modifier::BOLD),
        );
        put_text(
            buffer,
            marker_end,
            row.y,
            row.right().saturating_sub(marker_end),
            label,
            Style::default()
                .fg(config.palette.text)
                .add_modifier(Modifier::BOLD),
        );
    } else {
        let shortcut_style = Style::default().fg(config.palette.accent);
        let marker_end = put_segment(buffer, row.x, row.y, row.right(), " ◈ ", shortcut_style);
        put_text(
            buffer,
            marker_end,
            row.y,
            row.right().saturating_sub(marker_end),
            label,
            shortcut_style,
        );
    }
    if workflow_sidebar && config.mouse_capture && !config.fore_rsi {
        let label = format!("+ {TERMINAL_LABEL}");
        let width = display_width(&label).min(row.width);
        hits.sidebar_new_terminal = Rect::new(row.x, row.y + 1, width, 1);
        put_text(
            buffer,
            row.x,
            row.y + 1,
            width,
            &label,
            Style::default().fg(config.palette.overlay1),
        );
    }
    if let Some(rdir) = root_dir {
        hits.fore_rsi_view_switches.push(ForeRsiViewSwitchHit {
            rect: row,
            progress_pane_id: pane.pane_id.clone(),
            root_session_dir: rdir.into_owned(),
            inner_session: None,
            default_open: false,
        });
    } else if state.endpoints.len() > 1 {
        hits.endpoint_agents
            .push((row, state.active_endpoint_id.clone(), pane.pane_id.clone()));
    } else {
        hits.agents.push((row, pane.pane_id.clone()));
    }
    Rect::new(area.x, area.y + height, area.width, area.height - height)
}

/// Project each pane into its actual workspace and group once. The entry reference only
/// affects ordering; it never replaces the member's name or creates a second row.
fn navigation_rows<'a>(
    snapshot: &'a ClientShellSnapshot,
    config: &ClientShellConfig,
    collapsed_groups: &HashSet<String>,
    workflow_sidebar: bool,
) -> Vec<NavigationRow<'a>> {
    let agents: HashMap<_, _> = snapshot
        .agents
        .iter()
        .map(|a| (a.pane_id.as_str(), a))
        .collect();
    let ranks: HashMap<_, _> = ordered_agent_pane_ids(snapshot, config.agent_panel_sort)
        .into_iter()
        .enumerate()
        .map(|(rank, id)| (id, rank))
        .collect();
    let entries: HashSet<_> = snapshot
        .workspaces
        .iter()
        .filter_map(|w| token(&w.tokens, ENTRY_TOKEN))
        .collect();
    let workflow_workspace = workflow_workspace_id(snapshot);
    let mut by_workspace = HashMap::<&str, BTreeMap<Option<&str>, ForeRsiGroup>>::new();
    let mut by_inner = HashMap::<&str, BTreeMap<Option<&str>, ForeRsiGroup>>::new();
    let mut extra_inner_names: Vec<&str> = Vec::new();
    for pane in &snapshot.panes {
        let mut member = Member {
            pane,
            agent: agents.get(pane.pane_id.as_str()).copied(),
            tab_label: None,
        };
        if let Some(inner_name) = member.token(INNER_SESSION_TOKEN).filter(|s| !s.is_empty()) {
            if member.token(VIEW_TOKEN) == Some("progress") {
                continue;
            }
            if !extra_inner_names.contains(&inner_name) {
                extra_inner_names.push(inner_name);
            }
            let label = member.token(GROUP_TOKEN);
            let group = by_inner
                .entry(inner_name)
                .or_default()
                .entry(label)
                .or_default();
            if let Some(order) = member
                .token(GROUP_ORDER_TOKEN)
                .and_then(|s| s.parse::<u64>().ok())
            {
                group.order = Some(group.order.map_or(order, |current| current.min(order)));
            }
            group.members.push(member);
            continue;
        }
        let label = member.token(GROUP_TOKEN);
        let entry = entries.contains(pane.terminal_id.as_str());
        let declared_member = label.is_some() && snapshot.agent_view_label.is_none();
        // A workflow workspace uses this tree to switch shells as well as agents.
        let workflow_pane =
            workflow_sidebar && workflow_workspace == Some(pane.workspace_id.as_str());
        let visible =
            entry || declared_member || workflow_pane || ranks.contains_key(&pane.pane_id);
        if !visible || member.token(VIEW_TOKEN) == Some("progress") {
            continue;
        }
        // A tab name identifies an unnamed standalone shell, not an individual split.
        if workflow_pane
            && member.agent.is_none()
            && pane.label.is_none()
            && !snapshot
                .panes
                .iter()
                .any(|other| other.tab_id == pane.tab_id && other.pane_id != pane.pane_id)
        {
            member.tab_label = snapshot
                .tabs
                .iter()
                .find(|tab| tab.tab_id == pane.tab_id)
                .map(|tab| tab.label.as_str());
        }
        let group = by_workspace
            .entry(&pane.workspace_id)
            .or_default()
            .entry(label)
            .or_default();
        group.has_entry |= entry;
        if let Some(order) = member
            .token(GROUP_ORDER_TOKEN)
            .and_then(|s| s.parse::<u64>().ok())
        {
            group.order = Some(group.order.map_or(order, |current| current.min(order)));
        }
        group.members.push(member);
    }

    // In a single-workspace workflow, the progress shortcut already identifies the view.
    // Keep workspace rows for ordinary terminals and whenever there is a choice of workspaces.
    let show_workspace = snapshot.workspaces.len() != 1 || workflow_workspace.is_none();
    let mut rows = Vec::new();
    for entry in workspace_entries(snapshot, collapsed_groups) {
        let Some(workspace) = snapshot.workspaces.get(entry.index) else {
            continue;
        };
        let depth = if show_workspace {
            let depth = u16::from(entry.indented) + 1;
            rows.push(NavigationRow::Workspace { entry, workspace });
            depth
        } else {
            0
        };
        let Some(groups) = by_workspace.remove(workspace.workspace_id.as_str()) else {
            continue;
        };
        let mut groups = groups.into_iter().collect::<Vec<_>>();
        groups.sort_by_key(|(label, g)| (!g.has_entry, g.order.unwrap_or(u64::MAX), *label));
        for (label, mut group) in groups {
            if let Some(label) = label {
                rows.push(NavigationRow::Group {
                    label,
                    depth,
                    inner_rail: false,
                });
            }
            group.members.sort_by_key(|m| {
                let member_key = workflow_member_sort_key(m.token(MEMBER_TOKEN));
                (
                    !entries.contains(m.pane.terminal_id.as_str()),
                    member_key.0,
                    member_key.1,
                    member_key.2,
                    ranks.get(&m.pane.pane_id).copied().unwrap_or(usize::MAX),
                )
            });
            rows.extend(
                group
                    .members
                    .into_iter()
                    .map(|member| NavigationRow::Member {
                        member,
                        depth: depth + u16::from(label.is_some()),
                        inner_rail: false,
                    }),
            );
        }
    }

    if workflow_sidebar {
        let mut catalog = parse_inner_catalog(snapshot);
        let has_complete_catalog = progress_pane(snapshot)
            .and_then(|pane| token(&pane.tokens, INNER_CATALOG_TOKEN))
            .is_some_and(|raw| raw.chars().count() != LEGACY_TRUNCATED_TOKEN_VALUE_LEN);
        if !has_complete_catalog {
            for extra in extra_inner_names {
                if !catalog.iter().any(|entry| entry.name == extra) {
                    catalog.push(InnerCatalogEntry {
                        name: extra,
                        node_badge: "",
                        live: false,
                    });
                }
            }
        }
        if !catalog.is_empty() {
            let viewed_inner = effective_viewed_inner_session(snapshot);
            let progress_focused = progress_pane(snapshot).is_some_and(|p| p.focused);
            rows.push(NavigationRow::Group {
                label: INNER_SESSIONS_GROUP_KEY,
                depth: 0,
                inner_rail: false,
            });
            for entry in catalog {
                let default_open = entry.live || viewed_inner.as_deref() == Some(entry.name);
                let expanded =
                    is_inner_session_expanded(collapsed_groups, entry.name, default_open);
                let progress_on_this =
                    progress_focused && viewed_inner.as_deref() == Some(entry.name);
                let member_focused = snapshot.panes.iter().any(|p| {
                    p.focused && token(&p.tokens, INNER_SESSION_TOKEN) == Some(entry.name)
                });
                rows.push(NavigationRow::InnerSession {
                    name: entry.name,
                    node_badge: entry.node_badge,
                    live: entry.live,
                    expanded,
                    default_open,
                    active: progress_on_this || member_focused,
                });
                if expanded {
                    rows.push(NavigationRow::InnerProgress {
                        session_name: entry.name,
                        default_open,
                        focused: progress_on_this,
                    });
                    if let Some(groups) = by_inner.remove(entry.name) {
                        let mut groups = groups.into_iter().collect::<Vec<_>>();
                        groups.sort_by_key(|(label, g)| {
                            (!g.has_entry, g.order.unwrap_or(u64::MAX), *label)
                        });
                        for (label, mut group) in groups {
                            if let Some(label) = label {
                                rows.push(NavigationRow::Group {
                                    label,
                                    depth: 1,
                                    inner_rail: true,
                                });
                            }
                            group.members.sort_by_key(|m| {
                                let member_key = workflow_member_sort_key(m.token(MEMBER_TOKEN));
                                (
                                    member_key.0,
                                    member_key.1,
                                    member_key.2,
                                    ranks.get(&m.pane.pane_id).copied().unwrap_or(usize::MAX),
                                )
                            });
                            rows.extend(group.members.into_iter().map(|member| {
                                NavigationRow::Member {
                                    member,
                                    depth: 1 + u16::from(label.is_some()),
                                    inner_rail: true,
                                }
                            }));
                        }
                    }
                }
            }
        }
    }
    rows
}

fn endpoint_navigation_rows<'a>(
    endpoints: &'a [ClientShellEndpoint],
    collapsed_endpoints: &HashSet<ClientEndpointId>,
    collapsed_groups: &HashSet<String>,
    remote_collapsed_groups: &HashMap<ClientEndpointId, HashSet<String>>,
    config: &ClientShellConfig,
) -> Vec<EndpointNavigationRow<'a>> {
    let empty_collapsed_groups = HashSet::new();
    let mut rows = Vec::new();
    for endpoint in endpoints {
        rows.push(EndpointNavigationRow::Endpoint { endpoint });
        if collapsed_endpoints.contains(&endpoint.endpoint_id) {
            continue;
        }
        let Some(snapshot) = endpoint.snapshot.as_deref() else {
            continue;
        };
        let endpoint_groups = if endpoint.endpoint_id.is_local() {
            collapsed_groups
        } else {
            remote_collapsed_groups
                .get(&endpoint.endpoint_id)
                .unwrap_or(&empty_collapsed_groups)
        };
        rows.extend(
            navigation_rows(snapshot, config, endpoint_groups, false)
                .into_iter()
                .map(|row| EndpointNavigationRow::Content { endpoint, row }),
        );
    }
    rows
}

struct RowRenderContext<'a> {
    endpoint_id: &'a ClientEndpointId,
    endpoint_active: bool,
    multi_endpoint: bool,
    snapshot: &'a ClientShellSnapshot,
    config: &'a ClientShellConfig,
    collapsed_groups: &'a HashSet<String>,
    navigating: bool,
    selected_workspace: bool,
    dragged_workspace: bool,
}

/// Draw one tree row and register its existing Herdr interaction target.
fn render_row(
    buffer: &mut Buffer,
    rect: Rect,
    row: &NavigationRow<'_>,
    context: &RowRenderContext<'_>,
    hits: &mut ShellHitMap,
    palette: &Palette,
) {
    match row {
        NavigationRow::Workspace { entry, workspace } => {
            let status =
                displayed_workspace_status(context.snapshot, workspace, context.collapsed_groups);
            let workspace_rows =
                workspace_rows(workspace, status, entry.indented, &context.config.spaces);
            render_workspace_rows(
                buffer,
                rect,
                status,
                context.config.status_indicators,
                entry,
                workspace_rows,
                context.endpoint_active && workspace.focused,
                context.selected_workspace,
                context.navigating,
                context.dragged_workspace,
                palette,
            );
            let group_toggle = render_parent_group_toggle(
                buffer,
                rect,
                context.snapshot,
                entry.index,
                context.collapsed_groups,
                palette,
            );
            hits.workspaces.push(WorkspaceHit {
                rect,
                endpoint_id: context.endpoint_id.clone(),
                workspace_id: workspace.workspace_id.clone(),
                indented: entry.indented,
                group_toggle,
            });
        }
        NavigationRow::Group {
            label,
            depth,
            inner_rail,
        } => {
            let is_zh = context.config.fore_rsi && ui_language_is_chinese();
            let display_label = localized_group_label(label, is_zh);
            if *inner_rail {
                put_segment(
                    buffer,
                    rect.x,
                    rect.y,
                    rect.right(),
                    " │",
                    Style::default()
                        .fg(palette.overlay0)
                        .add_modifier(Modifier::DIM),
                );
                let x = rect.x.saturating_add(3);
                put_text(
                    buffer,
                    x,
                    rect.y,
                    rect.width.saturating_sub(x.saturating_sub(rect.x)),
                    &display_label,
                    Style::default().fg(palette.overlay1),
                );
            } else {
                let x = rect.x.saturating_add(depth.saturating_mul(2));
                put_text(
                    buffer,
                    x,
                    rect.y,
                    rect.width.saturating_sub(x.saturating_sub(rect.x)),
                    &display_label,
                    Style::default()
                        .fg(palette.overlay1)
                        .add_modifier(Modifier::BOLD),
                );
            }
        }
        NavigationRow::Member {
            member,
            depth,
            inner_rail,
        } => {
            let is_zh = context.config.fore_rsi && ui_language_is_chinese();
            let Member {
                pane,
                agent,
                tab_label,
            } = *member;
            if *inner_rail {
                put_segment(
                    buffer,
                    rect.x,
                    rect.y,
                    rect.right(),
                    " │",
                    Style::default()
                        .fg(palette.overlay0)
                        .add_modifier(Modifier::DIM),
                );
            }
            let indent = if *inner_rail {
                4
            } else if *depth <= 1 {
                depth.saturating_mul(2)
            } else {
                3 + depth.saturating_sub(2).saturating_mul(2)
            };
            let x = rect.x.saturating_add(indent);
            let content = Rect::new(
                x,
                rect.y,
                rect.width.saturating_sub(x.saturating_sub(rect.x)),
                rect.height,
            );
            let default_terminal_label = if is_zh {
                TERMINAL_LABEL_ZH
            } else {
                TERMINAL_LABEL
            };
            let label = member
                .token(MEMBER_TOKEN)
                .or_else(|| {
                    agent.and_then(|agent| {
                        agent
                            .display_agent
                            .as_deref()
                            .or(agent.name.as_deref())
                            .or(agent.agent.as_deref())
                            .or(agent.title.as_deref())
                    })
                })
                .or(pane.label.as_deref())
                .or(tab_label)
                .unwrap_or(default_terminal_label);
            let raw_agent_state = member.token(AGENT_STATE_METADATA_KEY);
            let session_wf_status = if member.token(INNER_SESSION_TOKEN).is_none() {
                workflow_status_token(context.snapshot)
            } else {
                None
            };
            let is_global_entry = member.token(GROUP_TOKEN) == Some("global");
            let has_budget_entry = budget_button_target(context.snapshot).is_some();
            let agent_state = match (raw_agent_state, session_wf_status) {
                (Some("auth_required"), _) if has_budget_entry => Some("sleeping"),
                (
                    Some("running" | "queued" | "ready" | "sleeping" | "pausing" | "paused"),
                    Some("completed" | "stopped_condition"),
                ) if !is_global_entry => Some("retired"),
                (
                    Some("running" | "queued" | "ready" | "sleeping" | "pausing"),
                    Some(
                        "paused" | "stopped" | "stopped_budget" | "stopped_deadline"
                        | "interrupted" | "failed",
                    ),
                ) if !is_global_entry => Some("paused"),
                (
                    Some("running" | "queued" | "ready" | "pausing"),
                    Some(
                        "paused" | "stopped" | "stopped_budget" | "stopped_deadline"
                        | "interrupted" | "failed" | "completed" | "stopped_condition",
                    ),
                ) if is_global_entry => {
                    if agent.is_none() || pane.terminal_id.is_empty() {
                        if matches!(session_wf_status, Some("completed" | "stopped_condition")) {
                            Some("retired")
                        } else {
                            Some("paused")
                        }
                    } else {
                        Some("ready")
                    }
                }
                (state, _) => state,
            };
            let state_color = match agent_state {
                Some("ready") => palette.blue,
                Some("running") => palette.green,
                Some("auth_required" | "queued" | "pausing") => palette.yellow,
                Some("sleeping" | "paused") => palette.overlay1,
                Some("retired") => palette.overlay0,
                Some("failed") => palette.red,
                _ => palette.subtext0,
            };
            let status = if agent_state == Some("auth_required") {
                crate::api::schema::AgentStatus::Blocked
            } else if matches!(agent_state, Some("paused" | "retired" | "sleeping")) {
                crate::api::schema::AgentStatus::Unknown
            } else {
                agent
                    .map(|agent| agent.agent_status)
                    .unwrap_or(crate::api::schema::AgentStatus::Unknown)
            };
            let status_icon = status_icon(status, context.config.status_indicators);
            let status_icon_width = display_width(status_icon);
            let avail_text_w = content
                .width
                .saturating_sub(status_icon_width.saturating_add(1));
            let label_with_state = agent_state.map(|state| {
                let full_state = localized_agent_state(state, is_zh);
                let double_spaced = format!("{label}  {full_state}");
                if display_width(&double_spaced) <= avail_text_w {
                    return double_spaced;
                }
                let single_spaced = format!("{label} {full_state}");
                if display_width(&single_spaced) <= avail_text_w {
                    return single_spaced;
                }
                format!("{label} {}", compact_agent_state(state, is_zh))
            });
            if context.endpoint_active && pane.focused {
                let hl_rect = if *inner_rail && rect.width > 2 {
                    Rect::new(rect.x + 2, rect.y, rect.width - 2, rect.height)
                } else {
                    rect
                };
                buffer.set_style(hl_rect, Style::default().bg(palette.active_row_bg));
            }
            put_text(
                buffer,
                content.x,
                content.y,
                status_icon_width,
                status_icon,
                Style::default().fg(status_color(status, palette)),
            );
            put_text(
                buffer,
                content.x.saturating_add(status_icon_width + 1),
                content.y,
                avail_text_w,
                label_with_state.as_deref().unwrap_or(label),
                Style::default().fg(state_color),
            );
            if context.multi_endpoint {
                hits.endpoint_agents.push((
                    rect,
                    context.endpoint_id.clone(),
                    pane.pane_id.clone(),
                ));
            } else {
                hits.agents.push((rect, pane.pane_id.clone()));
            }
        }
        NavigationRow::InnerSession {
            name,
            node_badge,
            live,
            expanded,
            default_open,
            active,
        } => {
            if *active && !*expanded {
                buffer.set_style(rect, Style::default().bg(palette.active_row_bg));
            }
            let chevron = if *expanded { " ▾ " } else { " ▸ " };
            let chevron_end = put_segment(
                buffer,
                rect.x,
                rect.y,
                rect.right(),
                chevron,
                Style::default().fg(palette.overlay1),
            );
            let dot_end = put_segment(
                buffer,
                chevron_end,
                rect.y,
                rect.right(),
                if *live { "● " } else { "○ " },
                Style::default().fg(if *live {
                    palette.green
                } else {
                    palette.overlay0
                }),
            );
            let badge_w = if node_badge.is_empty() {
                0
            } else {
                display_width(node_badge).saturating_add(1)
            };
            let name_pad = if badge_w > 0 {
                badge_w.saturating_add(1)
            } else {
                0
            };
            let right_limit = rect.right().saturating_sub(name_pad);
            if right_limit > dot_end {
                let name_style = if *active || *live {
                    Style::default()
                        .fg(palette.text)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(palette.subtext0)
                };
                put_text(
                    buffer,
                    dot_end,
                    rect.y,
                    right_limit.saturating_sub(dot_end),
                    name,
                    name_style,
                );
            }
            if !node_badge.is_empty() && rect.width > badge_w.saturating_add(6) {
                let bx = rect.right().saturating_sub(badge_w);
                put_text(
                    buffer,
                    bx,
                    rect.y,
                    display_width(node_badge),
                    node_badge,
                    Style::default().fg(if *active || *live {
                        palette.accent
                    } else {
                        palette.overlay1
                    }),
                );
            }
            let chevron_w = chevron_end.saturating_sub(rect.x);
            if chevron_w > 0 {
                hits.fore_rsi_inner_toggles.push(ForeRsiInnerToggleHit {
                    rect: Rect::new(rect.x, rect.y, chevron_w, rect.height),
                    inner_session: (*name).to_owned(),
                    default_open: *default_open,
                });
            }
            if let (Some(progress), Some(rdir)) = (
                progress_pane(context.snapshot),
                root_session_dir_for(context.snapshot),
            ) {
                let body_x = chevron_end.min(rect.right());
                if rect.right() > body_x {
                    hits.fore_rsi_view_switches.push(ForeRsiViewSwitchHit {
                        rect: Rect::new(body_x, rect.y, rect.right() - body_x, rect.height),
                        progress_pane_id: progress.pane_id.clone(),
                        root_session_dir: rdir.into_owned(),
                        inner_session: Some((*name).to_owned()),
                        default_open: *default_open,
                    });
                }
            }
        }
        NavigationRow::InnerProgress {
            session_name,
            default_open,
            focused,
        } => {
            let is_zh = context.config.fore_rsi && ui_language_is_chinese();
            let label = if is_zh {
                WORK_PROGRESS_LABEL_ZH
            } else {
                WORK_PROGRESS_LABEL
            };
            put_segment(
                buffer,
                rect.x,
                rect.y,
                rect.right(),
                " │",
                Style::default()
                    .fg(palette.overlay0)
                    .add_modifier(Modifier::DIM),
            );
            if *focused && rect.width > 2 {
                buffer.set_style(
                    Rect::new(rect.x + 2, rect.y, rect.width - 2, rect.height),
                    Style::default().bg(palette.active_row_bg),
                );
            }
            let x = rect.x.saturating_add(2);
            let marker = if *focused { " ◉ " } else { " ◈ " };
            let marker_style = if *focused {
                Style::default()
                    .fg(palette.accent)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(palette.accent)
            };
            let marker_end = put_segment(buffer, x, rect.y, rect.right(), marker, marker_style);
            let text_style = if *focused {
                Style::default()
                    .fg(palette.text)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(palette.accent)
            };
            if rect.right() > marker_end {
                put_text(
                    buffer,
                    marker_end,
                    rect.y,
                    rect.right().saturating_sub(marker_end),
                    label,
                    text_style,
                );
            }
            if let (Some(progress), Some(rdir)) = (
                progress_pane(context.snapshot),
                root_session_dir_for(context.snapshot),
            ) {
                hits.fore_rsi_view_switches.push(ForeRsiViewSwitchHit {
                    rect,
                    progress_pane_id: progress.pane_id.clone(),
                    root_session_dir: rdir.into_owned(),
                    inner_session: Some((*session_name).to_owned()),
                    default_open: *default_open,
                });
            }
        }
    }
}

fn snapshot_for(endpoint: &ClientShellEndpoint) -> &ClientShellSnapshot {
    endpoint
        .snapshot
        .as_deref()
        .expect("endpoint navigation content requires a snapshot")
}

fn workflow_member_sort_key(member_name: Option<&str>) -> (u8, u64, &str) {
    let Some(name) = member_name else {
        return (6, u64::MAX, "");
    };
    let (prefix, number) = match name.rsplit_once('-') {
        Some((head, tail)) => match tail.parse::<u64>() {
            Ok(parsed) => (head, parsed),
            Err(_) => (name, 0),
        },
        None => (name, 0),
    };
    let role_rank = match prefix {
        "coordinator" => 0,
        "supervisor" | "maintainer" | "watchdog" | "auditor" => 1,
        "explorer" | "curator" => 2,
        "checker" => 3,
        "experimenter" => 4,
        _ => 5,
    };
    (role_rank, number, name)
}

fn localized_group_label(label: &str, is_zh: bool) -> Cow<'_, str> {
    if label == INNER_SESSIONS_GROUP_KEY {
        return Cow::Borrowed(if is_zh { "子会话" } else { "Inner sessions" });
    }
    if !is_zh {
        return Cow::Borrowed(label);
    }
    match label {
        "global" => Cow::Borrowed("全局"),
        "watchdogs" => Cow::Borrowed("巡检池"),
        "auditors" => Cow::Borrowed("稽核池"),
        "supervisors" => Cow::Borrowed("监督池"),
        "maintainers" => Cow::Borrowed("维护池"),
        "explorers" => Cow::Borrowed("探索池"),
        "curators" => Cow::Borrowed("编纂池"),
        "verifiers" => Cow::Borrowed("核验池"),
        "designers" => Cow::Borrowed("设计池"),
        "checkers" => Cow::Borrowed("审查池"),
        "experimenters" => Cow::Borrowed("实验池"),
        _ => Cow::Borrowed(label),
    }
}

fn compact_agent_state(state: &str, is_zh: bool) -> &str {
    if !is_zh {
        return match state {
            "auth_required" => "sign in",
            _ => state,
        };
    }
    match state {
        "ready" => "就绪",
        "queued" => "排队",
        "running" => "运行",
        "auth_required" => "需登录",
        "sleeping" => "休眠",
        "pausing" | "paused" => "暂停",
        "retired" => "结束",
        "failed" => "失败",
        _ => state,
    }
}

fn localized_agent_state(state: &str, is_zh: bool) -> &str {
    if !is_zh {
        return match state {
            "auth_required" => "sign in required",
            _ => state,
        };
    }
    match state {
        "ready" => "就绪",
        "queued" => "排队中",
        "running" => "运行中",
        "auth_required" => "需登录",
        "sleeping" => "休眠",
        "pausing" => "暂停中",
        "paused" => "已暂停",
        "retired" => "已结束",
        "failed" => "失败",
        _ => state,
    }
}

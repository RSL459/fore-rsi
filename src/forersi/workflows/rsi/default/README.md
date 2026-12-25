<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `rsi-default`

`RsiDefaultWorkflow` (`--workflow rsi-default`) is ForeRSI's default entry workflow when `--workflow` is omitted. It launches or attaches to an inner Task-layer session (`task-default`, `task-inference`, or a custom workflow directory) while an outer `Supervisor` wakes at low frequency on macro milestones or progress anomalies to diagnose raw trajectories, author candidate workflow directories, and test them live on the inner run.

Use `rsi-default` when you want ForeRSI to improve the task workflow itself as well as the target codebase, or when evolving an existing workflow directory from saved `--reference` runs. Pass `--workflow task-default` or `--workflow task-inference` instead when you want a direct single-layer task run with no outer supervisor.

## Launch and lifecycle

Start a new session with default two-layer supervision, or launch explicitly against prior sessions to evolve a specific task workflow:

```bash
forersi --session house-prices --task house-prices-cpu
```

```bash
forersi --session rsi-inference \
  --workflow rsi-default \
  --reference sglang-throughput \
  --task tasks/rsi-default/rsi-inference.md
```

Run `forersi check` before a multi-hour run to verify both `rsi-default` and its coupled inner task workflow together, or add `--static-only` for a sub-second 0-token check. Stopping, pausing, or resuming the outer session (`forersi stop`, `forersi resume`, `Ctrl+C` twice) cascades cleanly to managed inner sessions, while `Watchdog` remains optional via team quota allocation.

## Inputs and outputs

- Inputs: A `--task` specification (or interactive Coordinator goal) describing the inner task or workflow evolution target, optional read-only `--reference` sessions (`explorations/lineage.sqlite3`, candidate diffs, `shared/`, and `runtime/harnesses/` transcripts), and combined outer plus inner runtime/token/USD budgets.
- Candidate workflow directories: Outer supervision mounts `knowledge/rsi-default/` and produces self-contained candidate packages under `workspaces/<id>-<slug>/` (storing only modified delta files, Jinja2 block overrides, optional `knowledge_bases` declarations, and highest-priority `knowledge_base/` overlay articles) runnable standalone via `forersi --workflow <dir>`.
- Live switch state: `<inner>/runtime/.workflow-switch` and `<inner>/runtime/active_workflow.json`, archiving prior snapshots under `<inner>/runtime/workflow_archive/` and rolling back unhandled hook or template faults in under 1 ms.
- Upstream handoff and reports: `shared/upstream_graduation.md` listing blind-verified mature workflow files and immutable host gaps for core promotion, alongside `report.md` and `explorations/frontier_brief.md`.

## Operating boundaries

- Live hot-switch scope: Writing a candidate directory to `<inner>/runtime/.workflow-switch` swaps delegated `TaskDefaultWorkflow` policy hooks, `prompts/`, `knowledge_base/`, and team quotas while keeping active experiments and SQLite stores intact. Changing `agent_roles`, `run_workflow`, or custom subflow loops requires `forersi stop` followed by `forersi resume --workflow <dir>` or a fresh inner session.
- Isolation and single-source budget guarantees: Outer supervision treats `--reference` sessions as strictly read-only, pre-stages managed inner runs with a relocatable `runtime/parent_outer_session.json` pointer so outer and inner spend share one real-time budget ledger owned by the outer task revision, and audits final deliverables through the resident Coordinator before closing out the session.

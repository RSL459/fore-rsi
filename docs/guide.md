<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI User Guide

English | [简体中文](guide_zh.md)

This guide covers choosing between task workflows and RSI workflows, writing tasks, configuring agent backends, steering a running team through the Coordinator, and inspecting progress and experiment reports. For installation and first launch, see the [Quick Start](../README.md#quick-start). For command syntax, exit codes, and directory layout, see the [CLI Reference](cli.md).

## Choose a workflow: task workflows and RSI workflows

Before starting a session, pick the workflow category matching what you want to optimize (see [Workflows and Custom Extensions](workflows.md) for architecture details):

- Task workflows (solve a concrete engineering or research problem): Coordinate `Coordinator`, `Explorer`, `Experimenter`, and companion `Checker` and `Watchdog` subworkflows to explore branches and run real evaluations on your codebase. Use `--workflow task-default` for general tasks, `--workflow task-inference` for deep LLM inference optimization, or `--workflow <dir>` for any custom or evolved task workflow directory.
- RSI workflows (build and evolve a task workflow itself): Use `--workflow rsi-default` so `Coordinator`, `Supervisor`, and `Checker` treat a task workflow directory as baseline `#0`, diagnose recurring bottlenecks from real run trajectories, and validate an upgraded reusable workflow directory on real tasks.
- Repository maintenance workflows (consolidate ForeRSI code or review PRs): Use `--workflow forersi-maintain` (paired 1-to-1 with `.agents/skills/forersi-maintain/SKILL.md`, which activates by default on Turn 1 when working directly inside the `fore-rsi` repository in Antigravity, Codex, Claude Code, or Pi) to consolidate improvements inside an isolated Git worktree with full local gates and four-pass blind review.
- Companion sidecar workflows (standalone verification, supervision, or knowledge curation): `sidecar-checker` and `sidecar-watchdog` mount automatically inside task workflows and can also run standalone via `--workflow sidecar-checker --reference <session>` or `--workflow sidecar-watchdog --reference <session>`; `--workflow sidecar-knowledge` curates and merges formal `knowledge_base/` trees.

## Write a task

You can describe a task interactively in the Coordinator pane or pass a Markdown file at startup with `--task FILE`. Including concrete goals, limits, and reproducible commands lets the team establish baseline `#0` and evaluate candidates without guesswork.

| Element | What to specify |
| --- | --- |
| Objective and metrics | Target system or model, measurable metrics, optimization direction (`higher` or `lower`), and target workload conditions |
| Fixed constraints | Invariants every candidate must preserve, such as model weights, numerical precision, API behavior, or deployment resource caps |
| Experiment resources | Total hardware or cluster capacity, independently assignable device slots or concurrency permits, and cleanup verification rules |
| Evaluation setup | Reference commands, datasets, random seeds, warmup settings, and quality checks for baseline `#0` and full candidate acceptance, plus any fast exploratory checks (such as standalone scripts or single-condition slices; Experimenters prepare shared native host environments, persistent caches, and fast screening/probe scripts up front and continuously evolve `shared/` evaluation tools across later waves whenever deeper bottlenecks or rising evaluation latency emerge) |
| Team and schedule | Independent role-pool quotas (`Explorer`, `Checker`, `Experimenter`, and `Watchdog`, enabled every 30 minutes by default), optional per-role backends (`harness`), models, reasoning effort, and subagent caps (`max_subagents`, default `5`), time, token, or USD budgets, and task-wide stop conditions |

### Minimal task template

Save the template below as `task.md`, adapt the commands and resource limits to your project, and start the team with `forersi --session my-task --task task.md`:

````markdown
# Optimize request latency and throughput

## Objective and constraints

- Target: service in the current repository, preserving existing API responses and test pass rate.
- Objective: increase throughput (req/s, higher is better) and reduce P95 latency (ms, lower is better) at concurrency 16.
- Fixed constraints: do not change external wire formats or disable request validation.
- Time budget: 4 hours total.

## Agent team

2 Explorers, 1 Checker, 1 Experimenter, and 1 Watchdog.

## Experiment resources

- Run benchmarks on the local host using port range 18000-18010, one service instance at a time.
- Stop candidate processes and verify the port is free before finishing each experiment.

## Baseline and evaluation

Give each candidate its own Git worktree and measure baseline `#0` before testing changes:

```bash
pytest -q
python benchmarks/run_load.py --concurrency 16 --requests 200 --seed 0
```
````

For production inference optimization examples on SGLang, see [Example Tasks](../tasks/README.md).

## Choose an agent backend

Select the default native agent CLI (used by the entry Coordinator and any role that does not specify its own backend) at startup with `--harness`, and optionally set the entry agent's model and reasoning effort:

```bash
forersi --session my-task --harness claude --model sonnet --effort high
```

Roles and individual quota slices can run on different backends (`pi`, `codex`, `claude`, or `agy`) inside the same session. Before opening a session, ForeRSI checks whether required CLIs are installed, runs the official user-level installer if missing, and guides native sign-in in the terminal. Inside the session, interactive questionnaire and plan-approval widgets are disabled so workflow turns proceed unattended.

| `--harness` | Native CLI | Supported authentication | Notes |
| --- | --- | --- | --- |
| `pi` (default) | Pi (`pi`) | Provider subscription or API key via `pi auth login` | Uses `PI_CODING_AGENT_DIR` or `~/.pi/agent` without altering personal defaults |
| `codex` | OpenAI Codex (`codex`) | ChatGPT browser login, device code, OpenAI API key, or custom `model_provider` | Preserves your Codex config and prompts natively when project hooks change |
| `claude` | Claude Code (`claude`) | Claude subscription (`--claudeai`), Anthropic Console (`--console`), or cloud provider | Supports wrapper scripts via `FORERSI_CLAUDE_EXECUTABLE` |
| `agy` | Google Antigravity (`agy`) | Google / Gemini Enterprise login, `GEMINI_API_KEY`, or ADC (`AGY_ADC_AUTH=true`) | Also accepts `antigravity`; handles workspace trust in the entry Coordinator pane |

### Backend notes

- Pi (`--harness pi`): When no usable model credentials are configured (or `--model` requires an unconfigured provider), ForeRSI opens Pi's provider picker and runs `pi auth login` before starting the session.
- Codex (`--harness codex`): Members inherit your existing Codex configuration and hook approvals. Review any new or modified project hooks in the native Codex prompt. If a custom `model_provider` declares a required environment variable (`env_key`) that is unset, ForeRSI reports the missing variable before startup.
- Claude Code (`--harness claude`): ForeRSI launches `claude` by default. To run a wrapper executable that forwards arguments to Claude Code, set `FORERSI_CLAUDE_EXECUTABLE` to its command name on `PATH` or its absolute path. Workflow messages stream directly into each member's conversation while leaving its input prompt free for you to type. If you press `Esc` in a Claude Code pane to interrupt a turn, Claude Code pauses plugin-dispatched prompts in that pane until you send a message there manually.
- Antigravity (`--harness agy`): By default, ForeRSI uses your signed-in Google or Gemini Enterprise account and runs `agy acp --login` when sign-in is needed. You can also export `GEMINI_API_KEY`, or use [Google Cloud Application Default Credentials](https://antigravity.google/docs/install/#application-default-credentials-adc) by setting `AGY_ADC_AUTH=true` (which guides `gcloud auth application-default login` when unconfigured). First-run folder trust prompts appear directly in the focused Coordinator entry pane, unviewed background turns execute headlessly, and focused member panes run the native `agy` interactive CLI while preserving your configured status line.

### Context window and compaction

ForeRSI configures each member up to a 500K-token context window by default (customizable per task via `agent_team.context_window_tokens`) and compacts earlier conversation history at 80% of the active window (`agent_team.auto_compact_percent`) across all four backends:

- Pi resolves each model's physical capacity (including extended OpenAI API and ChatGPT Codex limits), caps it at the 500K default target, and compacts at 80% per workflow session without modifying your personal profile; explicit model definitions or context-window overrides in `models.json` take precedence.
- Codex resolves each model's maximum supported window from `model_catalog_json`, `models_cache.json`, or known model limits (capped at the 500K default target) and sets an 80% post-turn compaction threshold unless your Codex configuration already specifies context or compaction limits.
- Claude Code selects `[1m]` variants when a target above 200K requires extended context and credentials allow it, caps `--autocompact` at the smaller of the target window (500K by default) and each model's limit, sets `CLAUDE_CODE_MAX_CONTEXT_TOKENS` to the clamped ceiling for non-Claude gateway models, and sets `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=80` unless already configured.
- Antigravity uses each model's native context limit and sets `AGY_CLI_AUTO_COMPACT_OVERRIDE` to 80% of ForeRSI's target context budget (400K tokens at the 500K default) unless already set in your environment.

## Steer a running task

Select the Coordinator pane in the ForeRSI terminal sidebar to adjust a task while it is running. Each accepted update writes a new `runtime/task/revision_<N>.json` in the session directory while keeping earlier revisions intact.

### Update requirements and constraints

Tell the Coordinator in plain language whenever goals, allowed changes, or evaluation rules change. Requirement updates steer active agent turns immediately; Experimenters let already-issued runs finish unless the update revokes their resource limits or authorization, in which case they stop the affected run and report cleanup status.

### Scale the team, mix backends or models, or enable Watchdog reviews

Ask the Coordinator to change role quotas, assign specific backends, models, reasoning effort, or concurrent subagent caps (`max_subagents`, default `5`; `0` disables subagents), or adjust Watchdog cadence:

- Dynamic multi-model allocations: `Coordinator` assigns `(harness, model, effort, quota, max_subagents)` slices per role based on task complexity and cross-vendor review diversity, while `Watchdog` can rebalance active quotas from live per-model yield.
- Headless background execution: Unviewed background turns across `pi`, `codex`, `claude`, and `agy` execute headlessly and switch in place to the native interactive CLI when focused in the sidebar.
- Flexible subagent delegation: Within `max_subagents`, agents use native CLI subagents or `delegate_subagent` (with configurable `timeout_seconds`) for cross-backend or model-specific subtasks.

For example:

> Use 3 Explorers on claude opus with at most 3 subagents each and 3 Explorers on codex gpt-5.4 with high effort, 2 Checkers (1 on claude opus and 1 on codex gpt-5.4), 2 Experimenters on pi sharing 4 GPUs, and 1 Watchdog reviewing progress every hour.

When Experimenter quotas or experiment resource pools change, ForeRSI pauses new measurement dispatches, waits for active benchmarks to drain, updates the shared resource pool, and resizes the Experimenter team before starting queued runs.

### Pause new experiments

To drain current benchmarks without starting new ones, tell the Coordinator:

> Set the Experimenter quota to 0 to pause new experiments.

In-flight runs finish and release their resources, while newly approved candidates remain queued until you restore a positive Experimenter quota.

### Suggest a specific exploration direction

Explorers choose candidate directions automatically, but you can inject a specific hypothesis at any time:

> Open an independent exploration branch to test chunked prefill size 4096 with CUDA graphs enabled.

The Coordinator queues that direction for the next available Explorer in the `explorers` pool without changing overall role quotas.

### Check subscription quota

Press `b` to open Accounts, Models & Budgets, or select Models & budgets in Cost & usage. The budget panel shows the provider pool, period, amount left, reset time if available, and the source and local time of each reading. Roles using the same pool share a single reading per period.

On startup, local sessions check signed-in accounts through the Codex app server (`account/rateLimits/read`) and Antigravity (`agy usage --json`). Antigravity can report separate Gemini and Claude/GPT pools. For Claude Code 2.1.273 or later, ForeRSI tries the built-in `/usage` when the CLI and subscription support a structured usage report. Viewers share results for up to five minutes. Select Refresh to check again and reread the session logs. Switching a saved account clears the previous account’s reading. SSH mirrors skip local account queries.

A “Shared pool” row lists both ways to use a subscription. ForeRSI matches Codex with Pi/openai-codex by workspace and user, and Claude Code with Pi/anthropic by organization and account. When Claude Code is signed in, Pi can also request its Anthropic OAuth profile for this check. Only hashed identifiers are kept in the local quota cache. For each matching scope and period, the row shows the latest reading and its source. Missing identity, conflicting reset times or session history alone leave the readings separate. This display does not change task budgets or scheduling.

Pi queries the services configured in its active profile. Each service refreshes independently. The following readings depend on the login type, permissions and response fields.

| Pi provider | What ForeRSI can show |
|---|---|
| Radius, Vercel AI Gateway | Organization funds available to the service |
| OpenRouter | Remaining key allowance, or the account credit balance if the key has access |
| DeepSeek, Moonshot AI, Xiaomi MiMo | Account balances in the reported currency or regional billing currency |
| Kimi Code, OpenCode Go, Z.AI, MiniMax, Xiaomi Token Plan | Percentage left by window or model, or remaining plan credits |
| OpenAI Codex, Anthropic, Google AI Ultra | Plan windows from a valid Pi OAuth login when the service exposes them |
| GitHub Copilot | Finite quota percentages with a configured Copilot GitHub token, excluding enterprise hosts |

ForeRSI uses Pi’s `auth.json` in `PI_CODING_AGENT_DIR` or `~/.pi/agent` and provider-specific API key variables. It skips command-based secrets, entries overridden in `models.json` and expired OAuth tokens. For Moonshot, choose the default Pi provider (`moonshotai` or `moonshotai-cn`) when using the shared `MOONSHOT_API_KEY`. The query stays in that region. If an endpoint changes or rejects access, the account quota remains unknown.

Session timestamps identify older Codex and Pi observations, which can belong to a different login. Pi also reads recognized OpenAI-compatible and Anthropic request and token headers from normal responses, including those of custom providers. These short-term counters expire after at most one minute. They measure throughput. Only the local viewer queries Pi accounts. Monitored sessions receive Pi readings from their own transcripts. Account balances, subscription percentages and rate limits stay separate and never change task budgets, concurrency or automatic recovery.

### Set or revise time, token, or cost budgets and stop conditions

You can bound the entire task by wall-clock duration, cumulative token volume, estimated USD spend, evidence-based criteria, or any combination (whichever limit is reached first stops the run cleanly):

- Time budget (`time_budget`): Tell the Coordinator, for example, "Use a total time budget of 6 hours." Active runtime is accumulated across runs from when the first task revision was accepted (offline time while a session is stopped does not consume the budget).
- Token budget (`token_budget`): Tell the Coordinator, for example, "Cap total LLM usage at 50M tokens." ForeRSI counts deduplicated input and output tokens across all roles, which works for subscription plans, local endpoints, and unpriced custom models alike.
- Cost budget (`cost_budget`): Tell the Coordinator, for example, "Keep total model spend under $50." ForeRSI evaluates cumulative API-equivalent USD cost across uncached input, prompt-cache reads/writes, output, and long-context pricing tiers. Every active model in the session must have a known USD rate (built in or configured in `pricing.toml`); otherwise `submit_task` prompts you to add a rate or use `token_budget` instead.
- Revising budgets and resuming: Revisions never reset accumulated runtime, tokens, or USD spend. You can raise, lower (above current usage), or clear (`null`) any budget during execution, or raise an exhausted budget via the Coordinator after `forersi resume` to continue from saved checkpoints.
- Evidence-based stop condition (`stop_conditions`): Tell the Coordinator, for example, "Stop the entire task once a candidate improves C16 output throughput by 15% over baseline #0 while passing GSM8K." A Checker verifies the condition against recorded measurements before ForeRSI stops all branches.

### Pause, stop, or recover from network and quota interruptions

You can stop a running session from the Coordinator conversation, from the terminal, or automatically when external faults occur:

- Pause or finish via the Coordinator: Tell the Coordinator "Pause the workflow for now" to stop active work while keeping checkpoints resumable, or "Stop and finish the task now" to retire unfinished branches and write the final `report.md`.
- Network and rate-limit recovery: Transient disconnects and rate limits (`429`) trigger exponential backoff and native conversation reconnection in place.
- Multi-model quota failover and unattended rolling-quota recovery: When one `(harness, model)` allocation hits a billing or subscription cap, ForeRSI shifts slots onto remaining healthy or standby models on that role; if all models for a required role are exhausted, it checkpoints active branches and transitions cleanly to `stopped` for `forersi resume` (or resumes automatically once sub-day or multi-day rolling quota windows reset, and recovers unexpected `SIGKILL` / OOM host kills, when opted in via `--auto-resume-on-quota-reset`, `constraints.auto_resume_on_quota_reset`, or Accounts & budgets).

### Migrate across machines or start a fresh session referencing prior sessions

To continue an existing session on another computer, copy its `<output-dir>/<session>/` directory directly and pass its folder name or folder path to `forersi --session ...` or `forersi resume --session ...`, with no separate `export` or `import` command needed. When an earlier session has gone through many iterations and you want a clean new session instead of continuing in place with `resume`, pass one or more prior session names or session folder paths via `--reference`:

```bash
forersi --session sglang-round2 \
  --workflow task-inference \
  --reference sglang-round1 sglang-exp-alt \
  --task tasks/inference/sglang-throughput.md
```

ForeRSI exposes each referenced session's `report.md`, `explorations/`, `workspaces/`, `knowledge_base/`, and `shared/` directories read-only to the new team while keeping the original sessions untouched. During baseline initialization, the lead `Explorer` in `explorers` and a `Checker` in `sidecar-checker` evaluate whether a referenced session's nodes were measured under task constraints and evaluation protocols compatible with the new run: when compatible, they can seed `#0` directly from the strongest verified node (automatically reconstructing reclaimed checkouts from `workspace.patch` when needed) and selectively adopt complementary `mature` frontier nodes, reusable `shared/` profile and runbook docs, and applicable `knowledge_base/` entries directly into the new pool without re-running baseline benchmarks; when constraints changed, they establish a fresh `#0` baseline while keeping all referenced files readable for cherry-picking code, harnesses, and findings.

### Supervise, refine, and reuse workflow directories

Use the built-in `--workflow rsi-default` RSI workflow (`Coordinator`, `Supervisor`, `Checker`) either to design an initial `v1` workflow from scratch or to supervise and refine an existing `#0` workflow alongside live or `--reference` Layer-1 sessions. `Supervisor` serves as unified workflow architect and inner-session lead, inspecting raw inner transcripts and artifacts directly, editing candidate directories (`workspaces/<id>-<name>/`), verifying them in Bash, and operating inner sessions directly via native CLI and runtime control files, while `Checker` wakes lazily in a fresh context to independently verify `mature` promotions (`promote_candidate`) and session completion (`finish`):

```bash
# Run Layer-2 RSI workflow supervision and refinement
forersi --session rsi-inference \
  --workflow rsi-default \
  --reference sglang-round1 \
  --task tasks/rsi-default/rsi-inference.md

# Run any resulting mature candidate workflow directory directly on new tasks
forersi --session sglang-next \
  --workflow outputs/rsi-inference/workspaces/3-streamlined-inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/inference/sglang-throughput.md
```

- Directory-first reuse: Any directory containing `workflow.py` (plus optional `agents/`, `subflows/`, sibling `.py` modules, `prompts/` template overrides, and `knowledge_base/` entries) loads out of the box via `--workflow <dir>` without wrapper manifests, and can serve as `#0` for subsequent RSI workflow rounds.
- Smooth inner lifecycle switching and archival: Reviewed candidates can activate on a live inner session via `runtime/.workflow-switch` (archiving the prior inner workflow under `runtime/workflow_archive/`, keeping in-flight nodes on their starting snapshot, and rolling back in `<1ms` on faults), reload the full workflow class while preserving lineage via `forersi resume --detach --workflow <dir>`, or start a clean detached inner run seeded directly from the strongest prior node via `forersi run --detach --session <new> --reference <old> --workflow <dir>`.

### Run experiments yourself (external operator mode)

If benchmarks must run on an external system or under manual operator control, tell the Coordinator to omit the `Experimenter` role (if Experimenters are currently active, let queued team runs finish first).

When an exploration item is approved for measurement, its status changes to `queued_for_experiment` and its `record.md` lists the candidate's `Working directory`, experiment request, and `External report file` path (`<output-dir>/<session>/explorations/<id>-<name>/experiment_report.json`).

1. Run the requested evaluation, stop any test services, and verify hardware cleanup.
2. Write the detailed narrative notes to `experiment_report.md` beside `experiment_report.json`, and write structured metrics to `experiment_report.json` with `resources_released` set to `true`:

```json
{
  "exploration_id": "1",
  "experiment_summary": "C16 throughput +14.2% vs #0",
  "resources_released": true,
  "measurements": [
    {
      "condition": "random, concurrency 16",
      "metric": "output throughput",
      "unit": "tok/s",
      "direction": "higher",
      "status": "valid",
      "value": 1485.4,
      "evidence": "artifacts/iter-1/summary.json#output_throughput",
      "parents": [
        {
          "exploration_id": "0",
          "value": 1300.6,
          "evidence": "../0-baseline/artifacts/summary.json#output_throughput"
        }
      ]
    }
  ]
}
```

3. Message the Coordinator (for example, "Experiment report for exploration #1 is ready; please relay it") so it validates and publishes the result to the waiting Explorer. Use `"status": "valid"` for full task-compliant evaluations completing `#0`'s workload with zero errors, `"status": "reference"` strictly for clean intentional screening slices or micro-benchmarks (or `"measurements": []` for qualitative checks), and `"status": "failed"` with `"value": null` on crashed, aborted, or workload-truncated canonical runs.

## Inspect progress and results

### Navigate the ForeRSI terminal and Work progress

Select `Work progress` at the top of the ForeRSI sidebar, reopen any saved session from your shell with `forersi --session NAME` (or stream a remote server session's data deltas for local rendering with `forersi --ssh user@host --session NAME`), or resume execution directly with `forersi resume --session NAME`. ForeRSI manages all session panes as a unified workspace: use the sidebar or native navigation shortcuts to switch between `Work progress` and agent panes (grouped by role pool: `global`, `explorers`, and `experimenters` in task workflows alongside companion `sidecar-checker` and `sidecar-watchdog` subworkflows under `Subworkflows`, or `global`, `supervisors`, and `checkers` in RSI workflows, plus an expandable `Task sessions` tree for drilling into managed inner runs, with background and standby panes viewing saved transcripts directly and launching interactive CLIs on demand), click `EN/中文` in the bottom-left sidebar footer to switch the workspace and `Work progress` between English and Chinese, click `detach` in the middle of the footer (or press `Ctrl+B` then `q`) to detach while leaving an active `running` team executing in the background (or cleanly closing an unresumed standby/archived view), or press `Ctrl+C` twice in a live or standby workspace (once in an offline archived view) to stop the session. Above the left-sidebar footer, ForeRSI displays the live workflow status badge (`● Running`, `⏸ Paused`, `■ Stopped`, `✓ Completed`, or `✕ Failed`) alongside `⏸ Pause`, `▶ Resume`, and `■ Terminate` controls.

Inside `Work progress`:

- Top view tabs, status filter, and cost bar: Switch the upper pane across `Exploration graph` and `Agent team` (plus `Progress charts` on terminals that support inline Kitty PNG graphics) at the top left, alongside active `Exploration pool` slots against quota (such as `3/4`, or `Paused` when `0`), any experiment blocker, and clickable status dots (`● Exploring`, `● Experimenting`, `○ Not adopted`) that toggle node visibility. The right-aligned badge (`$1.52 · 567K tok (55% cache)`, including `/ $budget` or `/ budget` caps when set) stays visible at any terminal width and opens `Cost & usage` on click.
- Upper graph pane (`Exploration graph`, `Agent team`, and optional `Progress charts`):
  - `Exploration graph` arranges baseline `#0` and derived nodes left-to-right by generation with author and model badges, status-colored borders, dashed `┄ #ID ┄` skip bridges, `├►` multi-parent collectors, ancestor/descendant path highlighting on selection, and a wrapped `Watchdog #1` -> `Watchdog #2` review strip underneath. Use `−` and `+` in the divider to zoom between 50% and 150% (click the percentage to reset to 100%, or press `-`, `+`/`=`, and `0` when focused), and scroll horizontally or vertically with trackpad/wheel gestures or click-and-drag panning.
  - `Agent team` displays three live zones (`Control & oversight` with `coordinator` alongside companion `Watchdog` and `Checker` statuses, `Exploration pool` with `explorer-k` cards, items waiting to conclude, and pending explorer slots, and `Experiment pool` with `experimenter` workers, leased units, and active `#ID` runs) alongside live active subagent counts (`sub K/M`) on running cards, and opens automatically during initialization before `#0` is registered.
  - `Progress charts` appears automatically on terminals supporting inline Kitty PNG graphics, rendering a full-width high-DPI `Milestones` or `Search trajectory` PNG switcher across six X-axes (`Time`, `Step`, `Cost`, `Calls`, `Tokens`, and `Compute`); on character-only terminals the tab is omitted, and real PNG charts open directly by selecting `Milestones chart` or `Trajectory chart` and clicking any metric header in `Overview`.
  - Click any card or use arrow keys to select it, click the divider arrow to collapse or expand the lower pane, and drag the divider to resize panes.
- Lower detail tabs:
  - Session tabs stay pinned on the left: `Overview` (collapsible task goal, subordinate subworkflows and task sessions, condition-grouped comparison tables with a `Milestones chart` / `Trajectory chart` selector and clickable metric column headers that open the corresponding high-DPI PNG, and exploration list with collapsible unadopted branches), `Cost & usage` (session KPIs, configured budget progress, and collapsible `By role`, `By model`, `By node`, and `Members` tables), `Message space` (collapsible scope groups and expandable cross-workgroup files under `<session>/shared/`), and `Task knowledge` (collapsible `Domain knowledge`, `Meta-knowledge`, and category groups under `<session>/knowledge_base/`).
  - Selecting an exploration node adds `Proposal` and `Experiments` tabs (node banner with owning pool, Experimenter, parents, duration, and per-node cost, plus a collapsible `Subworkflows` table for drilling directly into any subordinate workflow bound to that node and returning with `Esc`, alongside collapsible conclusion, proposal summary, iteration log, measurements, parent controls, experiment details, request, and commands); selecting a Watchdog card opens `Watchdog report` with collapsible review sections. Dragging to select text anywhere in the lower pane copies directly to your clipboard without triggering section or row clicks.

### Resolve blocked items and unconfirmed cleanup

A `Blocked` badge in `Work progress` highlights an item that requires operator or Coordinator action:

- Unconfirmed experiment cleanup: If an experiment was interrupted before confirming cleanup (`resources_released: false`), ForeRSI holds the assignment so another run does not collide with lingering processes or GPU leases. Check the host or cluster to ensure jobs exited and resources are free. If the workflow is still running, tell the Coordinator what you verified so it confirms cleanup and releases the existing report to the Explorer without rerunning the benchmark.
- Insufficient shared resource capacity: If queued runs cannot start because unconfirmed cleanup locks needed units or the task declares fewer `experiment_resources.units` than a multi-unit workload requires, confirm cleanup or ask the Coordinator to update `experiment_resources` in a new task revision.

### Read report.md and progress charts

In the `task-default` workflow, ForeRSI maintains a live Markdown report at `<output-dir>/<session>/report.md` alongside progress charts under `<output-dir>/<session>/report_assets/`:

- Task summary, metric progress, efficiency, cost, and distilled knowledge: Records the task goal, final outcome (when stopped or completed), latest independent Watchdog review link, a `Metric progress` table comparing `#0` baseline and the current strongest node (including unbeaten streaks across subsequent settled nodes) side by side, active runtime, measured experiment wall-clock and device unit-time, deduplicated LLM token usage (uncached input, cache read, cache write, output, and prompt-cache hit rate) with estimated USD cost and per-node active duration broken down across roles, models, and nodes, reasons for early-stopped branches, links to items with unconfirmed cleanup, an `Explorations` table (with per-node `Duration`) linking directly to each node's `progress.md` and `record.md`, and a `Knowledge base` index linking verified `knowledge` and `meta-knowledge` entries curated primarily by Watchdog under `<session>/knowledge_base/`.
- Baseline `#0` and gain percentages: `Measurements` groups comparison tables by `condition` (up to six metrics per table) and combines each measured value with its signed percentage change against `#0` in a single cell (`1250 (+25%)`), listing `#0` alongside branches measured under that condition while keeping exploratory `reference` checks inside each node's own `progress.md`, `record.md`, and archived `experiment_report.stage-<k>-<seconds>s.json` files. Gains compare `valid` measurements against root baseline `#0` under identical conditions; positive percentages always indicate improvement (`↑` higher is better, `↓` lower is better), while missing or zero baselines omit percentage deltas.
- Adopted milestones vs search history charts (with both `time` and `step` X-axes): Each measured condition and metric section embeds an `Adopted milestones` chart (ordered by breakthrough completion with two-tier score + mechanism shorthand callouts) and a `Search history` chart (plotting the monotonic best-so-far frontier alongside valid and screening trials across active session runtime, plus optional horizontal comparison lines for external `reference_benchmarks` supplied in the task spec, with collapsible alternate `time` and `step` X-axis views).

### Model pricing and custom overrides

ForeRSI tracks token usage across active and archived `pi`, `codex`, `claude`, and `agy` transcripts (including native subagents and `delegate_subagent` calls), and estimates API-equivalent USD cost using built-in public model rates (including long-context pricing tiers) plus any model pricing entries in Pi's local catalog. When a session uses an internal or custom gateway model without a built-in USD rate, ForeRSI still reports exact token counts and marks that model as unpriced.

To supply or override per-1M-token USD rates for custom or enterprise models, create `~/.config/forersi/pricing.toml` (`$XDG_CONFIG_HOME/forersi/pricing.toml` when set, or `%APPDATA%\forersi\pricing.toml` on Windows):

```toml
[models."internal-coder-70b"]
input = 2.0
output = 10.0
cache_read = 0.2
cache_write = 0.0
```

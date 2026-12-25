<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# CLI Reference

English | [简体中文](cli_zh.md)

Command syntax, subcommands, option defaults, environment variables, exit codes, and session directory layout for `forersi` (with aliases fore-rsi and frsi).

- Task setup, sign-in, and `Work progress`: see the [User Guide](guide.md)
- Built-in workflow map and Python SDK reference: see [Custom Workflows](workflows.md)

## Command synopsis

```text
forersi [OPTIONS] [{run,resume,check,list,stop,delete}]
forersi --version
forersi --help
```

When you omit the subcommand, `forersi` branches on the target session state: it creates and starts the session if absent, reconnects to the live TUI if already running (there is no `forersi attach` subcommand), or opens `Work progress` in read-only standby viewer mode if a saved session is not currently running. Pass `resume` when you want a saved session to continue from its checkpoint immediately instead of opening in standby.

## Session commands

| Subcommand | `--ssh` | Behavior |
| --- | --- | --- |
| Default (omitted) | Yes | Starts a new session if absent (local only), attaches live if running, or opens in standby viewer mode if saved and inactive |
| `run` | No | Requires a new session name or empty target directory and starts running immediately |
| `resume` | Yes | Continues a saved session from its latest checkpoint, or attaches if already running; accepts `--detach` |
| `check` | No | Verifies workflow package structure, state graphs, MCP schemas, and rendered prompts (coupling inner task workflows when checking `rsi-default`) without creating a session |
| `list` | Yes | Prints known local or remote sessions and status columns (rejects `--session`) |
| `stop` | Yes | Stops a running workflow host, cleans up active background experiments, and saves checkpoints (requires `--session`) |
| `delete` | No | Stops any active host and background experiments, deletes the session folder and transcripts, and preserves `--cache-dir` (requires `--session`) |

Start a new detached session:

```bash
forersi run --session sglang-opt --task tasks/inference/sglang-throughput.md --detach
```

Output:

```text
Started detached session 'sglang-opt' (/path/to/outputs/sglang-opt).
```

List local sessions:

```bash
forersi list
```

Output columns:

```text
SESSION       WORKFLOW       WORKFLOW_STATE  TERMINAL_SERVER
sglang-opt    rsi-default    running         running
```

Status values printed by `forersi list` and `forersi list --ssh`:

| Column | Values |
| --- | --- |
| `WORKFLOW_STATE` | `running`, `completed`, `stopped`, `failed`, `interrupted` (recorded running after host exit), `incompatible` (corrupted or superseded saved format), `unknown`, `—` |
| `TERMINAL_SERVER` | `running`, `stopped`, `unavailable` (local terminal server unreachable), `—` |
| `REMOTE_STATUS` (`--ssh` only) | `running`, `standby` (remote viewer active without a running workflow), `stopped`, `—` |

Inspect, resume, attach to, or stop an existing remote session over SSH:

```bash
forersi list --ssh gpu-box
forersi resume --ssh gpu-box --session sglang-opt --detach
forersi --ssh gpu-box --session sglang-opt
forersi stop --ssh gpu-box --session sglang-opt
```

`--ssh` operates on existing remote sessions by bare session name, so it rejects creation and override flags, and accepts `--detach` only alongside `resume`. Attaching interactively over `--ssh` streams incremental state deltas to `<user_state_dir>/remote_sessions/` rather than copying remote code worktrees upfront.

Inside an attached workspace, click the detach button in the sidebar footer or press `Ctrl+B` then `q` to close the viewer while keeping the host active. Press `Ctrl+C` twice in a running session to stop the workflow cleanly; press `Ctrl+C` once to exit a paused, standby, or finished view.

## General and session options

| Option | Default | Description |
| --- | --- | --- |
| `-h`, `--help` | — | Print help text and exit `0` |
| `--version` | — | Print installed `forersi` version and exit `0` |
| `--session NAME` / `DIR` | `default` | Session name (1 to 64 ASCII letters, digits, `.`, `_`, or `-`, excluding `help`) or local directory path |
| `--ssh HOST` | None | Remote SSH host (`[user@]host` or SSH config alias) rendered locally via delta sync |
| `--output-dir PATH` | `./outputs` | Parent directory storing `<output-dir>/<session>/`; relative paths resolve against the enclosing Git root, or current directory outside Git |
| `--cache-dir PATH` | `./cache` | Shared directory for reusable repositories, virtual environments, and build caches on local launch or resume (resolves relative paths like `--output-dir`) |
| `--detach` | `False` | Start a new session or `resume` a saved one in the background; on `forersi check`, print reports directly to standard output without opening the TUI |
| `--static-only` | `False` | Valid with `forersi check` only: run zero-token static contract and compiler checks and exit immediately |
| `--allow-risk` | `False` | Valid with `forersi check` only: exit `0` instead of `3` when Layer 2 reports `RISK` findings with zero `BLOCKED` pillars |
| `--timeout SECONDS` | None | Valid with `forersi check` only: wall-clock timeout in seconds for the Layer 2 read-only source walkthrough (uses the built-in limit when omitted) |
| `--budget USD` | None | Valid with `forersi check` on `pi` only: stop Layer 2 once estimated spend exceeds `USD` (task session runtime, USD, and token budgets live in `--task` or the `b` / `a` Accounts & Budgets panel) |

## Workflow and agent options

The Scope column below shows whether each option applies on initial launch, `resume`, or `check`. Boolean CLI flags enable their feature for that run; once a session is live, toggle quota auto-resume inside `Work progress` (Accounts & Budgets) or message the Coordinator to change elastic concurrency slots.

| Option | Default | Scope | Description |
| --- | --- | --- | --- |
| `--workflow TARGET` | `rsi-default` | Run / Resume / Check | Built-in workflow name, installed plugin, local directory, Python script path, or `module:ClassName` |
| `--task PATH` / `NAME` | None | Run / Check | Markdown task file path or built-in starter name (`house-prices-cpu`, `house-prices-cpu_zh`) |
| `--reference SESSION [...]` | None | Run / Check | Mount one or more prior session names or directories read-only; accepts space-separated, comma-separated, or repeated flags (see [User Guide](guide.md#continue-or-migrate-sessions)) |
| `--skill TARGET [...]` | None | Run / Resume / Check | Mount one or more optional Agent Skills by bare name, category subpath, or local directory path (`local/skills/`, `<user_config_dir>/skills/`, or `skills/`; mentioning a skill in `--task` alone does not load it); expands parent category folders, snapshots into `<session>/runtime/skills/` (additive on `resume`), preserves user default CLI skills, and excludes blind `Checker` reviews and read-only `check` walkthroughs |
| `--knowledge TARGET [...]` | None | Run / Resume / Check | Mount one or more read-only knowledge packages by bare name, category subpath, or local directory path (`local/knowledge/`, `knowledge/`, or `<user_config_dir>/knowledge/`); expands parent category folders, validates `knowledge/index.md` and `meta-knowledge/index.md` trees, snapshots into `<session>/runtime/knowledge/` (additive on `resume`), and excludes blind `Checker` reviews and read-only `check` walkthroughs |
| `--harness {pi,codex,claude,agy}` | `pi` | Run / Check | Default CLI backend for roles without a per-role assignment (`antigravity` accepted as alias) |
| `--model STR` | Backend default | Run / Resume / Check | Model identifier for the entry role (or read-only walkthrough reviewer on `check`) |
| `--effort {off,minimal,low,medium,high,xhigh,max}` | Backend default | Run / Resume / Check | Reasoning effort level for the entry role (or read-only walkthrough reviewer on `check`) |
| `--max-attempts INT` | `3` | Run / Resume | Maximum retry rounds per required tool call, proposal, review, or completion check (at least `1`) |
| `--elastic-slots` | `False` | Run / Resume | Allow roles to open up to 2x concurrent slots while earlier members await downstream evaluations |
| `--auto-resume-on-quota-reset` | `False` | Run / Resume | Resume automatically from checkpoint after rolling quota resets and unexpected host process kills |

## Logging options

Non-session management subcommands write diagnostic logs to standard error. Workflow hosts (attached or detached) write rotating 64 MB UTF-8 logs keeping 5 files at `<session>/runtime/workflow.log` unless `--log-file` overrides the destination.

| Option | Default | Description |
| --- | --- | --- |
| `--log-level {TRACE,DEBUG,INFO,SUCCESS,WARNING,ERROR,CRITICAL}` | `INFO` | Minimum Python diagnostic log level |
| `--log-file PATH` | None | Override the workflow host log file path, or add a file output sink on management commands |
| `--log-format {text,json}` | `text` | Record format across active diagnostic log outputs |

## Environment variables

| Variable | Effect |
| --- | --- |
| `FORERSI_HOST_TERMINAL` | Desktop terminal handoff policy: `auto` (default: opens Ghostty, Kitty, or WezTerm when the current terminal lacks Kitty graphics), `ghostty`, `kitty`, `wezterm`, `iterm` (macOS), or `current` |
| `FORERSI_CLAUDE_EXECUTABLE` | Explicit executable path when `claude` runs through a custom wrapper outside `PATH` |
| `PI_CODING_AGENT_DIR` | Override Pi profile directory (`~/.pi/agent` by default) |
| `CODEX_HOME` | Override Codex profile directory |
| `CLAUDE_CONFIG_DIR` | Override Claude Code configuration directory |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `CLAUDE_CODE_OAUTH_TOKEN`, `GEMINI_API_KEY`, `GOOGLE_API_KEY` | Headless backend credentials read at launch or `resume`; switching modes in Accounts & Budgets, writing `<session>/runtime/harnesses/<harness>/api_key` (`0600`), or passing updated keys to `forersi resume` refreshes credentials in place without restarting `forersi-terminal` |
| `GEMINI_API_KEYS`, `OPENAI_API_KEYS`, `ANTHROPIC_API_KEYS`, `PI_API_KEYS` | Comma- or whitespace-separated explicit API key pools sharded deterministically per member slot across `agy`, `codex`, `claude`, and `pi` (`PI_API_KEYS` accepts `provider:key` tokens such as `deepseek:sk-...`); verified by a 1-token generation check and configurable live per session in Accounts & Budgets or `<session>/runtime/harnesses/<harness>/api_keys.json` (`0600`) |
| `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY`, `MOONSHOT_API_KEY` | Pi provider keys and live balance endpoints queried in Accounts & Budgets |
| `AGY_ADC_AUTH` | Set `true` to authenticate Antigravity with Google Cloud ADC (`gcloud auth application-default login`) |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS`, `CLAUDE_CODE_DISABLE_1M_CONTEXT`, `CLAUDE_CODE_AUTO_COMPACT_WINDOW`, `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE` | Control Claude Code 1M context upgrades, custom gateway limits, and auto-compaction thresholds |
| `AGY_CLI_AUTO_COMPACT_OVERRIDE` | Explicitly override Antigravity auto-compaction token limit |
| `XDG_CONFIG_HOME`, `XDG_STATE_HOME` | Base configuration and state directories on Linux and macOS (`~/.config` and `~/.local/state` by default) |

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Clean command completion, `--help`, `--version`, or `forersi check` with zero Layer 1 violations and all three pillars `READY` (or `RISK` acknowledged with `--allow-risk`) |
| `1` | Cancelled login, failed `forersi check` verification (a Layer 1 contract or `shared/*.py` syntax violation, any `BLOCKED` pillar, an unverified source line citation, an incomplete three-pillar gate matrix, a check timeout, a reached `--budget` cap, or a backend/model that cannot enforce `--budget`), or runtime workflow error |
| `2` | Invalid CLI syntax, rejected flag combination, missing, invalid, or ambiguous `--skill` or `--knowledge` target, or invalid session target |
| `3` | `forersi check` completed with zero `BLOCKED` pillars while one or more pillars reported `RISK` without `--allow-risk` |
| `128 + signal` | Process terminated by OS signal: `129` (`SIGHUP`), `130` (`SIGINT` / `Ctrl+C`), or `143` (`SIGTERM`) |

## Session directory layout

Each local session stores its deliverables and runtime checkpoints under `<output-dir>/<session>/`:

```text
<output-dir>/<session>/
├── report.md                 # Live summary of metrics, costs, and exploration nodes
├── report_assets/            # Generated SVG and PNG progress charts
├── explorations/             # Node records, frontier_brief.md summary, and lineage.sqlite3 database
├── workspaces/               # Isolated Git checkouts per candidate branch
├── knowledge_base/           # Promoted domain and workflow knowledge articles
├── shared/                   # Experiment runbooks, target profiles, research corpus, and team inbox
├── watchdog/                 # Published Watchdog review reports and published.json index
├── subworkflows/             # Attached sidecars and child subworkflows (rsi-default inner runs live at <output-dir>/<inner-session>/)
└── runtime/                  # Session state, task revisions, backend transcripts, logs, and checkpoints
```

Shared user-level files outside individual sessions live in standard OS directories (`~/.config/forersi/` and `~/.local/state/forersi/` on Linux and macOS; `%APPDATA%\forersi` and `%LOCALAPPDATA%\forersi` on Windows):

| Path | Contents |
| --- | --- |
| `<user_config_dir>/ui-language` | Saved `Work progress` interface language (`en` or `zh`) |
| `<user_config_dir>/pricing.toml` | Custom per-1M-token USD pricing overrides checked before built-in tables |
| `<user_config_dir>/skills/` | Optional user-level private Agent Skills searched by `--skill` |
| `<user_config_dir>/knowledge/` | Optional user-level private knowledge packages searched by `--knowledge` |
| `<user_state_dir>/sessions.sqlite3` | Local index mapping `--session` short names to canonical session directories |
| `<user_state_dir>/account_profiles/` | Directory-isolated account profiles, active account markers, quota state ledgers, and digest-only 1-token API key probe caches |
| `<user_state_dir>/subscription_quota/` | 5-minute cached provider quota snapshots |
| `<user_state_dir>/remote_sessions/` | Local delta mirrors synced during interactive `--ssh` sessions |

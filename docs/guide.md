<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# User Guide

English | [简体中文](guide_zh.md)

Use this guide to choose the right workflow, write practical task files, mount custom or private skills and knowledge, sign in to all four CLI backends, manage detached or elastic runs, and inspect results in `Work progress` and `report.md`.

- First install and starter demo: see [Quick start](../README.md#quick-start)
- Commands, flags, exit codes, and files: see the [CLI Reference](cli.md)
- Built-in workflow map and Python SDK tutorial: see [Custom Workflows](workflows.md)

## Choose a workflow

Pick between the three primary task and evolution workflows based on what you are optimizing and whether you want outer workflow evolution:

| `--workflow` | When to choose it | What it sets up |
| --- | --- | --- |
| `task-default` | Direct single-layer run for software engineering, algorithm competitions, tabular ML, or general research | Dedicated exploration, experiment, blind `Checker`, and `Watchdog` loop spending 100% of budget on the task |
| `task-inference` | Direct single-layer run for LLM or deep-learning serving on a fixed model, accelerator chip, and workload | Stage and Roofline profiling first (`shared/target_profile.md` and `shared/experiment_runbook.md`), persistent compiler cache under `<cache-dir>/workflows/task-inference/`, and auto-mounted `skills/inference/` tools |
| `rsi-default` (default when omitted) | Long unattended run where workflow rules may become a bottleneck, or evolving a reusable `--workflow` folder from `--reference` runs | Launches and supervises an inner `task-default` or `task-inference` session (sharing one combined budget) and updates workflow prompts and hooks live when recurring process bottlenecks appear |

ForeRSI also ships `forersi-maintain` for repository maintenance and standalone `sidecar-checker`, `sidecar-watchdog`, and `sidecar-knowledge` workflows for offline verification, pool repair, and knowledge curation.

Launch `task-inference` directly in a single layer when you want every token focused on your serving cluster:

```bash
forersi --session vllm-opt \
  --workflow task-inference \
  --task tasks/inference/sglang-throughput.md
```

This creates `outputs/vllm-opt/`, profiles the target model and accelerator topology first, and iterates across parallel branches.

Run `rsi-default` against saved sessions to diagnose workflow bottlenecks and produce a standalone workflow directory:

```bash
forersi --session refine-task-flow \
  --workflow rsi-default \
  --reference vllm-opt \
  --task tasks/rsi-default/rsi-inference.md
```

ForeRSI tests candidate workflow edits on real inner runs and saves blind-verified workflow packages under `outputs/refine-task-flow/workspaces/`.

## Write a task

Omit `--task` when you want to describe your goal directly in the Coordinator chat pane. A 3-5 sentence prompt with the default `$80` session budget works out of the box: the Coordinator expands your objective into positive expectations, early `screen` checkpoints, and fairness boundaries in `shared/operator_intent.md`.

For repeatable multi-hour runs, put four concrete facts in a Markdown file and pass `--task my-task.md`:

1. Goal and fairness boundaries: State the baseline and target or stretch metrics alongside non-negotiable invariants and what they protect, such as BF16 precision, context length, read-only holdout labels, or generation quality parity.
2. Evaluation command and metric priority: Provide reproducible commands that write outputs into `$ARTIFACTS_DIR`, separate fast 10-to-30-second screening checks from full promotion runs, and state which metric breaks ties across concurrencies or splits.
3. Hardware and remote cluster access: List local CPU or GPU limits, or specify how local ForeRSI drives a remote cluster. A practical setup runs `forersi` on your local machine while agents sync candidate edits with `rsync` and execute benchmarks over passwordless `ssh` inside a resident container on the remote GPU node (list the SSH host alias, container name, pre-mounted weight and compiler cache paths, and assignable GPU IDs and ports).
4. Team concurrency and budgets: Assign role counts and models (typically 2 to 4 `Explorer` slots, 1 `Experimenter` per independent benchmark queue, 1 cross-family `Checker`, and 1 `Watchdog`), enable `--elastic-slots` when multiple `Explorer` tracks share a single benchmark queue, and keep metric stop conditions separate from time, token, and USD budgets (default `$80`) so raising a budget later never changes the goal.

Local CPU modeling task example:

```markdown
# Minimize RMSE on tabular validation split

## Goal
Reduce 5-fold cross-validation RMSE on data/train.csv using feature
engineering and gradient-boosted trees without touching data/test.csv labels.
Reaching CV RMSE <= 0.120 is a solid baseline win; push toward <= 0.112.

## Constraints
- CPU only, up to 8 threads, under 120 seconds per evaluation run
- Keep data/test.csv read-only so held-out evaluation stays leak-free
- Stop condition: reach CV RMSE <= 0.112 verified on held-out folds
- Global budgets: 2 hours active runtime or $80 estimated API spend
- Harness caps: limit claude to $40, failing over to codex if reached

## Agent team
- Explorer: 1 on claude (claude-opus-4-6, medium), 1 on codex (gpt-5.3-codex, medium)
- Experimenter: 1 on codex (gpt-5.3-codex, medium)
- Checker: 1 on pi (deepseek-chat, medium)
- Watchdog: 1 on codex (gpt-5.4-mini, low)

## Evaluation
Run evaluation with ARTIFACTS_DIR set to the node's artifacts folder:

python eval.py --output-dir "$ARTIFACTS_DIR"
```

<details>
<summary>Remote GPU container task template (local ForeRSI with passwordless SSH and rsync)</summary>

```markdown
# Optimize SGLang TP2 throughput and TPOT on remote GPU node

## Goal
Increase c=16 output throughput (tok/s) and reduce c=1 mean TPOT (ms/token)
for BF16 Qwen3.5-35B-A3B on SGLang at 262144 context length. Promote branches
that improve c=16 throughput without regressing c=1 TPOT or GSM8K accuracy.

## Remote cluster and fairness boundaries
- Run ForeRSI locally and drive remote host `gpu-box` over passwordless SSH
  inside resident container `sglang-dev`
- Sync candidate edits via `rsync -az --delete` before running inside
  `sglang-dev` at `/workspace/candidates/$EXPLORATION_ID/`
- Devices: GPUs 0,1 on port 30000 (1 benchmark queue); read-only weights at
  `/models/Qwen3.5-35B-A3B`, compiler cache at `/cache/forersi-jit`
- Keep BF16 weights, 262144 context window, and sampling parity intact
- Stop condition: c=16 output throughput >= 2200 tok/s with GSM8K parity
- Budgets: 12 hours active runtime or $120 estimated API spend

## Agent team
- Explorer (4 total, elastic slots enabled):
    - 1 general slot on codex (gpt-5.4, high): mount all session skills
    - 1 first-principles slot on claude (claude-opus-4-6, high): mount only
      `profile-stage-bottlenecks` and `replay-layer-in-seconds`
    - 2 specialized slots on codex (gpt-5.4, high) for `kernel-and-attention`
      and `scheduler-and-ipc`, mounting matching subsystem skills
- Experimenter: 1 on codex (gpt-5.4-mini, medium), mounting only
  `cache-compile-and-warm-load`, `hot-reload-live-server`, and `cluster-eval`
- Checker: 1 on claude (claude-opus-4-6, high)
- Watchdog: 1 on codex (gpt-5.4-mini, low)

## Evaluation
Sync candidate checkout, run 15s screen or full c=1/c=16 benchmark inside
`sglang-dev`, and copy JSON results back into local `"$ARTIFACTS_DIR"`:

./scripts/run_remote_eval.sh --host gpu-box --output-dir "$ARTIFACTS_DIR"
```

</details>

Before starting a full run, verify your task file and mounted skills with a sub-second 0-token static check or an interactive read-only walkthrough:

```bash
forersi check --workflow task-inference --task my-task.md --skill ./my-skills --static-only
forersi check --workflow task-inference --task my-task.md --skill ./my-skills
```

## Mount custom and private skills

Pass `--skill` on the command line to copy each leaf `SKILL.md` directory into `<session>/runtime/skills/`, while keeping each CLI backend's default global skills intact. You can also list discoverable skill names from `local/skills/` or `skills/` under your task's team section so the Coordinator snapshots them on startup, and follow-up `--reference` runs and managed inner sessions inherit snapshotted skills automatically. Custom Python workflows can pre-mount skills through `BaseWorkflow.skills`, which is how `task-inference` bundles the built-in inference toolkit.

ForeRSI resolves `--skill` targets in priority order across four common locations (see [Optional Skills](../skills/README.md) for `SKILL.md` frontmatter and the five packaged inference tools):

| Location | Git tracking | Typical use |
| --- | --- | --- |
| Explicit path (`./my-skill` or `/abs/path/to/skills`) | Caller-managed | Mount a local skill directory or expand a parent folder to all leaf `SKILL.md` directories inside it |
| `local/skills/` | Ignored by `.gitignore` | Keep proprietary cluster runbooks, SSH endpoints, and private hardware profilers inside a checkout without committing them |
| `~/.config/forersi/skills/` (`%APPDATA%\forersi\skills` on Windows) | Outside repo | Share personal or team private skills across projects on the same machine |
| `skills/` | Tracked / packaged | Public project skills and ForeRSI's packaged `skills/inference/` acceleration skills |

Mount multiple skills by name (from `local/skills/` or `~/.config/forersi/skills/`) or folder path at launch, or add a new skill onto an existing session during `forersi resume`:

```bash
forersi --session serving-opt \
  --workflow task-inference \
  --task my-task.md \
  --skill cluster-ops \
  --skill ./team-kernel-playbooks \
  --elastic-slots \
  --detach
```

```bash
forersi resume --session serving-opt --skill ./new-trace-skill --detach
```

### Differentiate skills across roles and Explorer groups

Once skills are snapshotted into `<session>/runtime/skills/`, the Coordinator translates the team instructions in `my-task.md` into per-slot skill allocations (`Checker` blind reviews and `forersi check` walkthroughs never mount optional task skills):

- Unfiltered slots mount every session skill: Leaving a role or `Explorer` group without an explicit skill filter mounts all snapshotted session skills onto those slots.
- Filtered slots mount only listed skills: Naming specific skill slugs on a role or `Explorer` group restricts those slots to only that subset. When private heuristic presets are mounted alongside neutral profiling or execution tools, assign a first-principles `Explorer` group only the neutral tools rather than leaving its skill list empty (an empty filter mounts all session skills, whereas an explicit neutral list keeps private presets off that track).

Describe per-group focus areas and skill assignments plainly under `## Agent team` in `my-task.md`:

```markdown
## Agent team
- Explorer (4 slots):
    - 1 full-toolkit slot: mount all session skills
    - 1 first-principles slot: mount only `profile-stage-bottlenecks` and
      `replay-layer-in-seconds` (omit private preset skills)
    - 1 `attention-kernels` slot: mount `replay-layer-in-seconds` and
      `priv-kernel-diag`
    - 1 `scheduler-batching` slot: mount `profile-stage-bottlenecks` and
      `priv-sched-trace`
- Experimenter (1 slot): mount only `cache-compile-and-warm-load`,
  `hot-reload-live-server`, and `priv-cluster-runner`
- Checker (1 slot, cross-family model) and Watchdog (1 slot)
```

## Mount custom and private knowledge

Pass `--knowledge` on the command line to snapshot read-only knowledge packages into `<session>/runtime/knowledge/`, keeping curated domain and methodology references separate from the session's writable `<output-dir>/<session>/knowledge_base/` output folder. The Coordinator also discovers unmounted packages under `local/knowledge/` and `knowledge/` so your task file can request them dynamically, and `--reference` continuations inherit snapshotted packages automatically. Built-in workflows pre-mount their matching packages through `BaseWorkflow.knowledge_bases` (`task-default` mounts `task-default`, and `task-inference` mounts `task-inference` and `task-default`).

ForeRSI searches five locations in priority order when resolving `--knowledge` targets (see [Knowledge Packages](../knowledge/README.md) for the two-branch `knowledge/index.md` and `meta-knowledge/index.md` article structure):

| Location | Git tracking | Typical use |
| --- | --- | --- |
| Explicit path (`./my-kb` or `/abs/path/to/kbs`) | Caller-managed | Mount a local knowledge package or expand a parent category folder to all leaf packages inside it |
| `local/knowledge/` | Ignored by `.gitignore` | Store proprietary hardware bounds, internal architecture notes, and private lessons without committing them (overrides same-named public packages) |
| `knowledge/` (project checkout) | Caller-managed | Share team knowledge packages inside your own project repository |
| `~/.config/forersi/knowledge/` (`%APPDATA%\forersi\knowledge` on Windows) | Outside repo | Reuse personal or team private knowledge packages across projects on one machine |
| Packaged `knowledge/` | Bundled with ForeRSI | Built-in `task-default`, `task-inference`, `rsi-default`, and `forersi-maintain` packages |

Mount extra knowledge packages at launch or append new ones onto a saved session during `forersi resume`:

```bash
forersi --session serving-opt \
  --workflow task-inference \
  --task my-task.md \
  --knowledge sm90-serving \
  --knowledge ./project-kb \
  --detach
```

```bash
forersi resume --session serving-opt --knowledge ./new-comm-kb --detach
```

### Differentiate knowledge across Explorer groups

Just like skills, the Coordinator can shard mounted knowledge packages across working seats (`Checker` blind reviews and `forersi check` walkthroughs stay unmounted):

- Unfiltered seats see every session package: Leaving a role or `Explorer` group without a knowledge filter exposes all session-mounted knowledge indexes alongside `<session>/knowledge_base/`.
- Filtered seats focus on assigned packages: Listing specific package names on an `Explorer` group restricts its Turn-1 briefing and step-prompt built-in knowledge views to only those assigned packages plus `<session>/knowledge_base/`, preventing unrelated large catalogs from crowding that seat's context and carrying the assignment forward across `-2` and `-3` context rotations.

State per-group knowledge assignments alongside skills under `## Agent team`:

```markdown
## Agent team
- Explorer (3 slots):
    - 1 first-principles slot: mount only `task-default` knowledge package
    - 1 kernel slot: mount `task-inference` and `sm90-serving` knowledge packages
    - 1 full-context synthesis slot: mount all session knowledge packages
```

## Configure agent backends

ForeRSI runs Pi, OpenAI Codex, Claude Code, and Google Antigravity natively. Every role defaults to the backend selected by `--harness` unless assigned separately in the task specification.

### Sign in and run headless

Launch `forersi` interactively once to follow guided terminal sign-in for any unauthenticated backend, or export API credentials ahead of time on headless servers:

| `--harness` | Interactive sign-in | Headless API or token variables | Profile directory override |
| --- | --- | --- | --- |
| `pi` | Built-in provider selector (subscription OAuth such as Google AI Ultra or ChatGPT Codex, plus API keys) | `PI_API_KEYS` (`provider:key` pool), or single-provider `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY`, `MOONSHOT_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `XAI_API_KEY`, `MISTRAL_API_KEY`, `GROQ_API_KEY` | `PI_CODING_AGENT_DIR` |
| `codex` | Browser login, device code, or API key | `OPENAI_API_KEY`, `OPENAI_API_KEYS`, or `codex login --with-api-key` | `CODEX_HOME` |
| `claude` | Claude subscription or Console OAuth | `ANTHROPIC_API_KEY`, `ANTHROPIC_API_KEYS`, or `CLAUDE_CODE_OAUTH_TOKEN` | `CLAUDE_CONFIG_DIR` |
| `agy` | Antigravity sign-in (`agy login`) or Gemini API key | `GEMINI_API_KEY`, `GEMINI_API_KEYS`, or `AGY_ADC_AUTH=true` with `gcloud` ADC | Isolated account profiles (file-backed OAuth) |

When a model name exists on both a Pi subscription plan and an API-key catalog, prefix it with the provider ID, such as `google-ai-ultra/gemini-4-carbon` or `openai-codex/gpt-5.4`. Passing `provider/model` on `pi` routes pre-launch authentication directly to that subscription provider without ambiguity.

Launch a mixed-backend session with Codex as the entry default and per-role Claude or Pi assignments inside the task file:

```bash
forersi --session mixed-team \
  --harness codex \
  --task path/to/task.md
```

When your `claude` CLI sits behind a custom wrapper script outside `PATH`, point ForeRSI to the executable explicitly:

```bash
export FORERSI_CLAUDE_EXECUTABLE="$HOME/.local/bin/claude-work"
forersi --session work --harness claude
```

### Context compaction and custom pricing

Team members begin auto-compacting earlier conversation history at 512,000 tokens by default (or near the model's physical ceiling on smaller-context models). You can adjust the compaction token threshold in your task description or by messaging the Coordinator.

If your session uses self-hosted or unlisted models alongside a USD cost budget, add per-1M-token USD rates in `~/.config/forersi/pricing.toml`:

```toml
[models."deepseek/deepseek-reasoner"]
input = 0.55
cache_read = 0.07
output = 2.19
```

<details>
<summary>Backend context windows, compaction variables, and web-access defaults</summary>

| Backend | Default window and compaction | Overrides and web access |
| --- | --- | --- |
| `codex` | Unlocks the model catalog ceiling when `config.toml` leaves `model_context_window` unset, and sets `model_auto_compact_token_limit` to the task threshold (bounded by the model's effective window) | Override via `model_context_window` or `model_auto_compact_token_limit` in `config.toml`; enables `web_search = "live"` when search settings are unset and permitted, and `sandbox_workspace_write.network_access = true` enables direct sandbox networking |
| `claude` | Enables `[1m]` automatically on Opus 4.6 and Sonnet 4.6 / 4.5 when credentials support 1M context, and sets `--autocompact` so Claude Code's native threshold fires at the task token target (or near capacity on 200K models) | Set `CLAUDE_CODE_DISABLE_1M_CONTEXT=1` to opt out; override limits via `CLAUDE_CODE_AUTO_COMPACT_WINDOW`, `CLAUDE_CODE_MAX_CONTEXT_TOKENS`, or `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE`; allows read-only web search subject to local permission rules |
| `pi` | Sets the session model window to `min(capacity, target + reserveTokens)` so Pi's native `contextWindow - reserveTokens` compaction fires at the task token target (or near physical capacity on smaller models) | Set custom windows in `$PI_CODING_AGENT_DIR/models.json` under `modelOverrides.<id>.contextWindow`, or customize `compaction.reserveTokens` in `settings.json` |
| `agy` | Writes per-member runtime settings under `<session>/runtime/harnesses/agy/` and sets the auto-compaction trigger to the task token target (clamped near capacity on smaller models) | Export `AGY_CLI_AUTO_COMPACT_OVERRIDE` to override the compaction token limit explicitly |

</details>

## Monitor quota, pause, resume, and migrate

ForeRSI tracks session spend separately from provider account balances so you can pause anytime, rotate across accounts on quota limits, run detached in the background, or move a session directory across machines.

### Manage multiple accounts and check quota

In a running or resumable local session, focus `Work progress` and press `b` or `a` to open the Accounts & Budgets panel (completed root sessions and `--ssh` mirrors skip local balance queries):

- Directory-isolated profiles: Clicking add-account under Antigravity, Codex, Claude Code, or Pi runs native CLI login inside an isolated profile directory without overwriting host-wide credentials. Antigravity profiles store file-backed CLI OAuth tokens separately from the Desktop `Antigravity.app` Keychain while sharing SSH config, global skills, and conversation history, so you can keep one account signed in on Desktop while ForeRSI runs or rotates across other saved CLI accounts. Profiles activate once login finishes, and running agents switch between turns while keeping their conversation history.
- Subscription windows and API balances: Displays rolling remaining percentages and reset timestamps for Codex, Claude Code, and Antigravity, plus live API balances for Pi when standard DeepSeek, OpenRouter, or Moonshot keys are active.
- Cached queries: Readings cache locally for 5 minutes with zero background polling while closed; click the refresh button inside the panel to re-query immediately.

Every backend row in Accounts & Budgets also includes an `[API Key]` toggle for session-scoped pay-as-you-go key pools (`<session>/runtime/harnesses/<agy|codex|claude|pi>/api_keys.json`, permissions `0600`):

- Explicit authorization only: ForeRSI never falls back automatically from an exhausted OAuth subscription to a paid API key pool. Paid keys take effect only when you enter and apply them for that session (or pass `GEMINI_API_KEYS`, `OPENAI_API_KEYS`, `ANTHROPIC_API_KEYS`, or `PI_API_KEYS` on the command line), and clicking `[Use OAuth]` or `[Use Account]` switches the session back to local subscription or profile credentials on the next turn.
- Deterministic slot pinning: When you supply multiple comma- or space-separated keys (on `pi`, prefix keys with the provider name when needed, such as `deepseek:sk-...`), each member slot binds deterministically to one key across turns. That keeps per-member prompt caches warm while multiplying per-key request and spend-rate ceilings.
- 1-token generation check and cap quarantine: Applying keys or starting a session runs a concurrent 1-token generation check against each key rather than a quota-exempt model list check. Keys rejected with `401` (invalid key) or `403` (billing or permission denied) block the update with per-key diagnostics, while keys hitting a `429` monthly spending cap alongside healthy keys are quarantined into `disabled_keys` automatically so active slots use only verified keys.

### Run detached, reattach, and use elastic slots

Start an unattended run in the background with `--detach`, and add `--elastic-slots` whenever multiple `Explorer` tracks share a single `Experimenter` rig or remote container:

```bash
forersi --session nightly-run \
  --workflow task-inference \
  --task path/to/task.md \
  --skill ./my-skills \
  --elastic-slots \
  --detach
```

ForeRSI prints the session name and output directory and returns to your shell immediately. Check status or reconnect to the live TUI anytime (there is no `forersi attach` subcommand; `forersi --session` reconnects directly when running, or opens `Work progress` in standby when paused or finished):

```bash
forersi list
forersi --session nightly-run
```

Inside an attached workspace, press `Ctrl+B` then `q` (or click `[detach]` in the bottom-left footer) to close the viewer while keeping the workflow running in the background. Pressing `Ctrl+C` twice inside a running session stops all agents and saves checkpoints (matching `forersi stop --session nightly-run` from your shell); pressing `Ctrl+C` once exits a paused, standby, or finished view.

Without `--elastic-slots`, an `Explorer` branch waiting in the `Experimenter` benchmark queue occupies its slot until measurement finishes. Enabling `--elastic-slots` at launch or on `forersi resume` (or asking the Coordinator in chat to turn it on) lets roles open up to 2x concurrent slots while earlier branches wait passively on queued or running downstream work, preventing a single hardware queue from stalling new code exploration.

### Pause, extend budgets, and resume

While attached to a workspace, the left sidebar footer provides session lifecycle controls, and the top alert bar surfaces one-click actions whenever a budget cap, quota limit, or expired login pauses execution:

| Control or alert button | Action |
| --- | --- |
| `[|| Pause]` / `[▶ Resume]` | Pause new agent turns at a clean checkpoint while keeping healthy background experiments alive for seamless pickup on resume |
| `[■ Terminate]` | Stop all active and background experiment processes, finalize the session, and write the closing report |
| `[detach]` | Close the terminal viewer while keeping the workflow running in the background |
| `[+2h & Resume]`, `[+$80 & Resume]`, `[+500M & Resume]` | Extend a reached runtime, USD, or token budget cap and resume in one click |
| `[Sign in / Switch]` | Re-authenticate or switch to another saved account when sign-in expires or hits a cap |
| `[○ Auto-resume]` | Wait for a provider-reported quota reset timestamp and resume automatically (matches `--auto-resume-on-quota-reset`) |

Pausing a session via `[|| Pause]` (or when a budget or API quota limit pauses execution) halts new LLM turns without running `cleanup_command` against healthy background benchmarks; on resume, `Experimenter` inspects the live PIDs and `artifacts/` outputs directly so long multi-GPU runs are never wasted. Running `forersi stop`, `forersi delete`, double `Ctrl+C`, or `[■ Terminate]` terminates local and remote experiment processes immediately so shared accelerators never leak.

When a session pauses after reaching its active runtime, USD (default `$80`), or token budget cap, reopen `forersi --session nightly-run` and click one of the `+Resume` buttons in the top bar (or press `b` to set custom limits in Accounts & Budgets and resume); alternatively, run `forersi resume --session nightly-run` and ask the Coordinator in chat to raise the budget (note that CLI `--budget` applies only to `forersi check`).

When Antigravity, Codex, Claude Code, or Pi hits a quota allowance or an expired OAuth grant on a saved profile, ForeRSI rotates to the next healthy saved account on that backend before shifting slots to fallback models. If no healthy backup account or fallback model remains, the session pauses in place while keeping each member's original name, conversation history, and active leases intact so resuming after an account switch or quota reset continues directly in the same member slots. Auto-resume defaults to off; when enabled via `--auto-resume-on-quota-reset` or the panel toggle, ForeRSI also recovers active members automatically after unexpected host process kills, while respecting manual pauses and `forersi stop`.

When launched interactively on a desktop terminal without inline Kitty PNG support, ForeRSI hands off automatically to Ghostty, Kitty, or WezTerm if installed (WezTerm on Windows) for smooth mouse support and inline charts. Export `FORERSI_HOST_TERMINAL=current` to stay in your current terminal.

### Continue or migrate sessions

Carry prior work into a fresh session with `--reference`, or copy an entire session directory to another host and resume there.

Start a follow-up run referencing one or more prior sessions:

```bash
forersi --session sglang-round2 \
  --reference sglang-round1 outputs/other-run \
  --task tasks/inference/sglang-throughput.md
```

ForeRSI mounts every `--reference` target read-only so prior sessions are never altered:

- Task workflow continuation: When constraints and evaluation rules match, the new team can seed `#0` directly from a verified frontier node in a compatible reference run, or import complementary prior branches as read-only snapshots to open clean child branches on top while reusing `shared/` notes and `knowledge_base/` articles across multiple references.
- Workflow evolution and sidecars: `rsi-default` and `sidecar-*` inspect the referenced exploration graph, workspace diffs, and raw transcripts directly to diagnose workflow bottlenecks, blind-check nodes, or curate knowledge.

To move a session onto a larger machine, copy `<output-dir>/<session>/` and resume by directory path:

```bash
forersi resume --session /data/runs/sglang-round1
```

If runbooks inside the copied folder still point to paths from the previous host, send one note to the Coordinator in chat so the team updates local paths and continues.

## Steer a running team

You do not need to wait for a round to finish before changing course. Message the Coordinator in plain language anytime:

- Shift exploration priorities: Ask the Coordinator to retire low-yield branches, queue new technical leads (available Explorers pick them up in order as slots free up), or toggle elastic concurrency slots.
- Update budgets and roles live: Press `b` in `Work progress` to change time, token, USD, or per-backend limits, role concurrency, assigned models, or quota auto-resume without restarting active agents (or ask the Coordinator in chat).
- Built-in oversight and on-demand sidecars: Watchdog sleeps at zero idle tokens during healthy runs and wakes on physical progress anomalies to inspect raw diffs and exit codes, steer healthy slots with new facts, reset drifted turns with clean Turn-1 briefings, and repair invalid pool records, while breakthrough knowledge notes are co-verified by Checker during promotion. You can also run `sidecar-watchdog` externally with `--reference`, or run `sidecar-knowledge` standalone to curate findings offline.

<details>
<summary>Run manual external experiments or clear unconfirmed cleanup</summary>

When benchmarks must run manually on an external cluster, ask the Coordinator to set Experimenter quota to 0 after in-flight runs finish. Once a candidate enters the experiment queue, check `<output-dir>/<session>/explorations/<id>-<name>/record.md` for its workspace path and benchmark request. After running the benchmark and stopping all test processes, write structured results to `experiment_report.json` (plus optional notes in `experiment_report.md`, up to 1 MiB) in that node folder, then tell the Coordinator in chat to record the report.

Use these `status` values for each entry in `experiment_report.json`:

| `status` value | When to use it |
| --- | --- |
| `"valid"` | Full baseline-equivalent evaluation completed with zero errors |
| `"reference"` | Reduced-sample or single-component fast screening measurement |
| `"failed"` | Crashed, timed-out, or truncated run (set `value` to `null`) |
| Empty list `[]` | Qualitative build or correctness check with no numeric metrics (`"measurements": []`) |

If an interrupted benchmark reports `resources_released: false`, ForeRSI holds the hardware lease and marks the node as waiting for cleanup confirmation so queued runs do not collide with stray processes. Once you verify on the host that processes, GPUs, and ports are free, tell the Coordinator in chat to confirm cleanup and release the queue without re-running valid measurements.

Sample `experiment_report.json` recording launch mode, startup-load versus active-evaluation seconds, on-disk diagnostic files, and the executed benchmark commands:

```json
{
  "exploration_id": "1",
  "experiment_summary": "C16 throughput +14.2% vs #0",
  "resources_released": true,
  "execution_mode": "hot_reload",
  "startup_load_seconds": 3.2,
  "active_eval_seconds": 28.5,
  "profile_paths": ["artifacts/iter-1/trace_summary.json"],
  "experiment_commands": ["python shared/run_bench.py --concurrency 16"],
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

</details>

## Inspect Work progress and report.md

Attach to any active or saved session to explore the live `Work progress` canvas in your terminal, or read the generated Markdown report directly on disk.

### Work progress workspace

The left sidebar lists every agent pane, lifecycle controls, the Accounts & Budgets button, and active or saved inner sessions, while the top-right masthead badge displays cumulative spend alongside active runtime and any configured USD, token, or time budget caps. Both the sidebar and `Work progress` Agent team cards distinguish `running` (executing an LLM turn), `waiting` (0-token event wait on an in-flight background experiment, queued evaluation, blind `Checker` review, or live inner session), and `sleeping` (truly idle with no pending downstream work). Exploration cards list up to three metrics in aligned columns (ordered by `#0`'s condition sequence), each led by its net change against the strongest measured parent (or `#0`), and color every measured row by meaning alone, even on unadopted cards: full `"valid"` evaluations read green when they rise, rose when they drop, and sky when flat, while fast-screen `"reference"` rows stay amber with a rose change on a drop. When a row compares against a parent other than `#0`, a right-hand column adds its semantically colored cumulative change against `#0` (for example `+1.03% #47  +20.8% #0`), and narrow cards fold that column first. A node's `Proposal` page shows its expected targets in the same aligned table as `Experiments`, comparing each target against its parents (strongest first) and `#0`; with several conditions, each condition name gets its own heading line and the numbers stay aligned across conditions, so long condition names never squeeze values into ellipses. Click any sidebar entry to switch panes; selecting a dormant or background member opens a foldable conversation history from Turn 1 with single-line speaker attribution, and selecting the Coordinator of a live child session or `--ssh` remote session connects directly to its native interactive CLI.

Keyboard shortcuts when `Work progress` is focused:

| Key | Action |
| --- | --- |
| `1` / `2` / `3` | Switch the upper canvas between Exploration graph, Agent team, and Progress charts (always visible on Kitty-capable terminals) |
| `-`, `0`, `+` or `=` | Zoom out, reset to 100%, or zoom in on the graph (or click the divider zoom buttons) |
| `h` / `l` or `[` / `]` | Pan horizontally across the graph; hold Shift (`H` / `L`) for larger steps |
| `o` / `c` / `m` / `k` | Switch the lower detail pane between Overview, Cost & usage, Message space, and Task knowledge (selecting a card adds Proposal, Experiments, or Watchdog report tabs) |
| `b` or `a` | Open the Accounts & Budgets modal |
| `r` or `R` | Resume a paused or interrupted session from its latest checkpoint, or confirm an in-place conversation refresh when a live idle Coordinator reaches the compaction rotation threshold |
| `Esc` or `Backspace` | Return from an inner session view to its parent session |
| `Ctrl+B` then `q` | Detach back to your shell while keeping active agents running |

Inside Progress charts, the default active-runtime view pairs the score curve (with an aligned upper-right key-metric summary rail on widescreen viewports) with time-aligned member activity lanes underneath (one lane per seat, so a rotated `watchdog-1-2` continues on the `watchdog-1` lane), showing which member worked on each node, benchmark compute windows, configured roles that stayed idle, Watchdog checks and interventions, offline pause boundaries, and outer-plus-inner lanes on two-layer workflow runs. You can also switch the X-axis across evaluation step, USD cost, LLM calls, total tokens, or experiment compute time, and click the PNG button to open a high-resolution chart in your OS viewer. On terminals without Kitty graphics (such as macOS Terminal.app or iTerm2), click any metric name in the Overview benchmark table to open its PNG chart directly. The table keeps `#0` first and lays nodes out as columns while they fit the pane, then stacks `#0, #1, #2...` as rows with one column per metric once many nodes are measured, reflowing whenever you resize the terminal.

### Live report.md and charts

ForeRSI refreshes `<output-dir>/<session>/report.md` and `report_assets/` automatically whenever nodes record measurements or branches settle:

- Overview and metric progress: Summarizes the task goal, latest Watchdog report link, and baseline versus strongest verified score per condition.
- Efficiency and cost: Breaks down active runtime, experiment compute time, hot-reload and warm-reuse launch counts versus cold starts, startup-load versus active-evaluation seconds, deduplicated token usage across branch forks, call counts, and estimated USD spend by role, model, and node.
- Explorations, knowledge, and measurements: Lists baseline, active, leading, mature, and recent nodes (full unpruned history lives in `explorations/lineage.sqlite3`), promoted knowledge articles, condition-grouped benchmark tables, and any pending resource cleanup notices.
- Milestone and trajectory charts: Renders adopted milestone progression alongside the full search trajectory in animated SVG and high-DPI PNG formats, pairing active-runtime curves with synchronized per-member activity and spend lanes underneath and providing collapsible alternate views across active runtime and evaluation steps.

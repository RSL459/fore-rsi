<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/forersi-dark.png">
    <img src="docs/assets/forersi-light.png" alt="ForeRSI" width="420">
  </picture>
</h1>

<p align="center">The best user of AI is AI itself.<br>A Recursive Self-Improvement (RSI) framework for Agent Teams.</p>

<p align="center">English | <a href="README_zh.md">简体中文</a> | <a href="https://shiweijiezero.github.io/fore-rsi/">Website</a> | <a href="https://shiweijiezero.github.io/fore-rsi/docs/">Documentation</a> | <a href="https://discord.gg/kqXHuqgfhU">Discord</a> | <a href="https://github.com/shiweijiezero/fore-rsi/discussions">Discussions</a> | <a href="#community-and-contributing">WeChat Group</a></p>

ForeRSI is a command-line tool and built-in terminal workspace that coordinates your local Claude Code, Codex, Antigravity, and Pi installations as one team. Agents work in isolated Git worktrees to research primary sources, edit code, and run real benchmarks, advancing only after an independent blind reviewer confirms the measured gains. It is built for unattended multi-hour or multi-day algorithm competitions, LLM serving optimization, and large-scale engineering refactors.

<p align="center">
  <img src="docs/assets/forersi-demo.svg" alt="ForeRSI terminal workspace showing task launch, exploration graph, agent team collaboration, and task knowledge" width="840">
</p>

## Quick start

Follow the steps below to install ForeRSI, try the starter task, launch your own task and skills, and control running workspaces.

### Install

Install ForeRSI with [uv](https://docs.astral.sh/uv/) to prepare an isolated Python 3.13 environment and register `forersi` on your PATH (with aliases fore-rsi and frsi):

```bash
uv tool install --python 3.13 forersi
```

<details>
<summary>Install with pip</summary>

In Python 3.13 or later, install from PyPI:

```bash
pip install forersi
```

</details>

<details>
<summary>Editable install from source</summary>

Building from source compiles the built-in Rust terminal and requires [Rustup](https://rustup.rs/) alongside your platform's C/C++ build tools. From the repository root, install in editable mode with `uv`:

```bash
uv tool install --python 3.13 -e .
```

Python edits under `src/forersi/` take effect immediately. If you prefer `pip`, create a virtual environment outside macOS-protected folders such as Desktop so the background terminal server can start:

```bash
python3.13 -m venv "$HOME/.venvs/forersi"
source "$HOME/.venvs/forersi/bin/activate"
pip install -e .
```

Keep that virtual environment activated when running `forersi`.

</details>

<details>
<summary>Update or uninstall</summary>

Before updating or uninstalling, [stop any running sessions](#inspect-progress-and-control-sessions). Uninstalling keeps your saved session outputs.

Update a release installed with `uv` or `pip`:

```bash
uv tool upgrade forersi
```

```bash
pip install --upgrade forersi
```

Uninstall ForeRSI cleanly:

```bash
uv tool uninstall forersi
```

```bash
pip uninstall forersi
```

After changing dependencies, `setup.py`, or Rust terminal code in a source checkout, reinstall in editable mode from the repository root:

```bash
uv tool install --python 3.13 --reinstall -e .
```

</details>

<details>
<summary>Use an HTTP proxy</summary>

If your network uses a proxy to download agent CLIs or reach model APIs, export these variables before installing or starting a session and replace the address with your proxy endpoint:

```bash
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export NO_PROXY=localhost,127.0.0.1,::1
```

</details>

### Launch your first session

Run the bundled CPU-only [House Prices Regression](tasks/kaggle/house-prices-cpu.md) starter task from any directory with no GPU, repository clone, or manual dataset download:

```bash
forersi --session house-prices --task house-prices-cpu
```

ForeRSI installs the selected agent CLI if missing, walks you through sign-in in the terminal when needed, and opens the agent panes alongside the live `Work progress` view. Pass `--harness` and `--model` to run on Claude Code, Codex, or Antigravity instead of the default `pi` backend:

```bash
forersi --session house-prices --task house-prices-cpu --harness codex --model gpt-5.4
```

To work directly on your own repository without writing a task file first, change into that folder and omit `--task` to enter your goal and evaluation command in the Coordinator chat pane:

```bash
forersi --session my-task --harness claude
```

### Run your own task and skills

To run an unattended engineering or cluster optimization job with your own task specification and private diagnostic skills:

```bash
forersi --session my-serving \
  --workflow task-inference \
  --task my-task.md \
  --skill ./my-skills \
  --harness codex \
  --elastic-slots \
  --detach
```

Four choices shape how your run executes:

- Choose a workflow: Pass `--workflow task-default` for direct single-layer coding, competition, or ML tasks, or `--workflow task-inference` for single-layer LLM serving optimization (with built-in inference skills auto-mounted). Omit `--workflow` to run two-layer `rsi-default`, where an outer supervisor evolves workflow prompts and hooks live when recurring process bottlenecks appear.
- Write `my-task.md`: State the target metric and fairness rules, the evaluation command writing outputs to `$ARTIFACTS_DIR`, local GPU limits or remote SSH plus `rsync` container access, and role concurrency with runtime or USD budgets (see [Write a task](docs/guide.md#write-a-task) and [Example Tasks](tasks/README.md)).
- Mount skills and knowledge bases: Mentioning a skill or knowledge package inside `my-task.md` alone does not load an external path. Pass `--skill` or `--knowledge-base` with a folder path or a name stored under Git-ignored `local/skills/` and `local/knowledge_bases/` (or your user config directory) so ForeRSI snapshots them into `runtime/skills/` and `runtime/knowledge_bases/`. Once mounted, you can assign focused subsets per role or `Explorer` group in your task file (see [Mount custom and private skills](docs/guide.md#mount-custom-and-private-skills) and [Mount custom and private knowledge bases](docs/guide.md#mount-custom-and-private-knowledge-bases)).
- Enable `--elastic-slots` on shared queues: When multiple `Explorer` directions share one bottleneck `Experimenter` rig or remote container, `--elastic-slots` opens up to 2x role slots so new branches keep coding while earlier branches wait for benchmarks.

### Inspect progress and control sessions

Inside a running workspace, click the detach button in the bottom-left footer or press `Ctrl+B` then `q` to return to your shell while agents keep running in the background. Press `Ctrl+C` twice inside a running session to stop all active agents and save checkpoints; press `Ctrl+C` once to exit a paused or finished view.

Check active and saved sessions from your shell:

```bash
forersi list
```

The command prints one row per session across four status columns:

```text
SESSION       WORKFLOW     WORKFLOW_STATE  TERMINAL_SERVER
house-prices  rsi-default  running         running
```

Reconnect to a detached, running, or saved session anytime (there is no `forersi attach` subcommand; `forersi --session` attaches live when running, or opens `Work progress` when paused or finished):

```bash
forersi --session house-prices
```

Reopening a session focuses `Work progress` in the terminal while updating `outputs/house-prices/report.md` on disk.

Stop a running session from your shell while keeping its checkpoints and logs:

```bash
forersi stop --session house-prices
```

Resume a stopped or paused session from saved checkpoints (add `--detach` to resume in the background):

```bash
forersi resume --session house-prices
```

When a runtime, USD (default `$80`), or token budget cap pauses a session, reopen `forersi --session house-prices` and click `[+2h & Resume]` or `[+$80 & Resume]` in the top alert bar (or press `b` to edit budgets), or raise the cap in chat after `forersi resume`. To start a fresh round that inherits a prior session's verified frontier and knowledge read-only, pass `--reference house-prices`.

Delete a session's outputs and agent logs while preserving your cross-session cache:

```bash
forersi delete --session house-prices
```

Before launching a long run, run `forersi check` to verify workflow state graphs, tool schemas, and rendered prompts with a sub-second 0-token static check or an interactive read-only walkthrough (see [CLI Reference](docs/cli.md) for headless `--timeout` and `--budget` flags):

```bash
forersi check --task house-prices-cpu --static-only
forersi check --workflow task-default --task house-prices-cpu
```

## How ForeRSI works

<p align="center">
  <img src="docs/assets/improvement-loop.png" alt="At the task layer, an Agent Team explores approaches, executes work, and runs experiments under Watchdog oversight; at the workflow layer, candidate workflows are drafted and validated on real tasks for reuse; at the infrastructure layer, humans and agents extend core modules and complete re-engineering and human confirmation." width="720">
</p>

ForeRSI separates improvement across three connected layers and measures every advance across effectiveness (verified gains on target metrics), efficiency (end-to-end turnaround from idea to merged code), and cost (token spend and hardware compute matched to real progress):

- Task layer: Agent teams branch out on a codebase or research problem, run real evaluations, and keep changes verified by independent blind review.
- Workflow layer: A supervisor team inspects raw task trajectories and updates workflow code and prompts directly on live inner runs when the process itself causes recurring bottlenecks.
- Infrastructure layer: Engineers and the maintenance workflow fold reusable capabilities back into ForeRSI's core runtimes, built-in terminal, and documentation inside isolated Git worktrees.

### Task execution loop and roles

Inside each task session, the team cycles through three stages:

1. Explore: Compare `#0`, permissible strong open-source implementations, and target expectations, read complete upstream code and papers, and propose one focused change (reproducing stronger external implementations before inventing from scratch).
2. Execute: Implement the change in an isolated workspace, test its capability headroom and intermediate observables with a fast local probe beyond basic smoke checks, and define full benchmark conditions.
3. Experiment: Train and run full evaluations on shared hardware slots to the expected target level, dissect raw output behavior and loss breakdowns across stages or sample buckets, and promote only after blind review.

Five built-in roles divide that work:

| Role | Scope | Responsibility |
| --- | --- | --- |
| Coordinator | Session entry | Parses goals and constraints, updates team size and budgets live, and relays user directions |
| Explorer | Exploration pool | Studies external primary sources, implements one hypothesis per branch, and concludes branches from measurements |
| Checker | Blind verification | Independently checks baselines, code edits, evaluation parity, and stop conditions in a fresh context |
| Experimenter | Experiment pool | Manages shared hardware slots, runs benchmarks, and confirms processes and devices are released |
| Watchdog | Session oversight | Wakes on physical progress anomalies to check raw diffs and exit codes, steer healthy slots, reset drifted turns with clean handoff briefings, and repair invalid pool records |

### Built-in workflows and sidecars

Every built-in workflow shares the same scheduler, pane manager, and exploration graph store:

| `--workflow` | Layer | When to use it |
| --- | --- | --- |
| `rsi-default` | Workflow layer | Default entry workflow that launches and supervises an inner task session while evolving workflow code and prompts live |
| `task-default` | Task layer | Direct single-layer workflow for software engineering, tabular ML, competitions, and research tasks |
| `task-inference` | Task layer | Direct single-layer workflow for LLM serving optimization across kernels, scheduling, KV cache, and multi-GPU concurrency |
| `forersi-maintain` | Infrastructure layer | Repository maintenance workflow for evolving ForeRSI runtimes, terminal, built-in workflows, and docs in Git worktrees |
| `sidecar-checker` | Reusable sidecar | Fresh-context cross-family blind verification (attached automatically or run standalone with `--reference`) |
| `sidecar-watchdog` | Reusable sidecar | Anomaly-triggered oversight and pool repair for live or saved sessions (attached or standalone with `--reference`) |
| `sidecar-knowledge` | Reusable sidecar | Curates papers, upstream repositories, and prior session findings into deduplicated knowledge articles |
| Local directory or Python target | Custom workflow | Custom Python workflow package, script file, or `module:ClassName` built on top-level `forersi` exports |

See [Custom Workflows](docs/workflows.md) for the built-in workflow package map and the complete custom workflow tutorial.

## Documentation

Browse the [Documentation Index](docs/README.md) or jump straight to a guide:

| Guide | Contents |
| --- | --- |
| [User Guide](docs/guide.md) | Choosing workflows, writing task files, mounting custom skills and knowledge bases, configuring backends, and managing detached or elastic sessions |
| [CLI Reference](docs/cli.md) | Command syntax, `list` states, startup and logging options, exit codes, and session directory layout |
| [Custom Workflows](docs/workflows.md) | Built-in workflow package map and tutorial for writing, checking, running, and packaging custom Python workflows |
| [Example Tasks](tasks/README.md) | Runnable tasks for CPU House Prices, GPU SGLang inference, and RSI workflow evolution |
| [Optional Skills](skills/README.md) | Public `skills/` and private `local/skills/` layout for mounting Agent Skills via `--skill` |
| [Knowledge Bases](knowledge_bases/README.md) | Public `knowledge_bases/` and private `local/knowledge_bases/` layout for mounting read-only knowledge packages via `--knowledge-base` |
| [Contributing](CONTRIBUTING.md) | Source build prerequisites, verification checks, packaging, and pull request workflow |

## Community and contributing

- Discord: Join the [ForeRSI Discord](https://discord.gg/kqXHuqgfhU) to chat with maintainers and users.
- Discussions: Ask questions, propose workflow designs, or share results in [GitHub Discussions](https://github.com/shiweijiezero/fore-rsi/discussions).
- WeChat Group: Scan the QR code below to join the ForeRSI WeChat community group.
- Issues and Showcase: File bug reports, workflow proposals, or reproducible benchmarks via [GitHub Issues](https://github.com/shiweijiezero/fore-rsi/issues/new/choose).
- Release history: Read [CHANGELOG.md](CHANGELOG.md) for version updates.
- Contributing and policies: Read [CONTRIBUTING.md](CONTRIBUTING.md), [Code of Conduct](CODE_OF_CONDUCT.md), and [Security Policy](SECURITY.md).

<p align="center">
  <img src="docs/assets/wechat-group.png" alt="ForeRSI WeChat community group QR code" width="220">
</p>

### Contributors

Thank you to everyone who has contributed code, workflows, issue reports, reproducible benchmarks, and documentation to ForeRSI. Every pull request helps make autonomous agent teams sharper and more reliable for the community.

<p align="center">
  <a href="https://github.com/shiweijiezero/fore-rsi/graphs/contributors">
    <img src="https://contrib.rocks/image?repo=shiweijiezero/fore-rsi" alt="ForeRSI contributors">
  </a>
</p>

## Citation

```bibtex
@software{forersi2026,
  title   = {ForeRSI: Recursive Self-Improvement for Agent Teams},
  author  = {Weijie Shi and Yehong Xu and Xiaochuan Tian and Qiang Xu and
             Haolun Ma and Jiarun Liu and Jiayao Gong and Ting Zhu and
             Senyu Yang and Xinlei Pu and Kehao Miao and Junle Chen and
             Jounghoon Kim and Jia Zhu and Jiajie Xu and Yaguang Wu and
             Xiaofang Zhou},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/shiweijiezero/fore-rsi}
}
```

## License

[Apache License 2.0](LICENSE).

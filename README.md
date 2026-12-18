<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/forersi-dark.png">
    <img src="docs/assets/forersi-light.png" alt="ForeRSI" width="420">
  </picture>
</h1>

<p align="center"><strong>The best user of AI is AI itself.</strong><br>A Recursive Self-Improvement (RSI) framework for Agent Teams.</p>

<p align="center">English | <a href="README_zh.md">简体中文</a> · <a href="https://shiweijiezero.github.io/fore-rsi/">Website</a> · <a href="https://shiweijiezero.github.io/fore-rsi/docs/">Documentation</a> · <a href="https://github.com/shiweijiezero/fore-rsi/discussions">Discussions</a> · <a href="#community-and-contributing">WeChat Group</a></p>

ForeRSI organizes multiple agents into role-specialized Agent Teams for complex tasks that require multi-round exploration and real-world experiments, driving continuous improvement across three layers:

- Task layer: Following a Workflow, the team collaborates on a concrete objective by exploring ideas in parallel, implementing changes, and running real experiments so measured results guide each next step, while independent review, Watchdog oversight, and optional human input keep work on track and accumulate proven solutions and domain knowledge.
- Workflow layer: Because a Workflow is itself code and accumulated know-how, recurring shortcomings across runs are addressed by drafting a candidate Workflow and validating it on the same real tasks, committing improvements for reuse once they demonstrate better results, faster convergence, or lower cost.
- Infrastructure layer: When proven workflow mechanisms generalize across domains or require new capabilities underneath, humans and agents extend ForeRSI's core modules, re-engineer experimental logic into clean foundations, and land changes with human confirmation.

<p align="center">
  <img src="docs/assets/forersi-demo.svg" alt="ForeRSI terminal workspace showing task launch, exploration graph, agent team collaboration, and task knowledge" width="840">
</p>

## Quick start

### Install

Install `forersi` with [uv](https://docs.astral.sh/uv/), which prepares an isolated Python 3.13 environment and places `forersi` (along with the `fore-rsi` and `frsi` command aliases) on your `PATH`:

```bash
uv tool install --python 3.13 forersi
```

<details>
<summary>Install with pip</summary>

Run in a Python 3.13 or later environment:

```bash
pip install forersi
```

</details>

<details>
<summary>Editable install from source</summary>

Building from source compiles the built-in ForeRSI terminal and requires [Rustup](https://rustup.rs/) plus your platform's C/C++ build tools.

From the ForeRSI directory, install in editable mode with uv:

```bash
uv tool install --python 3.13 -e .
```

Changes to Python files under `src/` take effect immediately without activating a virtual environment.

To use `pip` instead, create a virtual environment first. On macOS, place the virtual environment outside protected folders such as `Desktop` so the background terminal server can start:

```bash
python3.13 -m venv "$HOME/.venvs/forersi"
source "$HOME/.venvs/forersi/bin/activate"
pip install -e .
```

Keep that environment active when running `forersi`.

</details>

<details>
<summary>Update or uninstall</summary>

[Stop running sessions](#stop-resume-or-delete-a-session) before updating or uninstalling. Uninstalling preserves saved session data.

For a release installed with uv:

```bash
# Update
uv tool upgrade forersi

# Uninstall
uv tool uninstall forersi
```

For a release installed with pip:

```bash
# Update
pip install --upgrade forersi

# Uninstall
pip uninstall forersi
```

After changing dependencies, native terminal code, or build settings in an editable source checkout, reinstall from the ForeRSI root:

```bash
uv tool install --python 3.13 --reinstall -e .
```

For an editable `pip` environment, rerun `pip install -e .` inside that virtual environment.

</details>

<details>
<summary>Use an HTTP proxy</summary>

If your network requires a proxy to download harness CLIs or reach model APIs, export proxy variables before installing or starting a session. Replace `http://127.0.0.1:7890` with your proxy address:

```bash
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export NO_PROXY=localhost,127.0.0.1,::1
```

</details>

### Start a task

Open an interactive terminal in your target project directory and launch a named session with your workflow, backend, model, and Markdown task file. For example, run the [SGLang throughput task](tasks/inference/sglang-throughput.md) with the built-in `task-inference` workflow from the ForeRSI root:

```bash
forersi --session sglang-throughput \
  --workflow task-inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/inference/sglang-throughput.md
```

Each startup option can be customized or omitted to use its default:

- `--workflow`: Workflow to run (`task-default`, `task-inference`, `rsi-default`, `forersi-maintain`, `sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge`, or a custom workflow path; defaults to `task-default`).
- `--harness`: Agent CLI backend (`pi` by default, or `codex`, `claude`, or `agy`).
- `--model` (and optional `--effort`): Entry Coordinator model and reasoning effort (defaults to the backend's configured model).

Before opening a new session, ForeRSI installs the selected backend CLI if missing, checks authentication, guides you through native sign-in right in the terminal when needed, and starts the Agent Team automatically.

To run a self-contained tabular modeling benchmark locally without GPUs, see [Kaggle House Prices Regression](tasks/kaggle/house-prices-cpu.md) (`forersi --session kaggle-house-prices --task tasks/kaggle/house-prices-cpu.md`). To describe your task interactively instead of passing a file, omit `--task`:

```bash
forersi --session my-task
```

This opens a new session focused on the entry chat pane so you can state your objective, constraints, and evaluation commands directly. See the [User Guide](docs/guide.md) for task templates, mixing harnesses and models, and runtime steering.

### Detach and inspect progress

To leave the task running in the background and return to your shell, click `detach` in the bottom-left sidebar or press `Ctrl+B`, release, then press `q`. Pressing `Ctrl+C` twice inside a running session (or once after it finishes) stops the entire session while keeping its saved data.

Check session status or reopen the workspace from your shell:

```bash
forersi list
forersi --session sglang-throughput
```

When `sglang-throughput` already exists, `forersi --session sglang-throughput` opens `Work progress` in the terminal while continuously updating `outputs/sglang-throughput/report.md`.

### Stop, resume, or delete a session

Pause a running session while retaining its checkpoints, reports, and logs, resume it later from saved checkpoints, or delete it completely when you no longer need its records:

```bash
# Stop the workflow and terminal server, keeping checkpoints and session data
forersi stop --session sglang-throughput

# Resume a stopped, interrupted, failed, or completed session
forersi resume --session sglang-throughput

# Stop the session and remove its session outputs and agent conversations (preserving shared cache)
forersi delete --session sglang-throughput
```

## How ForeRSI works

<p align="center">
  <img src="docs/assets/improvement-loop.png" alt="At the task layer, an Agent Team explores approaches, executes work, and runs experiments under Watchdog oversight; at the workflow layer, candidate workflows are drafted and validated on real tasks for reuse; at the infrastructure layer, humans and agents extend core modules and complete re-engineering and human confirmation." width="720">
</p>

Across both task execution and workflow iteration, ForeRSI evaluates progress by three practical standards:

- Effectiveness: Deliver measurable gains in accuracy and target metrics.
- Efficiency: Shorten end-to-end turnaround across exploration, validation, and branch integration.
- Cost: Keep model calls and experimental compute in proportion to actual progress.

### Task layer: execute concrete tasks

For a given objective, the team works through a three-step loop:

1. Explore: Use problem context, initial baselines, and accumulated experience to propose concrete, testable ideas within the task constraints.
2. Execute: Implement the approach in an isolated workspace and specify what needs to be measured.
3. Experiment: Run the evaluation, confirm the environment is clean afterward, compare measured results against the baseline, record what worked, and decide the next step.

In the built-in general workflow, five roles divide the work:

| Role | Responsibility |
| --- | --- |
| Coordinator | Understands task goals and constraints, coordinates budgets and team size during a run, and responds to user input |
| Explorer | Researches the problem and prior evidence, proposes and implements candidates, and concludes each branch from measured results |
| Checker | Independently checks proposed ideas, code changes, test plans, and stop conditions against task constraints and evidence |
| Experimenter | Manages test resources, runs evaluations, confirms cleanup, and reports structured measurements |
| Watchdog | Monitors raw trajectories, task rules, and measurement parity, sends targeted teammate guidance, fixes current-session shared scripts and pool state via isolated staging plus blind Checker review, and maintains the session knowledge base |

### Workflow layer: supervise and refine workflows

Running on the same runtime as task sessions, `--workflow rsi-default` coordinates three roles to build a new workflow from scratch or refine an existing one against real task runs:

| Role | Responsibility |
| --- | --- |
| Coordinator | Clarifies workflow goals, validation tasks, and budgets, and responds to user input |
| Supervisor | Audits live task runs, designs and edits candidate workflows in isolated workspaces, and validates changes on real sessions |
| Checker | Independently verifies candidate workflow code and measured inner-task outcomes before promotion or completion |

Validated workflows can switch onto a running task session or run standalone via `forersi --workflow <dir>`.

### Infrastructure layer: evolve underlying infrastructure

When workflow iteration uncovers broadly useful capabilities, humans and agents evolve ForeRSI itself:

- Extend core modules: Add shared scheduling, backend integration, workspace isolation, and storage capabilities once instead of reimplementing them per workflow.
- Consolidate with human review: Replace experimental scaffolding with clean, maintainable implementations and merge them after human confirmation.

## Built-in and custom workflows

| `--workflow` | Use case |
| --- | --- |
| `task-default` | General-purpose task workflow (`Coordinator`, `Explorer`, `Experimenter`, paired with companion `Checker` and `Watchdog` subworkflows) for software engineering, algorithm design, and research tasks |
| `task-inference` | Inference optimization task workflow tailored to a target model, accelerator, and workload across weights/drafters, kernels, scheduling, memory management, and communication |
| `rsi-default` | Three-role RSI workflow (`Coordinator`, `Supervisor`, `Checker`) for creating, supervising, and refining task workflows into reusable workflow directories |
| `forersi-maintain` | Three-role repository maintenance workflow (`Coordinator`, `Maintainer`, `Checker`, paired with `.agents/skills/forersi-maintain/SKILL.md` and `scripts/verify_local.py`) for consolidating discoveries into clean ForeRSI code or executing blind PR reviews |
| `sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge` | Companion verification, trajectory supervision, and knowledge-curation workflows that run attached inside task sessions or standalone against `--reference` sessions |
| `<dir>` or `<file.py>` | Custom or refined workflow loaded from a local directory, Python file, or `module:ClassName` target; see [Custom Workflows](docs/workflows.md) |

## Documentation

Browse the [Documentation Index](docs/README.md) or jump directly to a guide:

| Guide | Contents |
| --- | --- |
| [User Guide](docs/guide.md) | Task authoring, supported harnesses (`pi`, `codex`, `claude`, `agy`), steering a running team, and reading `Work progress` and `report.md` |
| [CLI Reference](docs/cli.md) | Command synopsis, `list` state tables, startup and logging options, exit codes, and session directory layout |
| [Custom Workflows](docs/workflows.md) | Designing and registering custom RSI workflows, roles, subflows, and MCP tools |
| [Example Tasks](tasks/README.md) | Ready-to-run tasks covering Kaggle House Prices tabular modeling, SGLang GPU inference optimization, and RSI workflow evolution |
| [Contributing](CONTRIBUTING.md) | Editable development setup, pre-commit checks, wheel builds, and pull request guidelines |

## Community and Contributing

- Discussions: Ask questions, propose workflow ideas, or share runs in [GitHub Discussions](https://github.com/shiweijiezero/fore-rsi/discussions).
- WeChat Group: Scan the QR code below to join the ForeRSI WeChat community group (valid through December 25, 2026; if expired, leave a note in [GitHub Discussions](https://github.com/shiweijiezero/fore-rsi/discussions) for the latest invite).
- Issues and Showcase: File structured bug reports, feature or workflow proposals, or reproducible benchmark reports via [GitHub Issues](https://github.com/shiweijiezero/fore-rsi/issues/new/choose).
- Release history: Track changes across versions in [CHANGELOG.md](CHANGELOG.md).
- Contributing and policies: Read [CONTRIBUTING.md](CONTRIBUTING.md) for local build prerequisites, verification steps, and pull request conventions, review the [Code of Conduct](CODE_OF_CONDUCT.md) and [Security Policy](SECURITY.md), and thank you to all [contributors](https://github.com/shiweijiezero/fore-rsi/graphs/contributors).

<p align="center">
  <img src="docs/assets/wechat-group.png" alt="ForeRSI WeChat community group QR code" width="220">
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

<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Contributing to ForeRSI

English | [简体中文](CONTRIBUTING_zh.md)

Thank you for contributing code, workflows, documentation, or bug reports to ForeRSI. This guide covers local development setup, package boundaries, validation checks, distribution builds, and pull request conventions.

## Development Setup

Source builds compile the built-in Rust terminal under `terminal/` and bundle it as package data alongside the Python source. Install [uv](https://docs.astral.sh/uv/), [Rustup](https://rustup.rs/), and your platform's C/C++ build toolchain, then install ForeRSI in editable mode from the repository root:

```bash
uv tool install --python 3.13 -e .
```

Edits to Python modules under `src/forersi/` take effect immediately on `forersi` commands without activating a virtual environment. Re-run `uv tool install --python 3.13 --reinstall -e .` whenever `pyproject.toml`, `setup.py`, or Rust files under `terminal/` change. Additional installation options, including virtual-environment `pip install -e .` workflows, are covered in [README.md](README.md#install).

## Repository Layout

| Path | Responsibility |
| --- | --- |
| `src/forersi/__init__.py` | Lazy-loaded public SDK exports (`BaseWorkflow`, `TaskPoolWorkflow`, `LeadCheckerPoolWorkflow`, `LeadCheckerCheckpoint`, `BaseCoordinatorAgent`, `SharedCache`, `BaseAgent`, `TaskDefaultWorkflow`, `TaskInferenceWorkflow`, `RsiDefaultWorkflow`, `ForersiMaintainWorkflow`, `SidecarCheckerWorkflow`, `SidecarWatchdogWorkflow`, `SidecarKnowledgeWorkflow`, `SubworkflowBinding`, `SubworkflowResult`, `SessionMonitor`, `SessionSnapshot`, `KnowledgeTreeDiff`, `KnowledgeBase`, `Workgroup`, `Workgroups`, `AgentScheduler`, `ExpectedToolCalls`, `register_agent_tool`, and configuration/state types). |
| `src/forersi/cli/`, `main.py` | Command-line option parsing, validation, and top-level command dispatch. |
| `src/forersi/sessions/` | Detached workflow host startup and resume/standby orchestration (`host.py`), per-session locks, SQLite-backed session storage bindings (`manager.py`: `list`, `stop`, `delete`), and `--ssh` incremental session streaming and local mirror management (`remote_responder.py`, `remote_mirror.py`, `remote_ssh.py`). |
| `src/forersi/workflow_runtimes/` | Workflow-neutral runtime primitives and discovery (`loader.py`: AST discovery of self-declared `workflow_name` classes, `forersi.workflows` entry points, workflow directories containing `workflow.py`, `<file.py>[:ClassName]`, and `module:ClassName` targets), plus `BaseWorkflow`, `TaskPoolWorkflow`, `LeadCheckerPoolWorkflow`, `BaseCoordinatorAgent`, `SharedCache`, `SessionMonitor`, `KnowledgeTreeDiff`, `WorkflowRunner`, `BaseAgent`, `Workgroups`, `AgentScheduler`, `Task`, `ExplorationPool`, `ExperimentReport`, `WatchdogReports`, and `KnowledgeBase`. |
| `src/forersi/workflows/` | Built-in workflows across four categories: `task/` (`TaskDefaultWorkflow`, `--workflow task-default`; `TaskInferenceWorkflow`, `--workflow task-inference`), `rsi/` (`RsiDefaultWorkflow`, `--workflow rsi-default`), `maintain/` (`ForersiMaintainWorkflow`, `--workflow forersi-maintain`, paired with `.agents/skills/forersi-maintain/SKILL.md`), and `sidecar/` (`SidecarCheckerWorkflow`, `--workflow sidecar-checker`; `SidecarWatchdogWorkflow`, `--workflow sidecar-watchdog`; `SidecarKnowledgeWorkflow`, `--workflow sidecar-knowledge`). See [docs/workflows.md](docs/workflows.md) for the architecture and extension API. |
| `src/forersi/agent_runtimes/` | Native agent CLI adapters (`pi`, `codex`, `claude_code`, `antigravity`), installation and authentication checks, cross-harness usage and pricing (`usage.py`, `usage_store.py`, `pricing.py`, and per-adapter `<adapter>/usage.py`), and the loopback MCP tool host ([tool_mcp.py](src/forersi/agent_runtimes/tool_mcp.py), `tool_stdio.py`). |
| `src/forersi/reporting/` | Live `report.md` and `explorations/frontier_brief.md` generation, baseline comparison tables, and Matplotlib progress charts. |
| `src/forersi/ui/tui/` | Terminal workspace orchestration and the Textual `Work progress` viewer (exploration graph, agent team, overview, cost, message space, and knowledge tabs). |
| `src/forersi/utils/` | Layered Jinja2 prompt rendering across workflow namespaces (`prompt_renderer.py`), atomic private file writes (`paths.py`), and cross-platform process utilities (`process.py`). |
| `terminal/` | Built-in Rust terminal multiplexer and workspace server (`terminal/vendor/` contains vendored upstream crates and patches). |
| `docs/`, `tasks/` | User and developer guides (`guide`, `cli`, `workflows`, `code-style`, `code-review`, `ci-cd`) and maintained task examples. |

## Code and Documentation Conventions

Follow [docs/code-style.md](docs/code-style.md) for full module layout, core-logic-first ordering, function docstring, ASCII workflow diagram, and documentation rules:

- Structure and comments: Keep only top-level entry points at `src/forersi/` and group subsystem files into cohesive subpackages. Place primary classes and main orchestration methods at the top of each file and class ahead of helpers, document every public function and stage-owning helper clearly, and include ASCII flow diagrams (`-->`, `+--`, `+->`) on multi-stage workflow, subflow, and lifecycle functions.
- Diagnostics and output streams: Use `from loguru import logger` for Python diagnostics. Application entry points configure sinks through [src/forersi/logging.py](src/forersi/logging.py); Loguru closes synchronous sinks at process exit, and independent processes write to separate log files. Keep explicit command outputs (such as `forersi list` tables) on stdout, usage errors on stderr, and agent transcripts or experiment outputs in their respective session stores.
- Version metadata: [pyproject.toml](pyproject.toml) is the single source of truth for the package version. The CLI reads the installed version via `importlib.metadata`, and [setup.py](setup.py) passes `FORERSI_VERSION` to the Cargo build.
- Bilingual documentation: Update English and Simplified Chinese documentation together (`README.md` and `README_zh.md`, `CONTRIBUTING.md` and `CONTRIBUTING_zh.md`, `docs/*.md` and `docs/*_zh.md`). Organize content for final-state readers with headings, paragraphs, lists, code blocks, and tables; do not use bold emphasis or defensive caveat piling. Write natural technical prose in each language while keeping commands, flags, API symbols, and file paths aligned.
- Repository hygiene: Keep credentials, API keys, private hostnames, personal absolute paths, and local runtime artifacts (`outputs/`, `cache/`, `build/`, `dist/`) out of Git history.

## Pre-commit and Verification

Install `pre-commit` with `uv`, enable the Git hook, and run the full suite across all tracked files before opening a pull request:

```bash
uv tool install pre-commit
pre-commit install
pre-commit run --all-files
```

The configured hooks check whitespace and structured files (YAML, JSON, TOML), detect private keys and merge conflicts, lint GitHub Actions workflows with `actionlint`, compile, lint, type-check, and check repository hygiene (`python -I -m compileall -q src scripts terminal/scripts`, `ruff check`, cross-platform `ty check` across macOS, Linux, and Windows targets, and `python scripts/verify_local.py --hygiene-only`), and run `cargo fmt --check` plus cross-target `cargo clippy --tests` (`-D warnings`) across Linux (`x86_64-unknown-linux-gnu`), macOS (`aarch64-apple-darwin`), and Windows (`x86_64-pc-windows-gnu`) targets against `terminal/Cargo.toml` on any host OS.

Run the single local verification command (matching CI: `pre-commit --all-files`, clean-room wheel build, `twine check --strict`, isolated `scripts/verify_e2e.py`, and cleanup of temporary build directories):

```bash
uv run --no-sync python scripts/verify_local.py
```

Record the exact verification commands and observed outcomes in your pull request description. Available flags and session subcommands are documented in [docs/cli.md](docs/cli.md), and the end-to-end testing, CI, and CD architecture is documented in [docs/ci-cd.md](docs/ci-cd.md).

## Build Distributions

Build the source distribution (`.tar.gz`) and platform wheel (`.whl`) from the repository root:

```bash
uv build
```

Artifacts are written to `dist/`. The platform wheel bundles the compiled `forersi-terminal` executable and runtime assets; the source archive includes the Python and Rust inputs needed to rebuild from source. Before cutting a release, install the built wheel in a clean environment outside the source checkout and verify session startup and teardown.

## Pull Requests

Active development happens directly on the `main` branch. Base feature, bugfix, refactor, and documentation pull requests on `main` unless maintainers ask for a release-branch target.

External contributors should open pull requests from a fork. Maintainers with write access may use one short-lived branch in the main repository for each pull request. Do not create additional bridge or refresh branches; delete the head branch when the pull request is merged or closed. Other branches in the main repository are reserved for explicit long-term development efforts that span multiple related pull requests.

Use the [PR template](.github/PULL_REQUEST_TEMPLATE.md) (or [Chinese template](.github/PULL_REQUEST_TEMPLATE_zh.md)), keeping `TLDR`, `Purpose`, and `Validation` and removing sections that do not apply. Keep each pull request focused on one clear responsibility, and keep the motivation in `Purpose` separate from the implementation summary in `Design`. Open an issue or `[Proposal] RFC: <short title>` first to align on design before changing public SDK contracts, CLI flags, session storage schemas, role lifecycles, or permanent CI jobs.

When user-visible behavior, commands, configuration, or status output changes, update the paired English and Chinese documentation and examples together. Keep the pull request in Draft status until it is ready for full review.

Contributors are responsible for all submitted code, including AI-assisted changes. Before opening or reviewing a pull request, run the first-principles self-review and four-pass review workflow in [docs/code-review.md](docs/code-review.md): verify every changed line, confirm provenance and licensing, and report only commands, environments, and validation results that actually ran without copying raw execution logs. Never commit secrets, model credentials, private server addresses, personal absolute paths, or local runtime outputs.

## Branches and Commit Messages

Use short branch names that describe their purpose, for example:

```text
feat/standby-native-cli-wakeups
fix/scheduler-inbox-failover
docs/contributing-guide
refactor/workflow-tool-bindings
```

Use one or more bracket tags in pull request titles and commit messages in English (`[Tag] [Module]... Summary`, without parenthesized `type(scope):` prefixes):

```text
[Feat] [Workflows] [TUI] Add step-by-step forersi-maintain pipeline and quota modal
[Feat] [Workflows] Preserve metric-leading frontier checkouts
[Fix] [Terminal] Enable scrollback and scrollbar drag on dormant panes
[Docs] Add pull request templates and contributor guidelines
```

Combine one or more bracket tags for the change type (`[Feat]`, `[Fix]`, `[Docs]`, `[Refactor]`, `[Perf]`, `[CI]`, `[Chore]`) and every primary affected module (`[Workflows]`, `[Runtime]`, `[TUI]`, `[Terminal]`, `[CLI]`, `[Reporting]`). Describe the actual change instead of using vague messages such as `update` or `fix issues`.

## Community, Conduct, and Security

- Discussions and Issues: Use [GitHub Discussions](https://github.com/shiweijiezero/fore-rsi/discussions) for Q&A, workflow brainstorming, and Show & Tell, and use the structured forms under [GitHub Issues](https://github.com/shiweijiezero/fore-rsi/issues/new/choose) for bug reports, workflow or feature proposals, and reproducible benchmark showcases.
- Code of Conduct: Participation in ForeRSI community spaces is governed by [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
- Security: Report security vulnerabilities privately following [SECURITY.md](SECURITY.md) rather than opening a public issue.

## License

Contributions to ForeRSI are published under the repository's [Apache License 2.0](LICENSE). Make sure you have the right to submit all code, documentation, and test material included in your contribution.

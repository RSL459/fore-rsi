<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Contributing to ForeRSI

English | [简体中文](CONTRIBUTING_zh.md)

Thank you for contributing code, workflows, documentation, or bug reports to ForeRSI.

## Setup

Source builds compile the built-in Rust terminal under `terminal/` and bundle it into the Python package. Install [uv](https://docs.astral.sh/uv/), [Rustup](https://rustup.rs/), and your system C/C++ compiler, then install ForeRSI in editable mode from the repository root:

```bash
uv tool install --python 3.13 -e .
```

Edits to Python files under `src/forersi/` take effect immediately on `forersi` commands without activating a virtual environment. Whenever packaging files (`pyproject.toml` or `setup.py`) or Rust sources in `terminal/` change, re-run the install command with the reinstall flag:

```bash
uv tool install --python 3.13 --reinstall -e .
```

For prebuilt wheels or virtual-environment `pip install -e .` instructions, see [README.md](README.md#install).

## Repository layout

| Path | Responsibility |
| --- | --- |
| `src/forersi/__init__.py`, `py.typed` | Lazy-loaded public SDK exports (`BaseWorkflow`, `BaseAgent`, and top-level workflow and config classes) plus PEP 561 inline typing metadata. |
| `src/forersi/cli/`, `main.py` | Command-line flag parsing, boundary checks (`cli/validation.py`, exit code `2`), and command dispatch. |
| `src/forersi/sessions/` | Detached host startup, standby and resume flows (`host.py`), session locks, SQLite bindings (`manager.py`), and `--ssh` remote mirroring. |
| `src/forersi/workflow_runtimes/` | Workflow-neutral runtime building blocks: workflow discovery (`loader.py`), five-tier `skills` and `knowledge_bases` resolution and session snapshotting, role scheduling, workgroups, subworkflows, zero-token monitoring, and `ExplorationPool` stores. |
| `src/forersi/workflows/` | Shared `principles/` and built-in task, RSI, maintenance, and sidecar workflow packages, each with its own `README.md` and `prompts/`. See [docs/workflows.md](docs/workflows.md) for custom workflows. |
| `knowledge_bases/`, `skills/` | Packaged read-only knowledge packages (`task-default`, `task-inference`, `rsi-default`, `forersi-maintain`) and optional Agent Skills, paired with Git-ignored `local/knowledge_bases/` and `local/skills/` for private assets. |
| `src/forersi/agent_runtimes/` | Native CLI adapters, sign-in checks, usage accounting, and loopback MCP transport (`tool_mcp.py`). |
| `src/forersi/reporting/` | Live `report.md` and `explorations/frontier_brief.md` generation, comparison tables, and Matplotlib progress charts. |
| `src/forersi/ui/tui/`, `src/forersi/ui/web/` | Terminal workspace management, the read-only Textual `Work progress` viewer, and the sibling read-only Web frontend package. |
| `src/forersi/utils/` | Layered Jinja2 prompt rendering (`prompt_renderer.py`), atomic file writes, and cross-platform process utilities. |
| `terminal/` | Built-in Rust terminal multiplexer and workspace server (`terminal/vendor/` holds upstream crates without ForeRSI business logic). |
| `tests/` | Isolated sandbox real end-to-end lifecycle verification suite (`pytest`, zero mocks and zero isolated internal-function unit tests). |
| `docs/`, `tasks/` | Paired English and Chinese user guides, contributor references, and runnable task templates. |

## Code and documentation conventions

Read [docs/code-style.md](docs/code-style.md) before editing Python, Rust, or `.j2` workflow templates, and read [docs/doc-style.md](docs/doc-style.md) before editing English docs (checking [docs/doc-style_zh.md](docs/doc-style_zh.md) when updating Chinese counterparts).

Keep these repository-wide invariants in mind:

- Put main classes and entry functions at the top of each module ahead of stage helpers, and document multi-stage lifecycles with concise English docstrings and ASCII flow diagrams.
- Log Python diagnostics through `from loguru import logger` configured in `src/forersi/logging.py`. Write normal command output to `stdout` and usage errors to `stderr`.
- Keep the package version in `pyproject.toml` only. The CLI reads it via `importlib.metadata`, and `setup.py` passes `FORERSI_VERSION` to Cargo at build time.
- Update paired `*.md` and `*_zh.md` files together whenever user-facing behavior, flags, SDK hooks, or contributor workflows change.
- Never commit secrets, credentials, private hostnames, personal absolute paths, or local output and build directories such as `outputs/`, `cache/`, or `dist/`.

## Local verification

Install `pre-commit` for fast checks while committing:

```bash
uv tool install pre-commit
pre-commit install
```

Before opening or updating a pull request, run the full local verification script:

```bash
uv run --no-sync python scripts/verify_local.py
```

`verify_local.py` runs `pre-commit --all-files` (Ruff, three-OS type checks, repository hygiene, and three-OS Rust clippy when `terminal/` or packaging files change; pass `--full-terminal` to force). It then builds a wheel, validates package metadata with `twine check --strict`, runs `pytest tests/` in an isolated temporary sandbox (or offloads parallel runs via `--remote`), and removes temporary build directories. Routine feature work and refactors never add isolated unit tests or hand-crafted fake-data mocks to `tests/`; run ephemeral diagnostic probes directly on real session data or live processes during development and delete them before committing, rely on `verify_local.py` for the built-wheel end-to-end closed loop, and read modified modules plus their upstream and downstream call chains end to end for causal logic verification. See [docs/ci-cd.md](docs/ci-cd.md) for pipeline details.

## Building distributions

To build the source archive (`.tar.gz`) and platform wheel (`.whl`) into `dist/`:

```bash
uv build
```

The platform wheel bundles the compiled `forersi-terminal` binary, and the source archive includes all Python and Rust sources needed to compile from scratch. Delete `dist/` and `build/` after checking the artifacts so your working tree stays clean.

## Pull requests

Active development targets `main`. External contributors open pull requests from a fork; maintainers use one short-lived branch per pull request and delete the branch after merge.

Keep each pull request focused on a single responsibility. Before changing public SDK interfaces, CLI flags, session storage schemas, role lifecycles, or permanent CI jobs, open an issue or `[Proposal] RFC: <short title>` so we can agree on the design first.

Fill out [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md) (or [.github/PULL_REQUEST_TEMPLATE_zh.md](.github/PULL_REQUEST_TEMPLATE_zh.md)), keeping `TLDR`, `Purpose`, and `Validation` and removing unused sections. GitHub Actions applies module labels from [.github/labeler.yml](.github/labeler.yml) automatically based on changed paths when a pull request opens or updates. Walk through the self-review passes in [docs/code-review.md](docs/code-review.md) before requesting review, and list only verification commands you actually ran.

## Branch names and commit titles

Use short branch names that state the purpose of the change:

```text
feat/standby-native-cli-wakeups
fix/scheduler-inbox-failover
docs/contributing-guide
refactor/workflow-tool-bindings
```

Write pull request titles and commit messages in English using bracket tags (`[Type] [Module]... Summary`), without `type(scope):` prefixes or AI `Co-Authored-By` trailers:

```text
[Feat] [Workflows] [TUI] Add step-by-step forersi-maintain pipeline and quota modal
[Feat] [Workflows] Preserve metric-leading frontier checkouts
[Fix] [Terminal] Enable scrollback and scrollbar drag on dormant panes
[Docs] Add pull request templates and contributor guidelines

Types:   [Feat] [Fix] [Docs] [Refactor] [Perf] [CI] [Chore]
Modules: [Workflows] [Runtimes] [Harnesses] [UI] [Terminal] [Reporting] [Knowledge] [CLI]
```

## Community and security

- Chat in real time on [Discord](https://discord.gg/kqXHuqgfhU), discuss ideas on [GitHub Discussions](https://github.com/shiweijiezero/fore-rsi/discussions), and report bugs or proposals through [GitHub Issues](https://github.com/shiweijiezero/fore-rsi/issues/new/choose).
- Follow [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) across all project spaces.
- Report security vulnerabilities privately following [SECURITY.md](SECURITY.md) rather than opening a public issue.

## License

Contributions to ForeRSI are licensed under the [Apache License 2.0](LICENSE). Make sure you have the right to publish all code, documentation, and test files included in your contribution.

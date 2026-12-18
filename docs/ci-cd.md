<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Testing, CI, and CD

English | [简体中文](ci-cd_zh.md)

ForeRSI keeps testing, continuous integration (CI), and continuous delivery (CD) coarse-grained, necessary, and concise: build the real distributable package, verify one complete session lifecycle end-to-end without mocks or paid LLM calls, and publish verified multi-platform artifacts.

## Principles

- End-to-end and critical boundaries only: Verify packaged installation, `forersi-terminal` workspace lifecycle, loopback MCP (`ToolMcpHost` + `tool_stdio.py`), `ExplorationPool` SQLite/Markdown persistence, `report.md` generation, and `Work progress` TUI rendering as one cohesive flow. Do not add micro-unit tests for getters, field forwarding, CLI flags, or private helpers.
- Real local processes, zero mocks, zero LLM spend: Run against real SQLite files, real local sockets, real terminal sessions, and real packaged wheels without mock objects or `monkeypatch` stubs, and never invoke paid external LLM APIs in automated tests or CI.
- Verify the built distribution: Editable installs (`-e .`) read from the source checkout and can mask missing `package-data` or `MANIFEST.in` entries. CI and CD always build the `.whl` (and `.tar.gz`) first and run verification inside an isolated environment outside the repository.

## End-to-End Verifier

Automated verification is owned by one repository script, [scripts/verify_e2e.py](../scripts/verify_e2e.py):

```bash
uv run --no-sync python scripts/verify_e2e.py
```

Before importing `forersi`, the script re-executes inside a short-path disposable OS sandbox (`HOME`, `XDG_*`, `APPDATA`, `LOCALAPPDATA`, plus a hermetic `PATH` restricted to the test Python environment, `git`, and OS system directories) so host sessions, locks, SQLite indices, and ambient developer CLIs never leak into verification, then runs one complete lifecycle:

1. CLI and package provenance: Verify `forersi --version` (plus `fore-rsi` and `frsi` aliases), piped `--help` UTF-8 output, argument validation exit status (`2`), AST-discovered built-in workflows (`TaskDefaultWorkflow`, `TaskInferenceWorkflow`, `RsiDefaultWorkflow`, `ForersiMaintainWorkflow`, `SidecarCheckerWorkflow`, `SidecarWatchdogWorkflow`, `SidecarKnowledgeWorkflow`), and all registered `AGENT_ENTRY_POINTS` adapters.
2. Terminal workspace startup: Start a detached `forersi-terminal` server via `TuiRunner`, bind `sessions.sqlite3`, and mount the `Work progress` pane.
3. Workflow runtime, MCP bridge, store rollback, and reporting: Run a deterministic `BaseWorkflow` through `WorkflowRunner`, publish an `@register_agent_tool` server on `ToolMcpHost`, and call it through the bundled `libexec/forersi/tool_stdio.py` subprocess, asserting that invalid evidence returns an MCP error without mutating `ExplorationPool`, valid `ExperimentReport` metrics and `WatchdogReports` commit cleanly, `write_task_report` emits `report.md` and PNG charts, and `WorkProgressApp` renders the resulting exploration graph headlessly.
4. Session teardown: Run `forersi list`, `forersi stop`, and `forersi delete`, verifying that the terminal daemon, session output directory, stale cached-repo git worktrees, and `sessions.sqlite3` binding are removed while shared reusable assets in `--cache-dir` remain intact.

## Continuous Integration (`ci.yaml`)

[.github/workflows/ci.yaml](../.github/workflows/ci.yaml) runs a single `verify` job on `ubuntu-latest` with `permissions: contents: read` and zero external secrets:

```text
pull_request / push (main)
  |
  --> pre-commit (YAML/JSON/TOML, actionlint, Python syntax, ruff, 3-OS ty check, repo hygiene via scripts/verify_local.py --hygiene-only; + Linux, macOS, & Windows-target rustfmt/clippy when terminal/ or docs/assets/ changes)
  --> [skipped when only Markdown docs, tasks/*.md, or site/ changed]
        uv build --wheel --> twine check --strict
          --> clean-room `uv run --isolated --no-project --with dist/*.whl python -P scripts/verify_e2e.py`
```

Superseded runs on the same pull request or branch are cancelled automatically (`cancel-in-progress: true`). Zig and Cargo build caches are reused across runs so incremental checks stay fast on a single Linux runner without duplicating toolchain setup across jobs.

## Continuous Delivery (`release.yaml`)

[setup.py](../setup.py) compiles `forersi-terminal` as a standalone executable (`Binding.Exec`) and emits Python-ABI-independent platform wheels (`py3-none-<platform>`). CD therefore builds five native wheels plus one source archive (`sdist`) rather than multiplying across Python minor versions.

[.github/workflows/release.yaml](../.github/workflows/release.yaml) supports both `workflow_dispatch` multi-platform dry-runs and `v*` tag releases:

```text
git tag `vX.Y.Z` on `main` (or `workflow_dispatch` dry-run)
  |
  +-- sdist          --> verify `vX.Y.Z` == `pyproject.toml` & `main` ancestry --> `uv build --sdist` --> clean-room rebuild & `verify_e2e.py`
  +-- linux-wheels   --> `manylinux_2_28` (`x86_64`, `aarch64`) + `auditwheel repair` --> clean-room `verify_e2e.py`
  +-- native-wheels  --> `macos-15` (arm64), `macos-15-intel` (x86_64), `windows-latest` (x86_64) --> clean-room `verify_e2e.py`
  |
  --> publish (`push` of `refs/tags/v*` only, `cancel-in-progress: false`, environment `pypi`)
        verify all 5 platform wheels + 1 sdist --> generate `SHA256SUMS` --> PyPI OIDC Trusted Publishing + GitHub Release
```

| Target | Artifact | Environment |
| --- | --- | --- |
| Linux x86_64 | `py3-none-manylinux_2_28_x86_64.whl` | x86_64 Linux workstations and GPU nodes (`glibc >= 2.28`) |
| Linux ARM64 | `py3-none-manylinux_2_28_aarch64.whl` | ARM64 Linux hosts and GH200 / Grace Hopper nodes |
| macOS Apple Silicon | `py3-none-macosx_11_0_arm64.whl` | Apple Silicon macOS workstations |
| macOS Intel | `py3-none-macosx_10_15_x86_64.whl` | Intel macOS workstations |
| Windows x86_64 | `py3-none-win_amd64.whl` | Windows 10/11 x64 workstations (static-CRT `forersi-terminal.exe`) |
| Source archive | `forersi-<version>.tar.gz` | Source fallback build via `uv` / `pip` + Rustup |

## Releasing a Version

1. Update `version` in `pyproject.toml` (and `uv.lock` if changed) in a pull request targeting `main`, optionally trigger `Release` via `workflow_dispatch` to dry-run all six targets before cutting a tag, and merge to `main`.
2. Tag the merged `main` commit and push the tag:

```bash
git fetch origin main
git tag -a vX.Y.Z origin/main -m "Release forersi vX.Y.Z"
git push origin vX.Y.Z
```

`release.yaml` verifies that `vX.Y.Z` matches `pyproject.toml` and points to a commit on `main`, builds and verifies every artifact in clean rooms, and publishes to PyPI via keyless OIDC Trusted Publishing alongside the GitHub Release.

## Project Homepage and Documentation Site (`pages.yaml`)

[.github/workflows/pages.yaml](../.github/workflows/pages.yaml) runs [scripts/build_site.py](../scripts/build_site.py) (`uv run --isolated --no-project --with markdown python scripts/build_site.py --out _site`) to assemble [site/](../site/) and render all paired English and Chinese Markdown guides and task templates into `_site/docs/`, then publishes `_site/` to GitHub Pages on `main` pushes or `workflow_dispatch`.

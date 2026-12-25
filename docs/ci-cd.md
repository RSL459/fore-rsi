<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Testing, CI, and CD

English | [简体中文](ci-cd_zh.md)

ForeRSI tests what users actually install. Every CI and release run builds a real wheel or source archive, runs a full local session lifecycle end to end without mocks or paid LLM API calls, and publishes only artifacts that pass clean-room checks.

## Testing philosophy

- Maintain one simple practical real end-to-end closed loop without adding isolated unit tests: one cohesive session flow verifies package installation, `forersi-terminal` startup and teardown, loopback MCP tool calls, SQLite and Git lineage persistence, `.workflow-switch` fault rollback, report rendering, and `Work progress` UI views; routine development never adds isolated unit tests for internal functions or local classes to `tests/`, relying instead on ephemeral real-data probes during debugging (deleted before commit) plus full-module call-chain causal logic checks.
- Real processes, zero mocks, zero API spend: automated tests run against real SQLite files, local sockets, and terminal daemons, and never call external paid LLM endpoints.
- Test the built wheel outside the repo: editable installs (`-e .`) read straight from the Git checkout and can hide missing `package-data` files, so CI installs the built `.whl` into an isolated directory before running tests.

## Pytest contract suite (`tests/`)

Run the full test suite locally with:

```bash
uv run pytest tests/
```

Each test runs inside a short-path disposable OS sandbox (`tests/conftest.py`) with isolated home and XDG state directories so local sessions, SQLite bindings, and developer configs remain untouched:

1. CLI, stores, and runtime contracts: checks `forersi --version` and CLI aliases, invalid-flag exit code `2`, built-in workflow discovery, loopback MCP tool calls, out-of-band mid-turn preemption and clean respawn, incremental `InFlightPulseMonitor` wakeups, `ExplorationPool` SQLite and Git snapshot lineage, relocation rebasing, and `--ssh` delta batching.
2. Workflow state graphs, overlays, and reporting: verifies declarative multi-branch `StateGraph` transition guards, situational dynamic slot scaling, zero-prose physical telemetry headers and global Stigmergy snapshots, four-section `Turn1Briefing` synthesis, `--reference` frontier adoption, live `.workflow-switch` overlays with sub-millisecond fault rollback, `report.md` and progress charts, and headless `WorkProgressApp` rendering.
3. Packaged terminal daemon lifecycle: verifies `forersi-terminal` server startup, socket unlinking self-exit, and clean process-tree teardown.

## Continuous integration (`ci.yaml`)

[.github/workflows/ci.yaml](../.github/workflows/ci.yaml) runs a single `verify` job on `ubuntu-latest` with `contents: read` permissions and zero external secrets:

```text
pull_request / push (main)
  |
  --> pre-commit (YAML/JSON/TOML, actionlint, ruff, 3-OS ty check, repo hygiene;
                  plus 3-OS rustfmt & clippy when terminal/ or docs/assets/ changes)
  --> [skipped when only Markdown docs, non-packaged tasks/*.md, or site/ changed]
        uv build --wheel --> twine check --strict
          --> clean-room `uv run --isolated --no-project --with dist/*.whl`
              running `pytest tests/`
```

Pushing a new commit to the same branch cancels older in-flight runs (`cancel-in-progress: true`), and Zig plus Cargo caches stay warm on the single Linux runner.

## Pull request labeling and release categories

[.github/workflows/labeler.yaml](../.github/workflows/labeler.yaml) runs `actions/labeler@v5` with `sync-labels: true` on `pull_request_target` events so fork pull requests receive module labels automatically. The job grants only `contents: read` and `pull-requests: write`, reading path rules from [.github/labeler.yml](../.github/labeler.yml) on `main` over the GitHub API without checking out untrusted pull request code.

When a tagged release runs, [.github/release.yml](../.github/release.yml) groups merged pull requests into sections matching those module labels and omits `duplicate` entries from the generated GitHub Release notes.

## Continuous delivery (`release.yaml`)

[setup.py](../setup.py) compiles `forersi-terminal` as a standalone binary and tags wheels as `py3-none-<platform>`. Each release builds five native platform wheels and one source archive (`sdist`) without multiplying across Python minor versions.

[.github/workflows/release.yaml](../.github/workflows/release.yaml) supports manual `workflow_dispatch` dry-runs and `v*` tag releases:

```text
git tag `vX.Y.Z` on `main` (or `workflow_dispatch` dry-run)
  |
  +-- sdist          --> verify tag == `pyproject.toml` --> `uv build --sdist`
                         --> clean-room rebuild & `pytest tests/`
  +-- linux-wheels   --> `manylinux_2_28` (`x86_64`, `aarch64`) + `auditwheel`
                         --> clean-room `pytest tests/`
  +-- native-wheels  --> `macos-15` (arm64/x86_64), `windows-latest` (x86_64)
                         --> clean-room `pytest tests/`
  |
  --> publish (`refs/tags/v*` push only, `cancel-in-progress: false`)
        verify 5 wheels + 1 sdist --> `SHA256SUMS` --> PyPI OIDC + GitHub Release
```

| Target | Artifact | Environment |
| --- | --- | --- |
| Linux x86_64 | `py3-none-manylinux_2_28_x86_64.whl` | x86_64 Linux workstations and GPU servers (`glibc >= 2.28`) |
| Linux ARM64 | `py3-none-manylinux_2_28_aarch64.whl` | ARM64 Linux hosts and GH200 / Grace Hopper nodes |
| macOS Apple Silicon | `py3-none-macosx_11_0_arm64.whl` | Apple Silicon Macs |
| macOS Intel | `py3-none-macosx_10_15_x86_64.whl` | Intel Macs |
| Windows x86_64 | `py3-none-win_amd64.whl` | Windows 10/11 x64 (`forersi-terminal.exe` with static CRT) |
| Source archive | `forersi-<version>.tar.gz` | Source build via `uv` or `pip` with Rustup |

## Cutting a release

1. Open a pull request to `main` updating the package version in `pyproject.toml` (and `uv.lock` if dependencies changed). Optionally trigger a manual release dry-run across all six targets before merging.
2. Tag the merged `main` commit and push the tag (replacing `vX.Y.Z` with the version number):

```text
git fetch origin main
git tag -a vX.Y.Z origin/main -m "Release forersi vX.Y.Z"
git push origin vX.Y.Z
```

`release.yaml` confirms that the tag matches `pyproject.toml` on `main`, verifies every artifact in an isolated sandbox, and publishes to PyPI via keyless OIDC Trusted Publishing alongside the GitHub Release.

## Documentation site (`pages.yaml`)

[.github/workflows/pages.yaml](../.github/workflows/pages.yaml) runs [scripts/build_site.py](../scripts/build_site.py) to combine [site/](../site/) with rendered English and Chinese Markdown pages under `_site/docs/`, deploying the output to GitHub Pages on `main` pushes or manual dispatch.

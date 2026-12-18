<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI Agent Guide

`AGENTS.md` is the compact Turn-1 guide for coding agents working directly on ForeRSI (`CLAUDE.md` imports it directly). Keep `AGENTS.md` lean (`<= 12,000` bytes; hard limit `23,500` bytes checked by `scripts/verify_local.py --hygiene-only`) by placing deep topic standards in standalone files linked below instead of duplicating prose here.

- Default repository maintenance flow: Any coding agent working directly inside the `fore-rsi` repository follows the same 4-step maintenance workflow and `scripts/verify_local.py` checks, whether invoked interactively via [.agents/skills/forersi-maintain/SKILL.md](.agents/skills/forersi-maintain/SKILL.md) (`agy`, `codex`, `claude`, `pi`) or via `forersi run --workflow forersi-maintain` (skip only when running inside `outputs/<session>` on an external task).
- Target branch: Active development targets `main`.

## Core Principles and Conflict Priority

1. Act as long-term owner for unattended multi-day runs: expand terse user prompts across all implied sibling surfaces (`run`/`attach`/`standby`/`resume`/`--detach`/`--reference`/`.workflow-switch`, active/dormant views, 4 harnesses, 3 OSes, EN/ZH docs) and inspect primary evidence (`git log -S/-L`, full source modules, raw transcripts, `lineage.sqlite3`, `artifacts/`) rather than summaries. Pass file paths instead of truncated excerpts.
2. Derive from first principles before editing: strip away legacy framing, identify the single natural owner of state, and compare Route A (upstream state/ownership simplification so wrappers and extra commands vanish), Route B (causal agent autonomy with primary context and authority), and Route C (deterministic code strictly at locks, persistence, auth, and exact syntax). Reject Route C whenever Route A or B solves the root cause, and check 2 steps ahead across long runs and unrelated task domains (`inference`, `design`, `Kaggle`).
3. Maintain clean, single-owner code and subtract dead paths in one cut: keep modules cohesive and top-down without `_foo` helpers, cryptic abbreviations, god-files, single-caller fragments, 1-line forwarding wrappers, parallel mutable dicts, reverse host callbacks, or cross-module storage surgery.
4. Target true ceilings with real verification: start from strong open-source floors, keep continuous working conversations vs fresh cross-family blind `Checker` reviews (zero author cheat sheets), keep zero invented round/retry/calendar ceilings, keep quota-consuming switches opt-in (`--elastic-slots=False`, `--auto-resume-on-quota-reset=False`), and write plain human copy readable in 10 seconds with zero `**` bold or insider buzzwords.

Conflict tie-breakers:
- Truthfulness and correctness outrank brevity and single-turn speed.
- Fast screening stops early only on primary physical disproof of a key premise; never declare an approach infeasible without disproof.
- Stepping-stone acceptance (`adopted_conditions=[]`) covers verified reusable infrastructure or clean decoupling only, never weak patches or messy code.

## Standalone Topic Standards (Read by Path When Relevant)

- Code quality, layout, naming, docstrings, and bilingual docs: [docs/code-style.md](docs/code-style.md)
- First-principles Pass-0 check, 4-pass self-review, and PR review rules: [docs/code-review.md](docs/code-review.md)
- Historical architecture decisions and why past fixes exist: [docs/architecture-decisions.md](docs/architecture-decisions.md)
- CI/CD, packaging manifests, and local verification: [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/ci-cd.md](docs/ci-cd.md)
- Workflow architecture and SDK contracts: [README.md](README.md) and [docs/workflows.md](docs/workflows.md)
- Packaged cross-layer principles (eval velocity, oversight/Watchdog, visual craft & copy): [src/forersi/workflows/principles/](src/forersi/workflows/principles/)

## Architecture and Single-Owner Boundaries

Keep only entry points and shared config (`main.py`, `__main__.py`, `config.py`, `logging.py`, lazy `__init__.py`) at `src/forersi/`, binding CLI aliases (`forersi`, `fore-rsi`, `frsi`) solely in `pyproject.toml`:

- `src/forersi/cli/`, `main.py`: CLI parsing, boundary validation (`cli/validation.py`, exit code `2`), and command dispatch.
- `src/forersi/sessions/`: Detached host startup and resume/standby orchestration (`host.py`), session locks, SQLite bindings (`manager.py`), and `--ssh` delta streaming (`remote_responder.py`, `remote_mirror.py`, `remote_ssh.py`).
- `src/forersi/workflow_runtimes/`: Workflow-neutral AST discovery (`loader.py`), mechanical workflow hygiene (`hygiene.py`), scheduling, workgroups, subworkflows, zero-idle-token `SessionMonitor`, `KnowledgeTreeDiff`, shared pre-edit Socratic challenge (`checker_challenge.py`), CoW provisioning, `SharedCache`, and stores (`BaseWorkflow`, `TaskPoolWorkflow`, `LeadCheckerPoolWorkflow`, `ResumableCycleSession`, `BaseCoordinatorAgent`, `WorkflowRunner`, `BaseAgent`, `AgentScheduler`, `Task`, `ExplorationPool`, `ExperimentReport`, `WatchdogReports`, `KnowledgeBase`). Never leak workflow-specific or repo-specific policies here.
- `src/forersi/workflows/`: `principles/` (single-source two-tier principles), `task/` (`task-default`, `task-inference`), `rsi/` (`rsi-default`, exclusive `.workflow-switch` owner with `runtime/workflow_archive/` and `<1ms` rollback), `maintain/` (`forersi-maintain`), and `sidecar/` (`sidecar-checker`, `sidecar-watchdog` with isolated staging commit and single-writer session KB, `sidecar-knowledge`). Each workflow package uses `workflow.py`, `agents/<role>/{agent.py,tools.py}`, `subflows/`, `prompts/`, and `knowledge_base/`.
- `src/forersi/agent_runtimes/`: Thin native CLI adapters (`pi`, `codex`, `claude_code`, `antigravity`), auth/install checks, usage/pricing, and loopback MCP (`tool_mcp.py`, `tool_stdio.py`). Register MCP tools strictly for transactional state transitions, cross-workgroup wakeups, and shared store writes.
- `src/forersi/reporting/`, `src/forersi/ui/tui/`, `src/forersi/utils/`: Live `report.md` / `frontier_brief.md` / PNG charts; read-only `TuiRunner` & Textual `Work progress` viewer; Jinja2 `prompt_renderer.py` (mounts `principles/` and `<workflow_name>/`), atomic `paths.py`, and cross-platform `process.py`.
- `terminal/`: Built-in Rust terminal multiplexer and workspace server. Never place ForeRSI logic inside `terminal/vendor/`.

## Local Verification and PR Authorization

- Editable CLI: `uv tool install --python 3.13 -e .` (`--reinstall` after `pyproject.toml`, `setup.py`, or `terminal/` edits).
- Shared local verification (interactive skill and `--workflow forersi-maintain`): `uv run --no-sync python scripts/verify_local.py` runs `uvx pre-commit run --all-files --show-diff-on-failure` (including repo hygiene, Ruff, and 3-OS `ty`), clean-room wheel build + `twine check --strict`, isolated `/tmp` `scripts/verify_e2e.py`, and deletes `dist/`, `build/`, `_site/`, and `*.egg-info`.
- Zero-poisoning blind review: on structural changes (`>2` files or touching runtime/workflows/prompts/CLI/terminal/packaging), run a fresh read-only reviewer passing ONLY the verbatim user goal, repo/worktree path, `git_base`, and relevant principle file paths (zero author rationale or feature checklists).
- Remote authorization: never run `git push` or `gh pr` commands unless explicitly instructed. Use bracket titles (`[Feat] [Workflows] ...`, no `Co-Authored-By`) and `.github/PULL_REQUEST_TEMPLATE.md` (`TLDR`, `Purpose`, `Validation`).

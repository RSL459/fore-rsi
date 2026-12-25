<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI Agent Guide

`AGENTS.md` is the compact Turn-1 guide for coding agents working directly on ForeRSI (`CLAUDE.md` imports it directly). Keep `AGENTS.md` lean (`<= 12,000` bytes; hard limit `23,500` bytes checked by `scripts/verify_local.py --hygiene-only`) by placing deep topic standards in standalone files linked below.

- Default maintenance flow: Coding agents inside `fore-rsi` follow [.agents/skills/forersi-maintain/SKILL.md](.agents/skills/forersi-maintain/SKILL.md) and `scripts/verify_local.py` (or `forersi run --workflow forersi-maintain`; skip inside `outputs/<session>` on external tasks).
- Target branch: `main`.

## Three-Layer RSI Design and General-Purpose Sidecars

ForeRSI separates improvement across three vertical layers and reusable `sidecar-*` subworkflows:

- Task layer (`workflows/task/`: `--workflow task-default`, `task-inference`, or `--workflow <dir>`): Solves engineering, algorithm, or research goals and delivers a verified codebase, `report.md`, and session `knowledge_base/`.
- Workflow layer (`workflows/rsi/`: `--workflow rsi-default`): Evolves a workflow package (`workflow.py`, `prompts/*.j2`, `knowledge_base/`, `README.md`) against task runs via `<inner>/runtime/.workflow-switch` (`<1ms` fault rollback) and `shared/upstream_graduation.md`.
- Infrastructure layer (`workflows/maintain/`: `.agents/skills/forersi-maintain/SKILL.md` or `--workflow forersi-maintain`): Evolves ForeRSI runtimes, CLI, TUI, Rust terminal, built-in workflows, and docs in isolated Git worktrees verified by `scripts/verify_local.py` and Pass-0-to-4 review.
- Sidecars (`workflows/sidecar/`: `sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge`): Attachable under `<session>/subworkflows/`, callable via `BaseWorkflow.run_subworkflow(...)`, or standalone (`--reference <session>`, optional on `sidecar-knowledge`). `Watchdog` acts as a Level-0 circuit breaker (kicking/respawning, steering, invalidating runs, or demoting flawed `mature` nodes) without editing workflow `.py`/`.j2` or ghostwriting `shared/` / `knowledge_base/`; `rsi-default` evolves workflow code and prompts.

## Core Principles and Conflict Priority

1. Care for the project as an owner answering solely to the real end user, talk through principles in your own words before editing and at key pivots, and generalize patterns proactively: every role (`Coordinator`, `Explorer`, `Experimenter`, `Checker`, `Watchdog`, `Supervisor`, `Maintainer`) serves the user paying for compute and relying on the product, optimizing deliverable quality, progress per unit cost, and net simplicity over ticket closure. Separate periodic full-doc re-reads from causal reasoning aloud: never parrot rules verbatim or run silent tool chains until the end; before editing, on steers, at probe pivots, and when settling, explain in plain prose (matching task language) how our principles apply to full modules, transcripts, `rg` consumers, `git log -S/-L`, counterfactual domains, strongest-parent net gains, and raw `artifacts/` beyond `git diff`. Sweep sibling surfaces across maintenance (4 harnesses, 3 layers + sidecars, all roles, 3 OSes, live/replay, `1440px`/`375px` originals, EN/ZH docs), runtime ops (queue balance, single-supervisor budget share, CoW disk watermarks, post-switch role reminders), and task exploration (isomorphic stages and workload tiers).
2. Derive from first principles, trace `git log -S/-L` upfront, guide with positive expectations, and subtract inherited debt: when diagnosing a bug, auditing a repo, or checking an Issue/PR premise (not just before deleting code), inspect `git log -S/-L` and recent Issues/PRs first to separate deliberate physical safeguards and landed fixes from real debt, verify problem existence and causal layer (zero added code when absent or upstream), assign state to one natural owner, and compare Route A (upstream state/ownership simplification so wrappers vanish), Route B (causal agent judgment over primary context), and Route C (deterministic code strictly at irreversible external actions, locks, persistence, billing/quotas, auth, read-only isolation, and exact syntax, naming the protected invariant). Lead requirements, prompts, and handoffs with positive expectations (whose problem is solved, what victory looks like, which shortcuts fake compliance, and budget pacing) instead of ban walls. Reject at Pass 0 patches on bloated modules, parallel state dicts, or hand-rolled glue solved natively by the framework, and remove historical special cases, missing symmetric surfaces, parallel wrappers, or isolated unit tests in a net subtraction while keeping hard-won safeguards intact.
3. Study official framework tutorials first, follow PEP 8 `_name` private naming, and keep single-owner deep modules: study the current major version's official tutorial and ecosystem idioms (Python 3.13, Textual 8 `.tcss`/declaratives/`@work`, Pydantic v2, Jinja2 inheritance/macros, SQLite WAL, Matplotlib, Tokio, Serde, or domain stacks) before writing, refactoring, or reviewing code, preferring native declarative mechanisms over private dialects or monkey-patching private methods. Keep modules cohesive and top-down without cryptic abbreviations, god-files, single-caller micro-helpers, 1-line forwarding wrappers, parallel mutable dicts, reverse host callbacks, or cross-module storage surgery, using PEP 8 `_name` for module-private helpers, constants, and internal state attributes so public `__all__` SDK exports stay distinct.
4. Target true ceilings with full-channel native research + original invention, strongest-parent net evaluation, pipelined multi-unit evaluation, pure Stigmergy, and plain human copy: reuse 100% of native harness search and `bash`/`git`/`curl`/`gh`/file permissions across tutorials/manuals, GitHub repos/PRs/Issues, engineer blogs/forums, and papers (`30+` leads screened, `12-20+` full texts/repos in `SharedCache`), then break ceilings via original whole-pipeline mechanisms within hard invariants grounded in `target_profile.md`, diagnostics, and `artifacts/`, stating quantitative expected net gains (`expected_value` aligned to the requested `screen`/`full` condition and bounded by measured sub-component sink shares) and ceilings upfront in `description` while tuning synthesis/restudy cadence dynamically via `TaskConstraints` and `Watchdog`. Coordinate via pure Stigmergy disk reads with zero routine worker chat (`send_team_message` on execution roles allows only 1-to-1 `scope="member"`, and budget tracking belongs solely to `Coordinator`/`Watchdog`/`Supervisor`), co-lease fair parallel batches onto held evaluation units before idle units (`bounce` broken runs instantly, settle in `<5s` JSON, and re-claim in `CHECK_EXPERIMENTS`) while `Watchdog` guards queue backlogs and seat rotations preserve model tiers without mid-node cross-family switches. Inspect real `1440px`/`375px` images firsthand whenever visuals change, default role `effort="medium"` with opt-in quota switches (`--elastic-slots=False`, `--auto-resume-on-quota-reset=False`), and write plain human copy readable in 10 seconds with zero `**` bold, zero inline-code capsule lists, and zero insider buzzwords.

Conflict tie-breakers:
- Truthfulness and correctness outrank brevity and single-turn speed.
- Fast screening stops early only on primary physical disproof of a key premise; never declare an approach infeasible without disproof.
- Stepping-stone acceptance (`adopted_conditions=[]`) covers verified correctness or evaluation-fidelity `fix bug` repairs (flagging bug-inflated ancestors for `Watchdog` recalibration), reusable infrastructure, clean reproductions, behavior-preserving decoupling, clean first-generation foundations of a higher-ceiling solver paradigm verified in `artifacts/`, or relative advances under shifted conditions, never half-trained runs, failed tweaks, or messy patches.

## Standalone Topic Standards (Read When Relevant)

- Code quality, layout, naming, docstrings, `.j2` prompts: [docs/code-style.md](docs/code-style.md)
- Docs and website copy (read matching language guide; check counterpart on bilingual pages): [docs/doc-style.md](docs/doc-style.md) or [docs/doc-style_zh.md](docs/doc-style_zh.md)
- Pass-0 check, 4-pass self-review, PR review: [docs/code-review.md](docs/code-review.md)
- CI/CD, packaging, local verification: [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/ci-cd.md](docs/ci-cd.md)
- Workflow SDK and package docs: [README.md](README.md), [docs/workflows.md](docs/workflows.md), `src/forersi/workflows/**/README.md`
- Cross-layer principles (eval velocity, oversight/Watchdog, visual craft & copy): [src/forersi/workflows/principles/](src/forersi/workflows/principles/)

## Architecture and Single-Owner Boundaries

Keep only entry points, shared config, logging setup, lazy SDK exports, and PEP 561 typing metadata at `src/forersi/`, binding CLI aliases (`forersi`, `fore-rsi`, `frsi`) solely in `pyproject.toml`:

- `src/forersi/cli/`, `main.py`: CLI parsing, boundary validation (`cli/validation.py`, exit code `2`), and command dispatch.
- `src/forersi/sessions/`: Detached host startup, resume/standby orchestration, session locks, SQLite registry, and `--ssh` streaming.
- `src/forersi/workflow_runtimes/`: AST discovery, hygiene (`hygiene.py`), static/sandbox checker (`workflow_check/`), 5-tier `skills` and `knowledge` resolution/snapshots, `StateGraph`, telemetry/Stigmergy snapshots, `Turn1Briefing` and `working_register.md` handoffs, scheduling, workgroups, subworkflows, 0-token monitoring, CoW workspaces, `SharedCache`, and SQLite/Git stores (zero workflow/repo policy).
- `src/forersi/workflows/`, `knowledge/`, `skills/`: `principles/`, layers `task/` (`task-default`, `task-inference`), `rsi/` (`rsi-default`), `maintain/` (`forersi-maintain`), and `sidecar/` (`sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge`), each with `README.md`, `workflow.py`, state/drivers, `tools.py`, and `prompts/`; paired with read-only `knowledge/` + `local/knowledge/` (`--knowledge`, distinct from per-session writable `<session>/knowledge_base/`) and `skills/` + `local/skills/` (`--skill`).
- `src/forersi/agent_runtimes/`: Thin native CLI adapters (Pi, Codex, Claude Code, Antigravity), auth/install checks, usage/pricing, and loopback MCP (transactional state transitions, cross-workgroup wakeups, and shared store writes).
- `src/forersi/reporting/`, `src/forersi/ui/`, `src/forersi/utils/`: Live `report.md`, `frontier_brief.md`, and PNG charts; read-only `TuiRunner` and Textual viewers; Jinja2 `prompt_renderer.py`, atomic `paths.py`, and cross-platform `process.py`.
- `terminal/`: Built-in Rust terminal multiplexer and workspace server (`terminal/vendor/` holds upstream crates only).

## Local Verification and PR Authorization

- Editable CLI: `uv tool install --python 3.13 -e .` (`--reinstall` after `pyproject.toml`, `setup.py`, or `terminal/` edits).
- Local verification: `uv run --no-sync python scripts/verify_local.py` runs `pre-commit` (hygiene, Ruff, 3-OS `ty`), clean-room wheel build + `twine check --strict`, and `/tmp` `pytest tests/`, cleaning `dist/`, `build/`, `_site/`, and `*.egg-info`. Rely on that wheel E2E suite plus full-module causal logic checks (delete `<3s` probes before commit); never add isolated unit tests, fake fixtures, or mocks to `tests/` (reviewers/Checkers never request unit tests and prune unit-test bloat).
- Single blind review: skip spawning an author blind-review subagent when opening a PR; run one fresh read-only reviewer (passing only verbatim user goal, worktree, `git_base`, and principle paths) before delivering a major refactor directly without PR review.
- Remote authorization: never run `git push` or `gh pr` unless instructed. Use bracket titles (`[Feat] [Workflows] ...`, no `Co-Authored-By`) and `.github/PULL_REQUEST_TEMPLATE.md` (`TLDR`, `Purpose`, `Validation`).

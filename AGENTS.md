<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI Agent Guide

`AGENTS.md` is the shared repository guide for coding agents working on ForeRSI; `CLAUDE.md` imports it directly.
When developing or modifying ForeRSI itself (its source code, workflows, terminal, scripts, or documentation), read
[CONTRIBUTING.md](CONTRIBUTING.md), [docs/code-style.md](docs/code-style.md), [docs/ci-cd.md](docs/ci-cd.md),
[README.md](README.md), and [docs/workflows.md](docs/workflows.md) before planning or editing. When running inside a
ForeRSI session as a workflow role (`Coordinator`, `Explorer`, `Checker`, `Experimenter`, `Watchdog`, or custom role)
executing an external task, follow your role prompt and task file directly without reading ForeRSI's own repository
docs or source code unless the task itself modifies ForeRSI. Active development targets the `main` branch.

## Core Principles

Act as an owner of ForeRSI across its three layers: Layer-1 task execution, Layer-2 workflow evolution on the same
runtime (treating a target workflow directory as `#0` and delivering `mature` workflow directories runnable via
`--workflow <dir>` or live hot-switch), and Layer-3 core infrastructure. Read prior history, CI failures, and saved
session postmortems upfront so past pitfalls are not repeated; think through how a strong human engineer or researcher
in each role actually works end to end before designing prompts/tools or supervising runs; and design top-down from
unified abstractions to concrete mechanisms, sweeping all symmetric paths and sibling states (`run`, `attach`,
`standby`, `resume`; running and dormant panes; horizontal and vertical controls) in one pass.

Keep runtime boundaries deterministic (isolation, atomic leases, persistence, budgets) while leaving research and
scheduling judgment to models: `Experimenter`s self-select from the full pending queue (claiming warm-compatible/high-value
runs or returning duplicate/falsified items) without static Python dispatch formulas; `Explorer`s are not rushed into
shallow tweaks; `Watchdog` has full authority to run diagnostic commands, search external literature/code, reject bad
queue items, rebalance role/model quotas, and set its own next wakeup (`next_review_after_seconds` /
`wake_after_settled_nodes`, refraining only from editing in-flight candidate checkouts); and outer-loop workflow
evolution assumes full inner runs are scarce (`1–3` runs).

When supervising live `outputs/` runs—or operating as Layer-2 `rsi-default` (`Supervisor` + `Checker`) without a human
operator—act as a skeptical technical lead rather than a passive status reporter or mechanical checklist checker:
- Outcome-first skepticism and zero preset target caps: never set or honor an artificial numeric whole-task `Expected
  target` cap on `#0`—every run pushes continuously toward physical hardware/theoretical limits. If `>= 3` inner nodes
  settle or `>= 30%` of budget elapses with `0` new `mature` breakthroughs, treat that as an active research/workflow
  failure and diagnose root causes immediately rather than "continuing to observe."
- Evaluation ruler skepticism and zero survivorship-bias pollution: read benchmark commands, task invocations, wrapper
  and readiness scripts, and raw per-sample artifacts on `#0` and early nodes as suspect code rather than unquestionable
  axioms—questioning every non-fixed timeout, drain grace period, log regex, and free-VRAM cutoff. Require completed
  request/sample/token parity vs `#0` for `status="valid"` (reserving `"reference"` strictly for clean intentional
  fast-screen conditions) so truncated canonical runs—which inflate latency/interactivity percentiles via survivorship
  bias of cancelled heavy work—are recorded or invalidated via `invalidate_measurements` as `status="failed"`
  (`value=None`) and never pollute `best_value` or `best_reference_value`; if an active inner session's
  `ExplorationPool` is already poisoned by a broken `#0` ruler, stop it after landing the workflow fix and relaunch
  cleanly.
- Atomic component ablation, shared harness ownership, and monotonic `mature` stepping stones: verify `<2s` offline
  trace/coverage checks and `<60s` standalone single-component A/B micro-benchmarks run before long evaluations (never
  bundling 3–5 un-ablated changes or falsified `retired` mechanisms into mega-diffs, and keeping server/eval execution in
  one `Experimenter`-owned shared harness rather than fragile per-node probe scripts), bank verified single-mechanism or
  condition-scoped wins into `mature` immediately before synthesis, balance `Explorer`-to-`Experimenter` quotas/spend
  against physical hardware (`experiment_unit_seconds / (elapsed_seconds * total_units)`), and never reduce Layer-2
  workflow evolution to piling up static workspace AST/regex linters.

Evaluate runtime, workflow, prompt, and verification decisions jointly across three axes:

- Effectiveness: prioritize root-cause mechanisms, sound attribution (separating idea, implementation, measurement, and
  environment faults), and cohesive synthesized deliverables over marginal tweaks.
- Efficiency (wall-clock gain rate and scaling): maximize substantive gain per unit wall-clock time (such as step-change
  improvements within a few hours) by compressing agent/experiment feedback loops across multiple tiers—analytical
  bounds and predictive/simulation pre-screening, in-process hot-reload and warm-service reuse, and progressive cascade
  screening before full evaluations—while scaling many-agent concurrency into orthogonal exploration and timely synthesis
  without shared-context bloat, duplicate collisions, or queue stalls.
- Cost: treat LLM tokens and experimental compute as scarce budgets—keep prompts and cross-turn contexts compact, read
  detailed records and transcripts on demand, preserve prompt-cache locality, and resolve analytically or
  offline-verifiable questions on saved artifacts and zero-hardware call-chain checks before spending live hardware time.

## Architecture and Ownership Boundaries

Trace the complete execution and cleanup path across owning modules before editing:

- `src/forersi/cli/`, `main.py`: CLI argument parsing, validation, and top-level command dispatch. Keep argument
  parsing separate from runtime execution.
- `src/forersi/sessions/`: Detached workflow host startup and resume/standby orchestration (`host.py`), per-session
  file locks, and SQLite-backed session storage bindings (`manager.py`: `list`, `stop`, `delete`).
- `src/forersi/workflow_runtimes/`: Workflow-neutral discovery and loading (`loader.py`: `forersi.workflows` entry
  points, workflow directories containing `workflow.py`, `<file.py>[:ClassName]`, and `module:ClassName` targets),
  scheduling, workgroups, step tool tracking, shared reusable cache, and session stores (`BaseWorkflow`, `SharedCache`,
  `WorkflowRunner`, `BaseAgent`, `Workgroups`, `AgentScheduler`, `Task`, `ExplorationPool`, `ExperimentReport`,
  `WatchdogReports`, `KnowledgeBase`, `trajectory_digest`). Do not place workflow-specific prompts or role policies here.
- `src/forersi/task_workflows/`: Built-in Layer-1 task workflows (`DefaultWorkflow` in `task_workflows/default/` and
  `InferenceWorkflow` in `task_workflows/inference/`).
- `src/forersi/rsi_workflows/`: Parallel built-in Layer-2 RSI workflows that supervise and improve task workflows
  (`DefaultRsiWorkflow`, `--workflow rsi-default`, organized cleanly inside `rsi_workflows/default/`).
- `src/forersi/agent_runtimes/`: Thin adapters over native agent CLIs (`pi`, `codex`, `claude_code`, `antigravity`),
  authentication and installation checks, cross-harness token usage and model pricing (`usage.py`, `usage_store.py`,
  `pricing.py`, and per-adapter `<adapter>/usage.py`), and the loopback MCP tool host (`tool_mcp.py`, `tool_stdio.py`).
  Keep harness-specific flags, transcripts, and turn hooks inside each adapter.
- `src/forersi/reporting/`: Live `report.md` and `explorations/frontier_brief.md` rendering, baseline comparisons,
  and progress charts.
- `src/forersi/ui/tui/`: Terminal workspace orchestration (`TuiRunner`) and the Textual `Work progress` viewer.
  Viewers read session stores without mutating workflow state.
- `terminal/`: Built-in Rust terminal multiplexer and workspace server. `terminal/vendor/` holds vendored upstream
  crates and patches; do not place ForeRSI-specific logic in vendored trees.

## Code and Design Principles

- Design the end-to-end execution process and module boundaries upfront—applying the exact same architectural elegance
  bar across Layer-1 task codebases, Layer-2 RSI workflow candidates, and Layer-3 ForeRSI infrastructure: before
  writing or editing code or prompts, map out how data, state, and control flow from entry to completion, give every
  lifecycle, resource, default, and state transition a single clear owner, and verify strict necessity before adding any
  hook, state field, stage, tool, or configuration surface. Never rush straight into reactive code edits, monolithic
  flat files, cumulative patch-stacking, runtime monkey-patches, wrapper shims, or appended prompt walls—neither in
  ForeRSI itself, nor in candidate workflows authored by `Supervisor`, nor in task workspaces authored by `Explorer`;
  integrate changes cleanly into cohesive owning modules, delete superseded paths as you evolve, and enforce process
  clarity and structural elegance during independent `Checker` reviews across both Layer 1 (`publish=true`) and Layer 2
  (`promote_candidate` / `finish`).
- Keep `workflow_runtimes` workflow-neutral and `agent_runtimes` thin over native CLIs. Expose public SDK symbols
  lazily through `src/forersi/__init__.py`, delete superseded code, fields, or helpers with no consumer, and do not add
  legacy module, config, or protocol compatibility shims (bind CLI aliases `forersi`, `fore-rsi`, and `frsi` solely in
  `pyproject.toml`).
- Keep task workflows (`task_workflows/`) and RSI workflows (`rsi_workflows/`) parallel and unified on the same runtime
  stores, and keep inner runtime supervision orthogonal to outer workflow iteration: an RSI workflow (`--workflow
  rsi-default`, `DefaultRsiWorkflow` in `rsi_workflows/default/`) is an ordinary workflow operating on a read-only
  workflow source directory as its `#0` codebase and producing `mature` candidate workflow directories
  (`workspaces/<id>-<name>/` containing `workflow.py`, optional sibling `.py` modules, `prompts/`, and
  `knowledge_base/`). Organize multi-role workflow packages cleanly into `agents/<role>/{agent.py,tools.py}`,
  `subflows/`, `prompts/`, and `knowledge_base/` rather than scattering flat files across the workflow root, and use
  unified `task` / `rsi` naming (`task_workflows/`, `rsi_workflows/default/` -> `rsi-default`) instead of mixing
  `meta` and `evolve` labels. Any candidate workflow directory must run identically standalone via `--workflow <dir>`
  and when hot-switched onto a live session (archiving the prior inner workflow under `runtime/workflow_archive/`,
  preserving in-flight nodes on their starting snapshot, and rolling back in `<1ms` on unhandled hook or template
  faults). When starting or continuing a task from prior sessions (`--reference`), seed `#0` directly from the
  strongest verified node (reconstructing reclaimed checkouts from `workspace.patch` when needed and skipping redundant
  `#0` re-benchmarking) rather than restarting from scratch. `Watchdog` supervises faithful execution within the active
  inner session (branch nudges, synthesis/direction requests, and empirical `knowledge_base/` curation), whereas
  iterating a workflow directory upgrades working architecture (`effective_team_roles`, `explorer_quota_cap`),
  mechanisms (`validate_direction_submission`, `validate_exploration_submission`, `validate_experiment_report`,
  `validate_conclusion_submission`, `extra_role_tools`, `effective_watchdog_interval_seconds`, sibling `.py` modules,
  `.j2` overlays, and `knowledge_base/`), and harness/turn mechanics (`harness`, `model`, `effort`, `max_subagents`,
  `role_conversation_reset_tokens`) without maintaining a parallel state machine or manifest wrapper.
- Keep MCP tools minimal: agents already have native Bash execution, file read/write/edit, and Python invocation.
  Register MCP tools only for transactional workflow state transitions, cross-workgroup wakeups, shared session store
  writes, and deterministic workflow preflight—never add MCP wrappers around CLI commands (`forersi run --detach`,
  `forersi stop`, `forersi resume`), control files (`runtime/.workflow-switch`), workspace file copies, or log/source
  inspection that agents can run directly in Bash or Python.
- Keep built-in role prompts grounded in first-principles reasoning rather than illustrative examples from discussion:
  never hard-code named optimization recipes, fixed trick catalogs, or a single analytical formula as exhaustive review
  or exploration criteria, as prescriptive examples anchor and narrow downstream agent creativity.
- Respect workflow SDK contracts: register every role in `BaseWorkflow.agent_roles`, accept
  `(self, agent_name, workgroup, agent_config, *, workflow)` in `BaseAgent` subclasses, and set `self.system_prompt`
  in `__init__` before the scheduler starts the native pane. Bind private tool dependencies with `register_agent_tool`
  and guard step submissions with `BaseAgent.require_tool_submission`.
- Validate inputs at the owning boundary (`cli/validation.py`, Pydantic submission models, or MCP tool handlers
  raising `ToolError`). Catch only errors the caller can handle; do not mask broken invariants with silent defaults.
- Use `from loguru import logger` configured via `logging.py` for Python diagnostics. Keep normal command outputs on
  stdout and usage errors on stderr.
- Keep cross-platform stdio, process, and packaging boundaries explicit: configure Python entry points and subprocess
  text pipes as UTF-8 (`configure_utf8_stdio()`, `encoding="utf-8"`) so piped CLI output and embedded TUI panes never
  fall back to legacy Windows codepages (`cp1252`/`cp936`) when `PYTHONUTF8` is unset; keep Windows hook/status-line
  commands quote-free, background control subprocesses windowless (`CREATE_NO_WINDOW`), and headless CLI trees bound to
  a Job Object; and keep `MANIFEST.in`, `[tool.setuptools.package-data]`, `setup.py` `data_files`, and CI path filters
  synchronized whenever adding templates, companion scripts, or compile-time Rust assets (`include_bytes!`, such as
  `docs/assets/*.png`).
- Keep only genuine top-level entry points and shared configuration (`main.py`, `__main__.py`, `config.py`,
  `logging.py`, `__init__.py`) at `src/forersi/`; group subsystem modules into cohesive subpackages (`cli/`,
  `sessions/`, `workflow_runtimes/`, `task_workflows/`, `rsi_workflows/`, `agent_runtimes/`, `reporting/`, `ui/tui/`).
- Order every module and class from the primary flow downward: place state-owning classes and main entry/orchestration
  methods first so low-level helpers, SQL mappers, rollback routines, coordinate math, and auxiliary UI widgets never
  bury the core logic. Name functions and methods directly without leading underscores (`rollback_failed_launch`, not
  `_rollback_failed_launch`); express public surfaces through explicit `__all__` exports and module layout, reserving
  leading underscores for Python special methods (`__init__`, `__getattr__`) or required third-party framework hooks.
- Add the Apache-2.0 SPDX header to new first-party source and script files. Write clear English docstrings on every
  public function and stage-owning helper stating purpose, caller, outputs/side effects, and invariants—never strip
  substantive docstrings down to bare stubs. Include compact ASCII flow diagrams (`-->`, `+--`, `+->`) in the
  docstrings of multi-stage workflow, subflow, turn-loop, and session-lifecycle functions, and add brief `# Stage:` or
  invariant comments ahead of subtle phase transitions.

## Development Workflow

- Editable installation from the repository root uses `uv tool install --python 3.13 -e .`. Python edits under
  `src/forersi/` apply immediately; re-run `uv tool install --python 3.13 --reinstall -e .` after changing
  `pyproject.toml`, `setup.py`, or Rust files under `terminal/`.
- Each workflow run binds its `--session` name to `<output-dir>/<session>/` (default `./outputs/<session>/`) in the
  user session index while sharing reusable assets across sessions under `--cache-dir` (default `./cache/`). Stopped or
  completed sessions can be inspected via `forersi --session <name>` or resumed via `forersi resume --session <name>`;
  pick a fresh session name for isolated test runs and clean up temporary sessions with `forersi delete --session <name>`.
- Base branches and pull requests directly on `main` unless maintainers specify otherwise. External contributors use forks;
  when opening a PR in the main repository with maintainer write access, use one short-lived branch per PR (no bridge
  or refresh branches) and delete the head branch once merged or closed.
- Keep each PR focused on one responsibility, write Conventional Commit-style English commit messages and PR titles
  (`feat(scope): ...`, `fix(scope): ...`, `refactor(scope): ...`, `docs: ...`, `ci: ...`, `chore: ...`), and format PR
  descriptions with [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md) or
  [.github/PULL_REQUEST_TEMPLATE_zh.md](.github/PULL_REQUEST_TEMPLATE_zh.md) (keeping `TLDR`, `Purpose`, and
  `Validation`, removing inapplicable sections, separating motivation from implementation details, and reporting only
  commands and environments that actually ran without raw log dumps). Never commit credentials, personal absolute
  paths, or local runtime outputs and caches (`outputs/`, `cache/`, `build/`, `dist/`).

## Documentation Principles

Write documentation for the final-state user or developer, organized with headings, clear paragraphs, lists, code
blocks, and tables. Do not use bold emphasis.

Give each document a single responsibility instead of piling caveats onto reference pages:

- `README.md` / `README_zh.md`: Project overview and one clean default Quick Start path.
- `docs/guide.md` / `docs/guide_zh.md`: Task authoring, workflow concepts, team tuning, and interpreting results.
- `docs/cli.md` / `docs/cli_zh.md`: Concise command, flag, and session lifecycle reference.
- `docs/workflows.md` / `docs/workflows_zh.md`: Workflow runtime architecture, `DefaultWorkflow`, and custom SDK guide.
- `CONTRIBUTING.md` / `CONTRIBUTING_zh.md`: Editable setup, package map, verification, distribution builds, and PRs.
- `docs/code-style.md` / `docs/code-style_zh.md`: Module layout, core-logic-first ordering, docstrings, ASCII flow
  diagrams, error handling, and documentation standards.
- `docs/ci-cd.md` / `docs/ci-cd_zh.md`: End-to-end session verification (`verify_e2e.py`), single-job CI check, and
  multi-platform wheel/sdist CD architecture.

Write direct, self-explanatory plain language and eliminate redundancy across conversations, documentation, prompts,
task files, comments, and PR descriptions:
- Never invent numbered slogans, insider shorthand, metaphorical labels, or academic buzzwords (such as
  "three-yardstick", "three-gate", "forensic x-ray", "isomorphic substrate", or "counterfactual replay") when plain
  everyday words state the exact meaning on first read.
- State each fact or rule once in its single owning section (linking rather than repeating it elsewhere), keep internal
  function/hook/control-file details out of top-level `README` overviews, subtract overlapping clauses and nested
  parenthetical piles when editing so revisions get shorter and clearer rather than longer, and avoid defensive
  disclaimers or machine-like phrasing.
- Author native prose directly in each language rather than translating sentence by sentence: keep English and `_zh.md`
  files aligned in behavior, commands, flags, API names, and paths, while writing `_zh.md` directly in natural,
  idiomatic native Chinese short sentences—never literal English-syntax translationese ("翻译腔"), front-loaded modifier
  chains, or superfluous English glosses in parentheses.

## Validation, Testing, and Two-Pass Review

Follow [docs/ci-cd.md](docs/ci-cd.md) for testing and CI/CD discipline: keep verification coarse-grained, necessary, and
concise. Compare sibling workflows and verification targets in the repository/monorepo before designing new automation.
Verify one unified end-to-end session lifecycle (`forersi` CLI, `forersi-terminal` workspace, loopback MCP,
`ExplorationPool`, `report.md`, `Work progress`, and teardown) rather than splitting into multiple synthetic sessions or
preflight file/symbol-existence checks. Keep routine CI on a single Linux job reusing warm caches (reserving multi-OS
matrices for release CD), never invoke paid external LLM APIs in automated tests or CI, never add micro-unit tests or
mocks, and do not add permanent CI jobs, matrices, or blocking merge checks without maintainer review. Before modifying
CI/CD, packaging, or cross-platform runtime paths—or cutting a release—check recent failed Actions runs
(`gh run list --status failure`) and prior Windows/macOS bugfix PRs so solved platform traps are not reintroduced, and
dry-run multi-platform builds via `release.yaml` (`workflow_dispatch`) before pushing an immutable `vX.Y.Z` tag on
`main`.

Before reporting completion or committing, read and verify code across four dimensions—never relying on diff-only reading,
directory-filtered searches, or 1-node happy-path checks—and perform two full review passes over the final diff:

1. Functional, schema, and cold-branch pass: Read complete owning modules, exact Pydantic/dataclass/class schemas
   (verifying what every field means across state transitions such as `--reference` `#0` promotion, multi-stage
   iteration, and live overlay switch), and unfiltered repo-wide callers across code, prompts, tasks, and docs (`rg`
   from the repo root without omitting top-level files). Explicitly trace cold threshold guards (`if settled >= 2`),
   `except`/`finally` rollback paths, dict `.keys()` vs `.values()` iterations, concurrent file rotations, OS-invariant
   process/descriptor teardown order, clean-room tool fallbacks, and UTF-8 / Windows `.cmd` / Job Object boundaries,
   backing code reading with whole-package static type/attribute checking (`uv run --with ty ty check src/forersi` and
   `preflight_workflow_directory`).
2. Outcome, structural deletion, and maintainability pass: Simulate end-to-end execution on a real multi-hour run to
   confirm the change actually solves the bottleneck rather than adding surface lint gates; collapse redundant workflows,
   CI jobs, stages, synthetic test sessions, or shell wrappers into the smallest cohesive implementation; eliminate paid
   API or unnecessary matrix spend; and check ownership boundaries, API minimalism, naming, docstrings, link accuracy,
   clean top-level `README`s free of internal implementation dumps, bilingual alignment, and repository hygiene.

Run the checks covering your changes locally before pushing or opening/updating a PR and report the actual results:

- `pre-commit run --all-files` (enforces 3-OS `Linux` + `macOS` + `Windows` `cargo clippy --tests` parity whenever `terminal/` changes)
- Clean-room packaged wheel verification matching CI (`uv build --wheel --out-dir dist && uvx twine check --strict dist/*.whl` followed by `cd /tmp && uv run --isolated --no-project --python 3.13 --with <repo>/dist/*.whl python -P <repo>/scripts/verify_e2e.py`, which strips ambient developer `PATH` entries inside the sandbox)
- `forersi --help` and `forersi --version`, plus end-to-end execution of any additional CLI commands, workflow loading paths, or session actions affected by the change

## Review Guidelines

When reviewing pull requests, treat violations of the following repository invariants as actionable review findings (skip vendored crates under `terminal/vendor/`):

- Architecture and dead code: Flag ForeRSI logic placed in `terminal/vendor/`, domain-specific policy placed in `workflow_runtimes/`, redundant MCP wrapper tools around operations agents can run directly via native Bash/Python/file tools, flat scattered files inside multi-role workflow packages, mixed `meta`/`evolve` naming instead of `task_workflows` / `rsi_workflows`, low-necessity hooks or patchwork flags, workflow-loading changes that break standalone-directory / live-switch symmetry or introduce parallel state machines, legacy compatibility shims, duplicated parsers/helpers, unused symbols or translation strings, and superseded code paths not deleted with their consumer.
- Ordering, naming, and headers: Flag helpers or auxiliary widgets placed above a module's primary class or entry point, leading-underscore names (`_foo`) on functions/methods/classes/globals, missing Apache-2.0 SPDX headers on new first-party files, and PR/chat history left in comments or docstrings.
- Prompts, docs, and tests: Flag coined buzzwords, numbered slogans, insider shorthand, or opaque metaphors where plain everyday language states the exact meaning; stiff literal English-to-Chinese translationese ("翻译腔", front-loaded modifier chains, or gratuitous English parenthetical glosses) in `*_zh.md` instead of natural native Chinese; internal implementation details stuffed into `README` overviews; duplicated explanations or nested parenthetical walls stuffed into existing sentences; repetitive or multi-thousand-character run-on prompt blocks; prompt/context changes that unnecessarily inflate token spend or route analytically/offline-resolvable checks onto expensive live experiments; bold emphasis (`**...**`) in Markdown docs; user-visible doc edits missing their paired `*_zh.md` / English update; and micro-unit tests, mocks, or paid external API calls in automated tests/CI.

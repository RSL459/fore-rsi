<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI Code Style

English | [简体中文](code-style_zh.md)

This guide defines subpackage boundaries, module ordering, typing and concurrency contracts, Rust terminal and SQLite invariants, docstrings, `.j2` workflow prompts, and our zero-new-unit-test verification standard across ForeRSI.

For documentation and website prose rules, see [docs/doc-style.md](doc-style.md). For self-review and PR review standards, see [docs/code-review.md](code-review.md). For local setup and verification commands, see [CONTRIBUTING.md](../CONTRIBUTING.md).

## Subpackage boundaries and single natural state ownership

Keep `src/forersi/` and `terminal/` structured so every piece of mutable state has one obvious owner:

- Top-level package entry points: keep only entry points, shared config, logging setup, lazy SDK exports (`__init__.py`), and PEP 561 typing metadata (`py.typed`) at `src/forersi/`. Place subsystem implementations inside their owning subpackages (see the directory table in [CONTRIBUTING.md](../CONTRIBUTING.md)).
- Workflow-neutral runtime boundaries: keep `workflow_runtimes/` neutral across workflows with zero workflow-specific or repo-specific policy leaks, and keep `agent_runtimes/` focused on thin native CLI adapters. Keep `ui/tui/` and `ui/web/` viewers strictly read-only over session stores, and never put ForeRSI business logic inside `terminal/vendor/`.
- Cohesive built-in workflow packages: give each built-in workflow package under `src/forersi/workflows/` its own `workflow_name` and sibling `README.md`; keep its entry module, declarative state/driver modules, tool definitions, and `prompts/` cohesive inside that package while mounting shared read-only knowledge packages from top-level `knowledge/` via `BaseWorkflow.knowledge_bases`.
- Loopback MCP scope: register loopback MCP tools strictly for transactional workflow state transitions, cross-workgroup wakeups, and shared store writes. Leave shell commands and file edits to each agent's native CLI tools.

Before refactoring or deleting code, inspect `git log -S/-L`, related GitHub Issues and PRs, and packaged `knowledge/` notes so ForeRSI's hard-won architectural strengths and physical safeguards (cross-platform process cleanup, four-harness protocols and compaction billing, quota failover, CoW isolation, and `< 1 ms` `.workflow-switch` rollback) are cherished and preserved intact. Polish code and reader-facing bilingual documentation together in the same cut, walking updated pages from a newcomer's perspective so every command runs and every concept reads clearly in 10 seconds. When replacing an implementation, trace every reference with repo-wide `rg` and `ty check`, deleting superseded paths and shims in one net subtraction while pruning unused `__all__` exports and empty `__pycache__` directories.

## Official framework tutorials and native idioms

Before writing, refactoring, or reviewing code, study the current major version's official tutorial and architecture guide for the language and frameworks touched, and verify external model, CLI, or API behavior with minimal-cost firsthand probes rather than trusting vague memory or stale comments. Prefer native declarative mechanisms over hand-rolled imperative glue or monkey-patching private framework methods:

| Stack | Idiomatic pattern in ForeRSI | Anti-pattern to reject or refactor |
| --- | --- | --- |
| Python 3.13 | `dataclass(frozen=True, slots=True)`, structural `typing.Protocol`, explicit `__all__` paired with PEP 8 `_name` private internals | Deep single-consumer ABC trees, parallel mutable dicts across modules, or shallow single-caller wrappers |
| Textual 8 | Standalone `.tcss` stylesheets, `reactive` attributes with `watch_*`, typed `ModalScreen[T]` returning results via `dismiss`, and `@work` background workers for disk or SQLite reads | Monkey-patching private Textual methods, synchronous main-loop SQLite polling that rebuilds widget trees, or prefix-parsed string button IDs |
| Pydantic v2 and SQLite | `BaseModel` and `TypeAdapter` validation at boundaries and JSON columns over WAL-mode SQLite transactions | Repeated hand-written dictionary coercion loops and duplicate connection wrappers |
| Jinja2 and visuals | Template inheritance (`extends`, `include`) and macros for prompts and structured prose, plus firsthand inspection of rendered `1440px` and `375px` images | Multi-hundred-line Python string-concatenation prompt builders or unverified blind UI/chart edits |
| Rust (`terminal/`) | Tokio cancellation-safe persistent stream buffers and Serde derived schemas | Holding a synchronous `MutexGuard` across `.await` or placing ForeRSI logic inside `terminal/vendor/` |

## Core logic at the top and orthogonal cohesion

Order every file from primary orchestration down to supporting helpers so readers meet the main flow on screen 1:

1. SPDX license header and a concise module docstring stating what state or boundary the file owns.
2. Imports, constants, and typed domain data structures (prefer `dataclass(frozen=True, slots=True)`, Pydantic models, and structural `typing.Protocol` interfaces over untyped dicts or deep ABC inheritance trees that cause circular imports).
3. Primary state-owning classes and public entry functions, separating read-only queries from state mutations.
4. Stage helpers, SQL or serialization routines, rollback cleanup, and pure computation helpers.

Follow orthogonal cohesion rather than arbitrary line-count caps inside classes and across files:

- Public entry points first: place `__init__` and primary public methods above internal stage helpers, callbacks, and formatters.
- Clear unabbreviated names and PEP 8 private boundaries: write complete English domain names, and follow Python PEP 8 single-leading-underscore `_name` for genuinely module-private helpers, constants, and internal class state attributes (such as `self._lock`) so public SDK symbols exported in `__all__` stay clearly distinct from internal implementation details. Replace positional boolean flags and multi-boolean state flags with keyword-only parameters or orthogonal lifecycle enums.
- Split along orthogonal responsibilities: keep state machines and lifecycle steps that change together in one single-owner module. Split files only along orthogonal responsibilities (such as worker scheduling versus declarative `StateGraph` drivers, or SQLite persistence versus read-only UI views). Never slice sequential steps by arbitrary line or parameter counts into shallow single-caller micro-helpers (with or without leading underscores), leave one-line forwarding wrappers on host classes, pass parallel mutable dicts across modules, or add reverse host callbacks.
- Conciseness is not compression: cut redundant wrapper layers, dead branches, and obsolete shims, never readability. Do not code-golf multiple unrelated assignments onto one line, cram deeply nested comprehensions into 180-character one-liners, or strip invariant comments and docstrings.

## Concurrency, SQLite transactions, and Rust terminal boundaries

- Boundary parsing and loud failures: reject invalid CLI flag combinations in `cli/validation.py` with exit code `2`, writing normal output to standard output, usage errors to standard error, and diagnostics via `from loguru import logger`. Raise `ToolError` inside MCP handlers when an agent should correct its input in the same turn, and never mask broken invariants behind broad `except` blocks or silent empty defaults.
- Structured concurrency and bounded waits: acquire and release subprocess trees, file locks, temporary worktrees, and loopback servers in the same lexical scope. Bind every wait, reconnect, or cleanup loop to both a monotonic overall deadline and a cancellation flag, and never call blocking subprocesses or heavy synchronous I/O directly inside `async def` coroutines.
- SQLite concurrency invariants: configure `lineage.sqlite3` and session-registry connections outside transactions with `WAL` mode and `synchronous=NORMAL`, plus explicit busy timeouts and foreign-key enforcement. Acquire immediate write locks on mutating transactions to avoid read-to-write upgrade deadlocks, and close read cursors promptly so WAL checkpoints are never starved.
- Rust `terminal/` cancellation safety: read multiplexed socket or pipe streams into persistent buffers and detect partial frames on peer EOF; never hold a synchronous `MutexGuard` across suspension points. Verify live peer reachability and socket ownership identity (`dev/ino` on Unix or instance markers on Windows) before unlinking stale endpoints so crash recovery is idempotent.

## Docstrings, comments, and ASCII flow diagrams

### Function docstrings

Write an English docstring on every public function and every stage helper that owns a subprocess handshake, database transaction, lock transition, or non-obvious invariant. State four points concisely:

- Purpose: what decision, stage, or transformation the function performs.
- Caller: which CLI command, workflow stage, or runtime invokes it.
- Output and side effects: return value plus any in-memory or on-disk mutations.
- Failure invariants: lock ordering, slot reservation, cancellation, and what stays clean on rollback.

### ASCII lifecycle diagrams

Include a compact ASCII flow diagram (`-->`, `+--`, `+->`) in the docstring of multi-stage workflows, state-driver loops, turn-submission loops, cross-process handshakes, and session startup/stop/resume routines:

```python
async def run_new_workflow(config: Config, terminal: TuiRunner, arguments: Sequence[str]) -> None:
    """Validate a new session, prepare CLI credentials, and start the detached workflow host.

    Called by `forersi.main.main` when launching a brand-new workflow session.

    Startup flow:
        lock session name --> validate workflow & unused session/terminal records
                          --> install & authenticate selected CLI backend on foreground TTY
                          --> start terminal server --> bind storage --> prepare Work progress pane
                          --> spawn detached host --> wait for workflow.json --> release lock
        [any startup error] --> stop newly started terminal & unbind storage (rollback_failed_launch)
    """
```

### Inline comments

Place brief `# Stage:` or invariant comments before phase transitions, lock-scope changes, and recovery branches where syntax alone does not show ordering constraints. Omit line-by-line narration of ordinary syntax, comparisons with deleted code, and review chatter.

## Workflow `.j2` prompts and built-in knowledge

Workflow `.j2` templates and packaged `knowledge/` articles are executable workflow source code:

- Prompt caching vs turn context: keep prompt-cached `system.j2` templates focused on durable role responsibilities, directory contracts, and state invariants. Keep per-turn `<step>.j2` templates focused on live turn paths, submission schemas, and clear causal principles.
- Positive expectations over negative ban walls: write charters, stage prompts, and handoff briefings around positive goals (whose problem is solved, what genuine victory looks like, which low-resistance shortcuts only fake compliance, and healthy pacing against target and budget, inviting brief intent-and-shortcut restatements at drift-prone starts) instead of piling on negative keyword ban walls. Whenever hard guards protect irreversible external actions, locks, billing, or read-only isolation, state the protected physical invariant plainly.
- Single source of truth: maintain cross-layer mechanistic principles once under `workflows/principles/`, domain references and methodology articles in `knowledge/`, and deterministic state guards in Python workflow code. Never hard-code single-incident patches, arbitrary magic numbers, or backend-specific filenames into general prompts.

## Verification: simple practical end-to-end closed loop and full-module causal logic check (zero new unit tests)

ForeRSI enforces high-signal verification and rejects superficial unit-test bloat:

- Zero new isolated unit tests: routine development and refactoring do not add isolated function or class unit tests to `tests/`, hand-craft fake JSON or stream payloads, mock internal helpers, or assert regexes against source text.
- Ephemeral real-data probes: when debugging transcript parsers, SQLite/Git lineage, terminal multiplexing, or prompt rendering, run `< 2 s` one-off diagnostic probes directly against real on-disk session data, real database copies, or real subprocesses, and delete those temporary scripts before committing.
- Simple practical end-to-end suite: `uv run --no-sync python scripts/verify_local.py` builds the real wheel and exercises CLI dispatch, loopback MCP, SQLite/Git lineage, `.workflow-switch` fault rollback, built-in terminal lifecycle, and report/UI rendering in an isolated sandbox outside the repository (zero paid LLM API calls, hard overall deadlines on every wait loop), pruning obsolete test code whenever code is simplified.
- Full-module causal logic checks: read complete modified modules and their upstream callers and downstream consumers on disk end to end, tracing state ownership, cancellation safety, transaction boundaries, and all symmetric lifecycle modes (`run`, attach/standby/resume, and `--reference` across 4 harnesses and 3 OSes). Self-reviews, blind `Checker` reviews, and PR reviews never ask for unit tests and require deleting newly added unit-test bloat.

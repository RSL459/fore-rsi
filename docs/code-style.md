<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI Code and Documentation Style

English | [简体中文](code-style_zh.md)

This guide defines the module structure, code readability, commenting, error handling, and documentation standards for ForeRSI. It complements [CONTRIBUTING.md](../CONTRIBUTING.md), which covers local setup, verification commands, and pull request workflow.

## Package and module layout

Keep the package hierarchy navigable without opening every file:

- Root entry points only: Keep genuine top-level entry points and shared process configuration (`main.py`, `__main__.py`, `config.py`, `logging.py`, and lazy SDK exports in `__init__.py`) at `src/forersi/`. Do not scatter subsystem modules across the package root.
- Cohesive subpackages: Group modules that share a domain or lifecycle into dedicated subpackages (`cli/`, `sessions/`, `workflow_runtimes/`, `task_workflows/`, `rsi_workflows/`, `agent_runtimes/`, `reporting/`, `ui/tui/`). Keep built-in Layer-1 task workflows (`task_workflows/default/`, `task_workflows/inference/`) and Layer-2 RSI workflows (`rsi_workflows/default/`) parallel in naming and structure, organizing each multi-role workflow into `workflow.py`, `agents/<role>/{agent.py,tools.py}`, `subflows/`, `prompts/`, and `knowledge_base/` rather than scattering role files at the workflow root.
- Sharp ownership and minimal MCP tools: Keep `workflow_runtimes/` neutral to concrete workflows, keep `agent_runtimes/` as thin adapters over native CLIs, and keep `ui/tui/` viewers read-only over session stores. Bind MCP tools only for transactional workflow state transitions, cross-workgroup wakeups, and shared session store writes; do not wrap CLI launches, directory copies, file edits, or local scripts that agents can execute directly via native Bash, Python, and file tools. Do not place ForeRSI-specific business logic inside vendored trees under `terminal/vendor/`.
- Upfront process design and thorough code reading across layers: Design the end-to-end execution flow, state transitions, and minimal interfaces before writing code—applying the exact same bar to ForeRSI's runtime, candidate workflows in `rsi_workflows/`, and target codebases modified during `task_workflows/` runs. When reading or reviewing code, read complete owning modules, exact class and Pydantic/dataclass schemas (checking field meanings across state transitions such as `--reference` `#0` promotion and multi-stage iteration), unfiltered repository-wide callers across code/prompts/tasks/docs, and cold threshold (`if count >= 2`) or `except`/`finally` teardown branches, pairing manual tracing with static type and attribute checks (`ty check` and `preflight_workflow_directory`) rather than inspecting diff hunks or single-node happy paths alone. Keep creation, publication, and teardown of each lock, subprocess, workgroup, and file artifact with a single owner, refactor overlapping paths cohesively rather than bolting on flags or AST-linter prompt rules, and delete superseded code paths, fields, and helpers when their consumer is removed.

## Core logic first

Organize every module and class from the primary flow down to supporting details so readers never have to scroll past low-level plumbing to find what the code actually does:

1. SPDX license header and a concise module docstring stating the file's responsibility.
2. Module imports, shared constants, and domain type declarations.
3. Primary state-owning classes and main orchestration or entry-point functions.
4. Stage helpers, serialization or SQL mapping routines, rollback plumbing, coordinate layout calculations, and auxiliary UI widgets.

Apply the same top-down ordering inside every class:

- Place `__init__` and core public entry methods (such as `run`, `run_workflow`, `request_submission`, `send_message`, or `compose`) at the top of the class.
- Place stage helpers, event handlers, and formatting routines below the primary methods, grouped with clear section dividers when a class spans distinct lifecycle phases.
- Give functions and methods direct domain names without leading underscores (for example `rollback_failed_launch` rather than `_rollback_failed_launch`). Express public versus internal boundaries through explicit `__all__` exports, subpackage layout, and top-down ordering; reserve leading underscores for Python special methods (`__init__`, `__getattr__`) or third-party framework hooks that mandate them.
- Extract a helper when it owns a meaningful stage, state invariant, or reusable calculation—not to hide sequential orchestration behind chains of thin forwarding wrappers.
- Review any first-party file exceeding 300 effective code lines or function exceeding 150 effective code lines (excluding blank lines, pure comments, and docstrings) to verify that responsibilities remain cohesive and readable.

## Function contracts, comments, and ASCII flow diagrams

Code must be easy for humans to read in one pass. Do not strip docstrings down to bare stubs, and do not pad comments with vague filler.

### Function docstrings

Every first-party public function—and every helper function that owns a complete stage, subprocess handshake, transaction, or non-obvious invariant—must have a clear English docstring stating:

- Purpose: what decision, stage, or transformation the function performs.
- Caller or consumer: which command, workflow stage, or runtime invokes it.
- Output and side effects: what it returns, mutates in memory, or persists on disk.
- Lifecycle invariants: lock ordering, slot reservation, cancellation behavior, or what remains clean on failure.

### ASCII workflow and lifecycle diagrams

Multi-stage workflows, subflows, agent-turn submission loops, cross-process handshakes, and session startup/stop/delete functions must include a compact ASCII flow diagram (`-->`, `+--`, `+->`) in their docstring so maintainers can see stages, branches, and rollback paths at a glance:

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

### Structural comments inside functions

- Add short `# Stage:` or invariant comments ahead of major phases, lock-scope transitions, and subtle recovery branches to explain why two steps run in that order or who releases a resource after a handoff.
- Do not narrate obvious syntax line by line, compare against deleted code, or leave PR/review discussion history in comments.

## Error handling and diagnostics

- Validate at the owning boundary: Reject invalid CLI combinations in `cli/validation.py` (exit code `2`), validate structured agent inputs through Pydantic models, and raise `ToolError` in MCP tool handlers when an agent should correct and retry its submission.
- Surface broken invariants: Catch only exceptions the caller can handle or roll back cleanly. Never replace missing required state or unexpected failures with silent empty defaults.
- Separate output streams: Emit Python diagnostics through `from loguru import logger` configured via `logging.py`. Write explicit command results (`forersi list`, `--version`, `stopped session ...`) to `stdout` and usage errors to `stderr`.

## Documentation standards

Write documentation for the reader operating or extending the finished system, not as an incremental log of PR caveats:

- One responsibility per page:
  - `README.md`: Project overview and one clean default path from install to running, inspecting, and stopping a task.
  - `docs/guide.md`: Task authoring, backend authentication, steering a running team, and reading `Work progress` and `report.md`.
  - `docs/cli.md`: Concise command, flag, exit-code, and session-directory reference.
  - `docs/workflows.md`: Runtime architecture, `DefaultWorkflow` stages, and custom Python workflow SDK guide.
  - `tasks/*.md`: Task-specific goals, constraints, resource budgets, team quotas, and launch/evaluation commands—do not repeat workflow rules already enforced by built-in role prompts.
  - `CONTRIBUTING.md` and `docs/code-style.md`: Development workflow, verification checks, and engineering standards.
- Plain, non-redundant prose: Start with the shortest runnable path and concrete outcomes. Never invent numbered slogans, insider shorthand, metaphorical labels, or academic buzzwords across docs, prompts, task files, comments, or PR descriptions when plain everyday words state the exact meaning on first read. Keep internal function, hook, and control-file details out of top-level `README` overviews; state each rule or fact once in its single owning page (linking rather than duplicating it elsewhere); delete overlapping clauses and nested parenthetical piles instead of stuffing additions into old sentences; and omit defensive disclaimers or stiff machine-like phrasing.
- Clean formatting without bold emphasis: Structure pages with headings, paragraphs, lists, code blocks, and tables. Do not use bold emphasis in Markdown prose or lists.
- Native English and native Simplified Chinese: Update `*.md` and `*_zh.md` together with reciprocal language links at the top. Keep commands, flags, API names, and paths identical while authoring each file directly in natural, idiomatic prose for that language—write Chinese pages directly in crisp native Chinese short sentences rather than translating English syntax word for word ("翻译腔"), stacking front-loaded modifier clauses, or adding unnecessary parenthetical English glosses.

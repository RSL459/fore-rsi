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
- Cohesive subpackages: Group modules that share a domain or lifecycle into dedicated subpackages (`cli/`, `sessions/`, `workflow_runtimes/`, `workflows/`, `agent_runtimes/`, `reporting/`, `ui/tui/`, `utils/`). Partition built-in workflows into `workflows/{task,rsi,maintain,sidecar}/`, self-declaring `workflow_name` on each concrete workflow class, and organize each package into `workflow.py`, `agents/<role>/{agent.py,tools.py}`, `subflows/`, `prompts/`, and `knowledge_base/` rather than scattering role files at the workflow root.
- Sharp ownership and minimal MCP tools: Keep `workflow_runtimes/` workflow-neutral, keep `agent_runtimes/` as thin CLI adapters, and keep `ui/tui/` viewers read-only over session stores. Bind MCP tools only for transactional workflow state transitions, cross-workgroup wakeups, and shared store writes; do not wrap operations agents already run directly via Bash, Python, or file tools, and keep business logic out of `terminal/vendor/`.
- Logic-first value judgment: Having callers and tests only proves code is wired in, not that it adds value. Trace the end-to-end execution path to confirm every module, hook, and state field delivers clear payoff on quality, speed, or resource cost, and remove bespoke static preflights or duplicated lifecycle plumbing.
- Check historical designs and past pitfalls before editing: Inspect `git log` (`-L` / `-S`), prior pull requests, `knowledge_base/meta-knowledge/`, and saved session postmortems before refactoring or deleting existing code so real cross-platform, backend, subclass-template, quota-recovery, and storage invariants stay protected while previously falsified pitfalls are not revived.
- Upfront process design across cold paths: Map out state transitions, single resource owners, and teardown paths before editing runtime code, candidate workflows, or task workspaces. Check repository-wide callers alongside static type checks (`ty check`), and delete superseded code paths as soon as their consumer is removed.

## Core logic first

Organize every module and class from the primary flow down to supporting details so readers never have to scroll past low-level plumbing to find what the code actually does:

1. SPDX license header and a concise module docstring stating the file's responsibility.
2. Module imports, shared constants, and domain type declarations.
3. Primary state-owning classes and main orchestration or entry-point functions.
4. Stage helpers, serialization or SQL mapping routines, rollback plumbing, coordinate layout calculations, and auxiliary UI widgets.

Apply the same top-down ordering inside every class:

- Place `__init__` and core public entry methods (such as `run`, `run_workflow`, `request_submission`, `send_message`, or `compose`) at the top of the class.
- Place stage helpers, event handlers, and formatting routines below the primary methods, grouped with clear section dividers when a class spans distinct lifecycle phases.
- Give functions, methods, parameters, and local variables complete, self-explanatory domain names without leading underscores or cryptic abbreviations (for example `rollback_failed_launch` and `session_directory` rather than `_rollback_failed_launch`, `sdir`, `wg`, `cur`, or `hb`). Express public versus internal boundaries through explicit `__all__` exports, subpackage layout, and top-down ordering; reserve leading underscores for Python special methods (`__init__`, `__getattr__`) or third-party framework hooks that mandate them.
- Decompose by single state and decision ownership while preventing file fragmentation: keep logic that must be read and changed together in one place, and split only genuinely orthogonal responsibilities that evolve independently (such as worker-pool scheduling versus domain subflows, or runtime persistence versus read-only UI views). Review any first-party file exceeding 300 effective code lines or function exceeding 150 effective code lines (excluding blank lines, pure comments, and docstrings) by reading the entire module end to end to converge accumulated structural drift rather than appending more methods at the bottom. Never chop a file mechanically by line count into scattered single-caller fragments, leave 1-line thin forwarding wrappers on the host class, pass multiple parallel mutable `dict`s across files, introduce reverse `TYPE_CHECKING` host callbacks (`host -> helper -> host`), or hand-mutate another module's storage file format from a caller or UI view: encapsulate extracted state into a cohesive owner class or pure one-way domain module, lift shared parsers/cycle runners/UI chrome into their single owning layer, group multi-file domains into cohesive subpackages (`<module>/{mod.rs, ...}` in Rust) rather than flat directory sprawl, and migrate all callers in one cut without legacy shims or defensive null-masking.

## Function contracts, comments, and ASCII flow diagrams

Code must be easy for humans to read in one pass. Do not strip docstrings down to bare stubs, and do not pad comments with vague filler.

### Function docstrings

Every first-party public function, as well as every helper function that owns a complete stage, subprocess handshake, transaction, or non-obvious invariant, must have a clear English docstring stating:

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
  - `docs/workflows.md`: Runtime architecture, `TaskDefaultWorkflow` and companion sidecar stages, and custom Python workflow SDK guide.
  - `tasks/*.md`: Crisp, human-readable task goals, evaluation criteria, resource/time budgets, team sizes, and launch/evaluation commands, omitting built-in defaults, internal JSON schema keys, MCP tool or stage names, language boilerplate, and workflow rules already enforced by built-in prompts.
  - `CONTRIBUTING.md`, `docs/code-style.md`, and `docs/code-review.md`: Development workflow, verification checks, engineering standards, and self-review / PR review rules.
- Plain, non-redundant prose: Start with the shortest runnable path and concrete outcomes without coined slogans or buzzwords. State each fact once in its owning page and link elsewhere; trim nested clauses and parenthetical piles instead of stacking caveats onto old sentences.
- Clean standing charters versus turn briefs: Keep prompt-cached `system.j2` templates focused on durable role ownership, file layout, and hard state contracts, and keep `<step>.j2` templates focused on current turn context, submission format, and 2–3 plain decision-point principle sentences. Express top-level working paradigms and invariant boundaries once in their owning layer (universal paradigms in `prompts/`, domain ecosystem and companion-script references in `knowledge_base/`, deterministic contracts in Python), never hard-coding single-incident patches or harness filenames, never disguising a concrete example as a generalized synonym menu across multiple templates, and verifying every general prompt rule transfers unchanged to an unrelated task domain.
- Clean formatting without bold emphasis: Structure pages with headings, short paragraphs, lists, code blocks, and tables. Do not use bold emphasis in Markdown prose or lists.
- Native English and native Simplified Chinese: Update `*.md` and `*_zh.md` together with reciprocal language links at the top, keeping commands, flags, API names, and paths identical while writing natural, idiomatic prose in each language.

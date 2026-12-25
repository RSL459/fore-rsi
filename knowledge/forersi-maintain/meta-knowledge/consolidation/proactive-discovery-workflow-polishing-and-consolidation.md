<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Proactive Problem Discovery, Workflow Polishing, and Repository Consolidation

Infrastructure-layer maintenance turns empirical `outputs/<session>` runs, open-ended quality audits, and direct improvements into permanent, blank-slate upgrades across ForeRSI's workflows, built-in `knowledge_base/` trees, and core runtime/UI/terminal code. Treat every maintenance turn as full-stack ownership across proactive problem discovery, historical-rationale verification, validated knowledge routing, and blind review.

## Motivation

Naive post-session maintenance fails in three recurring ways:
- Passive patch porting: agents wait for the user to point out individual symptoms or copy raw `outputs/<rsi>/workspaces/<id>/` overlay subclasses and one-incident prompt clauses straight into `src/forersi/`, accumulating wrapper shims, domain-specific bias in general workflows, and unindexed notes while leaving sibling workflows, dormant TUI states, or paired Chinese docs untouched.
- Attention dilution in overloaded turns: when a workflow role or reviewer is asked to implement changes, check naming and docstrings, verify cross-platform packaging, check task-agnosticism, sync bilingual docs, and run end-to-end tests inside one single prompt submission, models focus on the primary code diff and rubber-stamp the rest, allowing shallow single-caller wrapper bloat, `StrictUndefined` template crashes, lagging docs, stale step counts, or truncated measurements to slip past review.
- Unexamined session stalls: runs in `outputs/<session>` spend hours spinning in shallow micro-tweaks, abandoning fixable startup failures, or leaving orthogonal `mature` component leaders unmerged because nobody audited raw `runtime/harnesses/` transcripts, `explorations/lineage.sqlite3`, and `watchdog/` logs back to the upstream workflow state machine that permitted the shortcut.

## Principles and Judgment

Separate root causes across four distinct destinations so every consolidated discovery lands in its single natural owner without bloating unrelated layers:
1. Universal deterministic mechanics belong in `workflow_runtimes/`, `agent_runtimes/`, `ui/tui/`, or `terminal/` (such as `LeadCheckerCheckpoint.pending_cycle_state`, `steering_revision` invalidation, copy-on-write worktree provisioning, quota failover, and split-pane scroll isolation).
2. Universal role coordination and anti-laziness state machines belong in built-in general workflows (`task-default`, `rsi-default`, `forersi-maintain`, `sidecar-*`): whenever a role can cut corners in a single turn, split the turn into sequential `step_models` (`self.ask(...)`) with deterministic `ToolError` validators that check disk paths and block `approved=True` or `promote_candidate` when earlier steps recorded defects.
3. Universal research and diagnostic methodology belongs in general workflow `meta-knowledge/` trees, while task-family physics, companion libraries, and `--workspace`-parameterized diagnostic probes belong strictly in dedicated task workflows (`workflows/task/<family>/`, such as `task-inference`) and their `knowledge_base/` trees (verified by testing every general sentence across `inference`, `design` qualitative tasks without scalar metrics or GPUs, and `Kaggle`).
4. Read-only diagnostic audits (`mode="audit"`) and PR reviews (`mode="review_pr"`) judge the completeness and accuracy of `Maintainer`'s findings against the unmodified target, whereas consolidation turns (`mode="evolve"`) require zero unresolved defects and green local verification (`scripts/verify_local.py`) before promotion.

Hold every product surface, runtime state store, and external CLI boundary to four transferable design laws so recurring rough edges are prevented structurally rather than fixed symptom by symptom:
- Single-channel visual encoding and zero defensive redundancy: encode each state once per visual scope. When an icon, color legend, section grouping, single evaluation condition, or top-level session banner already conveys a status, never repeat that same status as trailing row text or explanatory footnotes, and express input structure through clean defaults and direct steppers/presets rather than syntax disclaimers.
- Role state semantics and interactive entry parity: match state labels and capabilities to the user's mental model of each role. Always-available operator entry roles rest in a ready state (`ready`) and preserve live two-way steering across both root and subordinate sessions, whereas background scheduled or pooled workers hibernate (`sleeping`) between autonomous turns.
- Co-located actionability, locked column geometry, and canvas-verified interactive states: place 1-click recovery actions directly alongside status alerts at a stable top-level viewport slot instead of writing prose telling users where else to click; keep sibling row columns fixed-width regardless of conditional actions so edges never zig-zag; and verify `:hover`, `:focus`, active, and disabled tokens against the actual light/dark canvas so theme defaults never flash inverted dark blocks.
- Self-contained, location-independent persisted state and resilient boundary parsing: keep persisted session directories portable across machines and OS users (snapshotting external task/workflow definitions, auto-rebasing relocated paths and worktree metadata on open, and rotating missing host-local CLI conversation handles cleanly into history), and parse external logs or CLI tables across both startup headers and recent tails using structural column patterns rather than brittle single-character delimiters.

## Practice

Execute every Infrastructure-layer task through adaptive scoping without merging design, implementation plus verification, and blind review into one self-graded turn:
1. Inspect primary records and history first: read `git log -S/-L`, GitHub Issues/PRs, recent failed CI runs, complete owning/caller modules, and (whenever `outputs/<session>` runs exist) raw harness transcripts, `lineage.sqlite3`, `usage.json`, `watchdog/` reports, and all `mature` leaves so complementary breakthroughs and silent workflow bottlenecks are discovered together.
2. Excavate sibling issues whenever any single flaw appears: treat any bug, leftover phrase, or reviewer correction as a canary, running `rg` across `src/`, `terminal/`, `scripts/`, `docs/`, `tasks/`, and `.agents/` and reading untouched collaborating roles and initial drafts end to end before planning edits.
3. Design from a blank slate with 3-route thinking: expand terse user intent across implied sibling surfaces and protected invariants, compare Route A (upstream state/data dissolution), Route B (agent autonomy via primary context and tools), and Route C (additive deterministic mechanics), forward-simulate 2 steps, and trigger a brief file-path-only pre-edit challenge on major or structural changes. Fold evolved overlay workflow directories directly into their owning first-party Python/Jinja2 files (deleting overlay wrapper subclasses and superseded templates), guard optional `.j2` variables with `is defined` for `StrictUndefined` safety, and validate every touched `knowledge_base/` root with `validate_knowledge_tree(..., source="builtin")`.
4. Execute cleanly and verify directly: batch independent reads, searches, and disjoint edits in parallel; isolate edits; read complete touched modules end to end to subtract dead/write-only/retired-concept code and trim `__all__`; run `uv run --no-sync python scripts/verify_local.py` (covering `pre-commit`, repo hygiene, clean-room wheel build, `twine check --strict`, and isolated `pytest tests/`) and verify `dist/`, `build/`, `_site/`, and `*.egg-info` are removed; then run the zero-poisoning fresh-context two-pass blind review (omitting author summaries and `record_path` in `evolve` mode) until `APPROVED`.

## Boundaries and Exceptions

Do not split naturally atomic single-decision turns (such as `Coordinator` parsing a startup task file or blind `Checker` running one isolated publication verification) into artificial multi-step ceremony when a single deterministic schema validator already enforces the full contract. Keep remote `git push` and `gh pr` commands strictly blocked unless explicitly requested by the user.

## Examples and References

- Assimilating an `rsi-default` inner-supervision upgrade: fold the two-step `EvidenceAndDynamicsReview` and `SupervisionTurnDecision` state machine directly into `src/forersi/workflows/rsi/default/` (`supervision_loop.py` and `tools.py`) and lift `pending_cycle_state` onto `LeadCheckerCheckpoint`, rather than committing an overlay `workflow.py` subclass.
- Consolidating an inference profiling script discovered during a session: place the `--workspace`-parameterized script and domain entry under `knowledge/task-inference/` (or `skills/inference/` when packaging an optional execution playbook), run `validate_knowledge_tree(..., source="builtin")`, and keep `task-default` and `sidecar-watchdog` prompts free of GPU-only or scalar-only assumptions.

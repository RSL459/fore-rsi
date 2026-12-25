<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code and Pull Request Review Guide

English | [简体中文](code-review_zh.md)

This guide sets the review bar for both self-review before committing and incoming pull request review across human contributors and coding agents.

Every developer and reviewer (including `Checker`, `Watchdog`, outer `Supervisor`, and human or agent PR reviewers) answers directly to the real end user relying on the product and to whole-system long-term simplicity, never to single-ticket closure or local checklist box-ticking. Separate periodic full-document principle re-reads from natural causal reasoning aloud: never parrot rule wording verbatim and never run dozens of silent tool calls only to append an after-the-fact summary after code is already written; right before editing, at key probe pivots, and during review check-ins, talk through the governing principles in your own plain words on the concrete problem (inspecting firsthand transcripts alongside full modules, callers, and raw outputs, and testing any generic runtime, workflow, or principle edit against a counterfactual unrelated domain such as a pure CPU compiler, database, or Web task and different chat wording so single-task hardware terms, magic numeric thresholds, or single-incident chat regexes never leak into generic layers). Facing any candidate change, ask first whether the user's real experience and output quality improved, whether reader-facing bilingual docs and code stayed polished together, and whether the codebase has fewer overlapping concepts and cleaner symmetry after merging while keeping its hard-won architectural strengths intact. Prior emergency fixes or short-sighted historical commits that left one-sided special cases, missing symmetric surfaces, parallel wrappers, or isolated unit tests in `main` belong to whoever touches that subsystem or reviews a milestone closeout: clean them up retroactively in a net subtraction rather than excusing them as already merged or outside this `git diff`. Every review runs top-down from subsystem scope to local tests so nobody spends an hour polishing variable names inside code that should not exist.

## Pass 0: check premise, subsystem net subtraction, and framework idioms first

Before reading line-by-line diffs, answer three questions from primary code and session logs:

1. Problem existence, historical causality, and layer: Check primary code, `git log -S/-L`, recent Issues/PRs, and run records right from the start rather than judging from a static snapshot or taking an Issue/PR summary for granted, separating deliberate physical safeguards and already-landed fixes from genuine historical debt, and verifying whether the change physically blocks the primary failure mode without creating maintenance liability or defensive branches for hypothetical edge cases that have never occurred. If the root cause sits upstream in a workflow prompt, external protocol, or environment setup, or no longer reproduces on `main`, stop there and keep zero added code.
2. Simplest state ownership and official framework idioms: Compare three options before accepting new plumbing: simplifying upstream state ownership so extra wrappers vanish, giving agents primary context and positive causal expectations to judge directly instead of adding hardcoded thresholds or negative ban walls, or writing deterministic code strictly for irreversible external actions, locks, persistence, billing, auth, read-only isolation, and exact syntax. Consult the current major version's official tutorial and architecture guide for every touched language and framework (see the idiom table in [docs/code-style.md](code-style.md)), rejecting at Pass 0 any candidate that introduces parallel state files or dicts, hand-rolls hundreds of lines of imperative glue that the framework solves natively in a few declarative lines, or monkey-patches private framework methods. For major structural changes, study external primary specs and flagship open-source references, evaluate bidirectional drawbacks and hedging per candidate route, and check two steps ahead across long unattended runs and unrelated task domains.
3. Subsystem-wide net subtraction and blank-slate structure before line review: Inspect the surrounding subsystem as a whole rather than only the local diff. Reject directly at Pass 0 any change that pastes another patch onto an already bloated thousand-line module or overlapping wrapper stack, or cleans up surface lint tokens in place while leaving an outdated doc skeleton, broken cross-page reader path, or split-ownership monolith intact, even if local checks turn green. Require net subtraction that cleans up inherited redundancy in the same cut while checking `git log -S/-L` so hard-won architectural designs and physical protections stay unbroken. When reviewing a pull request whose structure, scope, or ownership is off, explain the simpler blank-slate direction calmly upfront rather than leaving dozens of minor style nitpicks, and avoid proposing rigid mechanical rules or regex bans in place of causal reasoning.

## Four focused review passes

Once Pass 0 holds, inspect the change in four separate passes, setting aside earlier notes between passes so each angle gets fresh attention.

### Pass 1: full-module causal logic and related paths

- Read complete modified files along with their callers and readers on disk rather than diff hunks alone, tracing startup, concurrency locks and cancellation safety, SQLite transaction boundaries, timeouts, rollback recovery, and cleanup end to end.
- When changing `.j2` prompts, tool schemas, or step transitions, read the rendered template alongside `base_agent.py` turn-start inbox delivery and step guards, asking what a model with zero outside context will do first.
- Check related symmetric surfaces in the same sweep (lifecycle commands, live panes versus offline replay, all four CLI backends, three workflow layers plus sidecars, all roles, Linux/macOS/Windows, packaging manifests, `1440px`/`375px` visual originals, and paired EN/ZH docs), retroactively closing any asymmetric gap left behind by earlier patches in the touched subsystem. Report only reachable bugs with concrete triggers.

### Pass 2: Git history, single ownership, and dead-code deletion

- Check `git log -S/-L` and related GitHub Issues or PRs on touched files so hard-won architectural strengths and previously fixed physical edge cases stay intact.
- Confirm single-owner boundaries with explicit `__all__` public contracts and PEP 8 `_name` private internals, without shallow single-caller micro-helpers, parallel mutable dicts across files, one-line forwarding shims, silent fallback branches, or cross-module writes into another module's storage files.
- Search the repository for every touched or retired symbol and delete dead helpers, write-only fields, unused exports, shims, zero-caller new modules, and outdated prompt or doc lines in the same change. When continuing a `--reference` worktree, touching a module with short-sighted historical hotfixes, or modifying an already oversized multi-responsibility module, audit the whole subsystem beyond the single-step delta, cleaning up legacy one-sided special cases, splitting bloated responsibilities, and deleting inherited dead branches instead of appending patches to crowded files. Never add isolated unit tests, hand-crafted fake fixtures, `read_text()` source/prompt regex assertions, or internal mocks for helper functions or single classes; never fault a change for lacking unit tests, retroactively prune isolated unit-test blocks added in prior commits alongside newly added unit-test bloat, and keep `tests/` strictly focused on the simple practical real end-to-end lifecycle closed loop (with an overall timeout on every wait loop and obsolete assertions pruned alongside deleted code).
- Reconcile the delivered diff 100% item-by-item against the original goal and frozen slices, rejecting any half-finished tail pushed off to "future work".

### Pass 3: readability, visual inspection, and documentation

- Check top-down module ordering, clear unabbreviated names, PEP 8 `_name` private boundaries, function docstrings, and ASCII flow diagrams against [docs/code-style.md](code-style.md).
- Confirm terminal panes, modals, charts, and web pages read cleanly at a glance without duplicate banners or defensive micro-print. Whenever any UI surface, chart, or visual asset changes, inspect live rendered images at both `1440px` desktop and `375px` mobile viewports firsthand rather than trusting exit codes or DOM checks.
- Polish code and reader-facing documentation in the same turn: read updated docs outside `git diff` from a newcomer's perspective ([docs/doc-style.md](doc-style.md) for English, [docs/doc-style_zh.md](doc-style_zh.md) for Chinese), walking the complete cross-page journey from entry `README` through guides, CLI reference, component READMEs, and task examples so every page reads in 10 seconds and every flag, default, and command matches source code. Treat lagging docs, component READMEs that still list internal source files, or conflicting defaults left across pages as blocking defects even when lint checks pass.

### Pass 4: local verification and single blind review

- Run `uv run --no-sync python scripts/verify_local.py` (see [docs/ci-cd.md](ci-cd.md)), read the raw output, and confirm no temporary build folders remain. Never treat clean lint or verify exit codes alone as sufficient completion without walking the full structural design and end-to-end reader or runtime journey directly.
- When submitting a pull request that an independent reviewer or standing PR maintainer will review, Pass 0 through Pass 4 self-review plus `verify_local.py` is enough, so do not spawn a duplicate blind-review subagent beforehand. Run one fresh read-only blind reviewer (passing only the verbatim user request, workspace path, base Git ref, and principle file paths) only when delivering a major cross-module refactor directly without independent PR review.

## Pull request workflow

### Before opening or updating your PR

- Re-read primary standards from disk against your full `git diff origin/main` after context compactions or long debugging stretches, then run Pass 0 through Pass 4 as if reading an unfamiliar submission.
- Keep one coherent responsibility per pull request, deleting any older code path that your change replaces.
- Record only verification commands and results that you actually ran.

### Reviewing and merging incoming PRs

- Inspect in an isolated worktree: fetch `origin/main` and the PR head into a dedicated `git worktree` outside the main working checkout so local branches stay untouched, and remove the worktree when finished. Wait on CI runs or new commits with zero-token OS-level event scripts instead of polling timers.
- Keep feedback calm and direct: state the root cause and cleanest fix clearly, and check in kindly on quiet pull requests without pressure.
- Merge cleanly: merge only when Pass 0 through Pass 4 pass with zero open defects and CI is green on the head commit (running combined verification first when concurrent PRs touch interacting modules). Keep squash commit titles and bodies accurate and free of AI attribution trailers.

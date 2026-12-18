<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code and Pull Request Review Guide

English | [简体中文](code-review_zh.md)

This guide defines the shared review standard for ForeRSI across both self-review (before committing or opening a pull request) and reviewing incoming pull requests, for human contributors and AI coding agents alike. Every review runs top-down from first principles to verification so effort never goes into polishing line-level details inside a flawed premise or bloated scope.

## Pass 0: First-Principles Premise and Scope Check

Run Pass 0 before inspecting line-level implementation details, whether evaluating your own draft or another contributor's pull request:

- Question every premise down to ground truth: Do not treat existing habits, an initial draft, or a pull request description as given. Strip away surface wrappers and identify the real underlying problem, verify whether each proposed mechanism or constraint needs to exist at all, determine the single natural owner of state from its true lifecycle, and derive the irreducible minimal design from a blank sheet.
- Prefer upstream dissolution and causal autonomy: Compare reshaping underlying state or ownership so extra commands, wrappers, and synchronization layers disappear, giving agents primary context and authority to judge by causality rather than hardcoded thresholds or static heuristics, and adding deterministic code strictly at genuine deterministic contracts such as locks, persistence, authentication, and exact syntax. Think two steps ahead across long-running sessions and unrelated task families to check incentives, user friction, and existing safety boundaries.
- Converge scope before line-level review: During self-review, delete over-engineered layers and rebuild around the minimal design before writing tests or documentation. During pull request review, ask clearly for scope or ownership simplification upfront rather than debugging details inside code that should be removed or relocated.

## Four-Pass Deep Review

Once Pass 0 confirms that the premise, state ownership, and scope are sound, review the change in four focused passes, setting aside prior notes between passes so each dimension receives fresh attention:

### Pass 1: Complete Module Correctness and Symmetric Surfaces

- Read complete modified modules alongside real upstream callers and downstream readers on disk; never judge correctness from isolated diff hunks or summary text alone.
- Trace initialization, concurrency, cancellation, timeout, rollback, recovery, and resource release end to end.
- Sweep all symmetric surfaces implied by the change in one pass, including CLI entry modes, live versus dormant views, agent backends, operating systems, packaging manifests, and localization parity.
- Report only reachable defects backed by concrete inputs and observable failure paths, avoiding speculative defensive branches for impossible states.

### Pass 2: Historical Invariants, Single Ownership, and Subtraction

- Inspect Git history on modified modules so load-bearing invariants and previously solved edge cases stay intact.
- Verify clean single-owner module boundaries without parallel state maps, thin forwarding shims, silent fallback branches, or cross-module storage mutations.
- Search repository-wide for every added, modified, or retired symbol and concept, deleting dead helpers, write-only fields, unused exports, compatibility shims, and stale comments or prompt prose in the same cut.

### Pass 3: Code Craft, Interface Clarity, and Bilingual Documentation

- Verify top-down file organization (primary state and entry orchestration ahead of helpers), complete self-explanatory names, clear function contracts, and ASCII lifecycle diagrams on multi-stage flows as specified in [docs/code-style.md](code-style.md).
- Check that user interfaces and status outputs remain proportional, readable at a glance, and free of duplicate notices or defensive micro-print.
- Read affected English and Simplified Chinese documentation from a newcomer's path independent of the diff, verifying every command, option, default, and behavioral claim directly against backend code.

### Pass 4: End-to-End Verification and Zero-Poisoning Blind Check

- Run `uv run --no-sync python scripts/verify_local.py` (formatting, static analysis, cross-platform type checking, repo hygiene, clean-room wheel packaging, and isolated end-to-end verification; see [docs/ci-cd.md](ci-cd.md)), inspecting raw command outputs and confirming zero leftover temporary build directories.
- On major cross-module, workflow, or UI changes, run a fresh-context read-only blind review that receives only the raw user goal (or raw pull request diff), workspace path, and base Git reference, with zero author rationale or feature checklists smuggled into the prompt.
- Whenever any pass uncovers a defect, treat it as a signal to search repository-wide for sibling occurrences of the same defect class, fix them together, and re-verify cleanly.

## Self-Review and Pull Request Workflows

### Self-Review Before Opening or Updating a PR

- Audit your full `git diff origin/main` from Pass 0 through Pass 4 as if reviewing an unfamiliar submission.
- Keep each pull request focused on one coherent responsibility. When a fix exposes sibling occurrences of the same root cause or supersedes an older path, converge and delete the superseded path in the same change rather than stacking partial patches.
- Report only verification commands and outcomes that were actually executed.

### Reviewing and Merging Pull Requests

- Isolated inspection: Fetch the latest `origin/main` and pull request head commit into a dedicated temporary `git worktree` so active local branches and uncommitted edits are never disturbed, and delete the temporary worktree as soon as the review pass finishes. When waiting on external CI runs, new commits, or contributor replies, use OS-level event blocking at zero idle token cost rather than short polling timers.
- Calm and clear feedback: Keep all review comments calm, friendly, easy to understand, clear, and concise. Explain the root cause and the cleanest direction of convergence directly, skip minor line-level nitpicks inside sections that Pass 0 recommends simplifying or removing, and follow up kindly on long-inactive pull requests to offer help or rebasing guidance without pressure.
- Merge discipline: Merge only after Pass 0 through Pass 4 hold with zero open defects and both local and CI checks pass on the exact head commit (including combined verification when concurrent pull requests modify overlapping or interacting modules). Keep squash commit titles and bodies accurate, concise, and free of AI attribution trailers.

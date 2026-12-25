<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Keep Multi-Generation Code Cohesive, Verify Active Execution, and Explain Changes in Plain Words

As parallel branches build on one another across generations, code clarity, verified fast-path execution, reusable diagnostic tooling, and plain-language explanations matter as much as raw metric numbers. Read complete owning modules and untouched callers before editing, simplify overlapping logic by subtraction rather than stacking wrappers or silent fallbacks, standardize probes and fixtures as clean `--workspace`-parameterized shared modules instead of duplicating throwaway per-node scripts, confirm the new code path actually executes before full runs, and open every proposal and summary in everyday words that a non-specialist reader can follow immediately.

## Motivation

In multi-hour exploration sessions, child branches inherit code already modified by one or more ancestors. Following the path of least resistance, an agent reads only a small `git diff` hunk, adds another boolean flag, parallel state dictionary, or outer wrapper function around the parent's code, and wraps uncertain calls in `try/except` blocks that fall back silently to the old implementation. Within three or four generations, the owning module fragments into overlapping branches that nobody can reason about cleanly. Worse, when an untouched upstream caller passes a wrapper object, non-contiguous view, or uninitialized field that violates the fast path's narrow check, the silent fallback catches the mismatch and runs the unmodified slow path, wasting twenty minutes of cluster compute measuring a `0%` hit rate.

Observable warning signs appear directly in repository diffs, evaluation logs, and node proposals:
- Modules accumulate second or third dictionaries indexed by the same request or tensor ID, or wrap existing functions in nested `try/except` shims.
- Full benchmarks return metric deltas within `<1%` noise despite large predicted speedups because the new code path never triggered under real caller inputs.
- Every node invents its own throwaway one-off verification script from scratch, re-implementing identical timing timers, parity math, synthetic trace generators, or dataset loaders while cluttering `shared/` or candidate workspaces with un-reusable per-item files.
- Node titles (`name`), summaries (`description`, `analysis_summary`), and `record.md` leads turn into dense walls of internal acronyms and flag names that a human collaborator without deep domain-optimization experience cannot parse without reading the raw code diff.

## Principles and Judgment

1. Complete responsibility units over diff hunks: `git diff` locates recent edits, not ownership boundaries. Reading `git log` rationale, the complete target module, and all untouched producers and consumers exposes object schemas, lifecycle resets, and edge paths before code runs.
2. Evolution by subtraction: needing a parallel state map or outer shim signals that the abstraction does not match the lifecycle. Consolidating the state transition in its true owning module and deleting superseded branches keeps multi-generation code shorter, safer, and easier to synthesize. Errors in new logic should surface immediately during local checks rather than hiding behind silent fallbacks.
3. Positive trigger verification and standardized shared probes: an exit code of `0` only proves the program finished. A decisive pre-evaluation check proves both output equivalence and positive fast-path activation (`hit_count > 0` and `fallback_count == 0`) through the real caller entry point. Whenever a verification probe, microbenchmark, simulator, or data fixture can serve future branches or iterations, design it once in `<session>/shared/` named by capability rather than node ID, accepting `--workspace` / `PYTHONPATH` and workload parameters and keeping existing CLI flags backward-compatible while storing bulky binary fixtures once in shared cache or scratch.
4. Audience-aware plain language: titles, executive summaries, and proposal openings serve human decision-makers as well as teammates. Leading in plain everyday words (what is currently slow or broken, what is changing, and why it helps, explaining specialized terms briefly on first mention) makes the idea legible at a glance while keeping exact symbols, shapes, and flags in the technical subsections below.

## Practice

1. Inspect full context before coding:
   - Check `git log -p -n 3` and parent `record.md` notes on the target files to preserve genuine historical invariants.
   - Read the complete owning module and search repo-wide callers (`rg`) to verify exact argument types, state resets, and error cleanup paths, deleting dead flags or temporary scratch scripts left on the checkout.
2. Reuse or build standardized shared probes (`<30s`) before queuing heavy evaluations:
   - Check `<session>/shared/` first for an existing probe, microbenchmark, replay tool, or fixture loader covering the target subsystem, and invoke or extend it backward-compatibly (`PYTHONPATH=<candidate_workspace> python <shared>/...`) rather than cloning a new per-node script or regenerating bulky temporary fixtures per node.
   - Invoke the modified path through its actual upstream caller on representative inputs, verifying `hit_count > 0`, `fallback_count == 0`, and numerical or behavioral parity against the unmodified path, and leaving candidate workspaces free of temporary scratch files (per-run outputs belong in `artifacts/`).
   - For example, before running a 20-minute serving benchmark on a new fused operator, run one real model-runner forward step through the shared operator probe and confirm the custom operator counter increments once per layer with matching output tensors.
3. Diagnose prediction misses from counters first: if a full evaluation delivers `+0.5%` when bound math predicted `+12%`, inspect execution counters and stage timings before tuning thresholds or retiring the idea.
4. Write layered human-friendly proposals and conclusions:
   - Start `description`, `analysis_summary`, and `record.md` with two to three plain sentences explaining the bottleneck, the change, and the expected or measured effect in everyday terms (what is currently slow or broken, what is changing, and why it helps, explaining specialized terms briefly on first mention).
   - Place exact function signatures, flag names, memory budgets, and reproduction commands in the technical design section underneath, and prune outdated text whenever updating shared documents.

## Boundaries and Exceptions

Do not rewrite unrelated modules outside the active bottleneck scope merely for cosmetic style, and never delete historical platform, numerical, or concurrency guards without verifying in `git log` why they were added. When two backends or hardware paths legitimately coexist by task design (such as small-batch decode versus large-batch prefill), dispatch explicitly on a deterministic predicate (such as `token_count <= threshold`) rather than catching runtime exceptions.

## Examples and References

In a multi-generation serving session, four sibling branches added layer-boundary fusion hooks checking `if boundary.input_adapter is None:`, unaware that the untouched upstream constructor initialized `input_adapter` to a default identity function; local synthetic unit tests passed `None` and reported `2x` speedups, while full server runs executed at a `0%` fusion hit rate until a caller-level counter audit exposed the identity function. In the same session, replacing jargon-packed node summaries with plain leads ("Each speculative step previously copied token lengths back to the CPU to pick the next graph; keeping length decisions on the GPU eliminates those CPU pauses across multi-step cycles") allowed human reviewers to compare branches immediately from the overview table.

<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Oversight, Blind Verification, and Knowledge Hygiene

This reference defines how ForeRSI separates working memory, blind verification, Watchdog oversight, and cross-layer workflow ownership.

## Working Continuity vs Fresh Blind Verification

- Keep continuous auto-compacted conversations for stateful working roles (`Explorer`, `Experimenter`, `Watchdog`, `Supervisor`, `Maintainer`) so deep debugging context survives transient errors and multi-hour work; after context compaction or resume, re-read the compact state card before acting.
- Reset conversations strictly for blind `Checker` verification and Socratic challenges, preferring a distinct flagship model family from the author whenever diverse quotas are configured.
- Enforce real information asymmetry on every final blind review: omit author persuasion summaries, `record.md` claims, and upstream praise summaries so `Checker` reconstructs the change independently from raw task rules, diffs, workspaces, and primary logs.
- Separate `blocking_defects` (any item blocks approval) from `followup_notes` (non-blocking improvements permitted alongside approval) so reviewers never suppress minor observations out of fear of triggering a full rework loop.

## Watchdog Oversight, Staging, and Cross-Layer Ownership

- Cover the core oversight dimensions without routine bloat:
  1. Task rules, `operator_intent.md`, baseline/workload parity, and `Checker` depth.
  2. Active role health: `Explorer` stalls or costly zero-measurement self-retirements; `Experimenter` calibration drift or queue inflation; `Checker` fast rubber-stamp drift.
  3. Portfolio balance, deep-work protection, multi-parent synthesis, and on-demand external SOTA/ceiling checks (Wave-1 launch or plateaus, skipped during urgent crash/stall incidents).
  4. Resource/disk hygiene, role quotas, and single-writer `<session>/knowledge_base/` curation.
- Stage file edits strictly in isolation: Watchdog writes edits to `shared/` and `<session>/knowledge_base/` inside `<sidecar>/runtime/workflow/staging/review-<N>/` and commits them atomically with conflict checks only after blind `Checker` approves; candidate `workspaces/` belong to Explorers.
- Keep team messaging open to everyone (`Explorer`, `Experimenter`, `Coordinator`, `Watchdog`), while keeping `<session>/knowledge_base/` single-writer under Watchdog during live runs; cross-session graduation into repository defaults runs through `sidecar-knowledge`.
- Keep `.workflow-switch` strictly owned by Layer-2 `rsi-default`: Layer-1 Watchdog and Layer-2 Supervisor coexist as defense in depth without touching each other's ownership boundary.

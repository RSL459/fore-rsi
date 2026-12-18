<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Architecture Decisions and Historical Rationale

English | [简体中文](architecture-decisions_zh.md)

This living ledger records why ForeRSI's load-bearing design choices exist and what failures they solved. Read the relevant entries alongside `git log -S/-L` before modifying or deleting existing behavior so past regressions are never reintroduced.

## Task Execution and Scheduling (Layer 1)

- Pre-experiment ranking belongs to `Experimenter`, not `Explorer` (`#160`): Explorers inflated self-reported expected gains to jump the evaluation queue. Queue order uses `Experimenter`'s independent `assessed_gain_pct` and calibration history; author self-claims must never drive dispatch or anchor triage.
- Wave-1 launch velocity without hardware stampedes (`#169`): Blocking `explorer-2..N` on the full 30-minute `#0` benchmark wasted startup wall time, while unleashing parallel workers before `shared/experiment_runbook.md` and host locks are verified caused GPU poaching and NFS stalls. Hold Wave 1 only for `target_profile.md` plus `experiment_runbook.md` (minutes, not `#0`'s full benchmark).
- Non-throttling Explorer queues and opt-in elastic slots (`#174`, `#178`, `#181`): Hard-throttling Explorers starved ideation during long runs, while unconditional elastic slot expansion burned user API quota unexpectedly. Keep Explorer queues non-throttling and keep quota-consuming switches (`--elastic-slots`, `--auto-resume-on-quota-reset`) opt-in (`False` by default).
- Deliverable workspace fingerprint parity and multi-parent provenance (`#184`, `#188`): Candidates previously mutated checkouts after measurement or misreported merge parents. `Checker` and `ExplorationPool` enforce workspace fingerprint parity between measured and promoted checkouts and track `provisioned_from_parent_id` alongside declared parents.
- Zero-cheat-sheet blind verification and resident sidecar resume (`#198` follow-up): Feeding author conclusions or praise summaries into blind `Checker` collapsed rejection rates to rubber-stamping; marking paused attached sidecars `COMPLETED` caused `forersi resume` to spawn duplicate `sidecar-checker-2/-3` directories. Keep final `Checker` turns blind to author persuasion and mark paused attached sidecars `STOPPED` so resume reuses them in place.
- Single-node turnaround compression without sacrificing blind rigor (`#202` follow-up): Real session traces showed 6 to 7 serial LLM turns per promoted node because `select_direction` ended before workspace provisioning, fast experiments (`<= ~2-3 min`) still detached via `nohup` + `track_experiment` into a second `check_experiments` turn, `can_conclude_item` held `#1` until `#0` cleared blind review even after `#0` measurements were on disk, and cold-start `Verifier` plus cold-start solo `Checker` duplicated full codebase/artifact reads twice on the same model quota. Now `submit_exploration_item` immediately CoW-provisions the candidate checkout so Explorers register and implement in one turn, Experimenters settle short non-blocking runs inline in one turn via `submit_experiment_report`, `#1` enters `conclude_exploration` in parallel as soon as `#0` has measurements (gating only `#1+` `mature` promotion on `#0` settlement with stale-baseline re-check), and `sidecar-checker` provisions the isolated verification checkout directly for one cross-family blind `Checker` turn.

## Oversight, Portability, and Runtime (Cross-Layer)

- Continuously self-contained crash-safe sessions instead of `export`/`import` (`#198`): Adding extra archive CLI commands created user friction and migration drift. Session folders stay self-contained and location-independent on disk, with `.host-location.json` reconciliation across `--ssh` and relocated directories, and Windows drive-letter preservation.
- Unbounded multi-day autonomy without arbitrary ceilings (`#198`): Fixed round counts, retry cutoffs, or calendar caps (such as `8 days`) prematurely killed healthy long derivations. Terminate only on explicit task budgets, stop conditions, operator action, or causal disproof.
- Isolated Watchdog staging commit and clean Layer-1/Layer-2 split: Editing live target directories directly and rolling back post-hoc required thousands of lines of attribution and marker code and broke repeatedly under concurrent teammate writes. Watchdog now stages edits strictly under `<sidecar>/runtime/workflow/staging/review-<N>/{shared,knowledge_base}/` and commits them atomically with SHA-256 conflict checks only after blind `Checker` approves; on rejection or crash the live session is never touched. Layer-1 Watchdog owns teammate nudges, current-session `shared/` and pool fixes, and single-writer `<session>/knowledge_base/`, while Layer-2 `rsi-default` exclusively owns reusable workflow code and `.workflow-switch`. Both coexist cleanly as defense in depth, with `SessionMonitor` waking Layer 2 on verified Watchdog interventions (`interventions.json`) rather than routine `observe` pulses.
- Cross-harness opt-in failover and Windows compatibility (`#169`, `#187`, `#189`): Never probe sibling harnesses unless explicitly opted in; preserve UTF-8 stdio, quote-free hooks, `CREATE_NO_WINDOW`, Job Objects, and WinError 5/32 atomic replace retries across macOS, Linux, and Windows.

## Layer-3 Governance and Review

- Turn-1 rule budget and standalone topic standards (`#185`, `#193`): Overloaded `AGENTS.md` files silently truncated tail rules in coding harnesses. Keep `AGENTS.md` lean (`<= 12,000` bytes; hard limit `23,500` bytes), store deep standards in standalone topic files (`docs/code-style.md`, `docs/code-review.md`, `src/forersi/workflows/principles/`), and enforce Pass-0 first-principles review plus zero-poisoning blind verification with explicit remote PR authorization (`allow_remote_pr_actions=False` by default).

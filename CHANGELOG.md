<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Changelog

All notable changes to ForeRSI are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and ForeRSI uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Pre-flight workflow check (`forersi check`): runs sub-second 0-token static checks over package structure, Jinja2 templates, declarative state graphs, and FastMCP tool schemas. Includes an interactive Textual inspector and a single-turn read-only cognitive walkthrough (`--static-only` and `--detach` supported).
- Mid-turn control and Turn-1 handoffs: added sub-second out-of-band `preempt_and_steer` and `kick_and_respawn` runtime primitives, live transcript pulse monitoring, four-section Turn-1 briefings, clean-boundary context rotation, and per-session live working registers.
- Multi-account profiles and quota failover: manage directory-isolated Antigravity, Codex, Claude Code, and Pi accounts from Accounts & Budgets without overwriting host credentials, rotate accounts on deterministic provider reset timestamps, and opt into detached quota-reset and crash recovery via `--auto-resume-on-quota-reset`.
- Full-channel native primary research and packaged knowledge: agents use their harness's native web search and `bash` (`curl`, `git clone --depth 1`, `gh`) directly to pull full papers, official tutorials, and upstream repositories into `SharedCache` (`cache/{literature,repos}/`) and `shared/research_corpus.md`, paired with top-level `knowledge/` and `skills/` packages dynamically mounted per role or `Explorer` seat (`--knowledge` and `--skill`).
- Pipelined co-leased evaluation and dynamic search-tree governance: added live synthesis and restudy cadence controls (`max_inflight_syntheses`, `min_non_merge_nodes_between_syntheses`, `impasse_restudy_streak`), condition-aligned `expected_value` sink bounds, value-aligned `adopted_conditions=[]` stepping-stone promotions (preserving verified correctness or evaluation-fidelity bugfixes, reusable infrastructure, and clean higher-ceiling paradigm foundations even on initial score drops), and multi-unit fair `Experimenter` co-leasing with instant `bounce` and `< 5 s` JSON settlement.
- Session portability and SSH delta streaming: sessions snapshot external task files, active workflow overlays, baseline workspaces, and transcripts automatically so `--session` and `--reference` accept bare names or copied directory paths. Remote `--ssh` attachments stream incremental state deltas locally without terminal freezes.
- Built-in Layer-3 repository maintenance workflow (`forersi-maintain`) paired with `.agents/skills/forersi-maintain/SKILL.md` and `scripts/verify_local.py` (supporting parallel remote SSH verification offload alongside local resource guards).
- Subworkflow engine and standalone sidecars: run `sidecar-checker`, `sidecar-watchdog`, and `sidecar-knowledge` standalone or attached. Added opt-in `--elastic-slots`, multi-parent provenance tracking, workspace code-footprint telemetry, and `shared/operator_intent.md`.
- Clean-room wheel and CI verification: replaced the legacy verification script with isolated wheel builds, `twine` metadata checks, and real end-to-end lifecycle verification in `scripts/verify_local.py`, alongside three-OS `ty` static type checking, Ruff, Rust formatting, and cross-target Clippy.
- Community templates, automated labeling, and project policies: GitHub Discussions, YAML Issue Forms, Fork-safe module auto-labeling (`.github/labeler.yml`), categorized release notes (`.github/release.yml`), `CHANGELOG.md`, `SECURITY.md`, and `CODE_OF_CONDUCT.md`.

### Changed

- Rewrote built-in task, RSI, maintenance, and sidecar workflows on centralized declarative `StateGraph` definitions, zero-prose physical telemetry headers, and on-disk Stigmergy coordination while preserving the public custom workflow SDK.
- Refocused `sidecar-watchdog` into a zero-idle-token anomaly-triggered Priority-0 circuit breaker that keeps a continuous KV-cached conversation with self-controlled `wake_policy` windows, monitors evaluation-queue saturation, steers healthy slots via queued notes, kicks and respawns drifted turns, and recalibrates invalid or bug-inflated pool records (breakthrough knowledge notes are co-verified by `Checker` during node promotion rather than staged by Watchdog).
- Unified the Textual `Work progress` viewer onto a virtualized canvas with bracketed action pills, dark/light ANSI contrast themes, native interactive Coordinator attachment across child and SSH sessions, automatic desktop GPU terminal handoff (`FORERSI_HOST_TERMINAL`), and faster report chart rendering.
- Removed hardcoded continuation round ceilings, fixed calendar quota-wait caps, and rigid pre-edit triage gates so agents pivot, restudy, or synthesize from primary measured evidence.
- Decoupled per-workflow documentation into sibling `README.md` files next to each `workflow.py` and added standalone bilingual documentation style guides (`docs/doc-style.md` and `docs/doc-style_zh.md`).
- Upgraded package development status in `pyproject.toml` from Alpha to Beta (package version remains `0.1.0` until the next tagged release).

### Fixed

- Hardened Windows atomic file replacements against transient lock contention and preserved monotonic PID timestamps across system sleep and clock shifts.
- Deduplicated idle Explorer wakeups, recovered orphaned experiment hardware leases, and prevented stale local fallback resolution on `stop` and `delete`.
- Hardened Antigravity (`agy`) headless stream stall recovery, loopback MCP warmup retries, expired CLI sign-in alerts on Coordinator panes, file-backed CLI credential decoupling from Desktop `Antigravity.app` Keychain writes, and per-member `frsi_*` MCP tool-schema cache isolation and cleanup.

## [0.1.0] - 2026-12-13

### Added

- Three-layer RSI architecture with continuous role lifecycles, live `.workflow-switch` hot-swapping with sub-millisecond fault rollback, and prior workflow archival.
- Bilingual documentation portal, interactive website, animated README walkthrough, and runnable example tasks for CPU House Prices, SGLang GPU inference, and RSI workflow evolution.
- Built-in Rust terminal workspace and Textual `Work progress` viewer with exploration DAG, progress charts, team topology, cost breakdown, and knowledge base views across macOS, Linux, and Windows wheels.
- Native CLI adapters for Pi, Codex, Claude Code, and Antigravity with context-window compaction, cross-backend usage and cost tracking, and loopback MCP workflow tools.
- Cross-platform Ruff, Rust formatting, three-OS `cargo clippy`, and clean-room wheel verification in CI and pre-commit.

## [0.0.1] - 2026-12-06

### Added

- Initial public release of ForeRSI with multi-agent workflow runtime, isolated workspace provisioning, SQLite exploration pool, built-in terminal multiplexer, and CLI entry points (`forersi`, `fore-rsi`, `frsi`).

[Unreleased]: https://github.com/shiweijiezero/fore-rsi/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/shiweijiezero/fore-rsi/compare/v0.0.1...v0.1.0
[0.0.1]: https://github.com/shiweijiezero/fore-rsi/releases/tag/v0.0.1

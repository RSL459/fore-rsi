<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Changelog

All notable changes to ForeRSI are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and ForeRSI uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Zero-ceremony cross-machine session migration: live sessions continuously snapshot external task files, directory workflows, active overlays, external `#0` workspaces (`workspaces/0-portable`), and harness transcripts, and both `--session` and `--reference` natively accept bare session names or local directory paths without separate export or import commands.
- Unbounded multi-day autonomy: live rolling quota reset countdowns, opt-in detached auto-resume and crash-recovery guardian (`--auto-resume-on-quota-reset`), automatic cross-harness standby failover, and `64 MB` log rotation (`retention=5`) on `workflow.log`.
- Streamlined 2 to 3 step `sidecar-watchdog` oversight with isolated staging (`staging/review-<N>/{shared,knowledge_base}/`) as the session's sole `<session>/knowledge_base/` writer, direct teammate nudges and front-prioritized `requested_directions`, transactional `demote_mature_nodes` / `invalidate_measurements`, and blind `Checker` sign-off followed by SHA-256 conflict-safe atomic commits (keeping `.workflow-switch` exclusive to Layer-2 `rsi-default`).
- Incremental `--ssh` remote session data-delta streaming rendered locally in the TUI, eliminating remote SSH terminal freezes.
- Built-in Layer-3 repository maintenance workflow (`--workflow forersi-maintain`, paired with `.agents/skills/forersi-maintain/SKILL.md`) backed by workflow-neutral mechanical hygiene checks (`workflow_runtimes.hygiene`) and single-command local verification (`scripts/verify_local.py`).
- Subworkflow execution engine, standalone `sidecar-checker`, `sidecar-watchdog`, and `sidecar-knowledge` workflows, opt-in `--elastic-slots`, multi-parent provenance tracking, intentional primary-parent switching, deliverable workspace fingerprint parity checks, and `shared/operator_intent.md` ledger.
- Three-OS `ty` static type checking (`darwin`, `linux`, `win32`) in pre-commit and CI alongside existing `ruff`, `rustfmt`, cross-target `cargo clippy`, and clean-room wheel end-to-end verification.
- Community infrastructure: GitHub Discussions, structured YAML Issue Forms (bug report, feature/workflow proposal, and benchmark showcase), `CHANGELOG.md`, `SECURITY.md`, and `CODE_OF_CONDUCT.md`.

### Changed

- Unified built-in workflow entry points under `task-default`, `task-inference`, `rsi-default`, `forersi-maintain`, and `sidecar-*` namespaces (superseding the earlier `default` and `inference` names).
- Removed static continuation ceiling `--max-rounds-without-progress` and fixed calendar quota wait limits so agents decide when to pivot, synthesize, or wait based on measured evidence.
- Updated `Experimenter` workflows to keep evolving `shared/` probes, fast screens, and warm harnesses across later waves rather than treating infrastructure setup as minute-0 only.
- Improved TUI performance and ergonomics with balanced `#0` DAG spine layout, lag-free drag/scroll, cross-page quota alerts with 1-click recovery, editorial progress charts, and live headless Antigravity (`agy`) steering.
- Upgraded package development status metadata in `pyproject.toml` from `3 - Alpha` to `4 - Beta` (package version remains `0.1.0` until the next tagged release).

### Fixed

- Hardened Windows atomic file replacements against transient `WinError 5` / `WinError 32` lock contention and preserved drift-free PID timestamps across sleep and NTP shifts.
- Deduplicated idle Explorer wakeups, recovered orphaned experiment leases, and prevented stale local fallback resolution on isolated `stop` and `delete` commands.
- Hardened Antigravity (`agy`) headless stream stall recovery, MCP warmup retries, and expired CLI sign-in surfacing on Coordinator panes.

## [0.1.0] - 2026-12-13

### Added

- Unified three-layer RSI architecture (`default`, `inference`, `rsi-default`) with continuous role lifecycles, live `.workflow-switch` hot-swapping with `<1ms` fault rollback, and prior workflow archival.
- Bilingual documentation portal, interactive website, animated README demo, and runnable example tasks covering Kaggle House Prices (CPU), SGLang GPU inference optimization, and RSI workflow evolution.
- Built-in Rust terminal workspace and Textual `Work progress` viewer with exploration DAG, progress charts, team topology, cost breakdown, and knowledge base views across macOS, Linux, and Windows wheels.
- Multi-harness native CLI adapters for `pi`, `codex`, `claude`, and `agy` with unified context-window compaction, cross-harness pricing/usage tracking, and loopback MCP workflow tools.
- Cross-platform `ruff` lint, `rustfmt`, three-OS `cargo clippy`, and clean-room wheel end-to-end verification in CI and pre-commit.

## [0.0.1] - 2026-12-06

### Added

- Initial public release of ForeRSI with core multi-agent workflow runtime, isolated workspace provisioning, SQLite exploration pool, built-in terminal multiplexer, and CLI entry points (`forersi`, `fore-rsi`, `frsi`).

[Unreleased]: https://github.com/shiweijiezero/fore-rsi/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/shiweijiezero/fore-rsi/compare/v0.0.1...v0.1.0
[0.0.1]: https://github.com/shiweijiezero/fore-rsi/releases/tag/v0.0.1

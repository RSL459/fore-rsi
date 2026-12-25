<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `task-default`

`TaskDefaultWorkflow` (`--workflow task-default`) is ForeRSI's general-purpose Task-layer workflow for software engineering, tabular modeling, algorithm competitions, systems optimization, and open-ended research. It coordinates parallel `Explorer` branches in isolated Git checkouts, schedules shared evaluation units (`experiment_resources.units` covering GPUs/NPUs, CPU clusters, benchmark servers, simulators, or hardware rigs) through `Experimenter`, verifies promotions blindly in fresh `Checker` contexts, and breaks drifted turns early with an anomaly-driven `Watchdog`.

Choose `--workflow task-default` when you want a direct single-layer task run without an outer `rsi-default` supervisor, or omit `--workflow` to let `rsi-default` manage `task-default` automatically as its inner workflow.

## Launch and customization

Launch a direct single-layer task run:

```bash
forersi --session house-prices \
  --workflow task-default \
  --task house-prices-cpu
```

Verify contracts and rendered prompts before running:

```bash
forersi check --workflow task-default --task house-prices-cpu
```

To adapt the exploration loop for a specific domain without rebuilding worker pools from scratch, subclass `TaskDefaultWorkflow` in your own Python package to layer `prompts_dirs` (`{% extends "task-default/..." %}`), `knowledge_bases` (or package-local `knowledge_base_dirs`), `extra_prompt_context()`, `extra_role_tools()`, or submission validation hooks. You can also mount extra packages from `local/knowledge_bases/` or `knowledge_bases/` via `--knowledge-base` or `Coordinator` `submit_task`, and shard subsets per `Explorer` seat via `AgentAllocation.knowledge_bases`. See [Custom Workflows](../../../../../docs/workflows.md) for the complete SDK tutorial.

## Inputs and outputs

- Inputs: A `--task` file or Coordinator chat goal defining evaluation commands, fixed constraints, stop conditions, budgets, and team role counts, plus optional read-only `--reference` sessions for adopting a verified frontier node as `#0`, branching child explorations from prior snapshots, or importing `shared/` and `knowledge_base/` files.
- Workspaces and exploration store: Isolated candidate Git checkouts under `workspaces/<id>-<slug>/`, per-node records and `artifacts/` under `explorations/<id>-<slug>/`, `explorations/lineage.sqlite3`, and `explorations/frontier_brief.md`.
- Shared team artifacts: `shared/operator_intent.md`, `shared/target_profile.md`, `shared/research_corpus.md`, `shared/reference_landmarks.json`, `shared/experiment_runbook.md`, optional `shared/on_mature_promoted.py` post-promotion deliverable hook, and reusable `shared/` capability probes parameterized by workspace.
- Deliverables and reports: Mounted `knowledge_bases/task-default/` snapshots under `runtime/knowledge_bases/` paired with session-promoted `knowledge_base/` articles co-verified on `mature` breakthroughs, post-check global deliverables published by `on_mature_promoted`, `report.md`, and SVG/PNG progress charts in `report_assets/`.

## Operating boundaries

- Cold-start overlap, multi-unit fair co-leasing, fast-track `screen -> full` promotion, and continuous idle infra: On multi-slot cold starts without `--reference`, `Explorer` slots overlap primary literature/repo study (`STUDY_PRIMARY`) with unmodified `#0` checkout bring-up (`PREPARE_BASELINE`) and parallel workspace exploration while `Experimenter` prepares `shared/experiment_runbook.md` and runs `#0` across leased evaluation units. When `Experimenter` verifies unmodified `#0` metrics and `shared/target_profile.md` is calibrated, `#0` promotes directly to `mature` (leaving `checker_name` unset so provenance stays honest), expanding up to `2x` base quota strictly on allocations where `--elastic-slots` is enabled. Search-tree synthesis and restudy cadence defaults to `max_inflight_syntheses=2`, `min_non_merge_nodes_between_syntheses=3`, and `impasse_restudy_streak=3` in `TaskConstraints`, and both `Coordinator` (`submit_task`) and `Watchdog` (`submit_watchdog_audit`) can adjust those thresholds live (from `0` concurrent merges during focused single-anchor attacks up to `3-4` merges with `0-1` spacing during orthogonal synthesis sprints, while rejecting covered subset merges). Queue ordering prioritizes `#0`, then `screen`-verified `full` promotion runs (including zero-edit direct promotions on unchanged measured checkouts via `submit_next_action(..., action="advance_experiment", queue_full_directly=True)`), then `screen` runs ahead of unscreened bare `full` sweeps, and `forersi resume` preserves pending `screen`/`full` evaluation modes and within-tier FIFO order. Across multiple evaluation units and parallel `Experimenter` seats, `claim_experiment` saturates idle parallel groups fairly first, reuses each seat's already-held units when co-leasing queued surpluses (`resource_ids` omitted), bounces broken or unprobed sink-violating claims immediately, reuses resident warm environments (`"hot_reload"` or `"warm_reuse"`) or zero-gap detached `"cold_start"` pipelines, and settles in seconds via `experiment_report.json`. Whenever any `Experimenter` worker sees free evaluation units and an empty queue in `AWAIT_QUEUE`, it runs bounded single-focus infrastructure turns (serialized by the single-writer study lock and preempted in `<1.5s` only when idle peer workers cannot absorb a newly queued run) until every applicable `#0` screen baseline, diagnostic artifact, warm-reuse harness, and stage-replay fixture exists on disk.
- Read-only immutability: Baseline `#0`, published `mature` checkouts, imported `--reference` sessions, and `shared_cache` assets stay unmodified in place; follow-up edits branch a new child node via `parent_exploration_ids`.
- Evaluation parity, value-aligned `adopted_conditions=[]` foundations, reference calibration, and pause-safe leases: Candidate `target_metrics.expected_value` entries align to the actual requested `screen` or `full` condition within measured sub-component sink bounds and are juxtaposed directly against post-run measurements in `CONCLUDE_EXPLORATION` and blind review. Candidate outputs write to `$ARTIFACTS_DIR` instead of Git checkouts or global deliverables before blind review, and built-in submission hooks enforce released hardware resources, non-empty per-node `artifacts/` outputs on `"valid"` measurements, and `"valid"`-backed `adopted_conditions` before persisting reports or promotions. Verified correctness or evaluation-fidelity `fix bug` repairs, reusable diagnostic/evaluation infrastructure, behavior-preserving net-subtractive decoupling, and clean first-generation foundations of higher-ceiling solver paradigms promote to `mature` via `adopted_conditions=[]` (badged `[stepping-stone: adopted=[]]` in `explorations/frontier_brief.md` so descendants can branch from them without overwriting canonical condition score leaders or `on_mature_promoted.py` deliverables). When the team introduces multi-tier fast screens (`status="reference"`) after `#0` is already settled, `Experimenter` calibrates `#0` under the same reference condition via `record_baseline_reference_measurements` without altering `#0`'s `mature` status or `valid` metrics. Session pauses (`[|| Pause]` or budget/quota pauses) preserve healthy running background experiment leases in `checkpoint.json` so `forersi resume` picks up live PIDs and completed `artifacts/` seamlessly, whereas `forersi stop`, `forersi delete`, `kick_and_respawn`, and `invalidate` tear down local process trees and run `cleanup_command`. Terminal closeout holds final hook execution and `TaskStop` until the resident Coordinator verifies the on-disk deliverables against `shared/operator_intent.md`.
- Live hot-switch support: When managed by `rsi-default` or updated via `<session>/runtime/.workflow-switch`, `TaskDefaultWorkflow` swaps delegated hooks, `prompts/`, `knowledge_base/`, and quotas live with under-1 ms fault rollback while pinning in-flight nodes to their starting workflow.

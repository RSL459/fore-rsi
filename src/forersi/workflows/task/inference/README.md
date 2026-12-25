<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `task-inference`

`TaskInferenceWorkflow` (`--workflow task-inference`) extends [task-default](../default/README.md) to optimize LLM and deep-learning serving engines around a fixed model architecture, accelerator chip, and cluster workload state. It pairs the packaged `knowledge/task-inference/` and `knowledge/task-default/` packages (`knowledge_bases = ("task-inference", "task-default")`, snapshotted into `<session>/runtime/knowledge/`) with the five packaged `skills/inference/` experiment-acceleration skills (`skills = ("inference",)`, snapshotted into `<session>/runtime/skills/`) so parallel branches optimize kernels, CUDA/HIP/MACA/ACL graphs, KV scheduling, speculative drafters, and collective paths while preserving output parity.

Pass `--workflow task-inference` when launching a direct single-layer serving optimization session, or specify it inside a task passed to default `rsi-default` when you want outer workflow supervision over the inference run.

## Launch and customization

Launch a direct multi-GPU inference optimization session:

```bash
forersi --session sglang-throughput \
  --workflow task-inference \
  --model gpt-5.4 \
  --task tasks/inference/sglang-throughput.md
```

Subclass `TaskInferenceWorkflow` instead of `TaskDefaultWorkflow` when building custom serving workflows that need the built-in inference prompt overlays, `task-inference` and `task-default` knowledge packages, default `skills/inference/` acceleration toolkit, and `inference_cache_dir` template variable.

## Inputs and startup discovery

- Task specification: Target model ID, precision and context-window constraints, concurrency regimes (`c=1` interactivity vs high-concurrency throughput), hardware unit limits, and server plus benchmark commands (see [SGLang Throughput Optimization](../../../../../tasks/inference/sglang-throughput.md)).
- Startup profiles: Before multi-branch iteration, `Explorer` maps model dimensions, hybrid/MoE layer layout, stage-split `EXTEND` and `DECODE` source hotspots, fusion/overlap catalog matches, and Roofline bounds into `shared/target_profile.md`, while `Experimenter` verifies accelerator SKUs (`nvidia-smi`, `rocm-smi`, MetaX `mx-smi`, or `npu-smi`), interconnects, dynamic device leases, persistent host compiler-cache mounts, and Rank-0 sublayer captures in `shared/experiment_runbook.md`.
- Reference reuse: Compatible `--reference` sessions can seed `#0` directly or share verified profiles and runbooks when hardware capacity and constraints match.

## Outputs and caches

- Customized serving codebase: Verified kernel, scheduler, graph, speculative-decoding, and runtime changes isolated under `workspaces/<id>-<slug>/` and summarized in `report.md` and `explorations/frontier_brief.md`.
- Persistent compiler, weight, and sublayer-capture caches: Shared per-workflow directory at `<cache-dir>/workflows/task-inference/` preserving host-mounted JIT/FX/TileLang/Triton/FlashInfer compiler caches (isolated per `<hostname>` and build slot when shared across NFS/Lustre nodes, sharing only read-only weights and captures), pre-warmed PageCache or IPC weight helpers, stage trace inventories, and Rank-0 sublayer `.pt` snapshots across `forersi delete`.
- Snapshotted five-stage acceleration skills and serving knowledge: Topic-indexed pure-Markdown `task-inference` and `task-default` knowledge packages snapshotted under `<session>/runtime/knowledge/` (shardable per `Explorer` seat via `AgentAllocation.knowledge_bases`) paired with the five zero-dependency skills snapshotted under `<session>/runtime/skills/` (`cache-compile-and-warm-load`, `profile-stage-bottlenecks`, `replay-layer-in-seconds`, `hot-reload-live-server`, and `fast-screen-and-kl-verify`).

## Operating boundaries

- Fixed constraints hold end to end, while internal pipeline architecture stays open: Declared precision/quantization limits, context lengths, lossless attention/state semantics, and quality checks (such as `GSM8K` or teacher-forced token parity) cannot be relaxed for speed, whereas `#0`'s internal module boundaries, synchronous waits, graph capture splits, and launch flags are completely open to cross-module structural replacement.
- Screening, `Experimenter`-coordinated warm/cold batching, and promotion parity: `Experimenter` coordinates evaluation turnaround so `hot-reload` convenience never restricts `Explorer` architectural overhauls. Single-GPU `<5 s` captured-sublayer replays, dummy-weight dry runs, resident hot-swapped worker checks (`hot-reload-live-server` pre-mounted across all `DP`/`TP` ranks and `Prefill + Decode` role nodes for topology-compatible candidates via `execution_mode="hot_reload"` or `"warm_reuse"`), zero-gap detached remote `tmux`/`setsid` `"cold_start"` pipelines for multi-module, stream/collective-overlap, graph, or launch-flag overhauls, and early-stopped streaming screens record `status="reference"` (anchored on `#0` under matching condition names), settling in seconds via `experiment_report.json` (`profile_paths` and executed `experiment_commands`) while bounded idle `AWAIT_QUEUE` turns close `shared/findings.json` and hot-reload hook gaps on disk. Clean `screen` winners fast-track directly to `evaluation_mode="full"` (`queue_full_directly=True`), matching formal `status="valid"` promotion runs to physical compatibility across the full `#0` workload with zero errors and zero grace-period cancellations: zero-edit `screen` winners run directly via `execution_mode="warm_reuse"` after flushing KV, prefix, and recurrent state; candidates with unchanged launch flags and static buffer topologies whose `ProcessStateGuard` check (`state_drift == []`, `dead_symbols == []`, and non-empty recaptured device graphs) plus dual-state KL parity pass run directly via `execution_mode="hot_reload"`; and cached `execution_mode="cold_start"` restarts run only on `cold_restart_required: true`, multi-round hot-swap fragmentation warnings, sticky device faults, or structural topology, communicator, non-resizable static-pool, or FX-inlined subgraph changes.

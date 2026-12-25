<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Specialize Inference Code Across One Model, One Chip, and One Cluster State

General-purpose serving engines pay recurring runtime dispatch, copy, and conservative scheduling costs to support hundreds of models, chips, and cluster layouts. When the deployment target fixes one model architecture, one accelerator chip, and one live cluster and workload state, lock onto all three axes up front, strip unused generality on the critical path, and synthesize orthogonal improvements into one cohesive, customized inference codebase.

## Motivation

Upstream serving frameworks such as SGLang, vLLM, and TensorRT-LLM are designed for broad hardware and model coverage: every decode step traverses generic Python dispatch tables, dynamic metadata reconstruction, defensive feature checks (LoRA, multimodal inputs, guided decoding, heterogeneous KV formats, general logit penalties), portable kernel tile grids, and topology-agnostic NCCL/scheduling defaults. When an optimization team treats the engine as an opaque black box and sweeps CLI launch flags, or writes disconnected one-off micro-patches without locking onto the exact model dimensions, silicon ridge point, and physical GPU interconnect, iterations stall quickly inside 1–2% noise while 30–60% of real hardware headroom remains trapped behind portability layers.

Observable warning signs appear early in exploration pools: branches tune server flags without reading `config.json` or `nvidia-smi topo -m`; parallel Explorers carve a single model into 8–9 isolated local submodules (single GEMV helper, single recurrent op, or `<1%` frontend tokenization) merely to avoid touching active teammates' files; low-concurrency (client concurrency `1`) optimizations degrade higher-concurrency (client concurrency `16+`) throughput because dispatch ignores actual GPU single-step active batch size `bs` and token count `M`; or validated kernel, graph, and scheduler improvements remain stranded on separate `mature` leaves instead of converging into one deliverable codebase.

## Principles and Judgment

Bespoke inference optimization treats `(Model x Chip x Cluster State)` as compile-time and architectural invariants on the active hot path:

1. Model lock: exact layer types and ordering (attention, recurrent/state-space blocks, dense vs MoE FFN with exact routed/shared expert counts and `top_k`), `hidden_size`, `head_dim`, `rotary_dim`, `vocab_size`, context window, precision/quantization constraints (when fixed by the task), and greedy (`temperature == 0`) vs stochastic sampling.
2. Chip lock: exact accelerator SKU, SM/CU count, Tensor Core MMA tile shapes, per-SM SRAM and register limits, L2 size, HBM bandwidth, peak FLOPs, and arithmetic intensity ridge point (`Peak_FLOPs / Peak_HBM_BW`, roughly 155–165 FLOPs/byte in BF16 on A100-80GB and ~295 FLOPs/byte on H100). Below the ridge point (small single-step batch `bs=1..2` decode), wall time is governed by HBM bytes transferred plus kernel launch and collective latency; above the ridge point (prefill and larger active token batches), Tensor Core utilization and prefill/decode interference dominate.
3. Cluster and workload lock: physical interconnect (`nvidia-smi topo -m` NVLink vs PCIe switches/host bridges), NUMA socket affinity, live host contention, single-instance deployment limits (`TP`/`EP`/`PP`, CPU, RAM) versus parallel experiment GPU permits, target client concurrencies (concurrency `1` interactivity vs concurrency `N` throughput, and the resulting server-side `bs` distribution under client think-time), and multi-turn prefix-cache reuse distribution.

Judge every candidate specialization by its coupled Amdahl and Roofline ceiling across all target concurrencies:

```text
S_end_to_end = 1 / ((1 - f) + (f / s) + a)
```

where `f` is the target stage's measured steady-state share at that concurrency regime, `s` is realistic local speedup bounded by silicon bytes or FLOPs, and `a` is added packing, sync, or conversion cost. Prioritize stages with large `f` and clear physical headroom (`>= 3–5%` end-to-end), and dispatch regime-sensitive logic dynamically by active GPU token batch `M` (or active request batch `bs`) so low and high client concurrencies improve together.

## Practice

1. Persist and refresh reusable shared profiles and read them on demand: at startup (including refreshing inherited `--reference` files when hardware capacity or starting baselines advance), `explorers` distills `config.json` and the engine's ingress -> scheduler -> KV/state pool -> model runner -> CUDA graph -> kernel -> collective -> detokenizer path into `shared/target_profile.md`, and `experimenters` queries live GPU SKUs, `nvidia-smi topo -m`, NUMA affinity, and warm timing baselines into `shared/experiment_runbook.md` in parallel, sizing bring-up depth to the session budget in `pace_telemetry` so all Explorers, Checkers, Experimenters, and Watchdogs consult those shared files on demand.
2. Divide parallel Explorers by cohesive pipeline, operating regime, or competing hypothesis, never by carving peripheral submodules: in GPU inference, memory round-trips and metadata handoffs between adjacent stages often cost more than arithmetic inside one op. Optimize complete producer-consumer paths across whatever architectural or kernel boundary owns the bottleneck, allow multiple Explorers to test genuinely distinct designs on a dominant (`>= 20%`) bottleneck, and drop `<2%` peripheral busywork when device or scheduling execution dominates.
3. Screen progressively without double-boot penalties: test custom Triton/CUDA kernels and math fusions in a 5–20s standalone 1-GPU parity and latency script (`reference` status) before booting a full model server, and inside full-server runs check an initial post-warmup window so regressions exit early while winners reset runtime caches and continue seamlessly through full multi-concurrency evaluation (`valid` status) in the same live process.
4. Consolidate diverged branches onto one trunk: when `report.md` shows multiple compatible `mature` branches across kernels, graphs, KV/prefill scheduling, and collectives sitting on separate leaves, combine them in a multi-parent synthesis (`parent_exploration_ids` listing the merged parents) so isolated wins converge into one cohesive codebase.

## Boundaries and Exceptions

Everything not marked fixed by the task (including weight, KV, or activation quantization, state representations, execution architecture, and custom kernels) is open to specialization. Never hardcode benchmark prompt strings, dataset answers, or truncated generation (`max_tokens` or premature EOS), and enforce every constraint the task explicitly marks fixed (such as fixed `dtype`/precision, lossless attention/state semantics, `context_length`, or deployment topology) end-to-end across weights, runtime KV/recurrent state, and computation without exploiting timing-only harnesses that omit a live quality score. Do not break fallback paths needed during server warmup, weight loading, or variable-length prefill chunks when specializing fixed-shape decode graphs.

## Examples and References

On a hybrid MoE + linear-attention model (`Qwen3.5-35B-A3B` BF16) running on a single A100-80GB (`TP=1`, 256K context) at client concurrency `1` and `16`, generic engine defaults spend substantial decode time in unfused Gated-DeltaNet elementwise/recurrent ops, small-M MoE grouped-GEMM padding at `bs=1`, full `[B, vocab]` FP32 logit materialization under `temperature=0`, and oversized prefill chunks spiking concurrency-`16` ITL. Locking kernel constants to the exact layer dims, dispatching `M <= 16` MoE tokens to a padding-free token-parallel kernel, using chunked BF16 argmax for greedy decoding, and adapting prefill chunk budgets by active GPU decode batch size `bs` compounds orthogonal wins into one cohesive serving implementation.

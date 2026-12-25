<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Design Inference Optimizations Across Kernels, Engine Scheduling, Routing, and Disaggregation

An inference bottleneck observed at one layer often originates from, or shifts immediately to, an adjacent execution, scheduling, routing, or cluster-placement boundary. Frame candidate designs with explicit data, state, and control ownership across layers, verify micro-optimizations under full service batching and streaming, and re-profile after each adopted gain as the critical path moves.

## Motivation

Inference systems couple microsecond GPU kernels with millisecond Python/Rust schedulers, multi-gigabyte KV/state pools, stateful HTTP/SSE routers, and multi-minute replica scaling loops. Optimizing one layer in isolation routinely produces local wins that vanish (or turn into regressions) inside the full service: a custom fused operator breaks `torch.compile` or CUDA Graph capture in the model runner; a larger prefill chunk accelerates client concurrency-`1` TTFT while blowing up concurrency-`16` decode tail ITL; aggressive cache-affinity routing overloads one replica's queue past the saved prefill time; or adding prefill workers in a disaggregated P/D deployment piles up unconsumed KV transfers when decode memory or NIC fan-in is the true bottleneck.

Warning signs appear when branches tune parameters within a single class without tracing callers and consumers, report standalone kernel speedups without checking service-level batching and memory side effects, or stack multiple cross-layer edits without defining which component owns reservations, aborts, and buffer lifetimes.

## Principles and Judgment

Assign every mechanism to the layer that owns its state and invariants, and evaluate coupled costs across boundaries:

1. Operators and graph runtime: owns arithmetic, SRAM/register fusion, operand/scale layouts, persistent/warp-specialized tiling, custom-op compiler metadata, and CUDA/HIP/MACA graph capture and memory pools.
2. Single-engine internals: owns continuous batching, chunked-prefill token budgets, paged KV and hybrid recurrent state lifecycles, speculative draft/verify scheduling, intra-instance TP/EP/CP/PP collectives, and CPU-GPU overlap loops.
3. Multi-instance request routing and admission: owns arrival queueing, deadline-feasibility admission, per-tenant fairness, in-flight dispatch reservations, prefix-affinity versus queue-delay scoring, and client disconnect cancellation propagation.
4. Cross-stage disaggregation and tiered storage: owns cross-stage execution boundaries, pre-registered RDMA/NVLink state and activation transfers, tiered DRAM/NVMe prefetching, and cross-stage failure/drain cleanup.
5. Cluster capacity and placement: owns GPU/NUMA/topology placement, sharded/peer checkpoint loading, sleep/wake recovery, and startup-aware token/KV-pressure autoscaling.

Before implementing a cross-cutting change, account for four conservation checks: what work or byte traffic is removed, what conversion/metadata/transfer work is added, how resident HBM headroom for KV caches changes, and whether behavior flips between low-concurrency latency (client concurrency `1`, single-step batch `bs=1`) and high-concurrency throughput (client concurrency `N`, larger active `bs`).

## Practice

1. Trace producer-consumer contracts end to end before editing: inspect tensor shapes, stride/scale conventions, stream synchronization, graph-capture eligibility, and request cancellation/flush hooks across the caller, target module, and consumer.
2. Compare alternative ownership boundaries explicitly when diagnosing a bottleneck: for example, deciding whether `TP=2` collective stalls should be solved by custom P2P `all_reduce` kernels (operator layer), compute-communication overlap (engine layer), or switching to `DP=2, TP=1` with prefix-aware routing (routing + cluster layer).
3. Validate bottom-up, then audit full-service integration:
   - Use standalone real-shape harnesses (`reference` status) to verify numerical fidelity and isolated operator/transfer speed quickly.
   - Immediately inspect full-service behavior (`valid` status) across target client concurrencies (concurrency `1` and concurrency `N`) to check whether padding, graph bucketing, host scheduling, KV memory displacement, or streaming serialization diluted the local speedup, fixing integration friction at its owning boundary rather than abandoning a sound mechanism prematurely.
4. Re-attribute remaining costs after each `mature` milestone: accelerating GEMMs exposes host launch gaps or collectives; eliminating launch gaps exposes detokenization or router queueing. Capture a brief targeted profile whenever a major shift changes the dominant stage.

## Boundaries and Exceptions

Respect the task's mutable scope and deployment budget: in single-instance engine tasks (`TP=1` or fixed single-node GPUs), focus on operator, graph, KV/state, engine-scheduler, collective, and host-streaming layers rather than introducing external cluster orchestrators or multi-node proxies not part of the deliverable. Conversely, when multi-replica or disaggregated serving is in scope, evaluate total GPU count across all stages (`E + P + D`) rather than reporting single-stage throughput in isolation.

## Examples and References

On a multi-GPU MoE serving task, observing slow decode steps inside `all_reduce` could prompt kernel-only tuning, yet cross-layer inspection often reveals two larger wins first: pinning each rank's process and first-touch buffers to its GPU-local NUMA node eliminates 3–4 ms of host arrival skew inside collectives, and, when model weights plus target-context KV fit on fewer ranks, replacing cross-PCIe `TP=2` with two `TP=1` data-parallel replicas eliminates per-layer barriers altogether while doubling aggregate concurrency-`16` throughput. Detailed mechanism notes for each layer are indexed in `../knowledge/index.md`.

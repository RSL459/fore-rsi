<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Request Latency Through Topology-Aware Cache Placement

Scaling out inference replicas without coordinating where prefix caches live either scatters related multi-turn sessions into repeated cold recomputation or funnels every remote cache restore through one congested interconnect link. Topology-aware replica and cache placement aligns worker affinity with high-speed NVLink islands, host NUMA DRAM, and RDMA fabrics so restoring cached key-value (KV) state remains faster than recomputing prefill from scratch. Analytical transfer-versus-compute bounds, disaggregated design-space modeling, and upstream `llm-d` and vLLM Production Stack source analysis define when locality-aware placement lowers end-to-end latency.

## Motivation

When an autoscaler adds GPU replicas to absorb rising traffic, placement controllers typically pick whichever cluster nodes have free GPUs without considering where warm KV caches reside or how those GPUs connect to shared memory tiers. Placing a new worker across a slow cross-rack link from an existing cache pool forces an awkward choice: either isolate the replica so every shared-prefix request routed there pays full cold-prefill compute, or pull multi-gigabyte KV blocks across a contended network link that takes longer to traverse than recomputing the tokens locally.

Conversely, packing every cache-dependent request onto one node to maximize hit rates turns that node's NIC, PCIe root complex, or host DRAM bus into a fan-in bottleneck. Placement decides where compute capacity and cached state physically sit across hardware domains, whereas per-request routing only chooses among already-placed replicas. Keeping state reuse genuinely faster than recomputation requires placing workers and cache tiers with explicit awareness of link bandwidth, state footprint, and multi-model GPU quotas.

## Principles and Analysis

For any candidate replica placement, total request service time follows:

```text
T = T_queue + T_restore + T_uncached_prefill + T_decode
```

Whether restoring a cached prefix from GPU high-bandwidth memory (HBM), pinned host DRAM, or a remote RDMA node beats cold prefill depends directly on link throughput and tensor size, and first requires exact compatibility across model checkpoint revision, positional encoding, KV data type, and connector block layout.

Consider a concrete arithmetic comparison: restoring `3 GiB` (`3.22 GB`) of cached KV state across an effective `20 GB/s` PCIe or 200 GbE path incurs a minimum raw payload floor of `161 ms` before index lookup, buffer staging, or multi-tenant link contention. If a fast Tensor Core replica can recompute that same prefix in `40 ms`, remote restoration actually slows the request down by more than `120 ms`; if the prefix belongs to a massive context or compute-heavy model needing `500 ms` of prefill, paying `161 ms` to restore wins easily. Because both paths still execute the uncached prompt suffix, blindly picking the placement with the longest token match does not guarantee the lowest latency.

Replicating hot prefixes across multiple NVLink or rack domains relieves fan-in link saturation at the cost of extra HBM/DRAM footprint and warmup traffic. Keep weight caching separate from KV placement when budgeting startup: pre-cached local model weights shorten container boot time without supplying warm request KV blocks.

## Method

Align replica placement and disaggregated prefill-decode (P/D) pairing with physical interconnect hierarchies (including GPU-to-NIC PCIe switch affinity, intra-node NVLink/NVSwitch domains, host NUMA memory channels, rack-local RDMA fabrics, and shared storage bandwidth) while respecting guaranteed GPU quota floors when multiple models share a cluster. Account for exact KV state geometry: dense BF16 attention, compressed multi-head latent attention (MLA), and hybrid recurrent layers carry vastly different byte footprints; quantizing model weights to FP8 accelerates matrix compute without shrinking BF16 remote KV transfers; and mismatched tensor-parallel (TP) widths between producer and consumer pools can force extra gather or replication traffic.

Keep subsystem ownership boundaries distinct: the cluster orchestrator owns pod topology placement, quota borrowing, and worker lifecycles; the KV storage engine and connector own physical block transfers; and the gateway router selects live endpoints per request. A distributed KV block index merely reports where cached hashes currently reside; it neither provisions workers nor reserves interconnect bandwidth.

A topology-aware placement workflow operates in five steps:

1. Enumerate candidate node groups satisfying GPU count, tensor/pipeline parallelism, P/D partner proximity, and multi-model quota constraints.
2. Query active prefix distributions, classify available cache tiers (local HBM, same-NUMA DRAM, intra-rack RDMA, or cross-rack storage), and compute exact per-request KV transfer bytes for the active model architecture.
3. Estimate net `queue + contended_restore + uncached_prefill` latency across the expected workload mix, factoring in cold-replica warmup overhead and duplicate-cache memory consumption.
4. Provision replicas inside the topology domain that minimizes net latency without saturating shared host or rack links, and advertise endpoints to routers only after weight and connector initialization finish.
5. Upon scale-down retirement, release node-local ephemeral caches cleanly through their engine owner while allowing shared remote-tier blocks to follow their independent retention TTL.

In current open-source stacks, `llm-d`'s cost-aware memory store (`cost_aware_memory.go`) bounds prefix-index memory consumption rather than placing Kubernetes pods, vLLM Production Stack (`routing_logic.py`) pairs LMCache lookups with cache/load routing rather than automatic pod migration, and Kueue (`kueue-rebalancing`) manages multi-model quota floors, spare-GPU borrowing, and preemption. Notice that weighted cache-affinity routers commonly apply static tier multipliers (such as discounting offloaded DRAM/remote hits by `0.5` relative to GPU-resident hits) as a coarse preference heuristic rather than a link-calibrated millisecond model, while non-prefill stages (standalone vision encoders or dedicated decode pools) route purely on active load.

## Results and Boundaries

- Measured outcome: Upstream `llm-d`, Kueue, and Production Stack architectural analysis alongside the Attention-FFN Disaggregation (AFD) design-space modeling study on NVIDIA B200 GPUs (comparing intra-domain scale-up NVLink against cross-node scale-out RDMA placement for FP8 Mixture-of-Experts P/D serving) confirm that matching replica placement to interconnect bandwidth bounds prevents state-transfer bottlenecks from erasing prefix-cache and disaggregation gains.
- Trade-offs and boundaries: Packing cooperating P/D pairs and cache-sharing replicas tightly inside one NVLink or rack island minimizes transfer latency at the risk of correlated domain exhaustion and higher duplicate-cache memory use when spilling across islands. Analytical topology models establish hardware-link feasibility boundaries rather than a fixed universal speedup ratio, so placement policies must re-evaluate transfer versus recompute thresholds whenever prompt lengths, KV precision, or link contention shift.

## References

- [llm-d cost-aware KV block index memory store (commit 5253f555)](https://github.com/llm-d/llm-d-inference-scheduler/blob/5253f55516f496129248766d1e4b745daba68887/pkg/kvcache/kvblock/cost_aware_memory.go)
- [vLLM Production Stack routing logic (commit 4e076e8d)](https://github.com/vllm-project/production-stack/blob/4e076e8de3698a3729b575e3a5ade65ffbb929cf/src/vllm_router/routers/routing_logic.py)
- [llm-d Kueue multi-model quota and rebalancing guide (commit 277b34d0)](https://github.com/llm-d/llm-d/blob/277b34d062ff954435cf8b1b05efbd75090cf788/guides/workload-autoscaling/kueue-rebalancing/README.md)
- [Attention-FFN Disaggregation (AFD) scale-up versus scale-out design-space study (arXiv:2605.28302v1)](https://arxiv.org/html/2605.28302v1)

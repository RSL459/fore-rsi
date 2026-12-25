<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Hide KV Loading Latency Through Tiered Prefetch

Offloading evicted key-value (KV) cache pages to host DRAM, local NVMe SSDs, or remote memory pools greatly expands effective prefix-cache capacity, yet blocking execution on synchronous whole-prefix restores can stall time to first token (TTFT) longer than recomputing prefill from scratch on fast GPUs. Layerwise asynchronous prefetching and lock-safe staging pipelines overlap lower-tier transfers with active transformer computation while protecting concurrent decode steps from SM or PCIe contention. Analytical transfer-versus-compute modeling and upstream source analysis of LMCache and NVIDIA Dynamo establish when tiered cache hits genuinely reduce user-visible latency.

## Motivation

GPU high-bandwidth memory (HBM) holds only a few dozen gigabytes of spare KV blocks after model weights load, causing multi-turn chat sessions and shared enterprise document prefixes to evict rapidly under traffic bursts. Tiered caching engines extend capacity by demoting cold KV blocks to pinned host DRAM (L1/L2), local NVMe drives, or disaggregated cluster memory pools, achieving high nominal cache-hit percentages across large working sets.

However, a high cache-hit rate does not automatically improve TTFT. Pulling a 1 GiB cached prefix synchronously over a contended PCIe bus or network link before layer 0 begins executing (while paying index lookup, host buffer staging, and queue delays) frequently takes longer than running dense Tensor Core prefill on modern accelerators. Furthermore, poorly implemented host-to-device (H2D) copy kernels or uncoordinated transparent hugepage compaction can steal GPU streaming multiprocessors (SMs) and host memory bandwidth from active decode batches, turning a supposed cache hit into both slower TTFT and spiked inter-token latency.

## Principles and Analysis

For standard dense or grouped-query attention, total KV payload bytes per tensor-parallel rank equal `D = 2 * L * N * H_kv * d * b`, given `L` transformer layers, `N` cached tokens, `H_kv` local KV heads, head dimension `d`, and `b` bytes per element (head replication, multi-head latent attention (MLA), and hybrid recurrent-attention models instead follow their exact per-layer state shapes). On a 32-layer model with 8 KV heads, head dimension 128, and BF16 precision (`b = 2`), an 8,192-token prefix occupies exactly `1 GiB` unsharded. Even at an effective sustained link rate of `20 GiB/s`, raw payload transport alone requires `50 ms`, before counting metadata lookup, page faults, layout packing, and destination block allocation.

First-token latency on a lower-tier cache hit decomposes as:

```text
T_hit = T_lookup + T_queue + T_stage + max(0, T_copy - T_overlap) + T_remaining
```

A tiered restore wins only when `T_hit` is strictly smaller than recomputing prefill over the same `N` tokens. Here `T_overlap` counts actual concurrent GPU computation executing while data moves, merely calling an asynchronous submit API without overlapping compute provides zero `T_overlap` credit, and concurrent background saves or active decode traffic reduce effective copy bandwidth below nominal link ratings.

In a layerwise prefetch pipeline, the engine restores layer 0 first, runs layer 0 projection and suffix attention while prefetching layer 1 in the background, and stalls only when layer `i + 1` has not yet arrived. In steady state, per-layer exposed time approaches `max(T_layer_copy, T_layer_compute)` plus pipeline fill and drain tails. Whole-prefix onboarding before forward execution forfeits intra-request layer overlap (though it can overlap with prior batch iterations), while SSD-to-DRAM-to-HBM restores introduce a three-stage pipeline where host memory bandwidth saturation can serialize seemingly independent transfers.

## Method

Clean tiered prefetching separates cache placement policy from asynchronous transfer lifetimes. The storage controller locates reusable blocks, pins or locks source entries against eviction, reserves destination HBM or L1 buffers upfront, and submits non-blocking transfers; the inference engine consumes a block only after its readiness event fires, and completion callbacks release source and destination locks safely even when a request cancels mid-flight.

Prefetch lookahead distance trades waiting stalls against premature destination HBM occupancy. In LMCache, `prefetch_controller.py` coordinates multi-tier restoration across fast local L1 memory and slower L2 backends through an explicit five-stage reservation lifecycle:

1. Acquire read locks on blocks already resident in L1 and dispatch asynchronous L2 lookup-and-lock requests for missing prefix chunks.
2. Collect resolved L2 locations and invoke the placement policy to plan restores (in the cited implementation, resolving target placement to a single L1 manager).
3. Reserve destination L1 buffers before starting data movement, then submit asynchronous source-to-destination read tasks into those reserved slots.
4. Upon transfer completion, admit restored objects into the L1 index, signal readiness to waiting consumers, and release both L2 source locks and temporary destination locks.
5. If a client request cancels early, retire unused reservations immediately, while deferring buffer reclamation on in-flight transfers until hardware DMA completion confirms no outstanding write still owns the memory.

NVIDIA Dynamo's KV Block Manager (`offload/pipeline.rs`) similarly decouples offload/onboard policy, batch coalescing, precondition checks, and physical transport across HBM, pinned DRAM, NVMe SSD, and object storage. Note that layerwise overlap additionally requires explicit per-layer synchronization hooks inside the model runner; submitting asynchronous transfers through Mooncake alone does not create a layerwise compute-and-wait schedule.

## Results and Boundaries

- Measured outcome: Source and analytical evaluation across LMCache and Dynamo KVBM architectures demonstrates that overlapping tiered DMA restores with prior batch execution or earlier transformer layers hides transfer latency whenever `T_layer_copy <= T_layer_compute` and link headroom exceeds concurrent write-back traffic, scaling effective prefix capacity from tens of gigabytes in HBM to terabytes across host DRAM and NVMe.
- Trade-offs and boundaries: Long, repeatedly shared prompts benefit strongly when PCIe or RDMA bandwidth is uncontended, whereas short prompts, low-reuse workloads, or saturated host memory buses make lower-tier restores slower than direct GPU recomputation. When restoring from host DRAM alongside active GPU decode, engines must use dedicated hardware DMA copy engines (`cudaMemcpyAsync` on a separate CUDA transfer stream) rather than SM-executed unified virtual addressing (UVA) copy kernels that steal compute SMs and spike decode latency, and hosts must disable synchronous multi-hundred-gigabyte transparent hugepage compaction or cross-NUMA staging bursts during live traffic.

## References

- [LMCache prefetch controller implementation](https://github.com/LMCache/LMCache/blob/4d69cdc43ac9bab9c0c1cd5cac380c480cb32224/lmcache/v1/distributed/storage_controllers/prefetch_controller.py)
- [LMCache distributed prefetch controller design](https://github.com/LMCache/LMCache/blob/4d69cdc43ac9bab9c0c1cd5cac380c480cb32224/docs/design/v1/distributed/storage_controllers/prefetch_controller.md)
- [NVIDIA Dynamo KVBM onboarding architecture](https://github.com/ai-dynamo/dynamo/blob/7708f041a965e35374af976ab8ad610b9537e3bc/lib/kvbm-engine/docs/onboarding.md)
- [NVIDIA Dynamo KVBM offload pipeline implementation](https://github.com/ai-dynamo/dynamo/blob/7708f041a965e35374af976ab8ad610b9537e3bc/lib/kvbm-engine/src/offload/pipeline.rs)

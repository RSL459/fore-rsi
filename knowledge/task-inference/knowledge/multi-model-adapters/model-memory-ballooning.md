<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Share GPU Capacity Through Multi-Model Memory Ballooning

Colocating completely different base language models on shared GPUs with fixed memory limits strands unused key-value (KV) cache capacity whenever traffic shifts between models, whereas tearing down and restarting whole engine processes triggers multi-ten-second cold-start stalls. Virtual-memory KV ballooning (as in Prism and `kvcached`) paired with reusable engine pools and parallel NVLink weight loading lets staggered models expand and contract across physical GPU memory elastically. This entry is backed by published OSDI 2026 cluster evaluations from Prism, `kvcached` driver source documentation, and ServerlessLLM checkpoint-loading analysis.

## Motivation

Multi-LoRA serving works only when every tenant shares the exact same base model architecture and frozen backbone weights. Real enterprise and cloud platforms, however, routinely host dozens of distinct full checkpoints side by side (such as specialized 7B code models, 8B multilingual assistants, 32B reasoning models, and 70B domain models) whose daily and minute-by-minute request bursts peak asynchronously.

Standard inference engines such as vLLM and SGLang pre-allocate a static fraction of GPU high-bandwidth memory (HBM), typically `gpu_memory_utilization = 0.90` for a single model, or rigid fractions like `0.45` each when colocating two engines, into contiguous KV cache tensors at startup so CUDA Graphs and paged-attention block tables hold stable device pointers. Under staggered multi-model traffic, static partitioning hits a severe efficiency wall: Model A sits idle holding 30 GiB of empty physical KV cache pages while Model B on the exact same GPU runs out of KV blocks and starts preempting active user requests. Conversely, fully shutting down Model A and spawning a fresh engine process whenever demand shifts incurs brutal cold-start delays from CUDA context creation, distributed communicator initialization, and single-GPU PCIe weight loading. GPU virtual-memory ballooning resolves this conflict by decoupling each engine's fixed virtual KV address space from on-demand physical HBM page backing.

## Principles and Analysis

Using GPU virtual memory management APIs (such as `cuMemAddressReserve`, `cuMemCreate`, and `cuMemMap`), each colocated engine reserves a full-sized, stable virtual address range for its KV cache tensors at startup without committing physical HBM upfront. Physical pages are mapped into that virtual range only as active token blocks are allocated, and unmapped back to the shared device pool as requests finish, leaving every logical tensor pointer and captured CUDA Graph address completely unchanged. Distinct models share raw physical HBM capacity cleanly without ever sharing KV state contents or attention head geometries.

At any instant across `J` colocated models on a GPU of physical HBM capacity `C`, physical memory feasibility requires:

```text
Σ_j (W_j + K_j + A_j) + R <= C
```

where `W_j` denotes resident model weights, `K_j` denotes currently mapped physical KV pages, `A_j` denotes peak activation and workspace buffers, and `R` denotes CUDA driver and runtime reserve. Virtual address reservations can safely exceed `C` because unmapped virtual ranges consume zero HBM. Whenever Model A's active token load drops, its physical `K_A` shrinks automatically so Model B's `K_B` can expand; if aggregate weight plus live KV demand still exceeds `C`, completely idle resident weights `W_idle` are evicted while preserving warm engine worker pools for fast reactivation. Only simultaneous peak bursts across colocated models remain bounded by physical `C` and require cross-GPU routing or admission control.

## Method

Multi-model sharing combines an OS/driver-level virtual KV page allocator (`kvcached`) with a cluster-and-node coordination layer (Prism) managing model placement, weight eviction, and fast parallel reactivation.

### Design

At the memory layer, `kvcached` intercepts KV block allocations and maps physical HBM pages aligned to each model's head/layer page geometry, reclaiming physical pages only once all blocks sharing a physical page have been freed. At the node and cluster layer, Prism pairs complementary-demand models onto shared GPUs, arbitrates local execution steps via latency-slack scheduling so colocated engines do not collide uncontrollably on SM compute, and maintains warm pre-initialized engine process pools that keep CUDA and NCCL contexts alive across weight evictions.

When an evicted model must wake back up on a multi-GPU node, Prism accelerates weight restoration independently of KV ballooning: instead of reading the full checkpoint over a single GPU's host-to-device PCIe link, it shards checkpoint reads across all GPUs on the node in parallel over their respective PCIe links and gathers shards at high speed across intra-node NVLink using bounded streaming buffers. Note that feature support differs slightly across artifacts: the OSDI 2026 Prism paper system, the archival `prism-research` prototype, and the standalone `kvcached` driver release evolve on independent schedules regarding prefix caching and CUDA Graph combinations.

### Implementation

The runtime lifecycle of virtual KV ballooning and warm-pool weight swapping proceeds as follows:

```text
// Engine initialization
reserve stable virtual KV address range V_j for each engine pool slot (0 physical pages mapped)

// Active serving & elastic KV growth
on allocate_kv_blocks(model_j, block_ids):
    for page in unmapped_physical_pages_covering(V_j, block_ids):
        phys_page = shared_hbm_pool.alloc_or_reclaim_idle_kv()
        vmm_map(V_j, page.virtual_offset, phys_page)
run model_j forward pass using unchanged virtual KV pointers V_j

// Elastic reclamation & idle-model weight eviction
on free_kv_blocks(model_j, block_ids):
    for page in fully_unused_pages(V_j, block_ids):
        vmm_unmap(V_j, page.virtual_offset)
        shared_hbm_pool.release(page.phys_page)

if incoming_model_k_needs_hbm_beyond_free_kv():
    quiesce_and_evict_weights(idle_resident_model_i)  // keep warm engine process & V_i alive
    parallel_pcie_to_nvlink_stream_weights(model_k, warm_engine_slot)
```

Every model runs its unmodified checkpoint weights, precision, and tokenizer with no retraining. Upstream `kvcached` v0.1.6 (`94d117c`) documents tested integration with vLLM (through v0.30.0) and SGLang (through v0.5.20), supporting standard, GQA, and hybrid attention layouts across both NVIDIA CUDA and AMD ROCm GPUs (defaulting to non-contiguous KV layout on AMD and automatically enlarging physical page granularity when per-block byte footprints exceed default page size under wide layers or specific tensor-parallel splits).

## Results and Boundaries

- Measured outcome: Evaluating 58 distinct models spanning 1B to 70B parameters across four 8x NVIDIA H100-80GB nodes (up to 32 GPUs total), the OSDI 2026 Prism system meets 99% of both TTFT and TPOT targets at tight SLO scales (5x dedicated-GPU P95 TTFT and 2x dedicated-GPU P95 TPOT) using just 16 H100 GPUs (halving hardware footprint relative to 32 GPUs) whereas baseline MuxServe++ requires 20 GPUs and only reaches 99% TTFT attainment once the TTFT target is relaxed to 30x or looser. These cluster-level savings reflect the combined effect of `kvcached` KV ballooning, demand-complementary placement, slack arbitration, and parallel NVLink weight loading.
- Trade-offs and boundaries: Virtual memory `map`/`unmap` calls add microsecond-to-millisecond driver overhead on page growth/shrink transitions, and sub-page block fragmentation can temporarily hold partially occupied physical pages until every resident block on that page frees. Virtual addressing cannot conjure physical HBM during synchronized traffic spikes across colocated models, simultaneous bursts still trigger weight swapping or queueing. For live request migration during swaps, systems such as ServerlessLLM highlight an orthogonal trade-off between host-optimized direct-I/O checkpoint loading plus token-replay migration (spending GPU prefill compute to rebuild KV state) versus direct network KV state transfer (spending interconnect bandwidth).

## References

- [Prism, OSDI 2026 presentation](https://www.usenix.org/conference/osdi26/presentation/yu-shan) and [OSDI 2026 paper PDF](https://www.usenix.org/system/files/osdi26-yu-shan.pdf) (July 2026): GPU virtual-memory KV ballooning, warm engine pooling, parallel PCIe-plus-NVLink loading, and 58-model H100 cluster evaluations.
- [`kvcached` repository at `94d117c`](https://github.com/ovg-project/kvcached/tree/94d117c1e2d6e6c190223e1de35d38e1882c7acb): v0.1.6 virtual-memory KV allocator plugin for vLLM and SGLang across CUDA and ROCm, hybrid-attention support, and page-sizing rules.
- [Prism research prototype repository](https://github.com/Multi-LLM/prism-research): reference prototype scripts and scope documentation.
- [ServerlessLLM, OSDI 2024 / arXiv:2401.14351v1](https://arxiv.org/html/2401.14351v1) and [ServerlessLLM repository](https://github.com/ServerlessLLM/ServerlessLLM): loading-optimized checkpoint layout, pinned direct-I/O transfers, and live token-replay migration.

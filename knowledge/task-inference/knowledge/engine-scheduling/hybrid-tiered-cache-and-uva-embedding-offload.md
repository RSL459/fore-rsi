<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Expand Effective KV Capacity with Host-Pinned Embeddings, DMA Tiered Prefetch, and Recurrent-First State Restores

On long-context models where GPU memory capacity limits concurrent batch size and prefix-cache retention, moving low-traffic untied token embeddings and evicted prefix state to NUMA-local host DRAM unlocks large first-token and throughput gains when copy paths avoid GPU compute contention. Full 256K-context multi-concurrency serving evaluations and controlled copy-interference experiments confirm three practical laws: pinning untied input embeddings in host DRAM via Unified Virtual Addressing (UVA) reclaims ~1 GiB of GPU HBM for KV pages at microsecond cost; restoring compact recurrent states before streaming full-attention KV pages over hardware DMA copy engines hides host-to-device latency with under 5% decode interference; and forcing Linux hugepage compaction on 100+ GiB host pools causes multi-minute startup stalls.

## Motivation

Serving a 30B-70B parameter model on a single 80 GiB GPU (or a tightly packed multi-GPU shard) under 128K-256K multi-turn agentic workloads leaves a narrow margin for first-level (L1) GPU KV cache after loading weights, CUDA Graph workspaces, and hybrid recurrent state pools (such as Mamba or Gated-DeltaNet slots). When 16 long-context conversations interleave tool calls and responses, a cramped 250K-300K token GPU KV pool suffers frequent prefix evictions: every evicted turn must either be recomputed from scratch (stalling time to first token, TTFT, by seconds and blocking active decodes) or reloaded synchronously from host DRAM (hierarchical cache, `HiCache`).

Naive attempts to expand capacity or speed up host-DRAM restores routinely hit three severe traps:

1. Teams accept large untied vocabulary embedding tables (`embed_tokens` of shape `[248320, 2048]` in BF16 = `~0.95 GiB`) as immovable GPU weights, even though each decode step touches only `1-4` rows (`4-16 KiB`) out of `0.95 GiB`.
2. Teams enable GPU kernel-driven host-to-device (H2D) tiered cache transfers (`hicache_io_backend="kernel"`) concurrently with active decoding, unaware that streaming gigabytes over PCIe inside SM threads steals memory controllers and warps from running decode kernels and more than doubles inter-token latency (ITL).
3. Teams allocate `100+ GiB` host pinned/page-aligned tiered KV pools with forced `MADV_HUGEPAGE` and multi-threaded pre-faulting on shared Linux servers, triggering synchronous kernel Transparent Huge Page (THP) memory compaction that freezes server startup for over 10 minutes.

## Principles and Analysis

1. Bandwidth economics of untied input `embed_tokens` UVA zero-copy offload:
   - Unlike the output `lm_head` (which multiplies hidden states against all `V` rows every step), input `embed_tokens` performs a sparse row gather `W_embed[token_ids]` reading `M * H * sizeof(dtype)` bytes per step.
   - For `H = 2048` in BF16 (`4 KiB` per token), a decode step (`M = 1..8`) transfers only `4-32 KiB` over PCIe Gen4 (`~25 GB/s` unidirectional, `< 5-11 us` via direct UVA cacheline reads inside a CUDA Graph), and a `4096`-token prefill chunk transfers `16 MiB` (`~1.3 ms` at `12.3 GB/s`, `< 0.5%` of a `300+ ms` prefill chunk). Trading `~10 us` per step to reclaim `~0.95-1.90 GiB` of HBM expands a `290K`-token L1 KV pool by `35%-45%` (`+130K` tokens), eliminating whole classes of multi-turn evictions.
2. Hardware DMA Copy Engines versus SM-executed UVA copy kernels for tiered KV reloads:
   - GPU hardware provides dedicated asynchronous DMA Copy Engines (`cudaMemcpyAsync`) separate from Streaming Multiprocessors (SMs). When an SM kernel reads host pinned memory directly over UVA to scatter `130K` tokens of paged KV (`several GiB`), dozens of thread blocks sit stalled on microsecond PCIe round-trips while holding SM issue slots and L2/memory-interface queues, inflating concurrent decode step times by `+118%` even on a low-priority CUDA stream (`+174%` at normal priority).
   - Staged `cudaMemcpyAsync` transfers use the dedicated DMA Copy Engine without occupying SM warps, keeping concurrent decode step interference near the physical PCIe memory-controller floor (`<= +4.7%` at `11.5-12.1 GB/s`).
3. Recurrent-first layerwise restoration in hybrid models:
   - In hybrid recurrent + sparse full-attention architectures (for example 30 Gated-DeltaNet/Mamba layers interleaved with 10 full-attention layers), a full-context prefix restore moves `O(1)` recurrent state matrices (`~30-80 MiB` total across all recurrent layers) alongside `O(L)` paged attention KV (`1-4 GiB` at `131K` context). Waiting for all `1-4 GiB` of attention KV before launching layer `0` stalls the step by `220-280 ms`; bursting the compact recurrent snapshot first (`~6 ms`) and pipelining each full-attention layer's KV DMA transfer ahead of its layer index hides almost the entire reload behind early-layer prefill compute.
4. Host memory compaction and multi-tenant PCIe contention:
   - On long-running multi-tenant Linux hosts, physical RAM is fragmented into 4 KiB pages. Calling `madvise(..., MADV_HUGEPAGE)` with parallel pre-faulting across a `100-150 GiB` host cache forces the kernel into synchronous direct page compaction (`650+ s` in `D`/kernel state). Standard 4 KiB paging with opportunistic non-blocking THP (`MADV_HUGEPAGE` omitted) and NUMA-local binding (`mbind` to the GPU's local CPU socket, staggered across co-located instances) faults cleanly at memory bandwidth (`~35 s`).

## Method

1. NUMA-local UVA zero-copy `embed_tokens` placement (when `tie_word_embeddings == False`):
   - Bind the worker process to the GPU's local NUMA node first, allocate a host tensor (`torch.empty((V, H), dtype=dtype, pin_memory=True)`) registered with `cudaHostRegisterMapped`, copy checkpoint `embed_tokens` weights into it once during model load, and free the HBM parameter tensor before KV pool profiling (`profile_run` / `mem_fraction_static` sizing) so the KV allocator automatically claims the freed HBM.
   - Implement the forward gather as a tiny CUDA/Triton kernel reading directly from the UVA device-mapped pointer (`max_abs_diff == 0.0`, fully compatible with CUDA Graph capture).
2. Hybrid pool rebalancing and recurrent-first DMA tiered cache (`HiCache`):
   - Size GPU recurrent/Mamba slots tightly to the true peak concurrent running request count (for example `16-24` live GPU slots instead of `50+` idle slots) while keeping hundreds of evicted prefix snapshots in the host DRAM pool.
   - Configure tiered H2D transfers to use staged DMA (`cudaMemcpyAsync` on a dedicated copy stream rather than SM UVA copy kernels), issue the recurrent state burst first, and pipeline full-attention KV pages layer-by-layer with per-layer CUDA events; guard device-to-host (D2H) write-back behind non-blocking device events so write-back yields when H2D or active decode needs the link.
3. Host RAM allocation hygiene on shared servers:
   - Check live `MemAvailable` (not total `MemTotal`, since `Shmem` / `/dev/shm` pages are non-reclaimable) before sizing host DRAM KV pools, omit synchronous `MADV_HUGEPAGE` pre-fault loops on `> 32 GiB` buffers, and stagger multi-instance `100+ GiB` host-pool initialization on the same NUMA socket.

## Results and Boundaries

In controlled copy-interference tests and full 300-second dual-concurrency (`C=1` and `C=16`, 256K multi-turn coding workload) evaluations on single-GPU A100-80GB PCIe:

- Offloading untied BF16 `embed_tokens` (`[248320, 2048]`, `0.95 GiB`) to NUMA-local UVA pinned DRAM plus trimming idle GPU Mamba slots (`51 -> 21`) expanded L1 GPU KV capacity by `+44.9%` (`292K -> 424K` tokens) with exact bitwise parity (`max_abs == 0.0`, `6.25-11.30 us` in-graph decode latency), cutting `C=16` mean TTFT by `-82.1%` (`14.7 s -> 2.64 s`) and P95 TTFT below `9.5 s`.
- Switching concurrent tiered H2D transfers from SM-kernel UVA copies (`+118.2%` decode step slowdown at priority `-1`, `+174.2%` at priority `0`) to chunked hardware DMA Copy Engines cut concurrent decode interference to `+4.67%` while sustaining `11.5-12.1 GB/s`.
- Ordering hybrid restores as recurrent-burst -> layerwise attention KV -> trailing draft KV reduced `131K`-token layer-0 wait from `224-282 ms` to `~6 ms` and cut `C=16` mean TTFT by an additional `-26.7%` at zero extra VRAM cost.
- Removing forced `MADV_HUGEPAGE` parallel pre-faulting on a `136 GiB` host cache reduced shared-host allocation time from `650 s` (`18.6x` compaction stall) down to `35 s`.

Boundaries: do not offload `embed_tokens` when `tie_word_embeddings == True` (where the same matrix serves as the dense `lm_head` read across all `V` rows every step). Always verify host NUMA locality (`nvidia-smi topo -m`); reading UVA pinned memory across a remote CPU socket interconnect (`SYS` / UPI / QPI) adds latency and halves effective PCIe bandwidth. When co-located processes on a shared server saturate host DRAM channels or PCIe root complexes, even clean DMA tiered reloads slow down, verify unchanged pure-prefill kernel sentinels before attributing TTFT swings to scheduler changes.

## References

- [NVIDIA CUDA C++ Programming Guide: Mapped Pinned Memory (UVA) and Asynchronous Concurrent Execution](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#mapped-memory)
- SGLang hierarchical radix cache and hybrid linear/Mamba memory pools (`python/sglang/srt/mem_cache/hiradix_cache.py`, `memory_pool_host.py`) and [tiered KV prefetch](../kv-cache/kv-tiered-prefetch.md).

<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reuse GEMM Setup Through Persistent Tile Scheduling

Launching one thread block per output tile in general matrix multiplication (GEMM) forces GPU streaming multiprocessors to repeat shared-memory and barrier setup, reload evicted cache lines, and stall on uneven tail waves during small-batch decode or skewed mixture-of-experts (MoE) layers. Keeping a fixed wave of resident worker thread blocks alive across multiple tile assignments amortizes prologue setup, improves L2 weight cache locality, and overlaps tile epilogues with the next tile's loads. This entry is grounded in kernel design analysis from Triton Gluon tutorials and NVIDIA CUTLASS persistent GEMM implementations.

## Motivation

Inside a modern large language model, dense projections and MoE expert layers rely on Tensor Core matrix multiply-accumulate (MMA) instructions for the bulk of their arithmetic. Yet achieving fast inner-loop MMA throughput does not guarantee a fast end-to-end GEMM kernel. In the classic output-stationary grid model, multiplying `[M, K]` activations by `[K, N]` weights launches a 2D grid of `ceil(M / BM) * ceil(N / BN)` cooperative thread arrays (CTAs, or CUDA thread blocks), where each CTA computes exactly one `BM x BN` output tile and then exits.

That one-block-per-tile model hits three sharp hardware penalties in real inference workloads, especially during autoregressive decode or grouped MoE execution where `M` per expert is small or highly uneven. First, every newly scheduled CTA pays fixed startup and teardown costs: initializing shared-memory circular buffers, configuring asynchronous barrier objects, and draining its output epilogue before another CTA can take its slot on the streaming multiprocessor (SM). Second, arbitrary hardware block scheduling across the grid scatters memory requests across disjoint weight columns, degrading L2 cache hit rates. Third, when total tile count is not an exact multiple of physical SM capacity (the wave quantization cliff), most SMs sit idle during the final partial wave waiting for a handful of straggler blocks to finish. Persistent tile scheduling eliminates repeated CTA teardown by launching a fixed pool of long-lived worker CTAs (typically one or two per physical SM) that loop continuously over assigned output tiles while keeping pipeline machinery warm.

## Principles and Analysis

Whereas a standard tiled GEMM launches `T = ceil(M / BM) * ceil(N / BN)` short-lived CTAs, a persistent GEMM launches `W` resident worker CTAs (bounded by `SM_count * occupancy_per_SM`) so each worker processes `ceil(T / W)` or `floor(T / W)` tiles inside an outer tile loop.

Keeping workers resident changes three system costs without adding peak Tensor Core FLOP/s:

1. Amortized setup and cross-tile overlap: shared-memory ring buffers, asynchronous Tensor Memory Accelerator (TMA) descriptors, and barrier phase states initialize once per worker launch instead of `T` times, and tile `i`'s output conversion and global-memory store epilogue can overlap directly with tile `i + 1`'s initial `K`-slice operand prefetch.
2. Cache-aware tile traversal (swizzling / grouped ordering): assigning neighboring `(m_tile, n_tile)` blocks across concurrent workers in 2D swizzled groups ensures multiple SMs reuse the same weight or activation strips from shared L2 cache before eviction.
3. Wave-tail realities and dynamic work imbalance: persistence alone does not magically erase wave quantization when tile count `T` divides unevenly across `W` workers: for example, with `T = 100` equal-cost tiles across `W = 80` workers, 20 workers still execute a second tile while 60 workers finish after one. However, when per-tile reduction lengths `K` or routed MoE token counts vary across experts, dynamic atomic tile pulling prevents fast workers from idling behind heavy multi-tile static assignments.

## Method

A persistent GEMM kernel separates outer tile scheduling from the inner pipelined `K`-reduction loop while managing multi-stage buffer lifetimes explicitly across tile boundaries.

### Design

Each persistent worker CTA allocates a fixed circular ring of shared-memory operand slots, phase-alternating barriers, and matrix accumulator storage once at kernel entry. Inside its outer tile loop, the worker queries a tile scheduler (either deterministic strided/grouped arithmetic or a dynamic work queue) for its next output tile coordinate, runs the asynchronous TMA-to-MMA inner reduction loop across `K`, and issues an asynchronous epilogue store that can overlap with the first TMA loads of the next assigned tile.

Hardware accumulator storage depends on GPU architecture: NVIDIA Hopper (`sm_90`) keeps warp-group `wgmma` accumulators in thread registers, whereas NVIDIA Blackwell (`sm_100`, `tcgen05`) places accumulators in dedicated per-SM Tensor Memory (TMEM), freeing general-purpose registers for deeper operand prefetching or fused epilogues. Tile dimensions (`BM, BN, BK`), pipeline stage count, and epilogue staging width must fit simultaneously inside per-SM register, shared-memory, and TMEM budgets to sustain target occupancy.

### Implementation

The core persistent worker loop with phase-tracked asynchronous buffers follows this structure:

```text
initialize shared-memory operand ring, phase barriers, and accumulator storage
for tile_coord in tile_scheduler.assigned_tiles(worker_id):
    clear_or_zero_init_accumulator()
    for k_slice in range(0, K, BK):
        slot, phase = ring.next_producer_slot()
        wait_until_slot_free(slot, phase)
        issue_async_tma_loads(A_tile, B_tile, into=slot, barrier=ready_bar[slot])

        wait_until_operands_ready(ready_bar[slot], phase)
        issue_async_mma(accumulator, slot)
        signal_slot_consumed_when_mma_reads_complete(slot)

    overlap_or_stage_epilogue_conversion_and_tma_store(accumulator, C_tile[tile_coord])
wait_for_all_outstanding_stores_before_cta_exit()
```

Each reused ring slot toggles its 1-bit barrier parity phase (`phase ^= 1`) on wraparound so a prior iteration's completion signal never prematurely unblocks the next iteration's wait, and epilogue shared-memory staging aliases operand storage only after explicit synchronization confirms prior consumers have finished. Note that when `M` and `N` are both so small that total output tiles `T < SM_count` (a single narrow wave), persistent scheduling alone cannot fill empty SMs; partitioning the `K` reduction across workers via split-K creates extra parallel tiles at the added cost of global partial-sum writes and a reduction pass.

## Results and Boundaries

- Measured outcome: Architecture analyses and reference kernels in Triton Gluon (`07-persistence.py`) and NVIDIA CUTLASS 3.x persistent cooperative and ping-pong schedules show that persistent worker waves eliminate repeated per-tile CTA startup/teardown gaps, overlap epilogue stores across consecutive tiles, and raise L2 hit rates via grouped tile swizzling across Hopper and Blackwell Tensor Core pipelines.
- Trade-offs and boundaries: Static cyclic tile assignment (`tile_id = worker_id + step * num_workers`) still suffers tail imbalance when grouped MoE tiles vary widely in routed token count or when SM occupancy drops slightly due to clock/memory variance across SMs. Deepening shared-memory rings or register staging to overlap cross-tile epilogues increases per-CTA resource footprints, which can drop occupancy from 2 CTAs/SM to 1 CTA/SM and hurt latency hiding. Finally, launching a persistent GEMM pinned across 100% of physical SMs starves concurrent communication kernels (such as NCCL `all_reduce` or `all_to_all` overlap streams) unless explicit SM headroom is left unallocated; MoE workloads must evaluate persistent tile schedulers under realistic skewed token routing as detailed in [MoE execution](../index.md).

## References

- [Triton Gluon persistent GEMM tutorial](https://triton-lang.org/main/getting-started/tutorials/gluon/persistence.html) and [pinned `07-persistence.py` source at `4ee1a82`](https://github.com/triton-lang/triton/blob/4ee1a827440d453ca276ded4219190d5e7346b8b/python/tutorials/gluon/07-persistence.py): ordinary vs. grouped persistent tile schedulers, TMA barrier phase tracking, and Hopper/Blackwell (`tcgen05`) accumulator lifetimes.
- [NVIDIA CUTLASS Efficient GEMM guide](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md): persistent cooperative and ping-pong kernel schedules, swizzled L2 tile ordering, epilogue overlap, and split-K trade-offs.

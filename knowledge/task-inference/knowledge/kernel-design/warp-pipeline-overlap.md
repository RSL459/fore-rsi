<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Overlap Load, Compute, and Store Through Warp Specialization

When every warp in a GPU thread block executes memory loads, Tensor Core matrix arithmetic, and output stores one after another, dedicated hardware DMA engines and matrix pipelines spend large fractions of each cycle waiting on each other. Partitioning warps inside a thread block into specialized producer, compute, and epilogue roles connected by circular shared-memory barriers overlaps data movement with computation so steady-state throughput approaches the single slowest hardware pipe. This entry is backed by Triton Gluon benchmark measurements on NVIDIA Blackwell (GB200) and kernel analysis from Triton Gluon and NVIDIA CUTLASS.

## Motivation

Modern datacenter GPUs (such as NVIDIA Hopper and Blackwell) provide physically separate, asynchronous execution units inside each Streaming Multiprocessor (SM): a Tensor Memory Accelerator (TMA) DMA engine that copies multi-dimensional tiles between high-bandwidth memory (HBM) and shared memory without consuming thread instructions, Tensor Core matrix multiply-accumulate (MMA) pipelines (`wgmma` on Hopper, `tcgen05` on Blackwell), and CUDA Core vector/SFU lanes that handle data-type conversions, scaling, and activations.

In a traditional homogeneous (SIMT-uniform) GPU kernel, every warp in a thread block marches through the exact same program sequence: issue tile loads, wait at a block-wide barrier, run matrix math, convert accumulators in registers, and write output tiles back to HBM. Even with software pipelining (`cp.async`), forcing every warp to wear all three hats hits two architectural walls. First, thread-block barriers couple load issuance, MMA dispatch, and epilogue vector work onto one shared instruction timeline, leaving TMA engines idle during epilogues and Tensor Cores idle during memory or barrier transitions. Second, every warp must hold the worst-case union of registers required by address calculation, MMA fragments, and epilogue staging, inflating total per-block register footprint and capping occupancy. Warp specialization splits warps within a block into dedicated single-responsibility teams so asynchronous DMA engines, Tensor Cores, and epilogue vector lanes stay concurrently busy while each warp group allocates only the exact registers its role needs.

## Principles and Analysis

Under warp specialization, a cooperative thread array (CTA) divides its warps into distinct producer and consumer warp groups (typically a lightweight TMA loader group, a Tensor Core MMA compute group, and an epilogue conversion/store group) communicating across ring-buffered shared-memory (or Tensor Memory) slots guarded by asynchronous hardware barriers (`mbarrier`).

Once the pipeline fills across enough independent tiles or reduction slices, steady-state time per tile compresses from the serial sum `T_load + T_compute + T_store` toward the bottleneck bound:

```text
T_steady ≈ max(T_load, T_compute, T_store)
```

Real kernels pay three concrete boundary costs around that ideal steady state:

1. Pipeline fill, drain, and short-trip limits: a shallow decode matrix multiplication with only a handful of `K`-slices or a single output tile per SM finishes before the circular pipeline ever reaches steady state, exposing initial load fill and final epilogue drain latency.
2. Multi-buffer storage vs. SM occupancy: keeping producer loads, in-flight MMAs, and epilogue stores active concurrently requires deeper shared-memory operand rings plus double-buffered accumulators, which can exhaust per-SM shared memory or Tensor Memory if tile dimensions are too large.
3. Dynamic per-role register reallocation: because a TMA producer warp only computes tile coordinates and pokes hardware descriptors, it can surrender registers (for example via `setmaxnreg` on Hopper/Blackwell) to register-hungry compute or epilogue warp groups while keeping total CTA register usage within SM limits.

## Method

Warp-specialized kernels wire dedicated warp branches together through phase-alternating ring barriers and explicit asynchronous memory-proxy fences.

### Design

The producer warp group walks through an `N`-stage circular ring of shared-memory operand slots, waiting for each slot to become empty before issuing asynchronous TMA global-to-shared loads and declaring the exact byte count expected by that slot's arrival barrier. Concurrently, the compute warp group waits for the arrival barrier to confirm all declared bytes have landed, issues asynchronous Tensor Core MMA operations (`wgmma` or Blackwell `tcgen05`), and signals operand consumption only after the Tensor Core hardware finishes reading those shared-memory inputs. When double-buffered accumulators are available (such as two TMEM regions on Blackwell), an epilogue warp group simultaneously converts the completed previous tile's accumulators, stages subtiles into shared memory, and triggers asynchronous TMA shared-to-global stores while the compute group already accumulates the next tile.

Within Triton Gluon, warp-specialized pipelines target Hopper (`sm_90`) and newer GPUs for TMA/barrier primitives, while the `tcgen05` Tensor Memory matmul specialization specifically requires Blackwell (`sm_100`). Note the clean division of labor with [persistent tile scheduling](gemm-persistent-tiles.md): persistent scheduling governs outer cross-tile assignment to long-lived CTAs, whereas warp specialization governs intra-CTA concurrency across hardware pipes.

### Implementation

Across one pipeline step, the specialized warp roles synchronize strictly via phase-tracked barriers and proxy fences:

```text
// Producer warp group (low register budget)
wait_barrier(empty_bar[slot], phase)
expect_bytes(ready_bar[slot], tile_bytes)
tma_load_async(global_in, shared_slot[slot], barrier=ready_bar[slot])

// Compute warp group (MMA pipeline)
wait_barrier(ready_bar[slot], phase)
issue_mma_async(accum_buf[acc_idx], shared_slot[slot])
commit_mma_and_signal_on_read_complete(empty_bar[slot])
signal_when_tile_k_loop_complete(accum_ready_bar[acc_idx])

// Epilogue & store warp group (high vector register budget)
wait_barrier(accum_ready_bar[prev_acc_idx], acc_phase)
convert_and_write_shared_epilogue_subtile(accum_buf[prev_acc_idx], epilogue_smem)
fence_async_proxy_shared()  // order generic SMEM writes before TMA engine read
tma_store_async(epilogue_smem, global_out)
wait_tma_store_group_and_release(accum_empty_bar[prev_acc_idx])
```

Two low-level hardware synchronization invariants are essential for correctness:

- Alternating 1-bit barrier phase parity (`phase ^= 1` each time `slot` wraps around the ring) prevents a fast warp from racing ahead and mistaking the previous lap's barrier completion state for the current lap.
- Issuing an explicit asynchronous proxy fence (`fence.proxy.async.shared::cta`) between ordinary CUDA-core shared-memory writes in the epilogue and the subsequent TMA store is mandatory, because ordinary barrier arrival orders threads in the generic memory proxy without ordering visibility to the separate TMA DMA proxy.

## Results and Boundaries

- Measured outcome: In Triton Gluon's published benchmark on an NVIDIA GB200 (Blackwell) GPU evaluating a `32768 x 32768` elementwise addition kernel, moving from an already asynchronous TMA baseline to a warp-specialized producer/consumer pipeline raises achieved memory throughput from 5.89 TB/s to 5.98 TB/s by hiding remaining loop-control, conversion, and store-wait bubbles behind continuous TMA transfers. On dense and grouped GEMMs (CUTLASS 3.x Hopper `PingPong` / `Cooperative` and Gluon Blackwell `tcgen05` schedules), warp specialization similarly hides epilogue conversion/store tails and TMA load latency behind continuous Tensor Core execution.
- Trade-offs and boundaries: Adding dedicated producer and epilogue warps increases total thread count, barrier tracking, and shared-memory ring buffering per CTA. On small decode shapes (`M <= 16` with short `K`) or memory-starved kernels where extra warps and buffers force lower SM occupancy or starve concurrent communication streams, a simpler single-role pipelined kernel can match or outperform a heavily specialized multi-warp-group pipeline.

## References

- [Triton Gluon warp-specialization tutorial](https://triton-lang.org/main/getting-started/tutorials/gluon/warp-specialization.html) and [pinned `08-warp-specialization.py` implementation at `4ee1a82`](https://github.com/triton-lang/triton/blob/4ee1a827440d453ca276ded4219190d5e7346b8b/python/tutorials/gluon/08-warp-specialization.py): producer/compute/epilogue role splitting, phase-flipping `mbarrier` rings, async-proxy fences, `tcgen05` Tensor Memory pipelines, and GB200 5.89 vs. 5.98 TB/s measurements.
- [NVIDIA CUTLASS Efficient GEMM guide](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md): Hopper warp-specialized cooperative and ping-pong schedules, per-role `setmaxnreg` register rebalancing, and subtiled epilogue staging.

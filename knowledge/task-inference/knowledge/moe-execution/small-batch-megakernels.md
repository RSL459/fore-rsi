<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Match Small-Batch MoE to Megakernel Work Partitions

Low-concurrency Mixture-of-Experts (`MoE`) decode activates many distinct experts with only one or a few tokens each, exposing kernel launch gaps, synchronization barriers, and tile underfill across separate dispatch, grouped-GEMM, and combine kernels. Persistent `MegaMoE` kernels fuse communication and computation onto a single GPU grid while selecting warp-role partitions and tile widths dynamically from the live routed token count rather than maximum buffer capacity. This execution model is backed by FlashInfer `MoE-EP` architecture analysis and `SM100` `MegaMoE` tuning measurements.

## Motivation

During interactive, low-batch decode on a fine-grained MoE model, even `1` to `8` concurrent requests selecting `8` experts per token can scatter `8` to `64` token evaluations across dozens of distinct experts, giving most active experts only `1` or `2` rows (`m_e = 1..2`). Under a conventional three-kernel expert-parallel (`EP`) pipeline (an all-to-all dispatch kernel, a grouped GEMM compute kernel tuned for wide `128`-row tiles, and an all-to-all combine kernel) the GPU spends much of the layer waiting across kernel launch boundaries, synchronizing barriers, and streaming expert weights into mostly empty matrix tiles.

Fusing dispatch, `FC1`, activation, `FC2`, and combine return into one persistent "megakernel" (`MegaMoE`) eliminates inter-kernel launch and intermediate HBM staging boundaries, but introduces a fierce on-chip resource contention problem. Inside a single persistent grid, communication warps and Tensor Core compute warps compete directly for Streaming Multiprocessors (`SMs`), registers, shared memory, and memory bandwidth, and tuning those warp splits solely for the server's maximum CUDA-graph buffer capacity (such as `2,048` tokens) degrades latency on the `8`-token steps where interactive decode actually spends its time.

## Principles and Analysis

Inside a persistent `MegaMoE` grid, specialized warp groups handle four coupled duties: staging incoming dispatched tokens, issuing `FC1`/`FC2` Tensor Core matrix products, running activation epilogues, and transmitting weighted expert outputs back to their origin ranks. Because total SMs, registers, and shared memory per SM are fixed:

- Assigning more warps to communication and token staging trims network arrival latency but takes SMs or registers away from matrix compute.
- Choosing a wide output-feature tile amortizes token loads when `m_e` is large, yet ties up registers and shared memory longer per expert when `m_e = 1`, starving waiting experts of execution slots.

Crucially, pre-allocated workspace capacity `C` is completely distinct from live routed token count `T`. A server engine must size persistent EP communication buffers for worst-case graph capacity (for instance, `C = 2048` tokens) to support CUDA graph capture and sudden bursts, even while everyday low-load decode steps repeatedly process `T = 8` live tokens. Capacity `C` dictates physical buffer sizes and maximum compile bounds, whereas live token volume `T` dictates which tile geometry and warp-role split minimize critical-path step time.

## Method

FlashInfer exposes both split (`dispatch` + `compute` + `combine`) and fused persistent `MegaMoE` execution backends parameterized by hardware- and precision-specific tuning profiles. On NVIDIA Blackwell (`SM100` `NVFP4`), candidate `MegaMoE` profiles vary output-feature tile width alongside who owns the final token-return transfer: folding token return into the `FC2` epilogue warps, recycling idle dispatch warps after ingress finishes, or dedicating standalone return warps.

To switch schedules cleanly inside captured graphs without runtime recompilation stalls, workspaces and profile tables are prepared offline and indexed at runtime by the step's live token bucket. Note that current FlashInfer design docs specify live-token-aware tuning buckets and pooled pre-created workspace profiles, whereas older tuning subsections reflect earlier capacity-only selection; runtime dispatch follows the active code path's supported bucket keys, and pooled profiles share underlying physical workspace memory rather than acting as concurrent multi-stream lanes.

End-to-end initialization and per-step dispatch follow five steps:

1. At engine startup, repack expert weights and block scales and load offline autotuning records covering the target GPU architecture, precision format (`BF16`, `NVFP4`, or `MXFP8`), model hidden dimensions, and recorded live-token buckets. (Never run collective compile-and-time autotuning on the live request path.)
2. Collectively allocate capacity workspaces in identical order across all EP ranks and warm them before CUDA graph capture; keep workspace allocations alive until all referencing CUDA graphs retire before destroying them through the owning layer.
3. On each forward step, look up the EP-wide maximum padded live token count inside the active capacity profile: select an exact recorded token bucket when available, otherwise the smallest recorded bucket larger than `T`, or finally the largest smaller bucket, and quantize/prepare valid input activations accordingly.
4. Launch either the split pipeline or persistent `MegaMoE` using the matched profile so warps stage valid rows, compute `FC1` + gated activation + `FC2`, and return router-weighted partials under the chosen warp-role partition.
5. Enforce stream ordering across shared workspace reuse and ensure output copies finish before downstream residual additions read the result buffer.

Support matrices remain architecture- and format-specific across `SM90` (Hopper), `SM100`-family (Blackwell), and non-CUDA targets, with `BF16`, `NVFP4`, and `MXFP8` maintaining separate numerical layouts. For complementary local HBM and multi-stream optimizations, see [gather-fused grouped GEMM](moe-gather-fusion.md) and [MoE dispatch overlap](../parallelism-communication/moe-dispatch-overlap.md).

## Results and Boundaries

- Empirical tuning trade-offs: persistent `MegaMoE` removes inter-kernel launch gaps and intermediate HBM staging buffers at low batch sizes, yet cannot invent weight reuse when active experts process a single row (`m_e = 1`), where execution remains fundamentally bound by reading expert weights from HBM. Notably, upstream `SM100` `TUNING.md` measurements document small-batch latency regressions when enabling combine wire quantization or aggressive in-kernel reductions that otherwise win at large batch sizes, proving that smaller wire payloads or tighter fusion are not monotonically faster across all `T`.
- Measurement and benchmark boundaries: standalone kernel microbenchmarks running on pre-staged device buffers omit per-forward activation quantization, input row staging, and output buffer copies, all of which remain part of real serving step latency. (The `C = 2048` versus `T = 8` contrast above illustrates capacity-versus-live-work decoupling rather than a benchmark measurement.)

## References

- [FlashInfer MoE-EP architecture design doc](https://github.com/flashinfer-ai/flashinfer/blob/a8e747c3c1f7dfe5d51fab3883824b15da6829b7/docs/design_docs/moe_ep_architecture.md) at commit `a8e747c3`: workspace lifecycle, pooled capacity profiles, and live-token bucket selection.
- [FlashInfer SM100 CuTeDSL MegaMoE tuning notes](https://github.com/flashinfer-ai/flashinfer/blob/a8e747c3c1f7dfe5d51fab3883824b15da6829b7/flashinfer/moe_ep/kernel_src/sm100/cutedsl_megamoe/TUNING.md) at commit `a8e747c3`: warp-role partitions, tile widths, small-batch combine trade-offs, and microbenchmark scope.

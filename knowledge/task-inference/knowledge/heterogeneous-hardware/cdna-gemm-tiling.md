<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Improve CDNA GEMM Efficiency with Shape-Aware Tiles and Layouts

Reusing CUDA-oriented matrix-multiply launch grids on AMD CDNA accelerators leaves Matrix Cores heavily underutilized because AMD GPUs execute 64-lane wavefronts, distinct matrix fused multiply-add instruction shapes, and chiplet-partitioned memory hierarchies. Dispatching shape-aware kernel schedules and preshuffled weight layouts according to actual `(M, N, K)` decode and per-expert token counts avoids severe tile padding and register spills. This guidance is backed by AMD CDNA architecture specifications and upstream AITER and vLLM source analysis.

## Motivation

When an inference engine runs on AMD Instinct GPUs built on the Compute DNA (CDNA) architecture (such as MI300X, MI325X, MI350X, or MI355X) general matrix multiplication (GEMM) shapes vary wildly across a single request's lifetime. Prompt prefill multiplies thousands of token rows (`M` large) against model weights, whereas autoregressive decode and sparse mixture-of-experts (MoE) routing often feed only a handful of rows (`M = 1..16`) into each projection or individual expert. Notice in particular that a 128-token MoE decode step spread across 64 experts gives each expert an average `M` of just a few tokens, not 128.

Applying a single large-tile GEMM configuration (or copying thread-block heuristics tuned for 32-thread NVIDIA warps) hits an immediate hardware wall on CDNA. AMD compute units (CUs) schedule 64-lane wavefronts, stage shared data in on-chip local data share (LDS) banks, issue fixed-geometry matrix fused multiply-add (MFMA) instructions, and spread CUs across multiple accelerator complex dies (XCDs). Launching an `M = 128` compute-bound tile when an expert receives `M = 4` tokens wastes `97%` of the tile's row slots on zero padding while starving most CUs across the XCD chiplets; conversely, choosing oversized tiles that exceed vector-register or LDS budgets triggers high-bandwidth memory (HBM) register spills that collapse throughput.

## Principles and Analysis

Multiplying activation matrix `X` of shape `[M, K]` by weight matrix `W` of shape `[K, N]` performs `2 * M * K * N` floating-point operations. At the logical minimum, the GPU reads `X` and `W` once from HBM and writes output `Y[M, N]` once; imperfect tiling adds repeated HBM tile reloads, quantization-scale fetches, and register-spill traffic. When `M` is very small, `W` dominates memory bytes and arithmetic intensity (`FLOPs / byte`) is low, making HBM bandwidth and CU occupancy across XCDs critical. As `M` grows, each loaded weight cache line is reused across more token rows, shifting the bottleneck toward Matrix Core math throughput.

Architectural parameters set hard tile boundaries across CDNA generations:

- CDNA3 (`gfx942`, Instinct MI300X and MI325X) executes `64`-lane wavefronts with `64 KiB` of LDS per CU.
- CDNA4 (`gfx950`, Instinct MI350X and MI355X) retains `64`-lane wavefronts while expanding LDS capacity to `160 KiB` per CU and adding native low-precision matrix instructions.

When `M` is small (such as `M = 4` inside an `M = 128` macro-tile), shrinking the `BM` tile dimension and splitting the reduction dimension `K` across multiple work groups (`Split-K`) exposes enough parallel work groups to occupy CUs across all XCDs, trading idle CUs against extra partial-sum writeout and reduction traffic.

## Method

### Design

Select the kernel backend, `hipBLASLt`, Composable Kernel (CK), or AI Tensor Engine for ROCm (AITER), dynamically from exact GPU architecture (`gfx942` vs `gfx950`), operand precision, `(M, N, K)` dimensions, and quantization block layout. AMD's vLLM V1 optimization guide maps skinny-`M` linear layers to AITER skinny-GEMM or tuned `hipBLASLt` solutions, applies required dimension padding for FP8 tensor paths, and enables native assembly FP4 GEMMs on CDNA4. Hardware precision support must be distinguished carefully: native Microscaling FP4 (MXFP4) MFMA execution requires CDNA4 (`MI350X`/`MI355X`) with matching preshuffled weights and block scales, whereas vLLM's `gfx942` MXFP4 fallback converts weights into a groupwise-INT4 representation with different runtime overhead.

To eliminate on-the-fly layout transposes inside tight inner loops, offline or load-time weight preshuffling packs weight tiles and quantization scales directly into the exact lane order expected by the target MFMA instruction. For MoE layers, tokens are sorted and grouped by destination expert first, and tile schedules are dispatched from the per-expert token distribution rather than aggregate batch size.

### Implementation

A shape-adapted CDNA tiled GEMM follows this execution structure:

```text
assign each work group an output tile (m0, n0) of shape [BM, BN]
initialize FP32 accumulation vector registers
for k0 over K in BK-sized steps:
    load bounds-checked X[BM, BK] and preshuffled W[BK, BN] from HBM
    stage operands in bank-conflict-free LDS or direct register fragments
    synchronize wavefront producer/consumer barriers before tile reuse
    issue MFMA instructions with matching block scales and accumulate
apply row/channel dequantization scales and fused bias/activation epilogue
store only valid (m < M, n < N) output elements to HBM
```

Software double-buffering overlaps the next `k0 + BK` HBM load with current MFMA arithmetic whenever per-CU vector registers and LDS capacity (`64 KiB` on CDNA3, `160 KiB` on CDNA4) allow without dropping wavefront occupancy below latency-hiding thresholds. When `Split-K` is active, cooperating work groups accumulate disjoint `K` slices and combine partial FP32 accumulators via an atomic or dedicated reduction pass prior to the non-linear epilogue, preserving exact scale and padding-mask semantics. Upstream AITER operator implementations and layout contracts can be verified directly in `op_tests/test_gemm_a8w8.py` and `op_tests/test_moe.py`; BF16, FP16, FP8, and MXFP4 each maintain independent tuning tables.

## Results and Boundaries

- Structural outcomes: Matching `[BM, BN, BK]` tiles and `Split-K` factors to actual decode and per-expert row counts eliminates massive `M`-dimension padding waste and raises CU occupancy across XCDs, while preshuffled MFMA weight/scale layouts remove runtime transpose traffic.
- Trade-offs and boundaries: Oversized tiles trigger vector-register spills to HBM or limit each CU to a single active wavefront, whereas aggressive `Split-K` on medium-to-large `M` wastes HBM bandwidth writing and reducing partial FP32 buffers. Although CDNA4's `160 KiB` LDS widens double-buffered tile options relative to CDNA3's `64 KiB`, vector-register pressure remains an independent ceiling. Separate tuning sweeps are required for `M = 1..16` skinny decode, `M >= 1024` dense prefill, and skewed MoE expert distributions.

## References

- [AMD ROCm GPU architecture specifications](https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html): CDNA3 (`gfx942`) and CDNA4 (`gfx950`) wavefront widths, CU counts, and `64 KiB` vs `160 KiB` LDS capacities.
- [AMD ROCm vLLM V1 optimization guide](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/optimization/vllm-v1-optimization.html): AITER linear/skinny-GEMM, `hipBLASLt`, FP8 padding, and CDNA4 FP4 configuration.
- [ROCm AITER repository, commit c09dc317](https://github.com/ROCm/aiter/tree/c09dc31787c21cd7fa7acbe4addef256766bd58a): preshuffled MFMA GEMM/MoE kernels and `op_tests/test_gemm_a8w8.py` / `test_moe.py` layout contracts.
- [vLLM MXFP4 quantization layer (`mxfp4.py`), commit 6849ca69](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/model_executor/layers/quantization/mxfp4.py): native CDNA4 MXFP4 vs `gfx942` groupwise-INT4 fallback paths.

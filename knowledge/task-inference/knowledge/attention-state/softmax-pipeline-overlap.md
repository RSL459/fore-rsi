<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Hide Attention Softmax Cost Through Asynchronous Pipelines

As Tensor Core matrix-multiplication throughput outpaces scalar exponential and reduction units on modern GPUs, online softmax evaluation and running-output rescaling become an exposed critical-path bottleneck during long-context attention prefill. Asynchronous warp-specialized pipelines such as FlashAttention-4 hide non-matrix softmax overhead behind adjacent query-tile matrix multiplications while curbing register pressure and redundant rescaling. This kernel design is backed by published FlashAttention-4 benchmark evaluations and CuTeDSL Blackwell kernel source analysis.

## Motivation

In dense Transformer prefill over 16K to 128K tokens, attention computes `softmax(Q * K^T) * V` by streaming blocks of keys and values through on-chip SRAM so the quadratic `L x L` score matrix never hits global high-bandwidth memory (`HBM`). On earlier GPU generations, the two matrix multiplications (`Q * K^T` and `P * V`) dominated kernel runtime, so overlapping memory loads with Tensor Core execution kept utilization high.

On newer architectures such as NVIDIA Blackwell (`SM100`/`SM110`), Tensor Core matrix multiply-accumulate (`MMA`) throughput has scaled far faster than the Special Function Units (`SFUs`) that compute base-2 exponentials and the vector ALUs that perform row-wise maximums, sums, and output rescaling. As a result, a naive tile loop stalls waiting for softmax exponentials and running-output rescaling between `Q * K^T` and `P * V`. Simply enlarging tile dimensions to amortize scheduling drives per-thread register usage past hardware limits and drops streaming multiprocessor (`SM`) occupancy without breaking the serial dependency chain inside online softmax.

## Principles and Analysis

Online tiled attention streams key/value blocks (`K`, `V`) for a fixed query block `Q` while tracking three running per-row quantities: the maximum logit seen so far (`m`), the running softmax denominator (`l`), and the unnormalized output accumulator (`O`). When the next scaled, masked score tile `S` arrives, exact real-arithmetic online softmax updates state as:

```text
m' = max(m, rowmax(S))
a  = exp(m - m')
P  = exp(S - m')
l' = a * l + rowsum(P)
O' = a * O + P * V
```

Both the running denominator `l` and the running output `O` must be rescaled by the exact same factor `a = exp(m - m')` relative to the new reference maximum `m'`; otherwise, encountering a larger logit in a later tile leaves earlier `P * V` contributions exponentially overweighted. While streaming tiles eliminates quadratic HBM score traffic, every K/V step still executes `rowmax`, `N_tile` exponentials, `rowsum`, and a full-width vector multiply `a * O`, work that remains exposed unless overlapped across independent query tiles and trimmed of unnecessary rescaling.

## Method

FlashAttention-4 breaks this serial bottleneck on Blackwell through three coordinated mechanisms:

- Ping-pong warp specialization with Tensor Memory (`TMEM`): each cooperative thread array (`CTA`) interleaves two independent query tiles. Asynchronous Blackwell MMA instructions write `Q * K^T` scores and `P * V` accumulators directly into dedicated on-chip Tensor Memory (`TMEM`), freeing general-purpose registers so Tensor Cores can compute matrix products for query tile 1 while dedicated softmax warpgroups evaluate exponentials for query tile 0, and a separate correction warpgroup rescales `a * O` out of the main MMA loop.
- Software exponential load-sharing: rather than queuing every `exp` instruction onto saturated hardware SFUs, softmax warpgroups split exponential evaluation between SFU instructions and polynomial approximations on idle fused multiply-add (`FMA`) vector pipelines.
- Conditional output rescaling: whenever a new tile's `rowmax(S)` exceeds the running reference `m` by less than a safe margin (where `exp(S - m)` will not overflow), the kernel keeps the old reference maximum instead of updating `m'` immediately, skipping the vector multiplication `a * O` on tiles that barely shift the maximum while maintaining consistent normalization across `P`, `l`, and `O` before final division `O / l`.

In execution, each query tile proceeds through four pipelined stages:

1. Initialize running row statistics (`m = -infinity`, `l = 0`, `O = 0`) for the paired query tiles and stage `Q` alongside the first `K`/`V` tiles into shared memory.
2. Issue asynchronous `Q * K^T` MMA into `TMEM` for the first query tile and signal score readiness; as softmax warpgroups consume those scores, immediately issue independent MMA or data-staging work for the partner query tile.
3. Convert scores into probabilities `P` (splitting `exp` across SFU and FMA pipelines), update `(m', l')`, launch `P * V` MMA, and route any required `a * O` rescaling to the correction warpgroup before recycling `TMEM` buffers.
4. Drain remaining valid `K`/`V` tiles across causal or paged boundaries and normalize `O / l` once after the final correction completes.

In the pinned FlashAttention CuTe interface (`flash_attn/cute/interface.py` and `flash_attn/cute/flash_fwd_sm100.py` at commit `1fc0221183e799363001394a12dd9e78e15f5dda`), `FlashAttentionForwardSm100` selects shape-dependent tile sizes, split-KV partitions, and 1-CTA or 2-CTA cluster schedules for `SM100`/`SM110` GPUs. The forward path supports `FP16`, `BF16`, and selected `FP8` input formats under head-dimension constraints (`FP8` forward emits `BF16` outputs and enforces a separate descale tensor shape contract). Paged KV tables, grouped-query attention (`GQA`), causal masking, and short query lengths alter schedule dispatch, while NVIDIA Hopper (`SM90`) and non-CUDA accelerators use separate architecture-specific kernels.

## Results and Boundaries

- Kernel critical-path impact: overlapping two query tiles across `TMEM`, SFU/FMA software exponentials, and conditional rescaling hides exposed softmax latency during dense long-context prefill without dropping attended tokens.
- Operational boundaries: polynomial FMA exponentials and conditional rescaling shifts introduce minor floating-point rounding differences relative to strict SFU-every-tile ordering, and FMA sharing only helps when vector FMA pipelines are not already saturated. Overly wide tiles or very short query sequences (such as single-token decode or tiny prefill chunks) starve the two-query-tile ping-pong schedule and lose SM occupancy. Split-KV final reductions and host/engine metadata preparation remain outside this kernel saving, and saturating SMs and HBM bandwidth more aggressively during long prefills can increase interference with co-scheduled decode requests in mixed continuous batches.

## References

- [FlashAttention-4, March 2026, v1](https://arxiv.org/html/2603.05451v1): forward pipeline, software exponentials, conditional rescaling, and reported comparisons.
- [CuTe interface at `1fc0221183e799363001394a12dd9e78e15f5dda`](https://github.com/Dao-AILab/flash-attention/blob/1fc0221183e799363001394a12dd9e78e15f5dda/flash_attn/cute/interface.py): actual architecture, dtype, shape, and schedule dispatch.
- [SM100 forward implementation at the same revision](https://github.com/Dao-AILab/flash-attention/blob/1fc0221183e799363001394a12dd9e78e15f5dda/flash_attn/cute/flash_fwd_sm100.py): asynchronous pipeline and correction-stage ownership.

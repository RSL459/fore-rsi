<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Bound Operator and Memory-Traffic Headroom with Roofline Analysis

Before rewriting GPU kernels, fusing operators, or restructuring key-value (KV) and recurrent-state memory layouts, compare each stage's active floating-point operations (FLOPs) and high-bandwidth memory (HBM) or interconnect byte traffic against the accelerator's peak compute, peak bandwidth, and kernel-launch floor. Roofline analysis separates genuinely underutilized operators with large optimization headroom from kernels already running near silicon saturation, while pinpointing the exact batch size where an operation flips from memory-bound to compute-bound. Foundational arithmetic-intensity modeling and empirical GPU HBM/Tensor Core ceiling calibration measurements ground these bounds.

## Motivation

Measured kernel duration in a profiler trace cannot by itself tell whether an operator is slow because of inefficient code or because it already saturates physical hardware limits. For instance, a single-stream decode attention or Mamba recurrent-state kernel taking `40 us` per transformer layer may dominate step time, yet if it already streams KV or state bytes at `85%` of peak GPU HBM bandwidth, low-level CUDA tiling tweaks can recover at most a few percent unless an algorithmic, precision, or paging change reduces total bytes moved. Conversely, a small-batch Mixture-of-Experts (MoE) or linear projection kernel running at `12%` of peak memory bandwidth and `5%` of peak Tensor Core teraFLOP/s (TFLOPS) exposes severe tile-padding waste, uncoalesced memory loads, or launch overhead with multi-fold speedup potential.

Applying single-kernel Roofline ratios blindly to whole-service latency is equally misleading: end-to-end serving bottlenecks governed by request arrival queueing, prefix-cache hit rates, speculative-decoding draft acceptance rates, or Python event-loop serialization are not determined by single-operator FLOP-to-byte ratios and must be paired with queueing or causal critical-path analysis.

## Principles and Analysis

For an accelerator with sustained peak arithmetic throughput `P_peak` (`FLOP/s` for the active data type), sustained peak memory or interconnect bandwidth `BW_peak` (`Byte/s`), and minimum kernel dispatch/launch latency `t_launch`, an operator executing `W` active FLOPs while transferring `Q` bytes across HBM (or a cross-GPU link) has arithmetic intensity `I = W / Q` (`FLOP/Byte`) relative to the hardware ridge point `I_ridge = P_peak / BW_peak`:

```text
T_floor = max(t_launch, Q / BW_peak, W / P_peak)
```

Every kernel falls into one of three physical regimes determined by `(W, Q, t_launch)`:

1. Launch- or latency-bound (`max(Q / BW_peak, W / P_peak) <= t_launch`): tiny elementwise, RMSNorm, rotary position embedding (RoPE), router-gate, or page-table metadata kernels at concurrency `C = 1` pay a fixed `2–6 us` dispatch and launch floor regardless of arithmetic speed; only multi-operator fusion or CUDA Graph capture lowers wall time.
2. Bandwidth-bound (`I < I_ridge` and `Q / BW_peak > t_launch`): single-stream (`C = 1`) weight-streaming matrix-vector products (GEMVs), paged KV attention reads, recurrent-state updates, and small-message cross-GPU collectives are governed by `Q`. Speedups require reading or writing fewer bytes (eliminating intermediate HBM round-trips via kernel fusion, quantizing weights/KV, reusing on-chip registers and shared SRAM, or caching shared prefixes) or fixing uncoalesced access patterns toward `BW_peak`.
3. Compute-bound (`I >= I_ridge` and `W / P_peak > t_launch`): dense prefill matrix multiplications (GEMMs), large-batch projections, and high-concurrency (`C = N`) speculative verification batches are governed by `W` and Tensor Core utilization. Speedups require cutting wasted FLOPs (eliminating ragged batch padding, capping speculative draft depth at high concurrency, or skipping cached/pruned tokens) or switching to higher-throughput matrix-multiply-accumulate (MMA) tile and low-precision (`FP8`/`FP4`) paths.

## Method

Rank candidate kernel optimizations by comparing actual measured operator latency `T_meas` against both the implementation's actual byte traffic `Q_impl` and the algorithm's irreducible compulsory byte floor `Q_min`, checking how utilization and regime membership shift from single-request latency (`C = 1`) to full production concurrency (`C = N`):

1. Record calibrated hardware ceilings once for the active GPU SKU: sustained peak Tensor Core `TFLOPS` for the target precision (`BF16`, `FP8`, `INT8`), sustained HBM triad/copy bandwidth (`GB/s`), unidirectional NVLink or PCIe bandwidth when multi-GPU collectives are in scope, and the resulting ridge point `I_ridge = P_peak / BW_peak`.
2. For each candidate operator or fused subgraph at exact runtime tensor shapes `(B, S, H, ...)`, calculate compulsory algorithmic bytes `Q_min` (unique weights + active KV/recurrent state + external input/output activations) alongside actual implementation bytes `Q_impl` (including materialized intermediate tensors, `.contiguous()` layout copies, FP32 logit upcasts, and MoE token-permutation buffers) and useful active FLOPs `W`.
3. Benchmark steady-state device duration `T_meas` on those exact shapes and compute achieved hardware efficiency (`(Q_min / T_meas) / BW_peak` when `I < I_ridge`, or `(W / T_meas) / P_peak` when `I >= I_ridge`). Prioritize targets that both occupy a meaningful share of the exposed critical path and exhibit a wide gap between `T_meas` and `T_floor` (especially where `Q_impl >> Q_min`).
4. Sweep target batch concurrencies (`C = 1` through `C = N`): verify whether techniques that spend extra FLOPs to save latency at `C = 1` (such as multi-token speculative verification or selective KV recomputation) cross `I_ridge` at higher batch sizes and turn into compute-bound throughput regressions unless dynamically throttled by active batch occupancy.

## Results and Boundaries

- Measured outcome: Empirical GPU Roofline calibration (as standardized in NERSC's HBM and Tensor Core Roofline methodology) consistently predicts within 10–15% which inference operators have multi-fold fusion or quantization headroom versus which kernels already achieve 80–90% of achievable HBM/Tensor Core silicon ceilings and cannot be accelerated further without changing algorithmic byte or FLOP counts.
- Trade-offs and boundaries: Single-stage Roofline floors apply strictly to device kernels, fused subgraphs, KV/state HBM traffic, and collective transfers sitting on the exposed execution path. They do not model asynchronous multi-stream overlap (pair with [causal critical-path reconstruction](latency-critical-paths.md)), open-loop arrival queueing, chunked-prefill head-of-line blocking, cache eviction hit rates, or stochastic speculative acceptance probabilities, combine Roofline step-cost bounds with queueing or probabilistic models whenever an optimization spans both kernel execution and scheduler policy.

## References

- [Roofline: An Insightful Visual Performance Model for Multicore Architectures (Communications of the ACM, 2009)](https://doi.org/10.1145/1498765.1498785)
- [NERSC Roofline Performance Model Guide for GPU HBM and Tensor Core calibration](https://docs.nersc.gov/tools/performance/roofline/)

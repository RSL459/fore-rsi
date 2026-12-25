<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Quantization Error with Activation-Aware Block Scales

Setting 4-bit weight block scales solely from the largest weight magnitude in each block treats quiet and heavily excited input channels identically while wasting midrange precision on non-uniform floating-point codebooks. Offline activation-aware local-Hessian scale search and `4`-versus-`6` codebook-endpoint selection choose higher-fidelity block scales while exporting standard `NVFP4` checkpoints that execute on unchanged GPU kernels. These methods are backed by NVIDIA ModelOpt calibration source analysis and published Four Over Six (`4/6`) evaluations.

## Motivation

Format specifications such as NVIDIA 4-bit floating point (`NVFP4`) group every `16` contiguous weights along the input channel dimension under one shared 8-bit `FP8` scaling factor, mapping scaled weights onto the non-uniform 4-bit `E2M1` codebook (`0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6`). Standard post-training quantization sets each block's scale directly from its maximum absolute weight (`amax / 6.0`) so no weight in the `16`-element group clips.

That naive `amax` rule hits two separate walls in real LLM serving. First, two weights inside the same `16`-channel block rarely matter equally to layer outputs: if channel `3` multiplies huge activation magnitudes on every prompt while channel `11` multiplies near-zero activations, sacrificing resolution on channel `3` just to avoid clipping a rarely used weight on channel `11` unnecessarily distorts attention and MLP outputs. Second, `E2M1` has a wide `2.0`-unit quantization gap between `4.0` and `6.0`; stretching a block scale all the way to `6.0` for a single outlier pushes the other `15` weights down into coarser midrange bins. Searching block scales offline against real activation statistics fixes both inefficiencies without adding a single runtime instruction.

## Principles and Analysis

For a linear projection `Y = W * X` with weight matrix `W[N, K]`, calibration activation matrix `X[K, T]` collected over `T` tokens, and quantized weight reconstruction error `Delta = Q(W, s) - W`, the squared Frobenius error on actual layer outputs decomposes cleanly via the trace identity:

```text
E(s) = ||Delta * X||_F^2 = tr(Delta * H * Delta^T),   where H = X * X^T
```

Here `H` is the uncentered input second-moment matrix (commonly referred to as the local Hessian in post-training quantization literature). Its diagonal entries `H_{k, k}` weight each input channel by its mean squared activation energy, while off-diagonal entries `H_{j, k}` capture whether quantization errors across correlated input channels reinforce or cancel one another. Constant scalar normalization of `H` (`1 / T`) leaves the optimal scale `s` invariant.

Independently of channel weighting, `E2M1`'s uneven level spacing motivates endpoint range selection (`Four Over Six`). Mapping a block's `amax` to `4.0` instead of `6.0` deliberately clips the single largest weight by up to `33%`, but shrinks the block scale by `4 / 6` (`0.667x`), tightening every quantization step across `[-4, 4]` for the remaining `15` weights in the block whenever their combined error reduction outweighs clipping the peak element.

## Method

Both methods operate strictly during offline checkpoint export so deployed models remain `100%` standard `NVFP4` tensors requiring zero custom inference kernels:

- `ModelOpt` `Local-Hessian` scale search: partitions the input dimension `K` into `16`-element `NVFP4` blocks, records one compact `16 x 16` second-moment block `H_b = X_b * X_b^T` per `16` input channels (ignoring cross-block `K x K` off-diagonal couplings to keep memory tiny), and evaluates `Delta_b * H_b * Delta_b^T` exhaustively across all `126` positive nonzero representable `FP8` block scale values for each `16`-weight row block. Sequential layerwise calibration can optionally propagate earlier layers' fake-quantized outputs forward so later layers calibrate against realistic quantized activation distributions rather than clean `BF16` inputs.
- `Four Over Six` (`4/6`) endpoint selection: compares the standard `amax -> 6.0` block scale against the tighter `amax -> 4.0` scale on each block and picks whichever yields lower reconstruction error (defaulting to weight MSE in the reference codebase, with activation-weighted options, shipping Blackwell CUDA and Triton kernels alongside a PyTorch reference). Crucially, this `4`-versus-`6` toggle applies to `NVFP4` (whose `FP8` `E4M3` block scales have mantissa bits to represent a `1.5x` ratio) and cannot transfer directly to Microscaling `MXFP4`, because `MXFP4` uses pure power-of-two `E8M0` exponent-only scales that can only step by factors of `2.0x`.

Offline `Local-Hessian` calibration and export execute in four steps:

1. Run a representative calibration prompt set through the model, hooking eligible dense and Mixture-of-Experts (`MoE`) linear layers to stream input activations.
2. Accumulate the `16 x 16` local second-moment matrices `H_b = X_b * X_b^T` for every `16`-channel input block.
3. Sweep the `126` representable positive `FP8` block scales per weight block, fake-quantize and dequantize the `16` weights for each candidate, and evaluate `Delta_b * H_b * Delta_b^T`.
4. Commit the error-minimizing `FP8` scale per block and export standard `NVFP4` packed weights and scale tensors for normal vLLM, SGLang, or TensorRT-LLM loading.

## Results and Boundaries

- Quality recovery at zero serving cost: activation-aware `Local-Hessian` scoring and `4/6` endpoint selection improve `NVFP4` output fidelity without adding runtime dequantization math, extra scale bytes, or non-standard checkpoint schemas (note that `126` describes the discrete `FP8` scale search space rather than a throughput measurement, and runtime GEMM latency matches `amax`-scaled `NVFP4` identically).
- Statistical and structural boundaries: because `Local-Hessian` scores each `16`-element block independently, error accumulation across distinct blocks within a wide `4,096`-channel dot product remains unmodeled. Furthermore, data-driven scale selection is only as representative as its calibration set: rarely routed MoE experts that receive almost no calibration tokens (or production workloads whose activation directions shift far away from calibration text) fall back to noisy `H_b` estimates.

## References

- [NVIDIA Model Optimizer Local-Hessian announcement, API, and limitations](https://nvidia.github.io/Model-Optimizer/announcements/local-hessian.html) and [calibration implementation at commit `b5f10f8bf96201241c35b86498557bd6fdde10ca`](https://github.com/NVIDIA/Model-Optimizer/blob/b5f10f8bf96201241c35b86498557bd6fdde10ca/modelopt/torch/quantization/model_calib.py).
- [Four Over Six paper, arXiv:2512.02010v5](https://arxiv.org/abs/2512.02010) and [author repository at commit `dadfad6901d473a734fe71e0b082e70ee993e23a`](https://github.com/mit-han-lab/fouroversix) (2026-04-21): `E2M1` `4`-vs-`6` scale range selection and `NVFP4` vs `MXFP4` `E8M0` representability limits.

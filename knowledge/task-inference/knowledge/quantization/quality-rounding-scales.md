<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Recover Quantized Quality Through Rounding and Scale Learning

Round-to-nearest (`RTN`) 4-bit weight quantization minimizes isolated scalar distance rather than full decoder-block output error, frequently degrading multi-step math and format-following accuracy. Offline blockwise rounding optimization (`AutoRound`) and straight-through per-block scale learning (`ModelOpt`) tune discrete rounding choices and `NVFP4` scales against real hidden states while exporting standard 4-bit checkpoints that run at zero extra serving cost. These methods are backed by `llm-compressor` `NVFP4` `GSM8K` benchmark measurements and NVIDIA `ModelOpt` scale-learning documentation.

## Motivation

When compressing an instruction-tuned LLM to 4-bit weights and 4-bit activations (`W4A4` `NVFP4`), standard direct calibration computes per-block scaling factors and snaps every individual weight to its closest 4-bit `E2M1` codeword (`round-to-nearest`, or `RTN`). While `RTN` minimizes elementwise `|w_hat - w|`, dozens of small same-sign rounding errors across a `4,096`-wide inner product can sum together along high-energy hidden-state directions and noticeably distort the output of an entire Transformer decoder block (`self-attention + MLP`), causing multi-step arithmetic and strict output formatting to slip.

Running full quantization-aware training (`QAT`) over every floating-point weight in a `70B` or `400B` model requires massive distributed GPU clusters and full optimizer state memory. Instead, flipping a fraction of borderline weights to their adjacent `E2M1` quantization bin (`AutoRound`) or optimizing only the `1`-per-`16` block `amax` scales via gradient descent (`Scale Learning`) compensates for correlated rounding errors across each decoder block offline, and still exports an ordinary `NVFP4` checkpoint that executes on unmodified production GPU kernels.

## Principles and Analysis

Given unquantized reference decoder block `F_l` (`l`-th Transformer layer), its fake-quantized counterpart `F_hat_l(h; theta)` parameterized by quantization variables `theta` (learned rounding offsets and clipping bounds, or continuous block `amax` scales), and calibration hidden states `h` entering layer `l`, blockwise reconstruction minimizes:

```text
L_block(theta) = sum_h ||F_hat_l(h; theta) - F_l(h)||_2^2
```

Two numerical details distinguish 4-bit floating-point (`NVFP4`) optimization from uniform 4-bit integer (`INT4`) rounding:

- Non-uniform `E2M1` grid spacing: unlike uniform `INT4` grids where `floor` and `ceil` sit `1` uniform step apart everywhere, `NVFP4`'s `E2M1` levels (`0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6`) double in step width toward the tails, so gradient updates must pass through the exact floating-point fake quantizer and active clipping window (`alpha`, `beta`).
- Export scale projection: in `NVFP4`, block scales themselves are stored in `8`-bit `FP8` (`E4M3`), not `FP32`. Even if continuous `FP32` scale parameters minimize `L_block` during optimization, the final exported checkpoint must project those scales back onto representable `FP8` values, making `FP8`-aware fake quantization or post-projection verification essential to avoid losing the learned gain at export time.

## Method

Two established open-source toolchains optimize `NVFP4` quantization choices offline without altering runtime inference formats:

- Sequential blockwise `AutoRound` (`llm-compressor`): marches sequentially from decoder layer `1` to layer `L`. For each layer, it captures incoming hidden states and clean reference block outputs, introduces learnable per-weight rounding shifts `V` alongside per-group lower/upper clipping multipliers `alpha` and `beta`, optimizes `L_block` for a small number of steps (such as `200` iterations), freezes the quantized block so the next layer sees realistic quantized activations, and exports standard `compressed-tensors` `NVFP4` weights.
- `ModelOpt` per-block `NVFP4` `Scale Learning`: keeps `RTN` rounding rules inside the fake quantizer while treating each `16`-weight block's `amax` scale parameter as a differentiable variable trained via straight-through estimators (`STE`), initialized from MSE-calibrated scales. `ModelOpt` supports lightweight scale-only optimization or joint weight-and-scale optimization under either local blockwise MSE or end-to-end output `KL`-divergence distillation. Note that documented `ModelOpt` scale learning currently targets `NVFP4` per-block (`16`-element) weight scales exclusively (not global per-tensor scales or activation scales), and while optimizing `1` scale per `16` weights cuts optimizer state memory `16x` relative to full weight training, forward and backward activation passes still traverse the full matrices.

In practice, offline optimization and deployment follow five steps:

1. Stream calibration prompts to capture input hidden states `h` and unquantized reference targets (per decoder block for `AutoRound`, or blockwise/end-to-end logits for `Scale Learning`).
2. Initialize the exact target `NVFP4` fake quantizer and baseline block scales.
3. Optimize `AutoRound`'s rounding and clipping variables `(V, alpha, beta)` sequentially per block, or update differentiable per-block `amax` scales via straight-through gradients.
4. Freeze optimized parameters, project learned scales onto exact exported `FP8` (`E4M3`) scale values, and pack final `E2M1` weight nibbles.
5. Export a standard `compressed-tensors` or `ModelOpt` checkpoint and serve it directly on vLLM's or SGLang's native `NVFP4` (or `Marlin` fallback) kernels.

## Results and Boundaries

- Measured `GSM8K` evaluation and metric nuance: the pinned `llm-compressor` `AutoRound` `W4A4` `NVFP4` example (`examples/autoround/quantization_w4a4_fp4` at commit `990fdd2fb41af48f105dbdebd088a96b627701b1`) benchmarks `Llama-3.1-8B-Instruct` quantized to `NVFP4` on `GSM8K` using `vLLM` and `lm_eval` (`5`-shot prompts, `add_bos_token=true`, automatic batching). Running `200` `AutoRound` iterations over the `0`-iteration baseline raises `strict-match` exact accuracy from `0.6702` to `0.6945` (`+2.43` percentage points), while `flexible-extract` accuracy moves from `0.7362` to `0.7210` (`-1.52` percentage points). Because `strict-match` and `flexible-extract` score the exact same generated completions under strict template parsing versus permissive number extraction, these paired measurements illustrate that offline 4-bit block reconstruction simultaneously alters mathematical reasoning outcomes and output formatting adherence, evaluating only one extraction regex can misread net task movement.
- Cost and structural boundaries: because exported tensors follow unmodified `NVFP4` schemas, serving throughput and kernel latency remain `100%` identical to baseline `NVFP4`; all added cost sits in offline calibration GPU time and activation/optimizer VRAM. Sequential blockwise objectives still approximate multi-layer global coupling, scale-only learning (`1` degree of freedom per `16` weights) has less freedom than per-weight rounding flips `V` or joint weight updates, and Mixture-of-Experts (`MoE`) checkpoints cannot improve on experts that receive too few routed tokens during calibration.

## References

- [vLLM llm-compressor AutoRound W4A4 NVFP4 example and GSM8K benchmarks at commit `990fdd2fb41af48f105dbdebd088a96b627701b1`](https://github.com/vllm-project/llm-compressor/tree/990fdd2fb41af48f105dbdebd088a96b627701b1/examples/autoround/quantization_w4a4_fp4).
- [NVIDIA Model Optimizer scale-learning announcement and NVFP4 per-block scope](https://nvidia.github.io/Model-Optimizer/announcements/scale-learning.html).
- [vLLM ModelOpt deployment formats guide](https://docs.vllm.ai/en/latest/features/quantization/modelopt/): runtime kernel execution of exported `NVFP4` checkpoints.
- Knowledge base overview on Mixture-of-Experts quantization: [inference optimization index](../index.md).

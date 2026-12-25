<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Balance Mixed-Precision Quality, Memory, and Kernel Cost

Quantizing every linear layer uniformly to 4 bits penalizes outlier-sensitive attention projections and router-adjacent layers just as harshly as forgiving feed-forward blocks. Gradient-sensitivity mixed-precision allocation (`AutoQuantize`) preserves model accuracy within an explicit effective-bit budget, provided candidate format assignments respect fused operator groups (`QKV`, `gate_up`, and grouped MoE experts) and executable runtime kernels. This framework is backed by NVIDIA ModelOpt `AutoQuantize` algorithm analysis and vLLM and SGLang deployment format specifications.

## Motivation

When compressing a large Transformer or Mixture-of-Experts (`MoE`) model to fit a strict GPU memory budget (such as an average of `4.8` or `5.5` bits per weight), uniform quantization forces a bad binary choice: uniform `FP8` (`8` bits) exceeds available HBM capacity, whereas uniform `NVFP4` (`4.5` bits) degrades sensitive attention output projections (`o_proj`), early/final decoder blocks, or down-projections enough to hurt reasoning and coding quality.

Assigning higher precision (`FP8` or `BF16`) to the small fraction of sensitive layers while compressing bulk feed-forward weights to `4` bits recovers nearly full accuracy within the target memory envelope, but naive per-matrix bit allocation creates severe serving traps. If an offline solver assigns `FP8` to `q_proj` and `NVFP4` to `k_proj` and `v_proj`, or mixes formats across experts inside a single MoE layer, the serving engine can no longer run a single fused `QKV` projection or grouped MoE GEMM, fracturing CUDA graphs and adding more kernel-launch and activation-conversion latency than the smaller weights ever saved.

## Principles and Analysis

To score candidate precisions without running full end-to-end benchmark evaluations on exponential layer combinations, `ModelOpt` `AutoQuantize` estimates the output-loss perturbation of assigning format `f` to operator `i` using a second-order diagonal Fisher (Taylor) approximation over calibration data:

```text
S_{i, f}  proportional to  sum_k g_{i, k}^2 * (Y_{i, k} - Y^Q_{i, f, k})^2

minimize   sum_i S_{i, f(i)}
subject to sum_i N_i * b_{i, f(i)} <= N_total * b_target
```

Here `Y_i` is the unquantized reference output of operator `i` across calibration tokens, `Y^Q_{i, f}` is its fake-quantized output under candidate format `f` (such as `NVFP4`, `FP8`, or `BF16`), and `g_i` is the backpropagated gradient of the calibration scoring objective (such as next-token cross-entropy or `KL` divergence against the unquantized model) with respect to `Y_i`. In the budget constraint, `N_i` counts weights in group `i` and `b_{i, f}` counts effective storage bits per weight including block-scale metadata (such as `4.5` bits for `NVFP4`).

Two modeling simplifications deserve explicit attention during capacity and latency planning:

- Unquantized parameter exclusions: layers excluded from the search menu (typically token embeddings, the final `LM head`, `RMSNorm` weights, and MoE router gates) still occupy full `BF16`/`FP32` HBM outside `N_total * b_target`.
- Additive sensitivity vs latency decoupling: summing local diagonal sensitivities `S_{i, f}` approximates rather than exactly captures non-linear cross-layer error interactions, and `b_{i, f}` measures static HBM footprint rather than GEMM execution time (for example, native `FP8` can execute faster than weight-only `4`-bit kernels at large prefill batch sizes `M` despite costing almost twice the storage bits).

## Method

Deployable mixed-precision search constrains the integer linear program (`ILP`) directly to the serving engine's fused operator boundaries and natively supported kernel menu (`BF16`, `FP8`, `NVFP4`, `MXFP4`). Coupled projections that execute as one fused GEMM at runtime (specifically `Q + K + V`, `gate + up` MLP projections, and all routed experts belonging to the same MoE layer) are locked into indivisible deployment groups before solving, summing member sensitivities `S_{i, f}` and weight counts `N_i` so every member of a fused operator receives one uniform format. Because exported checkpoints simply tag each layer group with standard per-layer ModelOpt quantization descriptors, vLLM and SGLang load heterogeneous models directly through their existing format dispatchers without a bespoke mixed-precision checkpoint schema.

Offline `AutoQuantize` search and deployment run in five steps:

1. Run calibration prompts forward and backward through the unquantized reference model (using language-modeling loss or `KL` divergence) to record layer inputs, reference outputs `Y_i`, and output gradients `g_i`.
2. Replay each deployable candidate quantizer `f` locally on every eligible operator and accumulate diagonal Fisher sensitivity scores `S_{i, f}`.
3. Merge coupled tensors (`QKV`, `gate_up`, and per-layer MoE expert arrays) into indivisible runtime deployment groups and tally each group's effective-bit cost `N_group * b_f`.
4. Solve the constrained integer linear program to select exactly one format per deployment group minimizing total sensitivity within `b_target`.
5. Apply the winning per-group quantizers, export the standard multi-format ModelOpt checkpoint, and load it directly in vLLM or SGLang.

## Results and Boundaries

- Quality-per-byte gain vs offline search cost: sensitivity-guided mixed precision concentrates `FP8`/`BF16` bits onto high-curvature bottlenecks while packing forgiving bulk projections into `NVFP4`/`MXFP4`, at the offline cost of calibration backward passes, multi-format local replay, and ILP solving (documented at `ModelOpt` snapshot `b5f10f8bf96201241c35b86498557bd6fdde10ca`).
- Serving runtime boundaries: because `AutoQuantize` optimizes output divergence under an effective-bit storage constraint rather than profiled GPU kernel time, keeping multiple quantized kernel families active inside one model (`BF16` + `FP8` + `NVFP4`) can allocate separate backend scratch workspaces, add dynamic activation-quantization transitions between layers, and alter CUDA graph memory footprints. Consequently, a mixed-precision checkpoint often raises peak concurrent throughput by freeing KV-cache memory while leaving batch-size-1 decode latency comparable to (or occasionally slightly slower than) a single uniform kernel path.

## References

- [NVIDIA Model Optimizer AutoQuantize announcement, scoring objective, grouping, and limitations](https://nvidia.github.io/Model-Optimizer/announcements/autoquantize.html) at ModelOpt snapshot `b5f10f8bf96201241c35b86498557bd6fdde10ca`.
- [vLLM executable ModelOpt quantization formats](https://docs.vllm.ai/en/latest/features/quantization/modelopt/): per-layer format dispatch and hardware kernel mappings.
- [SGLang quantization backends guide](https://docs.sglang.io/advanced_features/quantization.html): runtime mixed-format loading and kernel compatibility.
- Knowledge base overview on heterogeneous execution trade-offs: [inference optimization index](../index.md).

<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Quantization Outliers Through Coordinate Rotation

Systematic high-magnitude outlier channels in Transformer activations stretch 4-bit block quantization scales so wide that ordinary channels collapse onto one or two coarse levels near zero. Orthogonal Hadamard or learned coordinate rotations (`SpinQuant`, `QuIP`, and `TORQ`) spread outlier energy evenly across dimensions, recovering 4-bit accuracy at zero runtime cost wherever rotations fold offline into adjacent weights, and trading online transform overhead against low-bit GEMM speed across non-commuting nonlinearities. These trade-offs are backed by `SpinQuant` and `llm-compressor` implementation analysis alongside `TORQ` `MXFP4` evaluations.

## Motivation

When quantizing both weights and activations to 4 bits (`W4A4`) or aggressive 4-bit/8-bit grids, pretrained LLMs exhibit persistent activation outliers: a handful of fixed feature dimensions routinely spike `20x` to `100x` higher than neighboring channels across almost every token. Even under fine-grained `16`-element (`NVFP4`) or `32`-element (`MXFP4`) block scaling, a single `50.0` outlier sitting inside a `32`-element block forces the shared block scale to cover `[-50, 50]`, crushing the other `31` normal `[-1, 1]` activations into quantization noise and severely degrading perplexity and reasoning accuracy.

Simply clipping activation outliers destroys critical residual-stream features, whereas per-channel activation scaling breaks standard Tensor Core dot-product reductions because inner-dimension scale factors cannot factor out of `X * W^T`. Rotating the activation vector `X` and weight rows `W` by the exact same orthogonal matrix `R` before quantization smears concentrated channel spikes uniformly across coordinates without altering the underlying unquantized linear transformation, turning the practical engineering question into which rotations vanish offline into static weights and which ones must still run live on the GPU at every forward step.

## Principles and Analysis

For row-vector activations `X[M, K]`, weight matrix `W[N, K]`, and any orthogonal matrix `R[K, K]` satisfying `R * R^T = I`, rotating both operands yields `X' = X * R` and `W' = W * R`, preserving the exact linear map in real arithmetic:

```text
X' * (W')^T = (X * R) * (R^T * W^T) = X * (R * R^T) * W^T = X * W^T
```

Although the unquantized product is identical, block quantizers applied to `X'` and `W'` see drastically flatter peak-to-RMS ratios (`crest factors`). For a minimal two-coordinate example, a normalized `2 x 2` Hadamard rotation maps an outlier vector `[a, 0]` to `[a / sqrt(2), a / sqrt(2)]`, preserving Euclidean norm `|a|` while cutting peak coordinate magnitude by `29.3%`.

Two structural constraints govern how rotations interact with modern Transformer blocks and `16`/`32`-element block scales:

- Non-commutativity across nonlinearities: after absorbing `RMSNorm` channel scale vectors into the following linear weights, a global residual-stream rotation `R_res` can pass cleanly through `RMSNorm` and residual additions so `R_res` folds completely offline into embedding tables, attention/MLP input weights, output weights, and the `LM head`. Elementwise nonlinearities (`SiLU`, the `gate * up` product inside `SwiGLU`, and attention `softmax`), however, do not commute with orthogonal rotations, requiring an explicit online rotation kernel (such as a fast Walsh-Hadamard transform `FWHT`) on the intermediate activation tensor right before quantizing inputs to `MLP down_proj` (paired with offline `R^T` folded into `down_proj` weights).
- Inter-block vs intra-block scope: under `16`- or `32`-element block scaling, pure within-block rotations smooth peaks inside each `32`-element slice without equalizing energy across unbalanced blocks, whereas channel permutations or cross-block rotations redistribute outlier channels evenly across blocks first.

## Method

Deploying coordinate rotation safely requires transforming every producer-consumer weight pair in lockstep (accounting for residual connections, linear biases, `RMSNorm` scale absorption, shared MoE experts, and tied input/output embeddings) and running post-rotation quantization calibration only after all offline weight transforms and online transform nodes are in place.

Offline preparation and export follow four sequential stages:

1. Profile channel and block activation second-moment statistics on calibration prompts to select either fixed randomized Hadamard transforms or learned orthogonal matrices.
2. Absorb `RMSNorm` affine scales into downstream projections and fold matching orthogonal matrices `R` (and `R^T`) offline into all commutable embedding, attention, MLP, and `LM head` weights.
3. Insert explicit online fast transform ops (such as blockwise or full-width Walsh-Hadamard kernels) at non-commuting activation boundaries (most notably prior to `MLP down_proj` and value/output head projections where applicable).
4. Recalibrate weight and activation block scales on the rotated coordinates and export the checkpoint alongside online-rotation metadata supported by the target serving runtime.

Current open-source ecosystems and research designs cover distinct points on the fidelity-versus-deployability spectrum:

- `SpinQuant` and `QuIP` in `llm-compressor`: `SpinQuant` (`facebookresearch/SpinQuant` at commit `8f47aa3f00e8662caf1a484153920a07e5281c3a`, `eval_utils/rotation_utils.py`, dated `2025-02-14`) optimizes residual-stream orthogonal matrices via Cayley SGD on calibration data and provides explicit graph rewrites for standard dense Transformer embeddings, attention/MLP projections, inverse Hadamard `down_proj` paths, and `LM head` layers (including `ExecuTorch` export, while `vllm-project/llm-compressor` at commit `990fdd2fb41af48f105dbdebd088a96b627701b1` integrates `SpinQuant` and `QuIP` recipes). Note that standard dense `SpinQuant` graph rewrites do not automatically rewrite arbitrary recurrent or hybrid attention modules, and serving in vLLM requires runtime kernel support for any retained online Hadamard ops.
- `TORQ` Kronecker rotations for `MXFP4`: `TORQ` (`arXiv:2605.19561`, v1) specifically targets `32`-element power-of-two `MXFP4` blocks by factoring `R = R_inter (x) R_intra`. Sparse inter-block Givens rotations (`R_inter`) equalize covariance diagonals across `32`-element blocks so power-of-two `E8M0` scales are not skewed by hot blocks, while within-block orthogonal transforms (`R_intra`) alternate with scale updates to minimize `E2M1` codeword-occupancy imbalance `sum_j (p_j - 1 / J)^2` across the `J` levels. Because `TORQ` retains online activation rotations paired with offline weight inverses, its reference paper code remains distinct from an upstreamed vLLM or SGLang serving integration.

## Results and Boundaries

- Accuracy vs online transform latency: purely offline-folded residual rotations recover 4-bit quality with zero runtime overhead, whereas online activation rotations (`down_proj` Hadamard or `TORQ` online transforms) add extra memory passes and transform kernels on every step. At tiny batch-size-1 decode shapes, online transform kernel latency and lost activation-quantization epilogue fusion can outweigh the speedup of a 4-bit GEMM, even though recovering 4-bit accuracy still cuts total HBM weight footprint in half relative to `FP8`.
- Secondary weight side effects: folding dense orthogonal rotations into clean pretrained weights mixes smooth weight channels too, which can slightly raise raw weight-only quantization error if weights are not paired with activation-aware calibration or [rounding and scale learning](quality-rounding-scales.md) afterward.

## References

- [SpinQuant rotation utilities at commit `8f47aa3f00e8662caf1a484153920a07e5281c3a`](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/eval_utils/rotation_utils.py) (2025-02-14): residual folding, `RMSNorm` absorption, and online inverse Hadamard `down_proj` rewrites.
- [vLLM llm-compressor repository at commit `990fdd2fb41af48f105dbdebd088a96b627701b1`](https://github.com/vllm-project/llm-compressor/tree/990fdd2fb41af48f105dbdebd088a96b627701b1): `SpinQuant` and `QuIP` compression pipelines and vLLM export compatibility.
- [TORQ paper, arXiv:2605.19561, v1](https://arxiv.org/abs/2605.19561): `R = R_inter (x) R_intra` Givens covariance equalization and `MXFP4` codeword-occupancy balancing.
- Knowledge base overview on low-bit kernel design: [inference optimization index](../index.md).

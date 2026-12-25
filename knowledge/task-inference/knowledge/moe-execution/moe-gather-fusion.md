<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce MoE Materialization Through Gather-Fused Grouped GEMM

Sparse Mixture-of-Experts (`MoE`) layers often spend more high-bandwidth memory (`HBM`) traffic permuting routed token activations, materializing pre-activation buffers, and combining expert outputs than their modest arithmetic FLOP count suggests. Fusing indexed token gathering and gated `SwiGLU` activation directly into grouped matrix-multiplication kernels (as in `SonicMoE`) eliminates redundant intermediate HBM round-trips while keeping contiguous output stores where asynchronous DMA overlap wins. This kernel architecture is backed by SonicMoE training benchmarks and open-source Hopper and Blackwell kernel source analysis.

## Motivation

Fine-grained Mixture-of-Experts (`MoE`) architectures route each token to `K` out of `E` narrow feed-forward experts (such as `K = 8` out of `256` experts). Although activating only `K` narrow experts keeps floating-point arithmetic low, standard framework implementations break the layer into five separate memory-heavy kernels: a permutation kernel that gathers and duplicates each token `K` times into a contiguous `[T * K, H]` expert-sorted buffer in HBM, a grouped first linear projection (`FC1`) that writes `[T * K, 2 * I]` gate/up outputs to HBM, a `SwiGLU` activation kernel that reads `[T * K, 2 * I]` and writes `[T * K, I]`, a grouped second projection (`FC2`) that writes `[T * K, H]` partials, and a final scatter-reduce kernel.

When each expert's intermediate width `I` is narrow or the number of tokens routed per expert is modest, reading and writing these `[T * K, ...]` buffers repeatedly across HBM dominates layer runtime and wastes memory bandwidth. At the same time, blindly fusing every single gather and scatter into both GEMMs can backfire on modern GPUs if irregular scattered global stores stall asynchronous Tensor Core pipelines.

## Principles and Analysis

For an input activation matrix `X[T, H]` where each of the `T` tokens selects `K` experts, expert `e` processes `m_e` routed rows (`sum_e m_e = T * K` across valid routes) according to:

```text
H_e = gather(X, token_indices_e) @ W1_e
A_e = SwiGLU(H_e)
Y_e = A_e @ W2_e
y_t = sum_{e selected by t} routing_weight[t, e] * Y_e[row_e(t)]
```

Materializing `gather(X, token_indices_e)` explicitly writes `T * K * H` elements to HBM only to reread them immediately in `FC1`. Instead, passing the routing index map directly into `FC1` so threadblocks load `X[token_indices_e]` straight into on-chip shared memory removes that entire HBM write-and-read pass (`T` unique rows are read rather than writing and rereading `T * K` permuted copies). Likewise, computing `SwiGLU(H_e)` inside `FC1`'s register/shared-memory epilogue avoids writing the `2 * I`-wide pre-activation tensor `H_e` to HBM and halves intermediate activation traffic entering `FC2`.

Note that eliminating activation materialization does not eliminate grouped-GEMM tile quantization waste. For instance, if three active experts receive `[1, 17, 129]` tokens under a `128`-row matrix tile, those `147` valid rows span `1 + 1 + 2 = 4` tiles (`512` rows of scheduled tile capacity). That geometric example illustrates tile padding overhead rather than a direct wall-clock ratio, since masked loads, Tensor Core throughput, and weight reuse scale differently.

## Method

SonicMoE selectively fuses the memory stages that save HBM traffic without disrupting asynchronous GPU store pipelines, while leaving the router's selected experts and gating weights untouched:

- Fused `FC1` gather + `SwiGLU` epilogue: lightweight indexing kernels count routed tokens per expert and record source token indices without copying activation vectors. Grouped `FC1` fetches source rows on the fly into shared memory, multiplies by interleaved gate/up expert weights `W1_e`, and evaluates `SwiGLU` inside the epilogue to write compact `[T * K, I]` activated rows.
- Contiguous `FC2` store + dedicated gather-sum reduction: rather than forcing `FC2` to scatter-add weighted partials directly to original token slots, `FC2` writes contiguous expert-major `[T * K, H]` buffers and lets a fast standalone gather-and-sum kernel multiply by `routing_weight[t, e]` and accumulate `K` partials per token. On NVIDIA Hopper (`SM90`), scattered global stores prevent Tensor Memory Accelerator (`TMA`) epilogue writes from overlapping cleanly with the next MMA tile, so contiguous asynchronous TMA stores plus a streaming reduction kernel achieve lower total critical-path latency than aggressive all-in-one scatter fusion.

In practice, forward execution runs in four steps:

1. Histogram valid routes per expert, compute prefix-sum expert row offsets, and build the mapping between original token indices and expert-local row positions.
2. Launch grouped `FC1` to gather input tiles via the index map into shared memory, multiply against each expert's interleaved gate/up weights, and emit `SwiGLU`-activated rows directly from the epilogue.
3. Launch grouped `FC2` over the contiguous activated buffer and stream expert outputs contiguously to HBM via asynchronous epilogue stores.
4. Run the token-centric gather-and-sum reduction kernel to read each token's `K` expert outputs, apply original router weights, and write `[T, H]`.

In the pinned SonicMoE repository (`sonicmoe/functional/forward.py` and `benchmarks/moe-cute.py` at commit `7396f3e604827d8186c2e16e64b28ee33d3defd0`), kernels combine `CuTeDSL`, `QuACK`, and `Triton` for Hopper and Blackwell GPUs. Model loading must permute standard concatenated `[gate; up]` checkpoint weights offline into SonicMoE's interleaved gate/up tile layout without swapping gate and up channels, while preserving `BF16` operand precision and router normalization rules. Note also that in multi-GPU expert-parallel (`EP`) setups where the all-to-all dispatch buffer already delivers incoming activations grouped contiguously by local expert, local `FC1` input gathering is already satisfied by the network receive layout.

## Results and Boundaries

- Bandwidth and evaluation context: gather fusion eliminates the `[T * K, H]` permuted input HBM round-trip, and `SwiGLU` epilogue fusion eliminates the `[T * K, 2 * I]` pre-activation HBM round-trip, while contiguous `FC2` output intentionally trades one `[T * K, H]` reduction read for full asynchronous TMA epilogue overlap. Note that the SonicMoE paper evaluates primarily training throughput and backward-pass activation memory footprint, backward activation memory savings do not directly translate into inference decode memory or latency numbers.
- Scope and boundaries: SonicMoE's paper also proposes an optional token-rounding router to snap `m_e` counts to tile multiples, which modifies logical expert selection and requires training co-design, unlike the exact routing-preserving kernel path documented here. At small inference batch sizes where `m_e` is tiny, tile underfill, weight-read bandwidth, and final `K`-way reduction remain exposed even after gather and activation fusion.

## References

- [SonicMoE paper](https://arxiv.org/abs/2512.14080): algorithms 1–4, sections 3–5, and appendices B/F covering gather/epilogue fusion, Hopper TMA epilogue behavior, and training benchmarks.
- [SonicMoE repository at `7396f3e604827d8186c2e16e64b28ee33d3defd0`](https://github.com/Dao-AILab/sonic-moe/tree/7396f3e604827d8186c2e16e64b28ee33d3defd0): `sonicmoe/functional/forward.py` and `benchmarks/moe-cute.py`.

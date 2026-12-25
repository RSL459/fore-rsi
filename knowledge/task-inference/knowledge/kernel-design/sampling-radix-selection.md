<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Sampling Work Through Fused Radix Selection

Modern language models carry vocabularies of 150,000 to 256,000 tokens, causing naive full-vocabulary sorting and intermediate probability allocations during top-k and top-p sampling to consume a surprising share of post-forward decode latency. Selecting the top-k candidate slab via parallel radix passes before running exact top-p cumulative-mass truncation and inverse-CDF sampling shrinks sorting work by over two orders of magnitude without altering sampling semantics. This entry is grounded in algorithm and source analysis of FlashInfer's CAKE radix-sampling kernels.

## Motivation

Once attention and matrix-multiplication kernels are heavily optimized and captured inside CUDA Graphs, post-forward token sampling at the very end of the language model head frequently emerges as a visible decode bottleneck. Modern multilingual and multimodal tokenizers routinely span `V = 128,256` to `256,000` vocabulary entries. In standard autoregressive decode, every active request samples one row of length `V`; under speculative decoding with draft length `K` (such as 4 to 8 draft tokens per request), the target model verifies `K + 1` vocabulary rows per request on every single step, multiplying sampling batch rows several-fold.

A straightforward PyTorch sampling implementation converts `[batch, V]` logits into probabilities, sorts all `V` entries per row in descending order (`torch.sort`), computes a `V`-element cumulative sum (`cumsum`), masks entries past `top_k` and `top_p`, renormalizes, and draws a random token. Sorting 256,000 floating-point values per row across dozens of rows launches multi-pass global-memory radix sorts and materializes several full `[batch, V]` intermediate tensors in GPU high-bandwidth memory (HBM), even though `top_k` typically keeps at most 50 to 1,024 tokens and discards 99.6% of the vocabulary immediately. Replacing full-vocabulary sorting with fused cluster-wide radix selection avoids ever ordering the discarded tail while preserving exact tie-breaking and probability semantics.

## Principles and Analysis

Top-k filtering only requires identifying the `k` largest probability entries (the surviving support set) not establishing a total sorted order over the `V - k` rejected tokens. Once digit-wise parallel radix histogram passes isolate those `k` winning `(probability, token_id)` pairs into a tiny contiguous slab (at most 1,024 elements), sorting that compact slab in shared memory and locating the `top_p` cumulative probability prefix touches less than 1% of the original row width.

When fusing `top_k` and `top_p` into one pipeline, filter ordering is a strict mathematical contract rather than an implementation detail. Consider a 3-token probability row `[0.5, 0.3, 0.2]` evaluated with `k = 2` and `p = 0.6`:

- Applying `top_k` first retains `[0.5, 0.3]` with total surviving probability mass `0.8`; applying `top_p` relative to that surviving distribution seeks mass `0.6 * 0.8 = 0.48`, which the single top token `[0.5]` already satisfies alone.
- Applying `top_p` first against the full unnormalized mass `1.0` requires `[0.5, 0.3]` (cumulative mass `0.8 >= 0.6`) before `top_k = 2` leaves both tokens intact.

Therefore, a fused radix sampler targeting `top_k`-then-`top_p` semantics must compute its cumulative-mass cutoff against `top_p * mass(top_k)`, enforce deterministic boundary tie rules when multiple tokens share identical floating-point probabilities at the `k`-th cutoff, and bind pseudo-random uniform draws identically across execution paths.

## Method

Fused radix sampling isolates the top-k support across cooperating thread blocks before executing deterministic slab sorting, fixed-point prefix accumulation, and random drawing.

### Design

FlashInfer's CAKE (`cake_sampling`) implementation exploits Hopper (`sm_90`) and newer thread-block clusters with Distributed Shared Memory (DSMEM) to perform parallel radix-select histogram passes across a full `[V]` probability row without writing full-vocabulary scratch arrays back to global memory. Once the winning `k` candidates (`k <= 1024`) are gathered into a compact slab:

- Single-kernel fused path (`top_k_max <= 64`): when the maximum requested `k` across the batch is at most 64, slab sorting, `top_p` prefix truncation, mass renormalization, and Philox pseudo-random inverse-CDF sampling all finish inside the exact same kernel launch.
- Two-stage slab path (`64 < top_k_max <= 1024`): larger `k` values write the compact `[batch, k]` candidate slab out for a lightweight second-stage sort-and-sample kernel, optionally chained via CUDA Programmatic Dependent Launch (PDL) to overlap stage boundaries.

Inputs that fall outside specialized hardware or shape constraints (`k > 1024`, non-contiguous rows, or pre-Hopper GPUs) route automatically through a queryable capability check to FlashInfer's general deterministic sampler. Pure greedy decoding (`temperature == 0` or `top_k == 1`) bypasses probability normalization and radix selection altogether in favor of a single `argmax` reduction whenever log-probabilities are not requested by downstream consumers.

### Implementation

For each contiguous `float32` probability row on a supported Hopper-or-newer GPU, CAKE executes:

```text
// Stage 1: Cluster-wide radix selection over V vocabulary probabilities
run multi-pass bitwise radix histograms across DSMEM cluster blocks
identify exact k-th threshold probability and deterministic tie count
gather exact top-k (prob, token_id) pairs into compact slab (len <= 1024)

// Stage 2: Compact slab ordering & top-p inverse-CDF draw (in-kernel for k <= 64)
sort compact slab by (descending prob, ascending token_id)
compute deterministic fixed-point cumulative sums over sorted slab
cutoff = shortest prefix where cumsum >= top_p * total_top_k_mass
draw uniform u from Philox RNG state and return sampled token_id from prefix
```

FlashInfer exposes an explicit routing predicate in `flashinfer/cake_sampling.py` so engines can inspect at batch-preparation time whether the specialized CAKE kernel or fallback path will execute. Surrounding logit processors (repetition/frequency penalties, grammar bitmasks, temperature scaling, `softmax` conversion from BF16/FP16 logits to contiguous `float32` probabilities, and speculative rejection-sampling checks) run upstream or downstream of this core selection step and must be accounted for in total post-forward time.

## Results and Boundaries

- Measured outcome: Source and API specifications in FlashInfer (`d6dd9f3`) confirm that CAKE bounds sorting and cumulative-mass scans to at most 1,024 candidate pairs instead of `V` (a >150x reduction in sorted elements on 150K–256K vocabularies) and collapses the entire top-k + top-p + Philox sampling pipeline into a single kernel launch whenever `top_k_max <= 64` on Hopper (`sm_90+`) GPUs.
- Trade-offs and boundaries: Because the specialized CAKE entry point consumes contiguous `float32` probability rows, materializing an extra full-vocabulary `BF16 -> FP32` softmax tensor copy solely to call CAKE on tiny batch sizes can eat back the sorting savings unless softmax normalization is already required or fused cleanly. Requests with `top_k > 1024` or disabled `top_k` (`k = V`, pure `top_p` over flat high-entropy distributions) cannot use the 1,024-entry compact slab and fall back to general sampling paths. In [speculative decoding](../index.md), evaluate sampling speedups per accepted committed token rather than per raw verification row so draft-rejection rates are properly reflected.

## References

- [FlashInfer CAKE sampling API documentation](https://docs.flashinfer.ai/api/cake_sampling.html): Hopper/Blackwell (`sm_90+`) hardware requirements, `k <= 1024` slab cap, `top_k_max <= 64` single-kernel fusion threshold, and routing queries.
- [FlashInfer `cake_sampling.py` implementation at `d6dd9f3`](https://github.com/flashinfer-ai/flashinfer/blob/d6dd9f336dcd9e4820b1583d20077804fe61147c/flashinfer/cake_sampling.py): radix-select dispatch, deterministic ascending-`token_id` tie breaking, fixed-point cumulative mass, Philox RNG binding, and fallback logic.
- [FlashInfer general sampling API documentation](https://docs.flashinfer.ai/api/sampling.html): rejection-based and general top-k/top-p sampling operators for broader `k` regimes and pre-Hopper architectures.

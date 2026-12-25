<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Correction Cost with Fused Rejection Sampling

Once the target model finishes scoring speculative draft tokens across a `128K`-to-`256K` vocabulary, naive multi-kernel logit filtering, residual probability subtraction, random sampling, and host synchronization can consume a substantial share of decode step time. Fusing exact rejection sampling and residual correction into device-resident GPU kernels eliminates intermediate `[B, K, V]` probability round-trips without altering the target model's output distribution. This execution contract is backed by vLLM rejection-sampler source analysis, FlashInfer chain-sampling kernel specifications, and SGLang block-verification documentation.

## Motivation

In speculative decoding over a batch of `B` requests each verifying `K` draft tokens, the target language-model head produces `B * (K + 1)` vocabulary logit rows, spanning millions of floating-point elements per step on modern `150K+`-token vocabularies. Turning those raw logits into committed output tokens requires applying per-request temperature, top-k/top-p truncation, repetition penalties, or grammar masks; comparing target probabilities `p` against draft probabilities `q`; computing residual fallback distributions `max(p - q, 0)` on the first rejected slot; drawing random numbers; compacting variable-length accepted prefixes; and optionally extracting user-requested logprobs.

Implementing those steps as separate PyTorch tensor operations allocates and rereads multi-megabyte `[B, K, V]` intermediate tensors in high-bandwidth memory (`HBM`), launches dozens of small kernels, and often stalls the GPU waiting for the CPU to inspect where rejection occurred. Fusing acceptance testing, residual recovery sampling, and prefix compaction on device removes post-forward memory and synchronization bottlenecks without retraining the drafter or relaxing lossless accuracy.

## Principles and Analysis

Let `p` denote the fully processed target probability distribution (after temperature, penalties, top-k/top-p, and grammar masks) at a given candidate prefix, and let `q` denote the actual proposal distribution from which draft token `x` was drawn. Standard token-wise speculative verification accepts `x` with probability `min(1, p(x) / q(x))`. At the first rejected slot, instead of drawing directly from `p`, exact rejection sampling draws a replacement token from the normalized positive residual `normalize(max(p - q, 0))` and discards all later draft tokens; if all `K` drafts succeed, it draws one bonus token directly from `p_{K+1}`. This rule guarantees exact distributional equivalence to sampling directly from `p` (though not identical text for a fixed random seed).

A two-token vocabulary `{A, B}` with target `p = (0.6, 0.4)` and proposal `q = (0.8, 0.2)` shows why residual subtraction is mandatory:

- Token `A` is proposed with probability `0.8` and accepted with probability `min(1, 0.6 / 0.8) = 0.75`, yielding `P(accept A) = 0.8 * 0.75 = 0.60`. Because `p(A) < q(A)`, the residual `max(p - q, 0) = (0.0, 0.2)` assigns zero mass to `A` and `100%` normalized mass to `B`.
- Token `B` is proposed with probability `0.2` and accepted with probability `min(1, 0.4 / 0.2) = 1.0`, contributing `0.20`, while the `0.20` chance of proposing and rejecting `A` deterministically recovers `B`, giving `P(B) = 0.20 + 0.20 = 0.40`.

Drawing unconditionally from `p` after rejecting `A` would emit `A` an extra `0.20 * 0.60 = 0.12` of the time, biasing output probabilities to `(0.72, 0.28)`. Note two strict corollaries: a greedy (`argmax`) proposer has a `1.0` point-mass distribution `q` on its chosen token (not its pre-argmax softmax), and any draft-side candidate reranking or filtering must be reflected in `q`.

## Method

Fused verification keeps distribution comparison, residual sampling, and output token packing entirely on GPU without host stream synchronization. Every candidate position `j` evaluates `p` under its hypothetical causal prefix (`history + candidates[:j]`). To avoid branching on the CPU when finding the first rejection index, device samplers commonly precompute or fuse residual recovery draws across candidate slots on chip and select the winning contiguous prefix in registers. Beyond token-wise testing, exact block verification (`Block Verification Accelerates Speculative Decoding`) couples multi-token prefix probabilities jointly across the chain so borderline early tokens can survive slightly longer in expectation while still preserving the exact joint target distribution, a mathematically lossless coupling completely distinct from heuristic threshold lowering or skipping mismatched middle tokens.

Conceptually, lossless token-wise chain verification implements:

```text
for j in 0 .. K - 1:
    p = processed_target_distribution(history + candidates[:j])
    q = realized_proposal_distribution(j)
    if uniform(0, 1) <= min(1, p[x_j] / q[x_j]):
        append(x_j)
    else:
        append(sample(normalize(max(p - q, 0))))
        stop
if all K candidates accepted:
    append(sample(processed_target_distribution(history + candidates)))
commit emitted prefix; roll back uncommitted KV and recurrent state
```

Across production libraries, concrete kernel interfaces enforce distinct tensor and counter conventions:

- vLLM (`vllm/v1/sample/rejection_sampler.py` at commit `6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9`) splits deterministic greedy `argmax` matching onto a fast integer comparison path and computes stochastic residual recovery tokens on device before masking out post-rejection slots without host synchronization.
- FlashInfer (`flashinfer.sampling.chain_speculative_sampling`) consumes dense draft probabilities `[B, K, V]`, draft token IDs `[B, K]`, and target probabilities `[B, K + 1, V]` with explicit device RNG seed/offset management. Callers must distinguish FlashInfer's per-slot independent `accepted` count (which can include coincidental hits after an earlier rejection) from the contiguous `emitted` draft prefix length (which stops at first rejection and excludes the bonus token).
- SGLang (`docs/docs/advanced_features/speculative_decoding.mdx` at commit `e9400c5a8f3a0d0312a37aecef694f5edfd69341`) ships exact block verification on CUDA and ROCm for stochastic `EAGLE`, `EAGLE3`, and `NEXTN` chains (`topk = 1` with full-vocabulary proposal distributions) as well as supported sampled `DFlash` and `DSpark` paths.

## Results and Boundaries

- Execution savings and remaining ceilings: kernel fusion eliminates intermediate `[B, K, V]` HBM writes/reads, host-device sync stalls, and multi-kernel launch overhead during rejection/residual sampling. However, APIs that still materialize dense `[B, K + 1, V]` probability tensors prior to calling the fused sampler still pay `O(B * K * V)` memory traffic, and upstream top-k/top-p vocabulary sorting or user-requested prompt/output `logprobs` can remain dominant post-forward costs.
- Algorithmic boundaries: exact block verification adds extra full-vocabulary prefix reductions and yields zero accepted-length improvement under greedy (`temperature = 0`) point-mass `DFlash` proposals where `p` and `q` degenerate to `0/1` indicators. Regardless of kernel fusion, any target logits after the first rejected position conditioned on an invalid token history and must never be reused; for hybrid models with non-KV recurrent layers, uncommitted state rollback follows [recurrent replay buffers](../attention-state/state-write-replay.md).

## References

- [Pinned vLLM rejection sampler](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/v1/sample/rejection_sampler.py): greedy vs stochastic separation, point-mass handling, device residual recovery, and prefix compaction.
- [FlashInfer chain speculative sampling API](https://docs.flashinfer.ai/generated/flashinfer.sampling.chain_speculative_sampling.html): `[B, K, V]` tensor contracts, RNG offset handling, and `accepted` vs `emitted` counter semantics (match to installed FlashInfer version).
- [Pinned SGLang speculative decoding guide](https://github.com/sgl-project/sglang/blob/e9400c5a8f3a0d0312a37aecef694f5edfd69341/docs/docs/advanced_features/speculative_decoding.mdx): supported exact block-verification matrix and vocabulary-reduction overhead.
- [Block Verification Accelerates Speculative Decoding](https://arxiv.org/abs/2403.10444): joint prefix probability coupling derivation and lossless distribution proof.

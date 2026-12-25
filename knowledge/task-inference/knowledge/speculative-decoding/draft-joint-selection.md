<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Improve Draft Coherence Through Joint Candidate Selection

Parallel block drafters predict an entire window of future tokens in a single forward pass, causing independently chosen per-slot tokens to clash whenever multiple valid phrases compete and triggering early target rejection. Joint candidate selection (`LiLiCorr` and `DFlash2` selectors) scores cross-position token compatibility across each slot's top-k lattice before target verification, lengthening accepted prefixes when unary slot accuracy plateaus. This mechanism is backed by published LiLiCorr evaluations, vLLM and SGLang engine source analysis, and SpecForge training diagnostics.

## Motivation

One-pass parallel drafters (such as `DFlash`) eliminate serial drafting latency by predicting `15` future token slots simultaneously from target hidden features. Because all `15` output heads fire in parallel during one forward pass, however, slot `j + 1` does not observe which concrete token was just picked at slot `j`. Whenever the prompt admits two equally natural phrasings (such as `"in contrast to"` versus `"compared with"`, or naming a local variable `client_idx` versus `user_idx`) taking the highest marginal probability token independently at each slot frequently splices incompatible halves together (such as `"in"` followed by `"with"`, or declaring `client_idx` and referencing `user_idx` two tokens later).

When that spliced chain reaches the causal target verifier, the target immediately rejects at the seam even though every individual token had high marginal accuracy under the drafter. Raising backbone size improves per-slot recall slowly without fixing this cross-slot independence problem; adding a lightweight joint candidate selector over each slot's top-`k` shortlist resolves multi-token agreement before spending a full target verification pass.

## Principles and Analysis

Joint candidate selection decomposes parallel drafting quality into two separate stages: unary lattice coverage (whether the target's preferred continuation tokens appear inside each slot's top-`k` shortlist) and cross-slot path ranking (picking a mutually consistent sequence through that `[m, k]` lattice). No downstream selector can rescue a target token excluded from the initial top-`k` shortlist.

To rank paths without reverting to `m` sequential neural network forwards, `LiLiCorr` passes the `[m, k]` candidate lattice (`m` future slots, `k` top candidates per slot) through a small bidirectional Transformer encoder and projects each candidate into an incoming compatibility vector and an outgoing compatibility vector. Dot products between outgoing vectors at slot `j` and incoming vectors at slot `j + 1` evaluate all `(m - 1) * k^2` adjacent transition edges in one batched tensor contraction. Widening `k` improves unary lattice recall at `O((m - 1) * k^2)` pairwise scoring cost plus wider bidirectional lattice attention.

## Method

Joint selection places a lightweight correlator head between a trained parallel-block backbone (`DFlash`) and the unchanged causal target verifier. After the backbone emits unary logits across the block, the correlator scores pairwise transitions across the top-`k` lattice and constructs one coherent chain via a fast left-to-right walk conditioned on each preceding chosen token.

Two critical invariants govern correctness and checkpoint compatibility:

- Proposal distribution reporting: deterministic (`argmax`) path selection yields a `1.0` point-mass proposal distribution `q`; stochastic path sampling must pass the exact normalized conditional step probabilities along the realized walk to the target's rejection sampler, substituting the backbone's raw unary marginals would violate lossless rejection sampling.
- Architecture separation (`LiLiCorr` vs `DFlash2`): whereas `LiLiCorr` uses bidirectional lattice attention and incoming/outgoing compatibility projections, `DFlash2` models local token transitions using learned predecessor/successor token embeddings and local convolution. Their correlator head weights, training losses, and slot geometries are not interchangeable.

At serving time, joint block selection and verification run in five steps:

1. Run the parallel block backbone from the committed prefix and latest verified anchor token to extract top-`k` candidate IDs and unary scores for each of the `m` draft slots.
2. Encode the `[m, k]` candidate lattice jointly and compute incoming/outgoing vectors plus batched `(m - 1) * k^2` adjacent pair compatibility scores.
3. Walk left to right across the `m` slots (either greedily or via normalized conditional sampling) combining unary scores with transition compatibility against the token selected at the preceding slot.
4. Run standard causal target verification on the chosen linear chain, apply exact rejection/residual correction sampling, and commit only the accepted prefix plus correction or bonus token.
5. Discard unchosen lattice candidates and rejected chain tails before the next step.

During offline training, `LiLiCorr` co-trains the draft backbone and correlator head using oracle-prefix cross-entropy combined with target-weighted distractor penalties. Across current open-source serving and training stacks, deployment support has explicit boundaries:

- The pinned SGLang speculative guide (`e9400c5a8f3a0d0312a37aecef694f5edfd69341`) notes that no public `LiLiCorr` checkpoints are released yet (deployers must train compatible weights) and dispatches correlator architectures automatically from checkpoint config under `--speculative-algorithm DFLASH`.
- The pinned vLLM guide (`docs/features/speculative_decoding/lilicorr.md` at commit `6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9`) requires `LiLiCorrDraftModel`, complete correlator geometry/head tensors, and `Model Runner V2`. A checkpoint trained at block size `16` consumes `1` verified anchor slot plus `15` speculative slots; configuring fewer speculative tokens slices a prefix of those learned slot embeddings, whereas lengths beyond `15` cannot run because learned slot embeddings do not exist past the trained block width.
- SpecForge (`docs/sections/basic_usage/training.md` at commit `fdcc2eddf1b56b5b24a5a15d3abcb366adfeb5aa`) provides `DFlash2` selector training recipes and logs offline `oracle top-k` (lattice coverage ceiling) alongside `covered accuracy` (selector ranking quality), metrics that diagnose recorded-block training bottlenecks rather than measuring live stochastic serving acceptance.

## Results and Boundaries

- Coherence vs latency trade-off: joint lattice selection resolves multi-token phrase clashes inside one-pass block drafters without reintroducing `m` serial draft forwards, but adds lattice embedding lookup, bidirectional `[m * k]` self-attention, `(m - 1) * k^2` edge scoring, and sequential `m`-step path walking ahead of every target pass. Raising `k` expands oracle coverage without guaranteeing longer accepted spans if added distractors confuse ranking or inflate selector latency.
- Engine maturity boundaries: in SGLang, host-device length synchronization or eager PyTorch fallback inside the correlator head can erase wall-clock gains from slightly longer accepted prefixes. Meanwhile, the pinned vLLM guide explicitly marks `LiLiCorr`-specific GPU block-rejection verification tests and composition with [adaptive verification budgets](adaptive-verify-budget.md) as pending validation.

## References

- [LiLiCorr paper](https://arxiv.org/html/2608.20530): bidirectional lattice encoding, incoming/outgoing compatibility vectors, left-to-right path selection, and distractor-penalized co-training.
- [Pinned vLLM LiLiCorr guide](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/docs/features/speculative_decoding/lilicorr.md): `Model Runner V2` prerequisites, `1 + 15` anchor/slot conventions, conditional proposal probabilities, and pending feature matrix.
- [Pinned SGLang speculative decoding guide](https://github.com/sgl-project/sglang/blob/e9400c5a8f3a0d0312a37aecef694f5edfd69341/docs/docs/advanced_features/speculative_decoding.mdx): checkpoint-driven `DFLASH` dispatch, public-weight status, and CUDA-graph/backend constraints.
- [Pinned SpecForge training guide](https://github.com/sgl-project/SpecForge/blob/fdcc2eddf1b56b5b24a5a15d3abcb366adfeb5aa/docs/sections/basic_usage/training.md): `DFlash2` selector training objectives and `oracle top-k` vs `covered accuracy` diagnostics.

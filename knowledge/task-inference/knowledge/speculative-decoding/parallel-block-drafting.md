<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Remove Serial Draft Forwards with Parallel Blocks

Autoregressive speculative drafters run `K` sequential auxiliary forward passes before every target verification step, accumulating kernel launch, attention, and vocabulary-projection latency that bottlenecks fast GPUs. Parallel block drafters (`PARD` and `DFlash`) predict an entire `K`-token speculative window in a single auxiliary forward pass, trading wider block compute for eliminated serial drafting delay. This approach is backed by published `DFlash` and `PARD` benchmark evaluations alongside merged vLLM and SGLang production integrations.

## Motivation

Conventional speculative decoding pairs a large target model with a smaller autoregressive drafter (such as `EAGLE`, Multi-Token Prediction, or a `0.6B` standalone model). To propose `K = 8` or `K = 15` candidate tokens, however, an autoregressive drafter must still execute `8` or `15` sequential single-token forward passes one after another, launching kernels, reading draft key-value (`KV`) caches, and projecting across a `150K`-token vocabulary on every single draft step before the target verifier even starts.

On high-bandwidth modern GPUs (such as an NVIDIA H200 or B200) or medium-sized target models (`8B` to `32B`), a single target verification pass is already so fast that running `8` to `15` serial draft forwards consumes as much wall-clock time as the target model itself. Under this regime, making the autoregressive drafter deeper hurts step latency, while making it shallower hurts acceptance depth. Predicting the entire `K`-token block in one parallel forward pass breaks that `O(K)` serial launch chain completely.

## Principles and Analysis

Parallel block drafting replaces `K` sequential single-token forwards with one `K`-wide forward pass over masked future slots:

```text
Autoregressive draft step time = K * draft_forward(1) + verify(K) + correction
Parallel block draft step time = block_forward(K) + feature_handling + verify(K) + correction
```

Two complementary architectures realize `block_forward(K)`:

- Token-only masked adaptation (`PARD`): fine-tunes a small off-the-shelf autoregressive LLM to predict `K` masked future token positions simultaneously from committed token context alone, remaining decoupled from the target model's internal hidden dimension so one `PARD` drafter can serve an entire model family sharing a tokenizer.
- Feature-conditioned block diffusion (`DFlash`): trains a dedicated lightweight (`5`-layer) bidirectional block drafter conditioned directly on fused multi-layer target hidden states. Starting from the latest verified anchor token followed by masked future slots, `DFlash` allows bidirectional attention inside the candidate block and predicts all block positions in one pass while the target verifier remains strictly causal.

Because `block_forward(K)` predicts all `K` slots in parallel on GPU Tensor Cores, drafting `16` slots costs nearly the same wall-clock time as drafting `2` slots at low batch sizes, though wider blocks still enlarge target verification rows, LM-head projections, and KV buffers, and independently sampled slot marginals can conflict across positions unless paired with [joint candidate selection](draft-joint-selection.md).

## Method

Parallel block serving pairs one frozen causal target model with one parallel auxiliary drafter. After prompt prefill or any decode commit, the engine feeds committed tokens (and for `DFlash`, concatenated, projected, and normalized multi-layer target hidden states injected as extra draft `K`/`V` context) into a single `K`-wide draft forward pass, verifies the resulting linear token chain in one causal target pass, commits the accepted prefix plus the target correction or bonus token, and discards uncommitted draft tokens and draft KV tails. Note that dynamically truncating verification length after `block_forward(K)` finishes can still save congested target verification compute (see [adaptive verification budgets](adaptive-verify-budget.md)), even though the one-pass draft cost has already been paid.

For `DFlash`, offline training and online serving follow four core stages:

1. Generate target responses with the frozen target model, sample clean verified anchor positions, and append masked future token blocks.
2. Train one-pass block prediction using block-local bidirectional attention (isolating separate training blocks cleanly) with higher loss weights on early block slots, since an early rejection discards every downstream slot in causal verification.
3. At serving startup, load target-matched `DFlash` weights and wire target hidden-layer capture hooks across prefill and decode commits.
4. On each decode iteration, execute one masked block forward pass, run causal target rejection sampling (passing exact realized proposal probabilities whenever stochastic sampling is active), and roll back rejected suffixes.

`PARD` instead adapts small causal models via future-mask prediction and conditional drop-token objectives; upstream vLLM documents `amd/PARD-Qwen3-0.6B` enabled with `parallel_drafting: true`. Both vLLM (`PR #52816`, merged `2026-08-21` at commit `b389ac29465b33f9e9c534df221ea3c129e9793f`) and SGLang (`PR #35371`, merged `2026-08-19` at commit `c14312a66420b75ca9a11bf1817c4db1fa26b097`) ship `DFlash` (and compatible `DFlash2` checkpoints when paired with matching weights). In the pinned SGLang guide (`e9400c5a8f3a0d0312a37aecef694f5edfd69341`), SGLang infers block size from checkpoint metadata when present (noting block-size conventions often count the leading verified anchor token plus `K - 1` speculative slots), requires the draft attention window to be at least that block size, excludes pipeline parallelism (`PP`) and data-parallel (`DP`) attention, and disables CPU/GPU overlap scheduling and mixed chunked prefill.

## Results and Boundaries

- Published benchmark outcome: on `GSM8K` with `Qwen3-8B` running on an `NVIDIA H200` under the `Transformers` backend (`thinking` disabled, greedy `temperature = 0`, up to `2048` output tokens, `5`-layer `DFlash` drafter, block size `16`), the `DFlash` paper (Table 1) measures a `5.15x` wall-clock speedup over standard autoregressive decoding with an average accepted span of `tau = 6.54` tokens per verification step (including the target bonus token).
- Serving trade-offs and boundaries: eliminating `K` serial draft launches shines at low-to-moderate concurrency, whereas under high batch concurrency, verifying `16`-token blocks per request saturates target compute whenever early slot rejections waste the trailing `10+` verified rows. Furthermore, disabling CPU/GPU overlap scheduling and mixed chunked prefill in SGLang, or omitting `PP`/`DP-attention` support, imposes real system-level throughput trade-offs in large multi-request production deployments that single-stream `Transformers` benchmarks do not capture.

## References

- [PARD paper, v4](https://arxiv.org/html/2504.18583v4): token-only parallel mask drafting, target independence, and drop-token adaptation; [pinned vLLM parallel draft model guide](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/docs/features/speculative_decoding/parallel_draft_model.md).
- [DFlash paper](https://arxiv.org/html/2602.06036): feature-conditioned one-pass block diffusion, position-weighted training, and H200 GSM8K benchmarks; [official DFlash repository at `07ebd93db9f472af339b644bb70221ad8428328a`](https://github.com/z-lab/dflash).
- [vLLM PR #52816](https://github.com/vllm-project/vllm/pull/52816) (merged 2026-08-21 at `b389ac29465b33f9e9c534df221ea3c129e9793f`) and [SGLang PR #35371](https://github.com/sgl-project/sglang/pull/35371) (merged 2026-08-19 at `c14312a66420b75ca9a11bf1817c4db1fa26b097`).
- [Pinned SGLang speculative decoding guide](https://github.com/sgl-project/sglang/blob/e9400c5a8f3a0d0312a37aecef694f5edfd69341/docs/docs/advanced_features/speculative_decoding.mdx) and [SpecForge training guide](https://github.com/sgl-project/SpecForge/blob/fdcc2eddf1b56b5b24a5a15d3abcb366adfeb5aa/docs/sections/basic_usage/training.md): production scheduler constraints and training recipes.

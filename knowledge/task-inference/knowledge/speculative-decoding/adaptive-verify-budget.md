<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Balance Speculative Work Through Adaptive Verification Budgets

Fixed-width speculative decoding degrades serving throughput under concurrent batch load or long contexts whenever low-confidence trailing draft tokens consume target verification compute without surviving rejection sampling. Adaptive verification budgets score cumulative prefix survival against profiled batch step-cost curves so the target model verifies only contiguous draft prefixes expected to raise committed output tokens per unit of occupied service time. This mechanism is backed by upstream vLLM adaptive verification design documentation, merged confidence-scheduling pull requests, and contributor saturation evaluations.

## Motivation

In single-request, low-load inference, proposing a fixed chain of `K = 5` or `K = 8` speculative draft tokens per decode step is almost free on the target side because `6` or `9` verification tokens barely take longer than `1` token on a memory-bandwidth-bound GPU. As soon as a production server handles dozens of concurrent requests or long 32K-to-128K contexts, however, multiplying every active request's query tokens by `K + 1` pushes the target forward pass out of the flat bandwidth-bound regime into compute saturation and wider attention loops.

Under heavy concurrency, optimizing for raw token acceptance rate or keeping a static draft width `K` across every request wastes GPU capacity. One request generating predictable JSON boilerplate may accept `6` tokens reliably, while a sibling request reasoning through ambiguous code rejects at token `2` yet still forces the target model to evaluate slots `3` through `6`. Because serving throughput equals committed tokens divided by wall-clock step time, spending target verification slots on trailing suffix tokens that have a `<10%` chance of surviving slows down every co-batched request for near-zero expected output gain.

## Principles and Analysis

Draft generation and target verification represent two distinct cost decisions. Halting an autoregressive multi-step drafter early saves both the remaining auxiliary draft forwards and the corresponding target verification rows; truncating proposals after a single-pass parallel block drafter (such as `DFlash`) cannot refund the completed draft pass, yet still trims target verification rows and KV attention work.

Let `a[r, j]` denote the estimated conditional probability that request `r`'s `j`-th draft token will be accepted given that positions `1 .. j - 1` were accepted. Because causal verification stops at the first rejected position, cumulative survival probability up to position `j` is the prefix product `s[r, j] = product_{i=1..j} a[r, i]`. Choosing per-request verification prefix lengths `K[r]` maximizes expected batch throughput:

```text
maximize   sum_r (1 + sum_{j <= K[r]} s[r, j])
         / (draft_time + verify_time(admitted_slots, contexts) + correction_commit_time)
```

Every `K[r]` must select a contiguous prefix from slot `1` upward: a `95%`-confident token at position `5` contributes almost nothing if position `2` only has a `15%` survival chance (`s[r, 5] <= 0.15`). The leading `1 +` inside the numerator accounts for the guaranteed target correction or bonus token emitted on every verified request (away from end-of-sequence `EOS` or maximum-length stops). Crucially, `verify_time` depends on captured CUDA graph padding buckets and per-request context lengths: trimming `4` logical draft tokens across a batch yields zero wall-clock target savings if total batch tokens still round up into the exact same captured CUDA graph bucket.

## Method

Adaptive verification wraps an unmodified target-and-drafter pair with an online survival estimator and a profiled target step-cost table. After the drafter emits candidate tokens and confidence signals, a lightweight allocator converts per-slot confidences into cumulative prefix survival `s[r, j]` and admits prefix lengths `K[r]` whose marginal expected tokens beat their marginal step-time cost on the profiled batch curve. Both rejected verified slots and unverified truncated proposals are discarded cleanly after target verification so the next draft round always rebuilds from committed history.

In the pinned vLLM implementation (`docs/features/speculative_decoding/adaptive_verification.md` at commit `6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9`, introduced via `PR #47808` at commit `7f7a32cfec0f1bc5b73c37200b86631523a1ea8f`), confidence estimation uses either a pretrained `DSpark` confidence head when present or an online logistic estimator updated continuously from observed acceptance outcomes. Per-step execution follows four stages:

1. Generate candidate draft sequences across active requests and predict per-slot conditional acceptance probabilities `a[r, j]`.
2. Multiply conditional probabilities into cumulative prefix-survival curves `s[r, j]` and choose each request's admitted prefix length `K[r]` against the profiled batch/context verification cost curve (accounting for CUDA graph bucket steps).
3. Pack only the admitted query prefixes into the target batch and execute target verification.
4. Run exact rejection sampling, commit accepted prefixes plus each request's correction or bonus token, and update online logistic calibration weights using only positions actually verified in that step.

This vLLM snapshot supports `EAGLE`, Multi-Token Prediction (`MTP`), `DFlash`, `DSpark`, and standalone draft models; it requires full CUDA graph capture and attention backends supporting device-decided query lengths, while excluding `LoRA` adapters and pipeline parallelism (`PP`). Startup step-cost profiling defaults to an `8192`-token synthetic context. Note that vLLM's separate `num_speculative_tokens_per_batch_size` schedule (`dynamic_speculative_decoding.md`) is a simpler host-side lookup table that sets one uniform `K` (down to `0`) from active batch size, excludes data parallelism (`DP`), and does not perform per-request confidence allocation. For hybrid recurrent architectures under variable verification widths, ring-buffer sizing must still respect `D_max` as detailed in [recurrent state replay buffers](../attention-state/state-write-replay.md).

## Results and Boundaries

- Operational behavior and empirical findings: confidence-guided truncation cuts wasted target compute on low-survival draft tails during congested or long-context batches while preserving deep verification on predictable requests. Conversely, under light concurrency where spare GPU compute makes verifying full `K`-token chains nearly free, contributor benchmarks in vLLM `RFC #48202` report neutral (null) speedups from truncation, motivating load- and saturation-aware cost curves rather than treating shorter verification budgets as universally faster.
- Failure modes and boundaries: adaptive allocation adds confidence scoring, variable-length query packing, and estimator bookkeeping on every step. If live traffic context lengths diverge sharply from the `8192`-token startup profile, if online survival estimates become miscalibrated after a domain shift, or if coarse CUDA graph padding buckets absorb the trimmed token rows, allocation overhead can outweigh target compute savings.

## References

- [Pinned vLLM adaptive verification guide](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/docs/features/speculative_decoding/adaptive_verification.md) and [dynamic schedule guide](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/docs/features/speculative_decoding/dynamic_speculative_decoding.md): supported drafters, graph prerequisites, and exclusions.
- [vLLM PR #47808](https://github.com/vllm-project/vllm/pull/47808): confidence-scheduled verification, merged 2026-08-12 at commit `7f7a32cfec0f1bc5b73c37200b86631523a1ea8f`.
- [vLLM RFC #48202](https://github.com/vllm-project/vllm/issues/48202): contributor-reported low-load null results and saturation-sensitive cost analysis (note its companion [PR #48692](https://github.com/vllm-project/vllm/pull/48692) closed unmerged; active support follows the pinned guide above).

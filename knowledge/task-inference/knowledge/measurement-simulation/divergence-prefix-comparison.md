<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Diagnose Generation Divergence Through Fixed-Prefix and Task Comparisons

Because floating-point parallel reductions are non-associative, a tiny numerical perturbation after a kernel or batching change can flip a single near-tied token under greedy decoding, shifting the rest of the autoregressive context and making whole-output text comparisons look catastrophically broken. Separating teacher-forced fixed-prefix logit distribution checks from greedy first-divergence tracking and paired downstream task evaluations isolates benign tie-breaks from genuine numerical bugs. Analytical logit-margin bounds alongside PyTorch numerical-accuracy specifications and vLLM batch-invariance measurements ground this three-part diagnostic protocol.

## Motivation

Suppose an engineer replaces an attention or matrix-multiply kernel (or simply changes continuous-batching concurrency from 1 to 32) and sees a 500-token reasoning response diverge completely from the baseline starting at token 14. Comparing raw generated strings at the end of decoding makes a `0.0005` floating-point rounding shift look indistinguishable from a corrupted memory pointer, because once token 14 changes from `"Therefore"` to `"Thus"`, every subsequent token attends to a different prefix and follows a new valid phrasing trajectory.

Conversely, checking only whether short smoke-test prompts emit identical greedy strings can miss severe logit-scale or softmax-temperature bugs whenever top-1 tokens happen to sit far above runner-up candidates. Reliable numerical diagnosis must separate three questions that whole-string diffs conflate: how much next-token probability distributions shifted on identical prefixes, why and where greedy token trajectories first branched, and whether final task accuracy actually changed beyond baseline run-to-run variance.

## Principles and Analysis

Floating-point addition `(a + b) + c != a + (b + c)` causes split-K reductions, Tensor Core tile shapes, and dynamic batch grouping to perturb output logits slightly even at temperature zero with fixed seeds. Let `m = z_1 - z_2 > 0` denote the reference margin between the highest logit `z_1` and second-highest logit `z_2` at a given step. If every logit coordinate changes by at most `ε` (`max_i |z'_i - z_i| <= ε`), the greedy `argmax` choice is mathematically guaranteed to remain unchanged whenever `m > 2ε`. Notice that root-mean-square error (RMSE) across a 128,000-token vocabulary averages errors over all tokens and provides no max-coordinate bound: for example, top-two logits `10.000` and `9.999` (`m = 0.001`) swap places under tiny `-0.0006` and `+0.0006` perturbations even when full-vocabulary RMSE is near zero.

When evaluating identical teacher-forced token prefixes (preventing autoregressive context drift), three distribution metrics capture distinct aspects of local numerical fidelity between reference probabilities `p` and candidate probabilities `q`:

- Kullback-Leibler (KL) divergence `KL(p || q) = sum_i p_i * log(p_i / q_i)` weights log-probability error by reference probability mass, heavily penalizing cases where the candidate suppresses plausible reference tokens.
- Total variation (TV) distance `TV(p, q) = 0.5 * sum_i |p_i - q_i|` bounds the maximum absolute probability shift across any event in `[0, 1]`.
- Centered-logit RMSE subtracts each logit vector's mean before computing Euclidean error, because adding any constant scalar `c` to every logit leaves `softmax(z + c) == softmax(z)` strictly invariant.

## Method

Isolate kernel and precision fidelity from autoregressive butterfly effects by running two complementary evaluations: teacher-forced fixed-prefix distribution scoring over exact token-ID sequences, and free-running paired task evaluation. Always feed native integer token IDs with identical tokenizer vocabularies, chat templates, and special-token handling, detokenizing and re-encoding text introduces BPE boundary splits, and top-k HTTP logprob fields (`top_logprobs = 5` or `20`) omit tail vocabulary mass and cannot establish exact full-vocabulary KL divergence.

Characterize natural baseline non-determinism first by running the unmodified reference engine across realistic batch sizes, or enable vLLM's batch-invariance mode (`batch_invariance.md`, available within its documented beta hardware, model, and tensor-parallel support matrix at explicit kernel-throughput cost) when isolating non-batching changes.

At each teacher-forced prefix position over full-vocabulary logit vectors `reference_logits` and `candidate_logits`, compute:

```text
lp = reference_logits - logsumexp(reference_logits)
lq = candidate_logits - logsumexp(candidate_logits)
p = exp(lp); q = exp(lq)
KL = sum(p[i] * (lp[i] - lq[i]) for i where p[i] > 0)
TV = 0.5 * sum(abs(p - q))
centered_diff = (lp - mean(lp)) - (lq - mean(lq))
centered_RMSE = sqrt(mean(centered_diff * centered_diff))
top1_match = (argmax(lp) == argmax(lq))
topk_overlap = size(topk(lp) intersect topk(lq)) / k
record reference_margin = top1_logit - top2_logit and gold_token_prob_delta
```

Use numerically stable `logsumexp` normalization, treat any positive reference mass `p[i] > 0` paired with exact zero candidate probability `q[i] == 0` as `+inf` KL rather than silently clipping zeros away, and verify probability-mass coverage before normalizing rounded serialized outputs. When comparing free-running greedy trajectories, record native emitted token IDs (including exact end-of-sequence IDs), locate the first divergence index `t*`, inspect `reference_margin` and `KL` on the shared prefix `0 .. t*` right at `t*`, and evaluate paired benchmark accuracy across the full test set under identical answer extractors. As documented in vLLM Issue `#51187`, log-probability values can vary across runs even when emitted greedy token IDs remain 100% identical, confirming why logit drift and token flips must be logged separately.

## Results and Boundaries

- Measured outcome: Combining PyTorch 2.9 numerical-accuracy rules, vLLM batch-invariance diagnostics, and fixed-prefix margin analysis separates benign floating-point tie-breaks (`KL < 1e-4` and `reference_margin <= 2ε` at the first greedy branch point, with unchanged paired task accuracy) from genuine kernel/scale defects (elevated `KL` and `TV` across comfortable-margin positions where `m >> 2ε`, or statistically significant paired task degradation).
- Trade-offs and boundaries: Extracting full-vocabulary logits (`128K–256K` floats per token) adds substantial PCIe/serialization overhead and should run offline on curated diagnostic subsets (`32–128` multi-domain prompts) rather than inside live latency benchmarks. Conversely, passing fixed-prefix `KL` checks on short prompts does not automatically certify long-context RoPE accumulation or KV cache paging at `64K+` tokens, fixed-prefix probes must span target sequence lengths.

## References

- [PyTorch 2.9.0 Numerical Accuracy documentation](https://github.com/pytorch/pytorch/blob/v2.9.0/docs/source/notes/numerical_accuracy.rst)
- [vLLM Batch Invariance feature scope and performance trade-offs (commit 6849ca69)](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/docs/features/batch_invariance.md)
- [vLLM Issue #51187: log-probability variability with unchanged emitted token IDs](https://github.com/vllm-project/vllm/issues/51187)

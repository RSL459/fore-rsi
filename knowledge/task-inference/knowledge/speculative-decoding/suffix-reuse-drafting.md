<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Avoid Neural Drafting by Reusing Suffix Continuations

Code editing, multi-turn agent loops, and structured tool outputs frequently repeat token sequences already present in the prompt or prior responses. Suffix-matching speculative decoding proposes continuations from prompt and history n-gram or suffix indexes with zero auxiliary model weights while preserving exact target verification. Published suffix-decoding benchmarks and long-context serving experiments establish both its zero-VRAM gains on repetitive spans and critical overlap-scheduling and stochastic-sampling boundaries.

## Motivation

When an AI coding assistant rewrites a function, emits structured JSON tool calls, or updates a configuration file across multiple turns, large stretches of the generated output copy or lightly adapt lines already sitting in the `32K-256K` prompt history. Running an auxiliary neural draft model (such as EAGLE or Multi-Token Prediction) costs extra GPU weight/KV memory and sequential forward passes on every step even when the continuation is verbatim in the context. Unlike prefix caching (which skips prefill compute on known input prompts) suffix speculation searches known prompt and output tokens to propose unknown future output tokens for parallel target verification, provided index updates do not stall the CPU scheduler and draft depth stays profitable under the active sampling temperature.

## Principles and Analysis

Suffix Decoding matches the current trailing tokens against indexed histories, ranks continuations by frequency/path scores, and adapts proposal depth. It uses one target, no auxiliary neural model, and no newly trained weights. Counts estimate likely usefulness, but deterministic selection still has point-mass q. If the target probability of that token is p(x), exact token-wise acceptance is p(x); rejection samples the target distribution excluding x. Only actual frequency sampling uses normalized counts as q.

## Method

### Design

The original report maintains a CPU global suffix tree of earlier outputs and a per-request tree of active prompt/generation, with compact candidate trees. The engine adapter determines whether verification receives a tree or a chain. Restrict shared history to permitted data scope and retention rules: exact sampling does not authorize cross-tenant retention. Update indexes only from committed output; rejected candidates and cancelled speculative work are not observations of target generation.

### Implementation

A complete proposal cycle is:

1. Find matches for the committed suffix in request-local and permitted shared indexes.
2. Extract continuations, score paths by continuation frequencies, and cap depth according to match strength and the configured maximum.
3. Return the actual candidate layout and, for sampled proposals, the realized normalized proposal distributions.
4. Run the existing causal target verifier and correction sampler.
5. Commit the accepted path/prefix plus correction/bonus; index those committed tokens and query the new suffix next time.

Pinned vLLM integrates suffix speculation through `arctic-inference`, where `num_speculative_tokens` sets an upper bound rather than a fixed proposal length; prompt n-gram lookup is also available. [Sampling and correction](correction-fused-sampling.md) details the point-mass acceptance rule.

When integrating prompt n-gram or suffix lookup into an engine with 1-step CPU-GPU overlap scheduling, enforce two synchronization contracts:
- Build and update large (`64K-256K` token) prompt n-gram hash tables asynchronously in vectorized NumPy/C++ off the main scheduler thread (inheriting unchanged parent-turn tables across multi-turn extensions); synchronous pure-Python table construction during prefill blocks batch dispatch by `100-135 ms` and injects ITL spikes into concurrent decodes.
- Anchor suffix lookup on the exact committed device `bonus_token` (or verify inside the device graph prologue) rather than guessing a fixed host lag (`prev_k + 1`); under overlap scheduling, assuming all `prev_k` draft tokens were accepted misaligns the query anchor whenever partial rejection occurs and breaks consecutive speculative streaks.

## Results and Boundaries

Suffix reuse removes auxiliary model weights, extra draft KV pools, and neural draft forward passes, delivering strong speedups on greedy (`temperature == 0`) code-editing and structured extraction spans. However, controlled 256K-context stochastic coding evaluations (`temperature = 1.0, top_k = 20, top_p = 0.95`) expose a sharp entropy boundary: even when 4-gram prompt lookup achieves an `85%-86%` match rate, stochastic target sampling accepts only `1.42-1.62` tokens on average, falling below the break-even cost of a fixed `4`-token target verification pass, while expanding deep suffix ladders (`D = 12..16`) hits `< 6%` deep-span survival and inflates graph workspace VRAM. Under stochastic sampling, either blend a compact GPU L2-resident `3/4`-gram context posterior (`~13 MiB`, `alpha <= 0.35`, without artificial confidence boosts) into neural draft logits or gate zero-VRAM device-anchored suffix bypass strictly onto high-purity matches reusing existing verification graph buckets.

## References

- [Suffix Decoding report](https://arxiv.org/html/2411.04975): request/global trees, continuation frequencies, and adaptive expansion (2024).
- [Pinned vLLM suffix guide](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/docs/features/speculative_decoding/suffix.md): integration, dependency, and maximum-length semantics.
- [Arctic Inference](https://github.com/snowflakedb/ArcticInference) owns history indexing; use the installed adapter revision to determine its returned proposal layout and index lifecycle.
- [Pinned vLLM sampler](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/v1/sample/rejection_sampler.py): point-mass proposals and residual correction.

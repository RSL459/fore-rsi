<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Attribute Bottlenecks and Estimate Ceilings Before Modifying Systems or Models

Before rewriting code, tuning hyperparameters, or redesigning an algorithm, measure or decompose where time, error, or resource consumption actually goes and bound the maximum gain a proposed change could deliver. Grounding directions in concrete attribution steers parallel exploration away from low-ceiling guesswork and toward the few mechanisms capable of moving the overall objective.

## Motivation

When entering a complex codebase or scientific task, the most familiar or locally readable module is rarely the dominant bottleneck. Following intuition straight into code edits or parameter tweaks creates a predictable failure pattern: an Explorer spots a plausible inefficiency (such as a Python dictionary lookup in a request router, an auxiliary regularization weight in a training script, or a secondary post-processing loop in a numerical solver), spends a full round implementing a clean optimization, waits through an expensive benchmark, and discovers an end-to-end change of 0.4% that sits entirely inside run-to-run noise. Across parallel workgroups, several branches can burn hours of compute polishing peripheral paths while 80% of wall-clock latency or prediction error sits untouched in one unexamined stage.

Early warning signs appear clearly in exploration records and transcripts: proposals justify expected impact qualitatively without naming the target component's share of total runtime, memory, or loss; consecutive rounds produce changes below 2-3% with no stage breakdown; or branches sweep nearby constants around baseline `#0` without explaining why earlier values failed. Taking one fast diagnostic step to decompose the baseline turns blind trial-and-error into targeted engineering and hypothesis testing.

## Principles and Judgment

Any composite system or scientific objective obeys a ceiling law: if a component accounts for fraction `f` of total cost, error, or latency and is sped up or reduced by factor `s`, the maximum end-to-end improvement cannot exceed `f * (1 - 1 / s)` unless removing that component also unlocks batching, overlap, or convergence changes elsewhere. Even making a 3% stage infinitely fast yields at most a 3% total gain, whereas halving a 60% stage yields 30%.

The same principle governs scientific and machine-learning investigations through variance and error decomposition. If validation error is dominated by distribution shift or label noise in long-tail regimes, refining optimizer momentum on clean in-distribution batches cannot cross that floor; if a solver diverges because ill-conditioned modes amplify rounding error, vectorizing inner array operations only reaches divergence faster. Conversely, when training, simulation, search, or evaluation throughput itself limits how deeply or how often hypotheses can be tested, speeding up that underlying engine or untangling rigid code structure in a dedicated foundation branch (verified for exact parity and promoted to `mature` with `adopted_conditions=[]`) unlocks far greater downstream gains than tuning methods on a slow base.

Use two judgment checks before committing to an implementation round:

1. Check whether existing baseline artifacts, logs, source structure, or prior records already quantify the dominant contributors. When they do, compute the theoretical ceiling directly and proceed to implementation without running a redundant profiling job.
2. When dominant contributors remain unknown or two plausible hypotheses predict different internal behavior, run a lightweight attribution or ablation probe first (measuring stage timings, counter breakdowns, or stratified error slices) so the next implementation targets a verified dominant factor.

## Practice

1. Inspect baseline `#0` outputs, execution paths, and any recorded knowledge entries to break the primary metric into major stages or error sources (for example: prefill versus decode versus host scheduling in inference; data loading versus forward/backward versus communication in training; discretization error versus solver iteration count in scientific computing).
2. Estimate the ceiling of each candidate idea before proposing code changes. State both the component's current share and the realistic reduction mechanism so reviewers can verify why the idea can plausibly move the task metric beyond measurement noise.
3. When attribution data is missing, propose a focused diagnostic exploration item first: use built-in profilers, lightweight counters, or stratified evaluation slices that leave steady-state behavior intact, and record the resulting breakdown on the parent node or in session knowledge so every sibling workgroup benefits immediately.
4. Once a dominant bottleneck is confirmed, look for mature upstream capabilities, algorithmic changes, or architectural fast paths that address that exact stage before writing custom low-level workarounds.

## Boundaries and Exceptions

Do not turn bottleneck attribution into ceremonial overhead when the bottleneck is already established by baseline `#0` logs, source inspection, or prior items in the pool; repeating profiling once the dominant stage is known only delays real improvements. Heavy instrumentation (such as per-op synchronization barriers, full trace dumps over long runs, or disabling graph capture) can distort batching, caching, and kernel overlap; keep profiling windows short and run formal metric comparisons with diagnostic instrumentation disabled. Finally, recognize coupled bottlenecks where a seemingly small host stall or synchronization point serializes downstream parallel hardware: measure exposed critical-path time rather than isolated CPU utilization alone.

## Examples and References

In an inference throughput investigation where end-to-end generation runs at 900 tok/s, a 30-second profiler trace showing 68% of step time in grouped expert GEMMs, 22% in all-to-all dispatch, and 2% in tokenizer detokenization immediately rules out tokenizer micro-optimizations (ceiling under 2%) and directs exploration toward expert quantization layout and communication overlap (combined 90% share). In a scientific surrogate-model task where aggregate RMSE stalls, slicing error by physical regime reveals that 85% of squared error comes from sharp boundary layers comprising 6% of samples, redirecting work from global network width sweeps to boundary-aware sampling and multi-scale features.

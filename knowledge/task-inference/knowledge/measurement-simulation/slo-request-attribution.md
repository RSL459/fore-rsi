<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Diagnose SLO Failures Through Request-Level Compliance Attribution

Aggregate token throughput and standalone P95 time to first token (TTFT) or P95 inter-token latency (ITL) summaries frequently look healthy even when a large share of individual requests fail at least one latency target, time out, or hide multi-token pauses behind mean decode rates. Scoring joint per-request service-level objective (SLO) compliance across all attempted arrivals (and recording each failed request's complete set of violated criteria) prevents misleading goodput claims. Analytical joint-attainment bounds alongside NVIDIA AIPerf metric specifications and Vidur near-capacity evaluations ground this attribution protocol.

## Motivation

Inference benchmark reports often declare victory when raw `output tokens/s` increases by 20% while separate summary rows show `P95 TTFT <= 500 ms` and `P95 mean TPOT <= 30 ms`. In practice, three common measurement traps can make users experience worse service under that "faster" configuration: first, computing latency percentiles exclusively over `HTTP 200` completions silently drops timed-out or rejected requests from the denominator; second, different requests fail TTFT and decode-spacing targets, pushing joint failure rates twice as high as either marginal percentile suggests; and third, coalescing ten buffered tokens into one bursty network frame after a `300 ms` chunked-prefill stall preserves a `30 ms` average time per output token (TPOT) while visibly freezing the user's streaming UI.

Diagnosing why an optimization failed or helped requires shifting the primary evaluation criterion from disconnected aggregate percentiles to per-request joint compliance over every attempted arrival, while preserving exact multi-cause violation tags on each non-compliant request.

## Principles and Analysis

Across `N` attempted requests tracked to terminal outcomes over measurement window `T`, define indicator `g_i = 1` if and only if request `i` completes without error and simultaneously satisfies every declared SLO threshold (such as TTFT, maximum or mean ITL/TPOT, and total completion deadline), and `g_i = 0` otherwise. With `n_i` denoting verified generated output tokens on request `i`:

```text
joint_attainment = (sum_i g_i) / N
request_goodput  = (sum_i g_i) / T
token_goodput    = (sum_i g_i * n_i) / T
```

Notice how raw throughput and goodput diverge: a scheduler serving `100 completions/s` where only `60/s` meet both TTFT and ITL targets delivers `60 req/s` of useful request goodput, losing decisively to a balanced scheduler serving `80 completions/s` with `76/s` compliant (`76 req/s` goodput). Likewise, marginal attainment never determines joint attainment directly: if `95%` of requests pass TTFT and `95%` pass ITL on disjoint failure subsets, joint compliance drops to `90%` (whereas multiplying `0.95 * 0.95 = 90.25%` assumes statistical independence that rarely holds under correlated prefill-decode interference).

Finally, tail percentiles are non-additive across sequential or overlapping stages (`P99(Queue + Prefill + Decode + Transport) != P99(Queue) + P99(Prefill) + P99(Decode) + P99(Transport)`) because long-prompt requests dominate prefill tails while long-output requests dominate decode tails, and a single mid-generation pause violates strict maximum inter-chunk gap contracts despite low mean TPOT.

## Method

Evaluate joint compliance at the individual request level before aggregating across workload cohorts, retaining the complete set of violated conditions (for example `{ttft_exceeded, max_itl_exceeded}` or `{http_503_rejected}`) rather than forcing multi-symptom failures into arbitrary mutually exclusive single-cause buckets. When diagnosing tail regressions, filter the actual end-to-end tail requests first and decompose their individual stage timestamps, concurrent batch occupancy, rank skew, and prefix-cache outcomes rather than adding unrelated stage P99s together.

Fix the cohort denominator and window duration `T` unambiguously upfront: whole-trace runs exclude designated warmup arrivals and include tail drain time inside `T`, whereas steady-state slice evaluations count completions inside the window while reporting unfinished in-flight backlog alongside it. Because requests arriving inside the same traffic burst share correlated queue state, compute confidence intervals via independent run replicates or time-block bootstrap rather than naive i.i.d. per-request resampling.

Implement request-level attribution cleanly in one pass:

```text
for each attempt in measured_attempts:
    violations = set() if attempt.succeeded else {attempt.failure_kind}
    for (metric_name, threshold) in required_slo_criteria:
        val = attempt.metric(metric_name)
        if val is missing or val > threshold:
            violations.add(metric_name)
    compliant = (len(violations) == 0)
    record (attempt.id, attempt.workload_class, compliant, violations)

joint_attainment = count(compliant) / count(measured_attempts)
request_goodput  = count(compliant) / T
token_goodput    = sum(attempt.output_tokens for compliant attempts) / T  # requires verified token counts
tabulate counts grouped by (workload_class, violations)
inspect stage breakdowns on actual end-to-end tail attempts
```

Audit exact client-harness framing definitions before comparing numbers across tools: some HTTP Server-Sent Events (SSE) benchmark scripts stop the TTFT clock on an initial role-only `choices` metadata frame (with empty content text) and score ITL on the maximum inter-chunk gap while ignoring trailing `usage`-only SSE frames, whereas NVIDIA AIPerf computes mean per-request inter-token decode intervals and documents separate populations for active versus credit-delayed effective metrics. Similarly, time-series goodput plots that credit all `n_i` tokens at the instant request `i` finishes spike differently from per-step token-emission counters, and multi-window rollups must weight attainment by per-window request counts rather than averaging unweighted window percentages.

## Results and Boundaries

- Measured outcome: Request-level compliance attribution across AIPerf benchmark schemas and Vidur near-capacity SLO studies reliably uncovers regressions hidden by marginal percentiles, including disjoint TTFT-versus-ITL violation sets, survivorship bias from truncated or timed-out long prompts, and SSE multi-token chunk coalescing that lowers mean TPOT without eliminating user-visible stream stalls.
- Trade-offs and boundaries: Token goodput (`sum g_i * n_i / T`) inherently weights long-output generations much more heavily than concise 20-token answers; multi-class deployments mixing short tool calls with long document synthesis must track per-class `joint_attainment` and `request_goodput` alongside `token_goodput` so shedding short or long classes never masquerades as an overall efficiency gain.

## References

- [NVIDIA AIPerf Metrics Reference specification (commit e1daadd1)](https://github.com/ai-dynamo/aiperf/blob/e1daadd10faa395100384358131d784d6858c5ae/docs/metrics-reference.md)
- [NVIDIA AIPerf Effective versus Active Metrics specification (commit e1daadd1)](https://github.com/ai-dynamo/aiperf/blob/e1daadd10faa395100384358131d784d6858c5ae/docs/reference/effective-vs-active-metrics.md)
- [Vidur: A Large-Scale Simulation Framework for LLM Inference (MLSys 2024 PDF, Sections 7.2–7.3 on near-capacity SLO trade-offs)](https://www.microsoft.com/en-us/research/wp-content/uploads/2024/05/vidur_mlsys24.pdf)

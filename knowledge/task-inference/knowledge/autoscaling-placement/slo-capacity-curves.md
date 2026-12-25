<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Size SLO Capacity Through Calibrated Service Curves

Provisioning GPU replicas by dividing target token traffic by peak saturation `tokens/s` benchmarks systematically violates time to first token (TTFT) and inter-token latency (ITL) targets once bursty arrivals and variable prompt lengths induce queueing. Calibrating per-replica service-level objective (SLO) capacity curves across realistic input/output distributions and prefix-hit rates establishes the true maximum sustainable request rate before tail latency degrades. Analytical queueing-model evaluations on H100 GPUs alongside upstream NVIDIA Dynamo and `llm-d` autoscaler source analysis ground both curve-based planning and closed-loop SLO feedback.

## Motivation

Benchmark sheets routinely advertise a model replica's maximum batch throughput (such as `4,000 output tokens/s` at full GPU saturation) tempting capacity planners to divide expected cluster token demand by `4,000` to choose replica counts. At saturation batch sizes, however, each decode step stretches to tens or hundreds of milliseconds while incoming prompts wait seconds behind full prefill queues, violating interactive TTFT and ITL (or time per output token, TPOT) targets by wide margins.

Sustainable per-replica capacity is not a single hardware constant: it shifts sharply with prompt and generation length distributions, prefix-cache hit rates, speculative decoding acceptance lengths, KV cache precision, and whether the contract specifies mean, P90, or P99 latency. Sizing replicas solely around peak decode throughput leaves prefill queues and HBM KV capacity ceilings completely unprotected.

## Principles and Analysis

For a given workload distribution and replica configuration, define SLO-qualified single-replica capacity `μ_SLO` (in requests/s) as the highest offered arrival rate `λ` under which all declared latency percentile and completion-rate targets hold:

```text
μ_SLO = sup { λ : required TTFT, ITL/TPOT, and success-rate SLOs hold }
N_replicas_baseline = ceil(λ_demand / μ_SLO)
```

Note that `ceil(λ_demand / μ_SLO)` provides an idealized uniform-load baseline rather than an upper bound under routing imbalance, KV fragmentation, or replica cold starts. In disaggregated prefill-decode (P/D) architectures, `μ_SLO` must be calibrated independently for prefill and decode pools while subtracting KV-transfer overhead from the end-to-end TTFT budget.

To understand why latency rises nonlinearly well below peak token throughput, state-dependent continuous-batching queueing models approximate single-iteration execution time at active batch occupancy `i` (capped at scheduler batch limit `B`) as `T(i) = α + i * δ`, where `α` captures fixed per-step launch/fixed-weight overhead and `δ` captures marginal compute and KV-bandwidth cost per active sequence. Solving the resulting birth-death Markov chain over active plus queued requests predicts mean occupancy, queueing wait, and mean TTFT/ITL as functions of `λ`. Because closed-form birth-death solutions assume Poisson arrivals and exponential/mean length behavior, they serve as fast mean-latency estimators rather than exact P95/P99 tail predictors under heavy-tailed bursts. Furthermore, HBM KV memory exhaustion (governed by KV dtype, hybrid recurrent/sliding-window groups, tensor-parallel duplication, and long outputs) frequently caps `μ_SLO` before Tensor Core matrix compute saturates.

## Method

Bind every calibrated capacity curve explicitly to its deployment tuple: model checkpoint, GPU SKU, weight and KV precision, engine runtime flags, and tensor/pipeline parallelism. Always record tail latency percentiles and rejection/timeout rates alongside raw throughput so saturation points are never mistaken for SLO-compliant operating points.

Production autoscalers combine two complementary approaches, feed-forward profiled service curves and closed-loop SLO-ratio feedback:

- Profiled service curves: NVIDIA Dynamo's planner (`planner/README.md`, `throughput_scaling.py`) interpolates pre-profiled engine capacity models against live observed prefix-cache hit ratios and speculative-decoding acceptance lengths, holding current replica counts steady whenever profile calibration data is not yet ready.
- Closed-loop latency-ratio feedback: `llm-d`'s SLO-aware autoscaling guide (`slo-aware/README.md`, `prometheus-rule.yaml`) drives Kubernetes KEDA from the dimensionless pressure signal `max(P90_TTFT / S_TTFT, P90_TPOT / S_TPOT)`, where `S_TTFT` and `S_TPOT` are the target millisecond thresholds. Its Prometheus recording rules prefer predicted latency histograms (falling back to measured histograms), evaluate P90 over a 1-minute rate window, cap maximum ratio pressure at `2.0`, and apply a 45-second smoothing window alongside KEDA dead-band hysteresis and pending-replica credit (scoped in the cited guide to a single monolithic deployment variant and single SLO pair rather than disaggregated P/D pools).

To size replicas cleanly via a stateless recommendation boundary while leaving stabilization windows, min/max bounds, and pod actuation to the cluster controller:

1. Sweep single-replica offered arrival rates `λ` across representative prompt/output length pairs and prefix-hit ratios (using real benchmarks or calibrated replay), recording arrival-relative latencies and failure counts.
2. Fit step-cost parameters `(α, δ)` and HBM KV token ceilings for fast analytical screening across adjacent operating points, verifying tail behavior empirically near the knee.
3. Extract `μ_SLO` directly against the required tail percentile (such as P90 or P95) and error budget, never substituting a mean-latency formula when the SLA binds P95 or P99.
4. Compute `ceil(λ_demand / μ_SLO)` per stage (sizing prefill and decode pools separately and budgeting KV transfer latency in P/D setups).
5. Emit the stateless target replica count to the cluster controller so pending-boot accounting, cooldown hysteresis, and quota limits apply uniformly in one place.

## Results and Boundaries

- Measured outcome: In benchmark evaluations of "An Approximate Queueing Model" running vLLM on NVIDIA H100 GPUs with BF16 Llama-3.1-8B and Qwen2.5-14B (`max_num_seqs = 256`, `max_num_batched_tokens = 8192`), fitting `T(i) = α + i * δ` across 112 light-to-moderate load operating points per model predicts mean ITL within `4.6%` (8B) and `7.9%` (14B) mean relative error, and mean TTFT within `13.6%` (8B) and `15.8%` (14B). Near-saturation instability runs were excluded from those fits, confirming that compact queueing curves capture pre-saturation mean scaling accurately without claiming tail-percentile accuracy at overload.
- Trade-offs and boundaries: Provisioning against `μ_SLO` rather than peak saturation throughput deliberately trades lower average GPU FLOP utilization for reliable TTFT and ITL compliance, tightening a latency target requires allocating more replicas rather than making individual kernels faster. Pure latency-ratio feedback (`P90 / target`) reacts without offline profiling, yet lags during sudden traffic cliffs because capped ratios (`<= 2.0`) and 1-minute histogram windows cannot reveal whether demand jumped by 2x or 10x until new pods finish booting.

## References

- [An Approximate Queueing Model for Continuous-Batching LLM Serving (arXiv:2609.20957v1)](https://arxiv.org/html/2609.20957v1)
- [NVIDIA Dynamo capacity planner architecture (commit b2078c31)](https://github.com/ai-dynamo/dynamo/blob/b2078c3127bd2ad3a70a6d39beeb06ff2d0a67fd/components/src/dynamo/planner/README.md)
- [NVIDIA Dynamo throughput-scaling capacity estimator (commit b2078c31)](https://github.com/ai-dynamo/dynamo/blob/b2078c3127bd2ad3a70a6d39beeb06ff2d0a67fd/components/src/dynamo/planner/core/throughput_scaling.py)
- [llm-d SLO-aware workload autoscaling guide (commit 277b34d0)](https://github.com/llm-d/llm-d/blob/277b34d062ff954435cf8b1b05efbd75090cf788/guides/workload-autoscaling/slo-aware/README.md)
- [llm-d SLO pressure Prometheus recording rules (commit 277b34d0)](https://github.com/llm-d/llm-d/blob/277b34d062ff954435cf8b1b05efbd75090cf788/guides/workload-autoscaling/slo-aware/prometheus-rule.yaml)

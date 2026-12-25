<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Anticipate Capacity Demand Through Startup-Aware Token Forecasting

Reactive Kubernetes autoscalers that add GPUs only after request queues build respond minutes too late whenever pod scheduling, multi-gigabyte checkpoint loading, and CUDA Graph capture take 60 to 300 seconds. Projecting smoothed demand forward across measured replica startup lead times (while crediting already-booting workers as committed future capacity) prevents both cold-start timeout spikes and duplicate scale-up overshoot. Controlled hardware experiments on A100 GPUs and upstream source analysis of NVIDIA Dynamo and AIBrix establish the latency reduction and lifecycle-accounting invariants.

## Motivation

Unlike stateless web containers that boot in two seconds, bringing a large language model replica from a scale-up decision to serving its first token traverses metrics scraping, smoothing windows, Kubernetes pod placement, container image and checkpoint reads, weight deserialization/quantization, CUDA Graph warmup, and gateway route registration. Across 7B to 70B+ models, this end-to-end readiness lead time routinely spans `60` to `300 seconds`.

When a reactive autoscaler waits for current queue depth or latency to breach a threshold (or uses a time-series predictor that forecasts only the next `15-second` scrape interval) a `180-second` replica boot guarantees three full minutes of severe queueing before fresh GPUs arrive. Conversely, if the controller keeps re-evaluating high forecasted demand every 15 seconds without distinguishing booting replicas from active routable ones, it repeatedly triggers redundant scale-ups and overshoots cluster capacity wildly once all pending pods come online together.

## Principles and Analysis

Let `x_t` denote observed stage demand (such as arriving token rate in `tokens/s` or active-plus-waiting load) sampled every `T` seconds, smoothed via an exponentially weighted moving average (EWMA) `x_hat_t = α * x_t + (1 - α) * x_hat_{t-T}` with dimensionless smoothing factor `α in (0, 1]`. Given measured replica startup-to-routability lead time `Δ` (in the same time units as `T`), "Decomposing Predictive Kubernetes Autoscaling" projects demand to the exact future moment a newly requested replica would become routable:

```text
slope = (x_hat_t - x_hat_{t-T}) / T
x_hat_{t+Δ} = x_hat_t + slope * (Δ - T / 2)
demand_budget = x_hat_{t+Δ} + β * min(σ, γ * abs(x_hat_{t+Δ}))
```

Here subtracting `T / 2` centers the finite-difference slope estimate at the midpoint of the most recent observation interval, `σ` is the rolling standard deviation of `Δ`-horizon forecast errors, `β` scales the desired confidence cushion, and `γ` caps the uncertainty margin as a fraction of projected demand so noisy flat periods do not trigger runaway over-provisioning. In disaggregated prefill-decode deployments, forecast and size prefill and decode pools independently because their startup durations and per-replica capacities differ.

Keep physical forecasting limits clear: trend projection anticipates observable traffic ramps (such as morning enterprise ramp-ups or multi-minute wave bursts), whereas instantaneous unannounced step jumps cannot be predicted from prior samples and instead require either warm floor headroom, fast sleep-wake standby workers, or deadline-aware admission shedding.

## Method

Maintain explicit, disjoint replica lifecycle buckets inside the autoscaling controller: `requested`, `starting`, `ready`, `routable`, and `draining`. For example, a pool with `2` routable replicas and `2` starting replicas currently delivers `2` units of live serving throughput while already holding `4` units of committed `t + Δ` capacity. Counting `starting` pods toward committed target counts suppresses duplicate provisioning waves during the `Δ` boot window without falsely crediting unready pods as current serving capacity, provided stuck, image-pull-failed, or unschedulable pods exceeding expected boot timeouts are excluded from healthy pending credit.

Keep forecasting modular behind a pure recommendation interface while the cluster controller owns state collection, cooldown stabilization windows, min/max quota bounds, and pod actuation:

1. Sample stage workload demand every `T` seconds alongside measured `Δ` startup-to-routability durations for the active model, storage backend, precision, and CUDA Graph configuration.
2. Update the smoothed level `x_hat_t`, estimate centered slope, and project demand forward across the full readiness horizon `Δ` (not merely `t + T`).
3. Add the bounded forecast-error cushion `β * min(σ, γ * abs(x_hat_{t+Δ}))` and divide by SLO-calibrated single-replica stage capacity to obtain target replica count `N_target`.
4. Compare `N_target` against `routable + healthy_starting` replicas to request only the net missing delta, ignoring `draining` workers and timed-out failed boots.
5. Apply controller stabilization windows and quota bounds, actuate pod changes, and log realized `t + Δ` demand against earlier forecasts to update `σ` online.

Check upstream code carefully rather than trusting configuration field names alone: NVIDIA Dynamo (`predictors.py`, `throughput_scaling.py`) implements constant, ARIMA, Prophet, and Kalman `predict_next` interfaces paired with pending-start replica accounting, where a single-step `predict_next` call only covers startup delay if its configured step interval matches full readiness horizon `Δ`. In AIBrix, although user documentation (`predictive-autoscaling.rst`) lists predictive autoscaling parameters, inspection of the controller source (`autoscaler.go`) shows those fields are parsed and validated without being consumed by the scaling loop, which remains reactive.

## Results and Boundaries

- Measured outcome: In controlled hardware experiments from "Decomposing Predictive Kubernetes Autoscaling" serving Qwen2.5-7B-Instruct on vLLM 0.11 (one 40 GB NVIDIA A100 per replica, unspecified weight dtype) under a 5-minute `5 -> 15 -> 5 QPS` traffic ramp with 256-to-4,096-token Pareto prompts, 256-token max outputs, an injected `60-second` replica startup delay, and a `2.0-second` TTFT target, standard reactive KEDA suffers `63.5%` TTFT SLO violations and `24.0 s` P95 TTFT across completed requests. Startup-horizon EWMA lookahead with bounded uncertainty reduces TTFT violations to `3.7%` and P95 TTFT to `1.6 s` on the same physical trace (forecasting running-plus-waiting request load in that hardware run rather than split token streams).
- Trade-offs and boundaries: Startup-aware lookahead trades earlier GPU allocation (higher committed replica-minutes during ramps and false-positive slope noise) for dramatic tail-latency protection; it provisions GPUs on time rather than accelerating single-GPU execution. Coupling faster weight-loading or sleep-wake recovery directly shrinks `Δ`, narrowing the forecast horizon and reducing uncertainty buffer `σ` proportionally.

## References

- [Decomposing Predictive Kubernetes Autoscaling for LLM Serving (arXiv:2609.20874v1)](https://arxiv.org/html/2609.20874v1)
- [NVIDIA Dynamo load predictors implementation (commit b2078c31)](https://github.com/ai-dynamo/dynamo/blob/b2078c3127bd2ad3a70a6d39beeb06ff2d0a67fd/components/src/dynamo/planner/core/load/predictors.py)
- [NVIDIA Dynamo throughput scaler and pending-replica handling (commit b2078c31)](https://github.com/ai-dynamo/dynamo/blob/b2078c3127bd2ad3a70a6d39beeb06ff2d0a67fd/components/src/dynamo/planner/core/throughput_scaling.py)
- [AIBrix predictive autoscaling documentation (commit d0500b03)](https://github.com/vllm-project/aibrix/blob/d0500b0399cf35ad0bf95d073faa83c23308f463/docs/source/features/scaling-performance/autoscaling/predictive-autoscaling.rst)
- [AIBrix pod autoscaler controller implementation (commit d0500b03)](https://github.com/vllm-project/aibrix/blob/d0500b0399cf35ad0bf95d073faa83c23308f463/pkg/controller/podautoscaler/autoscaler.go)

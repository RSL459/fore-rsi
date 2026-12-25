<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Improve Goodput Through Predicted Deadline-Feasibility Admission

Forwarding every arriving request indiscriminately during traffic spikes burns GPU compute and key-value (KV) memory on requests that are already guaranteed to miss their latency targets, dragging subsequent healthy arrivals into cascading timeouts. Deadline-feasibility admission control predicts whether a candidate replica can still satisfy both time to first token (TTFT) and time per output token (TPOT) deadlines from the original ingress clock, shedding or holding infeasible overload early. Analytical slack modeling, SCORPIO benchmark evaluations, and upstream `llm-d` scheduler source analysis show how admission gating preserves arrival-normalized service-level objective (SLO) goodput under sustained overload.

## Motivation

When an inference cluster experiences a sudden surge in traffic, standard load-balancing routers continue forwarding every incoming request to whichever backend replica currently looks least congested. Because picking the "least overloaded" worker does not mean that worker actually has enough capacity left to finish on time, the engine executes prefill and allocates KV memory for requests whose client deadlines will already have expired before the first token arrives.

Worse still, once those doomed requests enter active GPU batches, they consume Tensor Core cycles and memory blocks that delay newer requests arriving right behind them, turning a temporary burst into a prolonged timeout cascade where nearly zero responses meet their latency contract. Pure worker-ranking policies cannot solve this problem because routing only selects where eligible work goes; protecting cluster goodput requires an upstream admission gate that tracks elapsed time from initial arrival and decides whether to dispatch, wait briefly in an ingress queue, or reject infeasible work immediately.

## Principles and Analysis

Deadline feasibility must always be measured against a request's original ingress arrival timestamp rather than resetting timeout clocks at each downstream hop. Suppose a request carries a `300 ms` TTFT target and already spent `100 ms` in tokenization and gateway waiting, leaving `200 ms` of remaining budget. If even the fastest available replica requires `120 ms` of worker queueing plus `100 ms` of uncached prefill (`220 ms` total), the request is already `20 ms` short (`-20 ms` slack), whereas resetting a fresh `300 ms` backend timeout would hide the upstream wait and waste `220 ms` of GPU execution on a guaranteed violation:

```text
remaining_slack = arrival_deadline - now - estimated_downstream_latency
```

Distinct latency contracts govern different execution phases and must not be conflated: TTFT deadlines bound first-token readiness, end-to-end completion deadlines include full autoregressive generation, queue time-to-live (TTL) limits gateway waiting time, and TPOT targets bound per-step decode spacing. Negative predicted slack signals infeasibility, where estimator bias trades false rejections (under-utilization) against false admissions (congestion spillover).

In SCORPIO, coordinated admission combines immediate TTFT infeasibility rejection, deadline-ordered waiting queues, and batch-wide TPOT feasibility checks. Because concurrent requests can carry heterogeneous decode SLOs, SCORPIO represents active decode load through a virtual batch size summing token-rate proportions, admitting a candidate request into decode only when the resulting batch's predicted TPOT still satisfies the strictest TPOT deadline among all co-scheduled requests.

## Method

Clean overload control separates stateful ingress admission from stateless replica ranking. The gateway stamps the immutable arrival time, resolves trusted tenant SLO thresholds, manages bounded waiting queues and in-flight capacity reservations, and returns explicit overload rejection status codes distinct from execution timeouts. Backend engines enforce physical KV memory limits and iteration batching, cluster autoscalers provision new replicas on minute timescales, and routing scorers rank candidate workers without mutating global admission quotas.

Upstream schedulers illustrate why ranking and rejection must remain distinct boundaries: in `llm-d`, saturation flow-control admission (`admission.go`) gates cluster entry separately from the predicted-headroom latency scorer (`latency/plugin.go`), which continues ranking idle or least-deficit endpoints even when every worker exhibits negative headroom, while vLLM Production Stack (`routing_logic.py`) forwards request priority labels without performing predictive rejection.

An end-to-end deadline-feasibility admission loop executes in five steps:

1. Record the monotonic ingress arrival timestamp, look up server-authenticated SLO targets (rather than untrusted client headers), and compute absolute wall-clock deadlines without restarting clocks on retries or internal hops.
2. For each healthy, model-compatible replica, estimate remaining first-token latency across worker queue backlog, tiered KV restore time, uncached prefill execution, and network delivery.
3. Verify both positive first-token slack (`remaining_slack >= 0`) and post-admission decode TPOT and KV memory feasibility for the deployment's exact model, precision, attention backend, and parallelism layout.
4. If at least one worker is feasible, reserve its incremental capacity immediately and dispatch; otherwise, hold the request in a deadline-ordered gateway queue only while remaining slack exceeds minimum service time, rejecting immediately once no future dispatch can meet the deadline.
5. Re-evaluate queued heads whenever completion events free worker reservations, and release gateway in-flight accounting promptly on completion, error, or client disconnect while the engine reclaims physical GPU blocks asynchronously.

## Results and Boundaries

- Measured outcome: Evaluated under arrival-normalized goodput (`goodput = completed requests meeting all declared SLOs / elapsed time`, where both early rejections and late completions count as unmet in the total arrival denominator), deadline-feasibility admission substantially raises useful service during traffic spikes. For example, if 1,000 requests arrive during an overload window and unthrottled forwarding completes only 500 within SLO due to queueing cascades, rejecting 300 doomed arrivals upfront so 650 complete on time lifts true arrival-normalized SLO attainment from 50% to 65% (which must be reported as 65% of total arrivals rather than an inflated 92.9% of the 700 admitted requests, matching SCORPIO's accounting discipline).
- Trade-offs and boundaries: Feasibility gating systematically sheds longer prompts and tighter-SLO tiers first during crunch periods unless paired with per-class capacity reservations or fair queues. Brief ingress waiting absorbs sub-second micro-bursts at the cost of consuming deadline slack, and uncalibrated latency estimators after kernel, precision, or hardware upgrades can trigger premature rejections even when GPUs have spare headroom.

## References

- [SCORPIO: Serving Large Language Models with Coordinated Deadline-Aware Admission and Scheduling (arXiv:2505.23022v2)](https://arxiv.org/html/2505.23022v2)
- [llm-d inference scheduler admission controller (commit 5253f555)](https://github.com/llm-d/llm-d-inference-scheduler/blob/5253f55516f496129248766d1e4b745daba68887/pkg/epp/requestcontrol/admission.go)
- [llm-d predicted-headroom latency scorer plugin (commit 5253f555)](https://github.com/llm-d/llm-d-inference-scheduler/blob/5253f55516f496129248766d1e4b745daba68887/pkg/epp/framework/plugins/scheduling/scorer/latency/plugin.go)
- [vLLM Production Stack routing logic (commit 4e076e8d)](https://github.com/vllm-project/production-stack/blob/4e076e8de3698a3729b575e3a5ade65ffbb929cf/src/vllm_router/routers/routing_logic.py)

<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Queueing Delay with Predictive Routing and Dispatch Reservations

Routing incoming requests to the replica with the fewest active requests ignores orders-of-magnitude variation in uncached prompt tokens and triggers herd oscillations whenever bursts arrive faster than backend metrics refresh. Combining token-aware incremental latency prediction with immediate router-side dispatch reservations steers requests accurately while preventing pileups on newly idle workers. Published Preble and DualMap benchmark evaluations alongside source analysis of `llm-d`, NVIDIA Dynamo, AIBrix, and vLLM Production Stack ground both the routing mechanics and telemetry-reconciliation contracts.

## Motivation

Traditional microservice load balancers rely on "least active requests" or round-robin selection under the assumption that individual requests perform comparable work. In large language model serving, however, a replica holding three uncached 16,384-token document prompts faces far more prefill computation than a replica holding ten 128-token chat turns, and a third replica with five queued requests might still finish earliest if it already holds a 95% prefix-cache hit for the new arrival. Request-count routing routinely sends short interactive queries behind multi-second prefill walls.

Periodic metrics scraping introduces a second failure mode even when token counts are tracked. If replicas publish queue telemetry every 500 ms to 2 seconds, any replica reporting zero queued tokens looks completely free for the entire interval, causing a concurrent traffic burst to dump dozens of heavy requests onto that single GPU before its next heartbeat arrives. Eliminating both length blindness and herd pileups requires predicting token-calibrated wait-plus-service time and recording newly dispatched work inside the router at the exact instant of selection.

## Principles and Analysis

For each candidate replica, expected completion of the target phase (such as time to first token, TTFT, or per-step decode spacing, TPOT) decomposes into existing backlog plus the new request's marginal cost:

```text
finish_estimate = current_wait_estimate + incremental_service_estimate
```

Accurate estimation separates uncached input tokens (which pay quadratic or chunked prefill compute), cached prefix tokens (which skip compute or pay tier-restore bandwidth), resident decode context lengths (which govern KV memory reads per decode iteration), and replica hardware/parallelism geometry. Preble models profiled token-dependent execution times alongside recent worker load and cache-eviction penalties, while DualMap compares pending prefill token backlogs across two hash-selected candidate replicas. Because kernel efficiency varies nonlinearly with precision, attention backend, and tensor-parallel width, cost coefficients must be calibrated per deployment configuration.

To close the telemetry gap between scrapes, the gateway maintains an immediate dispatch reservation ledger representing work already sent to a worker since its last reported observation snapshot. Naively adding all active router-side requests onto the latest scraped engine queue depth double-counts requests that the engine already ingested before emitting that snapshot. Exact reconciliation therefore requires tagging observations by sequence or request membership so a reservation expires the moment engine telemetry reflects that request (or upon terminal completion/error).

## Method

Keep responsibility boundaries clean across the serving stack: backend engines export periodic execution and KV-cache observations, the gateway owns request scoring, synchronous pre-dispatch reservations, and lifecycle cleanup, and the cluster autoscaler adjusts replica counts over longer horizons.

Current open-source routers span a spectrum of predictive fidelity: vLLM Production Stack (`routing_logic.py`) sums in-prefill and in-decoding request counts, AIBrix integrates Preble-style prefix and load policies, NVIDIA Dynamo (`reference.rs`) analytically scores block-level prefill work, cache overlap, decode context load, and active requests, and `llm-d` pairs an XGBoost latency-prediction sidecar with request-control lifecycle hooks to rank replicas by predicted TTFT and TPOT SLO headroom.

A complete reservation-backed predictive routing pass follows five steps:

1. Merge each eligible worker's latest sampled execution state with any router-held dispatch reservations issued after that observation timestamp.
2. Predict candidate-specific TTFT, TPOT, and remaining SLO headroom using models calibrated on matching streaming semantics and hardware topology.
3. Rank candidates by predicted headroom or minimum finish time. In `llm-d`'s latency scorer (`latency/plugin.go`), endpoints are bucketed by predicted headroom: when predictions are missing across all endpoints, routing falls back to a composite KV-utilization, queue, and prefix-match score; when every endpoint predicts negative headroom, routing still ranks idle endpoints or shallower deficit buckets highest rather than rejecting traffic.
4. Atomically record the winning worker's incremental token reservation in the gateway ledger before any concurrent routing thread reads worker load.
5. Clear the temporary dispatch delta once a newer engine observation includes the request, and release full in-flight accounting on stream completion, upstream error, or client cancellation.

Pay close attention to partial-data and training-label edge cases during calibration: in the cited `llm-d` scorer, an endpoint with partially missing predictions can remain in the nonnegative bucket with zero headroom (behaving differently from the all-missing fallback), and training data collected from non-streaming requests records end-of-sequence (EOS) total latency under the TTFT label with TPOT neutralized, mixing non-streaming and streaming labels corrupts first-token predictions.

## Results and Boundaries

- Measured outcome: Published evaluations in Preble and DualMap alongside `llm-d` and Dynamo source analysis confirm that token-calibrated cost prediction combined with synchronous router-side reservations eliminates scrape-window herd spikes and prevents short interactive requests from stalling behind uncached long-context prefills.
- Trade-offs and boundaries: At light cluster load where multiple replicas sit idle, external sidecar inference (such as remote XGBoost RPCs) can add more gateway overhead than simple analytic token formulas save. Furthermore, low mean regression error does not guarantee accurate relative ranking when a kernel upgrade, quantization change, or unaccounted KV eviction shifts the latency knee, making explicit fallback rules and streaming-consistent label validation essential in production.

## References

- [Preble: Efficient Distributed Prompt Scheduling for LLM Serving (arXiv:2407.00023v2)](https://arxiv.org/html/2407.00023v2)
- [DualMap: Dual-Candidate Prefix- and Load-Aware Routing for LLM Serving (arXiv:2602.06502v1)](https://arxiv.org/html/2602.06502v1)
- [llm-d predicted-latency data producer design and label contracts (commit 5253f555)](https://github.com/llm-d/llm-d-inference-scheduler/blob/5253f55516f496129248766d1e4b745daba68887/pkg/epp/framework/plugins/requestcontrol/dataproducer/predictedlatency/README.md)
- [llm-d latency scorer plugin implementation (commit 5253f555)](https://github.com/llm-d/llm-d-inference-scheduler/blob/5253f55516f496129248766d1e4b745daba68887/pkg/epp/framework/plugins/scheduling/scorer/latency/plugin.go)
- [NVIDIA Dynamo KV router reference selector (commit 7708f041)](https://github.com/ai-dynamo/dynamo/blob/7708f041a965e35374af976ab8ad610b9537e3bc/lib/kv-router/src/scheduling/selector/reference.rs)
- [vLLM Production Stack routing logic (commit 4e076e8d)](https://github.com/vllm-project/production-stack/blob/4e076e8de3698a3729b575e3a5ade65ffbb929cf/src/vllm_router/routers/routing_logic.py)
- [AIBrix prefix-cache-aware gateway routing documentation (commit d0500b03)](https://github.com/vllm-project/aibrix/blob/d0500b0399cf35ad0bf95d073faa83c23308f463/docs/source/features/gateway-routing/prefix-cache-aware-routing.rst)

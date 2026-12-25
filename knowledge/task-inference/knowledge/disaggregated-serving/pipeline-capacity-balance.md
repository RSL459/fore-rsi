<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Prevent Pipeline Backlogs Through Joint Stage-Capacity Allocation

Scaling multimodal encoder or prompt-prefill replicas without matching interconnect transfer bandwidth and downstream decode cache capacity builds up unconsumed intermediate state that exhausts memory without raising end-to-end throughput. Sizing worker pools, transport bandwidth, and inter-stage admission buffers jointly across all serving stages keeps throughput stable and bounds tail latency. This principle is supported by queueing-network stability analysis, upstream NVIDIA Dynamo multimodal architecture docs, and published SARA benchmark evaluations.

## Motivation

Consider a three-stage disaggregated multimodal serving pipeline (`E -> P -> X -> D`): dedicated vision/audio encoder workers (`E`) turn media inputs into embedding tensors, prefill workers (`P`) combine embeddings with text prompts to build initial key-value (KV) caches, the network transport layer (`X`) ships those KV caches across servers, and decode workers (`D`) stream output tokens until completion.

When tail time-to-first-token spikes under heavy traffic, an intuitive operational response is to autoscale additional encoder (`E`) or prefill (`P`) GPUs. Yet if KV network transfer (`X`) or downstream decode KV residency (`D`) is already the slowest link in the chain, adding upstream `E` and `P` workers makes the outage worse: upstream GPUs finish faster and pile completed multi-hundred-megabyte embeddings and multi-gigabyte KV caches into pinned holding buffers waiting for a free transfer slot or decode worker. Within seconds, unconsumed intermediate state pins all prefill high-bandwidth memory (HBM), deadlocking or crashing upstream replicas while delivered end-to-end completions per second do not budge.

## Principles and Analysis

Across a serial disaggregated pipeline `E -> P -> X -> D` subjected to sustained arrival rate `lambda` (measured in a single consistent unit of requests per second under the live workload distribution), steady-state queue stability requires:

```text
lambda < min(n_E * mu_E, n_P * mu_P, mu_X, n_D * mu_D)
```

where `n_s` is the active worker count at stage `s` and `mu_s` is the per-worker sustainable request completion rate under that workload's image-count, prompt-length, and output-length distribution. Never compare raw isolated stage metrics (such as encoder images/second versus prefill input tokens/second versus decode output tokens/second) without converting them through the workload's per-request token and lifetime ratios; in particular, `mu_D` depends directly on how long each active generation occupies KV memory across hundreds of decode steps.

To see why uncoordinated scaling backfires, suppose requests arrive at `lambda = 8 req/s` while effective stage capacities `(E, P, X, D)` are `(12, 10, 7, 9) req/s`. Here KV transport (`mu_X = 7 req/s`) is the bottleneck. Doubling `P` capacity from `10` to `20 req/s` leaves end-to-end throughput capped at `7 req/s` while `P` dumps `1 req/s` of excess finished KV state into the `P -> X` holding queue indefinitely. By Little's law, even in a stable stage (`lambda < C_s`), mean in-flight requests equal `lambda * W_s`, and physical buffer memory equals the size-weighted sum over resident payloads, where a small fraction of 64K-token prompts or multi-image requests can dominate total pinned HBM.

## Method

### Design

Allocate stage GPU replicas `(n_E, n_P, n_D)`, interconnect link capacity, and intermediate staging HBM jointly against an end-to-end tail-latency constraint, pairing capacity sizing with backpressure admission so upstream stages never admit work faster than downstream stages can drain. Note that stage completion acts as a data-readiness barrier rather than an atomic all-stage lock, presenting a concrete reservation trade-off: reserving a destination `D` slot before `E` and `P` start guarantees immediate post-prefill handoff at the cost of stranding idle decode KV memory throughout prefill, whereas selecting `D` dynamically when `P` finishes maximizes decode KV utilization at the risk of queuing behind `D` contention if ingress admission is unthrottled.

SARA formalizes joint P/X/D resource planning analytically by modeling prefill pools as `M/G/k` queues, KV network links as `M/G/1` queues, and continuous-batching decode pools via a state-dependent birth-death Markov chain, searching over compute, link bandwidth, and HBM allocations under tail-latency quantile targets (keeping in mind that Poisson arrivals and independent prompt/output lengths are analytical approximations that do not capture correlated multimodal traffic bursts). In production frameworks, NVIDIA Dynamo documents both `E/PD` (disaggregated encoder feeding combined prefill-decode) and full `E/P/D` topologies transferring embeddings via NVIDIA Inference Xfer Library (NIXL), with feature support varying by engine backend.

### Implementation

Joint pipeline capacity planning and backpressure-safe execution proceed as follows:

```text
profile per-request stage service times and intermediate byte sizes on one workload distribution
search candidate (n_E, n_P, n_D), link bandwidth, and staging HBM splits under fleet budget
evaluate stage queue-delay quantiles (or SARA queueing approximations) against TTFT/TPOT SLOs
commit balanced stage cohorts together during deployment and autoscaling steps
throttle ingress admission to the minimum sustainable capacity across all active stages
run stage E and publish refcounted embedding descriptors to shared/NIXL storage
run stage P and pin output KV blocks across the P -> D transport window
select a compatible ready D worker at P completion and transfer KV shards
release intermediate embedding and source KV buffers upon downstream readiness or request abort
```

In a live three-stage multimodal `E/P/D` deployment (for example pairing shared encoder embedding storage with Mooncake RDMA P-to-D KV transport) selecting the decode replica dynamically at prefill completion using fresh KV-headroom metrics while enforcing bounded in-flight handoff semaphores and cross-stage cancellation cleanup prevents orphaned buffers from exhausting `E` or `P` memory.

## Results and Boundaries

- Measured outcomes: Matching stage capacities and gating ingress prevents unusable upstream work from piling up as pinned embeddings or untransferred KV blocks. SARA combines queueing simulation with physical NVIDIA A100 + SGLang experiments: on its physical `LLaMA-3.1-8B` production-trace replay, baseline strategies suffer peak-period maximum goodput drops relative to SARA of `21.5%` (Splitwise), `45.6%` (Colocated), and `57.2%` (empirical static ratios). Read the denominator carefully: those percentages report how much goodput each baseline loses relative to SARA (`(SARA - baseline) / SARA`), not the multiplier by which SARA exceeds each baseline; furthermore, larger model sweeps in the SARA paper (`Qwen2.5-32B` and `GPT-3-175B`) include simulator-driven evaluations rather than uniform single-dtype physical runs.
- Trade-offs and boundaries: Disaggregating into `E`, `P`, and `D` pools adds separate model weight footprints, staging buffers, cold-start coordination, and independent failure domains. Average-rate stability (`lambda < min C_s`) does not prevent transient HBM exhaustion during correlated bursts of high-resolution video/image prompts unless explicit byte-bounded staging watermarks throttle `E` and `P` admission directly.

## References

- [NVIDIA Dynamo multimodal encoder disaggregation guide (`E/PD` and `E/P/D`), commit b2078c31](https://github.com/ai-dynamo/dynamo/blob/b2078c3127bd2ad3a70a6d39beeb06ff2d0a67fd/docs/fern/pages/use-cases/multimodal-serving/encoder-disaggregation.md): NIXL embedding transfer topologies and backend support matrix.
- [SARA: SLO-Aware Resource Allocation for Disaggregated LLM Serving (arXiv:2609.26763v1)](https://arxiv.org/html/2609.26763v1): `M/G/k` + `M/G/1` + birth-death joint P/X/D capacity modeling and A100/SGLang trace-replay evaluations.

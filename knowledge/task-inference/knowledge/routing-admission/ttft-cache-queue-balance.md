<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce First-Token Latency by Balancing Prefix Reuse Against Queueing

Routing every request that shares a popular system prompt or document prefix unconditionally to the single replica holding that cached state creates hotspot queues whose waiting time quickly exceeds the saved prefill computation. Scoring candidate replicas by estimated net time to first token (TTFT) (weighing uncached prefill compute and tier-restore cost against live worker queue backlog) preserves prefix locality at low load while spilling traffic bursts cleanly onto idle GPUs. Published Preble and DualMap evaluations alongside upstream source analysis of NVIDIA Dynamo, AIBrix, vLLM Production Stack, and `llm-d` ground this cache-versus-queue trade-off.

## Motivation

Prefix caching lets an inference engine skip redundant prefill matrix multiplications whenever an arriving prompt shares leading tokens (such as a large tool-use system prompt, shared code repository context, or multi-turn chat history) with blocks already resident in a replica's key-value (KV) cache. Naive "cache-first" or sticky hash routers exploit this by sending 100% of requests matching a prefix key to the single warmest replica in the pool.

As soon as a popular shared prompt receives a burst of concurrent requests, however, every arrival piles onto that one replica while neighboring GPUs sit completely idle. Because a prefix-cache hit only accelerates execution after the request reaches the front of the worker's schedule, queueing ten requests on one cache-warm GPU easily adds hundreds of milliseconds of waiting delay to save tens of milliseconds of prefill compute. Optimizing actual user-experienced TTFT rather than raw cache-hit percentage requires trading prefix reuse off directly against live worker queueing.

## Principles and Analysis

For any candidate replica, user-visible first-token latency decomposes into waiting, state preparation, remaining computation, and transport:

```text
estimated_TTFT = ingress_wait + worker_wait + cache_ready_time + uncached_prefill_time + response_overhead
```

Notice the explicit `cache_ready_time` term: an advertised prefix match sitting in GPU high-bandwidth memory (HBM) is available immediately (`cache_ready_time ≈ 0`), whereas a match indexed in host DRAM or remote tiered storage must be transferred and installed before attention executes, meaning raw matched-token length alone does not determine effective readiness speed.

A concrete arithmetic comparison illustrates why sticky affinity breaks under contention. Suppose a 10,000-token request arrives and Replica A already holds 9,000 tokens in HBM (needing only `30 ms` to prefill the uncached 1,000-token suffix), while Replica B is completely cold (needing `220 ms` to prefill all 10,000 tokens). If Replica A has `300 ms` of queued work ahead of the arrival while Replica B has only `20 ms`, Replica B delivers the first token in `20 + 220 = 240 ms`, beating cache-warm Replica A (`300 + 30 = 330 ms`) by `90 ms`. Once Replica A's queue drains back down to `40 ms`, Replica A delivers `40 + 30 = 70 ms` and wins decisively again.

## Method

Effective prefix-aware routers continuously compare marginal compute saved against marginal queue delay across healthy candidates, while keeping ownership boundaries distinct: backend engines own physical block eviction and iteration scheduling, the gateway router owns candidate scoring and immediate dispatch load accounting, and cluster placement owns replica provisioning. Remember that multi-replica gateways maintaining independent local prefix trees only observe the traffic passing through their own instance unless backed by engine-published KV events.

Research and production systems implement this trade-off along two main designs, calibrated execution-time models and bounded heuristic blends:

- Execution-time and two-choice models: Preble tracks profiled compute time, active load, and cache-eviction penalties to decide between exploiting a warm replica and exploring a colder replica to replicate hot prefixes. DualMap hashes each prefix to two deterministic candidate replicas, defaults to the cache-warm primary, and spills to the secondary replica whenever predicted TTFT approaches the SLO ceiling (splitting hot prefix keys adaptively across broader pools while keeping cold prefixes pinned for high hit rates).
- Production composite scorers: NVIDIA Dynamo's KV router (`reference.rs`) computes block-level prefill and decode cost minus prefix-overlap credit, decaying a replica's overlap credit whenever its queued token backlog exceeds the least-loaded candidate (normalizing excess backlog by incoming prompt length rather than wall-clock milliseconds). AIBrix blends normalized prefix-match and load scores (`5 * prefix + 4 * load_balance` by default) or enforces a load-ceiling threshold before honoring cache affinity; vLLM Production Stack subtracts relative in-flight request count from the matched-token fraction; and `llm-d` composes modular prefix, queue-depth, KV-load, and predicted-latency scorer plugins.

Regardless of the specific scoring formula, implement the routing decision in four steps:

1. Filter healthy, model-compatible replicas and read their latest prefix-index matches alongside reconciled queue and in-flight token load.
2. Distinguish HBM-resident prefix hits from offloaded DRAM/remote tier hits, estimating both `cache_ready_time` and remaining `uncached_prefill_time`.
3. Score net TTFT (or calibrated composite utility) across candidates so excess backlog smoothly overrides prefix affinity before SLO violations occur, spreading hot shared prefixes onto a second warm replica automatically.
4. Record the dispatched request's uncached tokens and expected prefix insertion immediately in the router's local state so the very next arrival within the same millisecond sees both the added queue pressure and the newly warming replica.

## Results and Boundaries

- Measured outcome: Benchmark evaluations in Preble and DualMap together with upstream Dynamo, AIBrix, and `llm-d` router implementations demonstrate that load-penalized prefix scoring captures near-optimal cache savings at low-to-moderate utilization while eliminating single-replica hotspot tail spikes during shared-prefix bursts, spontaneously replicating popular system prompts onto just enough workers to absorb demand.
- Trade-offs and boundaries: Composite ratio heuristics (such as weighted sum of matched-token ratio and request count) express uncalibrated relative preferences that require retuning when prompt lengths span from 256 to 64K tokens, because request-count load hides massive uncached prefill skew. Furthermore, session-ID sticky routing without live KV index confirmation can send follow-up turns back to a heavily loaded replica whose HBM already evicted that session's blocks minutes earlier.

## References

- [Preble: Efficient Distributed Prompt Scheduling for LLM Serving (arXiv:2407.00023v2)](https://arxiv.org/html/2407.00023v2)
- [DualMap: Dual-Candidate Prefix- and Load-Aware Routing for LLM Serving (arXiv:2602.06502v1)](https://arxiv.org/html/2602.06502v1)
- [NVIDIA Dynamo KV router reference selector and overlap-decay logic (commit 7708f041)](https://github.com/ai-dynamo/dynamo/blob/7708f041a965e35374af976ab8ad610b9537e3bc/lib/kv-router/src/scheduling/selector/reference.rs)
- [AIBrix prefix-cache-aware gateway routing documentation (commit d0500b03)](https://github.com/vllm-project/aibrix/blob/d0500b0399cf35ad0bf95d073faa83c23308f463/docs/source/features/gateway-routing/prefix-cache-aware-routing.rst)
- [vLLM Production Stack routing logic (commit 4e076e8d)](https://github.com/vllm-project/production-stack/blob/4e076e8de3698a3729b575e3a5ade65ffbb929cf/src/vllm_router/routers/routing_logic.py)
- [llm-d prefix-cache scorer plugin documentation (commit 5253f555)](https://github.com/llm-d/llm-d-inference-scheduler/blob/5253f55516f496129248766d1e4b745daba68887/pkg/epp/framework/plugins/scheduling/scorer/prefix/README.md)

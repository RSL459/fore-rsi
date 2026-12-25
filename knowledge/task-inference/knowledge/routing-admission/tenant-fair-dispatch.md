<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Avoid Tenant Starvation with Per-Flow Fair Queues and Bounded Dispatch

A single first-in, first-out (FIFO) gateway queue lets one tenant's background batch burst delay interactive users for minutes, whereas strict static priority queues can starve lower tiers indefinitely under sustained load. Per-flow fair queueing backed by token-weighted service accounting, bounded wait-time aging, and immediate disconnect cleanup isolates bursty tenants without leaking in-flight capacity reservations. Published Virtual Token Counter (VTC) and DLPM evaluations alongside upstream `llm-d` and AIBrix source analysis establish the exact fairness guarantees and gateway-versus-engine ownership boundaries.

## Motivation

Multi-tenant inference gateways routinely multiplex interactive chat users, multi-turn coding agents, and bulk document-extraction jobs onto one shared GPU pool. When all arrivals enter a single global FIFO ingress queue, a single tenant submitting 1,000 long prompts at once monopolizes dispatch slots and forces every other tenant's single-turn query to wait behind the entire burst. Switching naively to strict static priority classes fixes high-tier latency only by pushing lower-tier traffic into indefinite starvation whenever premium demand fills the cluster.

Even per-tenant round-robin request dispatch falls short because one tenant's 32K-token summarization consumes orders of magnitude more prefill and decode GPU time than another tenant's 100-token prompt, and disconnected clients whose canceled requests are never reconciled can leave phantom token charges or capacity locks stranded in the gateway forever. Effective multi-tenant dispatch must isolate flows under authenticated identities, meter actual input/output token cost, bound maximum queue wait, and reclaim abandoned state deterministically.

## Principles and Analysis

Sound ingress flow control separates four orthogonal mechanisms that cannot substitute for one another: priority chooses which service tier takes precedence, fairness divides capacity among competing flows within an eligible tier, saturation limits cap total active in-flight work, and request time-to-live (TTL) bounds how long queued work may wait before expiring. For example, `llm-d`'s `globalstrict` policy strictly orders queue heads within each priority band while explicitly providing zero cross-tenant fairness inside that band.

When sharing capacity across tenants or multi-step agent programs, two distinct scoring laws optimize different objectives:

- Least-Attained Service (LAS, implemented as `program-aware` fairness in `llm-d` and closely related to VTC token accounting) prioritizes the active flow that has consumed the smallest cumulative token service so far. Because decode steps are memory-bandwidth-heavy per emitted token, `llm-d` weights output tokens at twice the cost of input tokens (`input + 2 * output`) and exponentially decays historical usage over wall-clock time so previously active tenants are not penalized forever after going idle.
- Session turn-priority (`score = turnNumber + timeWeight * headWaitSeconds` in `llm-d`) instead prioritizes deeper multi-turn conversations that are close to completion and likely hold warm prefix-cache state on backend GPUs. Notice that turn-priority intentionally sacrifices equal tenant share for session completion and cache locality, and because accumulated waiting credit is upper-bounded by `timeWeight * requestTTL`, aging only prevents starvation if `timeWeight * requestTTL` exceeds typical turn-depth gaps.

## Method

Bind per-flow queues strictly to gateway-authenticated tenant or session identities rather than unverified client-supplied headers; otherwise, a single caller can mint random IDs to split one heavy batch across hundreds of apparent flows (a Sybil fairness bypass). Similarly, turn-depth policies require a dedicated session identity per conversation, aggregating unrelated anonymous traffic into one shared default bucket turns its cumulative counter into meaningless noise.

Maintain a clean architectural split across layers: the gateway flow controller owns per-flow waiting queues, saturation holdbacks, TTL expiry, and in-flight dispatch reservations; stateless replica scorers rank healthy backend GPUs without maintaining hidden secondary queues; and backend engines enforce step-by-step GPU batch fairness (see [engine token-fairness counters](../engine-scheduling/token-fairness-counters.md)). Note also that uncoordinated per-replica gateway processes only enforce local fairness across the traffic each frontend sees.

A bounded fair-dispatch cycle executes in five stages:

1. Authenticate the caller's tenant/session flow ID and priority tier, stamp the request's absolute TTL expiry, and append it to that flow's queue under the gateway admission controller.
2. Lazily purge expired or client-canceled queue heads, then filter priority bands eligible under current cluster saturation (for instance, `llm-d`'s `priorityholdback` plugin throttles lower-priority tiers progressively earlier as total cluster utilization approaches capacity so burst headroom remains available for higher tiers).
3. Select the winning flow head among eligible queues: under LAS, decay each flow's historical token ledger to the current timestamp and pick the lowest attained service (breaking ties by head wait time); under turn-priority, pick the highest `turnNumber + timeWeight * headWaitSeconds`.
4. Atomically reserve cluster and endpoint capacity, dequeue the request, record in-flight dispatch state, and route it to the best-scoring backend replica.
5. On terminal stream completion, reconcile actual reported prompt and output token usage into the flow's attained-service ledger and release the in-flight reservation; on client disconnect, timeout, or upstream error, release the gateway reservation immediately while letting the backend engine abort generation and free physical KV blocks.

Existing gateways differ in reconciliation depth: AIBrix's basic VTC plugin (`vtc_basic.go`) charges estimated routing-time token counts upfront without reconciling actual generated output length at completion, while vLLM Production Stack (`routing_logic.py`) forwards integer priority hints to backend vLLM engines without maintaining gateway-side fair queues.

## Results and Boundaries

- Measured outcome: Source analysis of `llm-d` and AIBrix alongside published VTC and DLPM/D2LPM scheduling evaluations confirms that per-flow token-fair queues prevent single-tenant batch floods from blocking interactive tenants and account accurately for asymmetric prompt/generation lengths, unlike request-count round-robin or global FIFO queues.
- Trade-offs and boundaries: Turn-priority boosts multi-turn completion rates and prefix hits at the direct expense of first-turn newcomers; under `llm-d`'s default parameters (`timeWeight = 0.05/s`, `requestTTL = 60s`), maximum aging credit reaches only `0.05 * 60 = 3` turn-equivalents, meaning a turn-1 newcomer can never overtake an active turn-5 session stream before expiring under sustained congestion. Finally, gateway dispatch fairness only controls when requests enter the backend pool, once admitted, long generation streams still require engine-level iteration fairness or chunked prefill limits to avoid monopolizing GPU decode steps.

## References

- [llm-d global-strict fairness policy documentation (commit 5253f555)](https://github.com/llm-d/llm-d-inference-scheduler/blob/5253f55516f496129248766d1e4b745daba68887/pkg/epp/framework/plugins/flowcontrol/fairness/globalstrict/README.md)
- [llm-d program-aware LAS and turn-priority fairness documentation (commit 5253f555)](https://github.com/llm-d/llm-d-inference-scheduler/blob/5253f55516f496129248766d1e4b745daba68887/pkg/epp/framework/plugins/flowcontrol/fairness/program-aware/README.md)
- [llm-d priority-holdback saturation control documentation (commit 5253f555)](https://github.com/llm-d/llm-d-inference-scheduler/blob/5253f55516f496129248766d1e4b745daba68887/pkg/epp/framework/plugins/flowcontrol/usagelimits/priorityholdback/README.md)
- [AIBrix basic Virtual Token Counter gateway plugin (commit d0500b03)](https://github.com/vllm-project/aibrix/blob/d0500b0399cf35ad0bf95d073faa83c23308f463/pkg/plugins/gateway/algorithms/vtc/vtc_basic.go)
- [vLLM Production Stack routing logic (commit 4e076e8d)](https://github.com/vllm-project/production-stack/blob/4e076e8de3698a3729b575e3a5ade65ffbb929cf/src/vllm_router/routers/routing_logic.py)
- [Fairness in Serving Large Language Models (VTC, arXiv:2401.00588v2)](https://arxiv.org/html/2401.00588v2)
- [DLPM / D2LPM multi-tenant LLM fairness bounds (arXiv:2501.14312v1)](https://arxiv.org/html/2501.14312v1)
- [Balance Multi-Tenant Throughput with Token-Weighted Engine Fairness Counters](../engine-scheduling/token-fairness-counters.md)

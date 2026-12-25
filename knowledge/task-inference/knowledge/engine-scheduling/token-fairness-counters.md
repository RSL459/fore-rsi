<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Balance Token Service with Weighted Counters and Locality-Aware Deficits

Round-robin fairness by request count treats a 32K-token long-context generation identically to a 100-token chat turn, allowing heavy multi-thousand-token streams to monopolize GPU compute and memory bandwidth. Tracking weighted input-and-output token service counters alongside bounded deficit credits equalizes actual GPU service across tenants while still permitting short burst runs that exploit prefix-cache locality. This synthesis draws on Virtual Token Counter and Deficit Longest-Prefix Matching theoretical analyses and evaluations plus upstream AIBrix and `llm-d` gateway source inspection.

## Motivation

Suppose two tenants share a multi-tenant inference cluster: Tenant A submits concise 100-token prompts that generate 100-token answers, while Tenant B submits 16,000-token document prompts or reasoning queries that stream 4,000 output tokens each. A classical round-robin or request-rate-fair ingress queue alternates one request from Tenant A with one request from Tenant B, giving Tenant B dozens of times more GPU matrix compute and key-value (KV) cache bandwidth per turn, especially after admission, where Tenant B's active generations continue draining decode slots for thousands of engine iterations.

At the same time, enforcing strict step-by-step alternation across tenants creates a sharp conflict with prefix-cache locality. If Tenant A sends twenty queries sharing a cached 8,000-token system prompt or codebase context, serving several of Tenant A's requests back to back on the replica holding that warm KV prefix avoids expensive prompt recomputation and eviction; breaking every single request apart to enforce rigid instantaneous equality thrashes the prefix cache and hurts everyone's throughput. Fair inference scheduling therefore combines weighted token accounting, as formalized in Virtual Token Counter (VTC), with bounded locality quanta such as Deficit Longest-Prefix Matching (DLPM) and gateway-level Least-Attained Service (LAS) dispatch.

## Principles and Analysis

Virtual Token Counter (VTC) quantifies cumulative service received by client `c` using separate linear weights for prompt prefill (`wp`) and autoregressive output generation (`wq`):

```text
service_delta = wp * input_tokens + wq * output_tokens
```

Because generating an output token reads model weights and historical KV blocks on its own memory-bound decode step whereas prompt tokens batch efficiently together, policies typically assign `wq > wp` (noting that constant linear weights remain a policy cost approximation rather than exact context-dependent GPU milliseconds). Under `wp = 1` and `wq = 2`, a `1,000`-input / `100`-output request costs `1,200` service units, whereas a `100`-input / `1,000`-output generation costs `2,100` units, exposing the heavy decode cost that request-count fairness hides.

VTC always admits the next waiting request from the backlogged client holding the smallest virtual counter, lifting newly active idle clients to the current active floor so an idle tenant cannot hoard historical silence to starve active peers later. Under bounded request lengths, bounded batch sizes, positive net service rate, and zero mid-flight preemption, VTC proves a constant upper bound on the cumulative service difference between continuously backlogged clients, which guarantees fair compute share over time, not a hard tail-latency bound per request.

Deficit Longest-Prefix Matching (DLPM) reconciles fair shares with prefix-cache reuse by maintaining a bounded deficit credit per client: the scheduler prioritizes requests with the longest cached KV prefix match among clients whose deficit credit remains strictly positive. Notably, charging only uncached prompt extension tokens (`input_tokens - cached_prefix_tokens`) plus generated output tokens tracks true executed GPU work, meaning clients who structure prompts for high cache hit rates legitimately receive more logical processed tokens for the same GPU compute share; charging full logical `input_tokens` instead enforces logical-token entitlement parity regardless of cache savings.

## Method

### Design

Separate cumulative compute accounting from bounded locality windows and keep gateway scope distinct from engine scope:

- Inside a single engine, VTC equalizes attained token service across backlogged tenants via incremental runtime charging and idle counter lifting, while DLPM grants short prefix-cache runs bounded by each client's `quantum` parameter (larger quanta raise prefix-cache hit rates at the cost of wider short-term service bursts). Across multi-replica clusters, Distributed DLPM (D2LPM) coordinates per-worker client deficits with cache-affinity routing so local replica fairness composes with cluster-wide prefix locality.
- Across system layers, the gateway router owns authenticated tenant identity, ingress queue fairness, and cache/load-aware replica selection, while the inference engine owns actual executed prompt/decode token counts; cluster autoscaling provisions replica counts without maintaining a duplicate fairness ledger. Remember that per-gateway-instance counters enforce fairness strictly across traffic traversing that gateway shard rather than a global engine-level service guarantee unless state or post-completion usage reconciles back.

### Implementation

Inside an engine admission loop, exact VTC tracking executes three rules:

1. Counter lifting on reactivation: when an idle client enqueues its first waiting request, raise its virtual counter to `max(c.counter, min_{u in waiting} u.counter)`, or, if the waiting queue was completely empty, lift to at least the counter of the most recent client dequeued from waiting (excluding running-only clients with zero waiting requests from the floor comparison).
2. Minimum-counter admission: whenever batch token and KV headroom permits admission, pop the head request of the waiting client with the lowest virtual counter.
3. Incremental runtime charging: add `wp * executed_prompt_tokens` as prefill chunks run and add `wq` on every generated output token, retaining the client's final counter value across brief idle gaps so rapid stop-and-go bursts cannot game the floor lift.

For DLPM admission, scan queued requests from clients with `deficit > 0` and admit the candidate maximizing cached KV prefix length on the worker, deducting `wp * uncached_input_tokens` at prefill and `wq` per generated output token; only when every queued client has `deficit <= 0` do active non-positive clients receive `+quantum` credits.

In production open-source gateways, verify the exact accounting contract in code rather than assuming textbook VTC: AIBrix's `vtc-basic` gateway plugin (`pkg/plugins/gateway/algorithms/vtc/vtc_basic.go`) charges estimated prompt and predicted output tokens at routing time to score target pods alongside load without reconciling actual post-generation completion token counts in that plugin file, whereas `llm-d`'s program-aware fairness plugin (`pkg/epp/framework/plugins/flowcontrol/fairness/program-aware/`) applies time-decayed LAS and turn-based priority over gateway dispatch queues before requests enter downstream engines.

## Results and Boundaries

- Measured and structural outcomes: Weighted `(wp, wq)` token counters prevent long-output streaming tenants from monopolizing decode capacity under equal request arrival rates, while DLPM/D2LPM deficit quanta preserve prefix-cache hit locality without allowing unbounded cache-hot starvation.
- Trade-offs and boundaries: Admission-only token fairness cannot instantaneously reclaim GPU slots already occupied by an admitted 16K-token decode stream without mid-flight preemption or cadence throttling, so ingress dispatch fairness and per-tick engine execution fairness remain distinct mechanisms. Overly large DLPM quanta degrade short-term responsiveness for cold-prefix tenants, and uncalibrated output-length estimates in routing-time VTC (such as `vtc-basic` without completion reconciliation) can over- or under-charge clients whose actual generation lengths diverge from predictions.

## References

- [Fairness in Serving Large Language Models: Virtual Token Counter (VTC) (arXiv:2401.00588v2)](https://arxiv.org/html/2401.00588v2): counter-lifting invariant, weighted input/output charging, and bounded service-difference proof.
- [Locality-Aware Fair Scheduling for LLM Serving: DLPM and D2LPM (arXiv:2501.14312v1)](https://arxiv.org/html/2501.14312v1): deficit-bounded longest-prefix matching and cache-hit vs service-bound trade-offs.
- [AIBrix VTC gateway routing plugin (`vtc_basic.go`), commit d0500b03](https://github.com/vllm-project/aibrix/blob/d0500b0399cf35ad0bf95d073faa83c23308f463/pkg/plugins/gateway/algorithms/vtc/vtc_basic.go): routing-time estimated token accounting and pod load scoring.
- [llm-d inference scheduler program-aware fairness guide, commit 5253f555](https://github.com/llm-d/llm-d-inference-scheduler/blob/5253f55516f496129248766d1e4b745daba68887/pkg/epp/framework/plugins/flowcontrol/fairness/program-aware/README.md): gateway-queue decayed Least-Attained Service (LAS) and turn-priority scope.

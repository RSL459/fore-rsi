<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Size Replicas Through Uncached-Token and KV Pressure

Autoscaling signals based on request counts or coarse GPU SM utilization blind controllers to prompt-length shifts, prefix-cache reuse, and single-rank key-value (KV) memory exhaustion hidden behind comfortable cluster averages. Driving scale-up from per-engine uncached prefill backlog and worst-rank KV residency pressure (paired with post-redistribution feasibility checks before scale-down) aligns replica counts with actual compute and memory bottlenecks. Upstream `llm-d` token-aware KEDA source analysis and Token-service-share Rebalancing Engine (TRE) multi-model evaluations ground these token- and KV-level signals.

## Motivation

Consider an inference deployment steady at `20 requests/s` where user traffic suddenly shifts from 256-token chat questions to 32,768-token repository-analysis prompts. A request-count autoscaler sees ten queued requests before and ten queued requests after, holding replica count flat while prefill queues explode over 100x and time to first token (TTFT) collapses. Conversely, if 90% of those 32K prompts share an already-cached system prefix, raw prompt-token sums overestimate prefill compute by 10x while still consuming real KV cache blocks during decode.

Pool-wide averages create an equally severe blind spot under skewed routing or data-parallel (DP) execution. If one replica or DP rank hits `0.95` KV block utilization (halting new admissions or triggering decode preemption) while an idle sibling sits at `0.15`, the pool average reports a healthy-looking `0.55` and suppresses scale-up completely. Accurate scaling must separate uncached prefill compute from resident decode KV footprint and evaluate hotspots per engine before averaging.

## Principles and Analysis

Express workload pressure in explicit physical units rather than raw request counts:

- Prefill compute backlog: divide queued uncached prompt tokens (`queued_input_tokens - matched_prefix_tokens`) by the replica's calibrated prefill throughput (`tokens/s`) to obtain estimated prefill drain seconds, or normalize against target per-step batched-token capacity. Shared prefix hits skip prefill FLOPs yet still lock resident KV capacity.
- Decode memory pressure: divide scheduled-plus-queued context tokens (active prompt tokens plus generated tokens so far, optionally plus expected remaining output) by the engine's total physical KV token capacity. Notice that memory pressure is an HBM capacity bound rather than a direct TTFT timer, and using FP8 model weights accelerates matrix compute without shrinking BF16 KV residency.

When rebalancing a shared GPU pool across heterogeneous models with different sizes and service-level objectives (SLOs), raw `tokens/s` rates cannot be compared directly across a 7B and a 70B model. TRE introduces a normalized Token Service Share (`TSS`) metric over a common measurement window:

```text
TSS_raw = (w_p * r_prefill + r_decode) / (active + w_q * waiting)
service_ratio = TSS_smoothed / θ
```

Here `r_prefill` and `r_decode` are realized prefill and decode `tokens/s`, `active` and `waiting` are concurrent running and queued request counts, and `w_p`, `w_q` are dimensionless phase weights. Both `TSS_raw` and the model/SLO-calibrated healthy boundary `θ` carry units of weighted `tokens/s` per weighted outstanding request, making `TSS_smoothed / θ` a dimensionless health index where values `< 1.0` signal an actionable capacity deficit comparable across models.

## Method

Preserve per-engine (and per-DP-rank) maxima rather than collapsing telemetry prematurely into a single pool mean: trigger expansion as soon as hot engines breach scale-up thresholds, and permit contraction only when all engines sit below scale-down thresholds and surviving replicas can absorb the retired engine's active plus queued KV load without immediately crossing the scale-up threshold again. Remember that adding replicas relieves a single-rank hotspot only if the gateway router steers subsequent arrivals away from the saturated rank.

Account accurately for modern cache layouts: full dense attention, compressed multi-head latent attention (MLA), sliding-window layers, hybrid attention/recurrent cache groups, and prefill/decode context parallelism (`PCP/DCP > 1`) partition physical KV slots differently, single-pool uniform token-capacity formulas must be adapted per cache group so the tightest pool governs pressure. Keep ownership boundaries clean: the gateway maintains its immediate in-flight token ledger, engines publish authoritative scheduled batch and KV pool telemetry, and the autoscaler computes side-effect-free replica targets.

A per-engine token- and KV-pressure scaling loop executes in four steps:

1. Scrape each engine's uncached queued prefill tokens, scheduled-plus-queued decode context tokens, and usable KV token capacity alongside metric timestamps and cache-group scope.
2. Normalize prefill pressure by calibrated prefill `tokens/s` (or batched-token budget), normalize decode pressure by usable KV token capacity, and take their maximum (or calibrated composite) on colocated prefill-plus-decode instances.
3. Recommend adding replica groups when worst-engine pressure exceeds the expansion threshold; recommend removing a group only when every engine sits below the contraction threshold and `total_pressure * N / (N - 1)` remains safely below the expansion threshold.
4. Clamp recommendations to controller min/max bounds and cooldown windows, holding current replica counts unchanged whenever observations are stale, incomplete, or come from non-KV pools such as standalone vision encoders.

In upstream `llm-d`, the in-flight load data producer (`inflightload/producer.go`) discounts matched prefix tokens from prefill pressure, drops a request's prefill contribution once token streaming begins, clears remaining request load on stream completion or TTL expiry, and purges stale series when endpoints are deleted. Its disaggregated KEDA configurations (`prefill-scaledobject.yaml`, `decode-scaledobject.yaml`) drive prefill replicas from summed uncached prefill backlog divided by measured prefill throughput and drive decode replicas from summed decode KV utilization fractions, while TRE calibrates dimensionless `TSS / θ` deficits to reallocate GPUs across colocated multi-model pools.

## Results and Boundaries

- Measured outcome: Upstream `llm-d` disaggregated KEDA evaluations and TRE's multi-model rebalancing experiments confirm that uncached-prefill and KV-capacity signals immediately detect prompt-length explosions at constant QPS and surface rank-local KV exhaustion that request-count and average-SM-utilization scalers miss completely.
- Trade-offs and boundaries: Estimating future decode KV demand from static `max_tokens` budgets over-provisions memory when sequences emit end-of-sequence (EOS) early, while ignoring output growth risks mid-generation preemption on long-tail reasoning outputs. Detailed router-side token ledgers also degrade if lost completion callbacks leak phantom load (requiring TTL bounds), and scaling out replicas cannot rescue a hot rank if sticky session affinity keeps pinning traffic to that single worker.

## References

- [llm-d in-flight token and KV load producer implementation (commit 5253f555)](https://github.com/llm-d/llm-d-inference-scheduler/blob/5253f55516f496129248766d1e4b745daba68887/pkg/epp/framework/plugins/requestcontrol/dataproducer/inflightload/producer.go)
- [llm-d token-aware KEDA disaggregated prefill ScaledObject (commit 277b34d0)](https://github.com/llm-d/llm-d/blob/277b34d062ff954435cf8b1b05efbd75090cf788/guides/workload-autoscaling/keda-epp-token-aware/pd-disaggregation/base/prefill-scaledobject.yaml)
- [llm-d token-aware KEDA disaggregated decode ScaledObject (commit 277b34d0)](https://github.com/llm-d/llm-d/blob/277b34d062ff954435cf8b1b05efbd75090cf788/guides/workload-autoscaling/keda-epp-token-aware/pd-disaggregation/base/decode-scaledobject.yaml)
- [Token-service-share Rebalancing Engine (TRE) multi-model scaling paper (arXiv:2609.29160v1)](https://arxiv.org/html/2609.29160v1)
- [TRE public benchmark and controller artifact repository](https://github.com/zxzx9898/Token-service-share_Rebalancing_Engine)

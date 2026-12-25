<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Meet Adapter Deadlines Through Rank- and Slack-Aware Scheduling

Multi-tenant low-rank adaptation (LoRA) clusters serve dozens of customer adapters whose internal ranks vary by an order of magnitude alongside distinct first-token and per-token latency targets, allowing bursts of heavy high-rank adapters to starve lightweight co-tenants. Combining rank-aware cluster placement (LoRAServe) with deadline-slack worker scheduling and parallel base-plus-adapter decode execution (HALO) protects per-tenant service targets without sacrificing shared-backbone batching. This entry synthesizes published benchmark evaluations from LoRAServe and HALO together with SGLang multi-LoRA runtime documentation.

## Motivation

Consider a shared multi-tenant cluster hosting a 8B or 34B base language model with dozens of customer-specific LoRA adapters multiplexed onto the same GPUs. One customer attaches a lightweight rank-8 adapter for an interactive chat widget that demands sub-second time to first token (TTFT) and smooth inter-token latency (ITL, also called time between tokens or TBT), while another customer runs bulk document extraction through a heavy rank-128 adapter under a relaxed 10-second service-level objective (SLO).

Standard multi-LoRA routers and batch schedulers treat all adapter requests as interchangeable items in a first-in-first-out queue and balance load purely by request or token count. That uniform treatment hits two immediate walls. At the cluster level, co-locating rank-8 and rank-128 requests inside the same ragged multi-LoRA batch inflates adapter memory footprint and kernel latency for everyone, in LoRAServe's baseline measurements, simply co-serving a rank-8 tenant alongside rank-128 traffic degrades the rank-8 tenant's 95th-percentile (P95) TTFT by 84%. At the single-worker level, strict step-by-step decode executes requests with ample latency margin right alongside urgent requests about to miss their deadline, while running base-model projections and LoRA low-rank projections strictly one after the other even during small-batch decode steps that leave GPU streaming multiprocessors (SMs) underutilized.

## Principles and Analysis

Meeting heterogeneous multi-adapter SLOs decomposes cleanly into cluster-wide capacity placement and node-local deadline scheduling:

1. Rank-normalized cluster placement and fractional routing (LoRAServe): an adapter's true GPU footprint scales with its rank `r` rather than raw token arrival rate alone. LoRAServe profiles each rank tier's sustainable token throughput capacity under the target SLO offline, divides each active adapter's recent token arrival demand by its rank-specific capacity to obtain a normalized load fraction, and packs normalized adapter budgets across cluster replicas. Grouping adapters of comparable rank onto the same server avoids ragged rank-padding penalties in batched LoRA kernels, fractional routing weights summing to 1.0 split high-demand adapters across multiple servers cleanly, and warm-state stickiness minimizes cross-node weight migrations when traffic shifts.
2. Token-slack deferral and concurrent base-plus-LoRA decode (HALO): within each worker, every active request has a concrete wall-clock slack relative to its next required token delivery, measured against its TTFT deadline prior to token 1 and against its TBT cadence for subsequent tokens. Whenever fast recent iterations have already placed unconsumed tokens into an outgoing delivery buffer, that request accumulates positive token slack and can safely skip an oversubscribed decode step so urgent requests run faster. Independently, because the dense base projection `X W^T` and the low-rank branch `s * (X A^T) B^T` read the exact same layer input `X`, partitioning GPU SMs across concurrent CUDA streams lets base and LoRA decode kernels overlap in hardware before summing their outputs, shortening per-step decode compute (whereas output-queue pacing governs visible delivery smoothness).

## Method

Cluster-level adapter placement and worker-level iteration scheduling operate at separate timescales while running unmodified base checkpoints, tokenizers, and trained LoRA weights.

### Design

At the cluster router, periodic demand estimation updates rank-normalized server assignments and fractional routing tables, fetching remote adapter weights over InfiniBand / GPUDirect RDMA when placement expands onto a new replica. At each GPU worker, the iteration scheduler computes per-request deadline slack before forming the prefill/decode batch, prioritizing low-slack requests within token budgets and deferring positive-slack decode sequences whose buffered output queue can continue feeding the client on schedule. During decode layers, HALO launches the dense base operator and batched LoRA operator concurrently using offline-profiled asymmetric SM partitions rather than a naive 50/50 split; prefill layers remain sequential because dense base GEMMs already saturate SMs at high token counts.

### Implementation

Composing cluster placement with worker-local slack scheduling follows this two-level control flow:

```text
// Cluster control loop (LoRAServe placement & routing)
for adapter in active_adapters:
    demand = estimate_recent_token_rate(adapter)
    norm_budget[adapter] = demand / profiled_slo_capacity(adapter.rank, adapter.slo)
assignments, routing_fractions = pack_similar_ranks_with_minimal_migration(norm_budget, servers)
dispatch incoming requests according to routing_fractions

// Worker step loop (HALO slack scheduling & decode overlap)
for request in resident_requests:
    slack[request] = next_token_deadline(request) - now + buffered_tokens(request) * target_tbt(request)
urgent_batch = select_prefill_and_decode_by_slack(resident_requests, slack, step_token_budget)

for layer in model.layers:
    if is_decode_step(urgent_batch):
        y_base = launch_on_stream_a(base_linear, x, sm_quota=profiled_base_sms)
        y_lora = launch_on_stream_b(batched_lora, x, sm_quota=profiled_lora_sms)
        y = synchronize_and_sum(y_base, y_lora)
    else:
        y = sequential_base_then_lora(x)
enqueue_generated_tokens_and_pace_ordered_delivery(urgent_batch)
```

Note that LoRAServe and HALO are complementary designs from two independent research systems rather than a single merged open-source scheduler, and neither cited preprint links a public code repository. Practical deployment remains subject to the underlying engine's physical residency and batching constraints (documented for example in SGLang's LoRA runtime): an urgent deadline cannot execute an adapter whose weights have not finished transferring into GPU memory, and hardware SM partitioning requires explicit driver or CUDA stream-multiprocessor affinity support.

## Results and Boundaries

- Measured outcome: On four-server NVIDIA A100 testbeds serving Llama-family models with mixed adapter ranks from 8 to 128 (frequently under a 10 s P95 TTFT constraint), LoRAServe reports up to 2x higher SLO-compliant throughput than S-LoRA and 20% gains over Toppings, eliminating the 84% P95 TTFT inflation seen when rank-8 adapters share unisolated batches with rank-128 traffic. Evaluating HALO on single A100 80GB GPUs (Llama3-8B, Qwen2.5-7B) and 4x A100 nodes (32B/34B models), hardware base-plus-LoRA SM parallelism speeds up decode steps by 8.3% on average (and up to 14.7%, with no prefill gain), while the full HALO multi-SLO scheduler plus output buffer raises SLO-goodput by 19.5%–29.5% over QoServe, VTC-R, VTC-T, and S-LoRA.
- Trade-offs and boundaries: Base-plus-LoRA concurrent SM partitioning helps only during decode steps where neither branch saturates all SMs alone; forcing SM splits during compute-dense prefill slows down the base GEMM. Strict rank-tier grouping can underutilize server capacity when traffic within one rank tier is sparse, and aggressive slack prioritization for tight-SLO interactive tenants consumes headroom that relaxed batch tenants would otherwise use, requiring admission caps when aggregate demand exceeds physical cluster capacity.

## References

- [LoRAServe, arXiv:2511.22880v1](https://arxiv.org/html/2511.22880v1): rank-specific SLO capacity profiling, rank-grouped server packing, RDMA adapter fetching, and 84% mixed-rank TTFT interference measurements (code and traces noted for post-acceptance release; not linked in v1).
- [HALO, arXiv:2610.04956v1](https://arxiv.org/html/2610.04956v1) (submitted 2026-10-04): token-slack scheduling, buffered output pacing, and profiled SM-partitioned base-plus-LoRA decode overlap on A100 80GB clusters (no public repository linked in v1).
- [SGLang LoRA serving documentation](https://docs.sglang.io/advanced_features/lora.html): production multi-adapter batching, memory pool configuration, and runtime constraints (referenced against `main` at `e9400c5`).

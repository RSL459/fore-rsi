<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Adapter Thrashing Through Residency-Aware Request Dispatch

When a multi-tenant server hosts more active low-rank adaptation (LoRA) checkpoints than can fit simultaneously in GPU memory slots, admitting requests in arrival order triggers continuous host-to-device weight swapping that stalls urgent interactive traffic. Gating request admission against the currently GPU-resident adapter set and prioritizing latency-sensitive tiers (as in CLIMB) eliminates background cache churn while maintaining full request throughput. This entry is backed by published ICML 2026 evaluations and open artifact code from CLIMB alongside source analysis of SGLang's LoRA memory pool.

## Motivation

Suppose a single GPU serves a shared base language model alongside dozens of tenant-specific LoRA adapters, where remaining GPU high-bandwidth memory (HBM) after allocating model weights and key-value (KV) cache pages holds only 4 concurrent adapter slots. At peak hours, 8 or more distinct adapters receive steady requests, mixing high-priority interactive requests (VIP traffic) with best-effort background batch jobs.

Modern inference engines such as vLLM, SGLang, and TensorRT-LLM support dynamic host-to-GPU adapter loading with least-recently-used (LRU) slot eviction, so functionally every request eventually runs. Performance, however, hits a cliff as soon as demanded adapters exceed physical residency slots. Under naive first-in-first-out (FIFO) admission, every arriving background request for a non-resident adapter enters the engine immediately, evicts a warm VIP adapter from HBM, and stalls batch execution behind PCIe host-to-device weight copies. Moments later, the next VIP request arrives to a cold miss and pays another PCIe load penalty, causing 99th-percentile (P99) time to first token (TTFT) to balloon from milliseconds to tens of seconds. Coordinating ingress admission with GPU adapter residency breaks this thrashing loop by holding cold background arrivals outside the engine whenever active VIP adapters already fill the available GPU slots.

## Principles and Analysis

With `S` GPU adapter residency slots and `D > S` concurrently demanded adapters (for instance `S = 4` slots facing `D = 8` active adapters), eager FIFO handoff forces up to one eviction-and-load cycle per request transition. Holding requests for non-resident background adapters in an outer ingress queue eliminates cache-eviction interference against warm interactive adapters, shifting wait time entirely onto delay-tolerant background queues (whose outer queueing time must still be counted in background end-to-end latency).

Adapter memory pressure is governed strongly by rank `r` and adapted module coverage rather than adapter count alone. For a single linear projection of input width `h` and output width `o` stored at `b` bytes per parameter, the `A` and `B` low-rank matrices occupy:

```text
Bytes_layer = b * r * (h + o)
```

A rank-128 adapter consumes 16x as much HBM per adapted layer as a rank-8 adapter, and in engines that pre-allocate uniform slot pools padded to `max_lora_rank`, a single high-rank ceiling shrinks total slot count `S` across all adapters or directly steals HBM pages from the shared KV cache pool (even when the base model itself is quantized to FP8 or INT4 while adapters remain in BF16/FP16).

## Method

Residency-aware dispatch decouples outer request admission policy from inner engine slot management so background work never evicts actively demanded high-priority adapters.

### Design

CLIMB's `gate_rr` ingress controller tracks two lightweight counters per adapter (outer queued requests and inner in-flight engine requests) together with a logical active set sized to the engine's GPU residency capacity `S`. On each scheduling event, adapters with zero queued and zero in-flight requests drop out of the active set. Next, the controller counts `w_vip`, the number of distinct VIP adapters that currently have either queued or in-flight work (counting distinct demanded VIP adapters rather than raw request volume or stale idle resident slots).

Whenever `w_vip` reaches residency capacity `S`, the background gate closes: idle background adapters leave the active set, new background activations pause without aborting already in-flight background requests, and VIP adapters rotate into free active slots via round-robin fairness. Only when `w_vip < S` does the controller admit background adapters into spare slots. Inside the inference engine, the native device memory pool remains authoritative over physical buffers: for instance, SGLang's `LoRAMemoryPool` protects pinned and current-batch adapters from eviction, copies incoming weights into a free slot, zeroes buffers for unadapted modules, synchronizes adapter UID tables across tensor-parallel ranks, and waits for active kernels to complete before recycling any slot.

### Implementation

The outer `gate_rr` admission loop coordinates with the engine as follows:

```text
prune active_set entries that have zero queued and zero in-flight requests
w_vip = count_distinct_adapters(vip_adapters, where=(queued > 0 or in_flight > 0))
background_open = (w_vip < residency_capacity)

activate waiting vip_adapters in round-robin order while len(active_set) < residency_capacity
if background_open:
    activate waiting background_adapters while len(active_set) < residency_capacity
else:
    prune idle background_adapters from active_set

eligible_requests = [
    req for req in ingress_queue
    if req.adapter in active_set and (req.is_vip or background_open)
]
if eligible_requests:
    chosen = oldest(eligible_requests)
    in_flight[chosen.adapter] += 1
    dispatch_to_engine(chosen)

on engine_request_complete(req):
    in_flight[req.adapter] -= 1
    re_evaluate_gate()
```

Note that `policies/gate_rr.py` in CLIMB's public artifact implements the admission state machine cleanly above the engine while delegating actual weight transfers and slot indexing to the serving backend. CLIMB's benchmark harness uses synthetic rank-128 adapter tensors to reproduce HBM slot pressure and PCIe swap cost deterministically; production deployments supply standard PEFT-compatible trained LoRA weights for the target base checkpoint.

## Results and Boundaries

- Measured outcome: Under heavy single-GPU multi-LoRA load where active adapters exceed remaining GPU residency slots (evaluated with synthetic rank-128 adapters in CLIMB's ICML 2026 benchmark), residency-gated round-robin dispatch cuts VIP P99 TTFT by nearly 3x, from 38.7 s down to 13.1 s, while keeping aggregate system throughput steady at 10.66 requests/s and maintaining inner VIP engine execution time near 0.13 s (the publication summary omits exact GPU SKU and base model identifiers).
- Trade-offs and boundaries: Protecting VIP residency comes directly out of background queue waiting time, and holding background work back during adapter transitions can momentarily leave batch slots underfilled. Enlarging the GPU LoRA pool reduces swap frequency only up to the point where shrinking KV cache capacity triggers sequence preemption instead. Engine-level optimizations remain complementary and carry their own constraints: SGLang's asynchronous weight-load overlap hides PCIe transfer latency behind compute but restricts multi-adapter prefill batching, static adapter pinning sacrifices dynamic slot flexibility, and speculative prefetching wastes PCIe bandwidth if predicted adapters go unused.

## References

- [CLIMB, ICML 2026 (`pmlr-v306/zhang26dg`)](https://proceedings.mlr.press/v306/zhang26dg.html) and [CLIMB artifact repository at `a96f7f3`](https://github.com/maxsignalll/CLIMB_artifact/tree/a96f7f3cb65b9bb86dec3d0a1f0c511705f05360): residency-gated dispatch formulation, `policies/gate_rr.py` controller implementation, and VIP P99 TTFT evaluations.
- [SGLang `LoRAMemoryPool` at `e9400c5`](https://github.com/sgl-project/sglang/blob/e9400c5a8f3a0d0312a37aecef694f5edfd69341/python/sglang/srt/lora/mem_pool.py) and [SGLang LoRA runtime guide](https://docs.sglang.io/advanced_features/lora.html): physical slot allocation, eviction exclusion, and tensor-parallel UID synchronization.
- [vLLM LoRA documentation](https://docs.vllm.ai/en/latest/features/lora/) and [TensorRT-LLM LoRA documentation](https://nvidia.github.io/TensorRT-LLM/advanced/lora.html) (referenced at `31c1a3f`): host-to-GPU adapter caching and slot configuration in sibling engines.

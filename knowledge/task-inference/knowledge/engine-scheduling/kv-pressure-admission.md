<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Avoid KV Thrashing Through Memory-Aware Batch Selection

Admitting new requests whenever enough key-value cache blocks exist for their initial prompts frequently triggers cascading mid-generation evictions and recomputation thrashing as concurrent outputs grow. Reserving future key-value headroom from output-length estimates and watermark envelopes keeps the active batch feasible through completion without wasting capacity on worst-case maximum-token reservations. This design is supported by upstream vLLM V1 scheduler source analysis and published SOLA and SCORPIO scheduling evaluations.

## Motivation

Consider a GPU whose paged key-value (KV) cache holds 131,072 tokens of state. Sixteen incoming requests each carry a 7,000-token prompt (`112,000` prompt tokens total), so an eager scheduler that checks only immediate prompt fit admits all sixteen at once. Over the next thousand decode iterations, every running request appends one new KV entry per step; within 1,200 generated tokens, total KV demand crosses 131,072 tokens and exhausts physical memory.

Once free KV blocks hit zero, the engine cannot advance all running requests and must preempt victims, discarding their dynamically generated KV blocks (or stalling on host PCIe swaps), returning them to the waiting queue, and burning full prefill compute all over again later to rebuild their lost state. Under sustained traffic, naive current-footprint admission falls into a thrashing loop where GPUs spend a large share of cycles evicting and recomputing partial generations rather than emitting new output tokens. Conversely, statically reserving every request's configured `max_tokens` ceiling (such as 8,192 or 32,768 tokens) leaves most of the KV pool idle because typical replies finish far earlier.

## Principles and Analysis

To see how quickly post-admission growth invalidates an initial fit check, suppose two concurrent requests enter with `8K`-token prompts and predicted `1K`-token outputs (`18K` peak tokens expected), fitting comfortably in a `24K`-token remaining budget; if both instead generate `8K` output tokens, their combined KV footprint nearly doubles to `32K` tokens mid-flight. For standard dense or grouped-query attention across `layers` transformer blocks, logical KV footprint grows linearly with resident sequence length:

```text
KV_bytes ≈ resident_tokens * 2 * layers * KV_heads * head_dim * element_bytes
```

Real per-GPU block usage modifies this baseline through tensor parallelism (TP) head sharding, compressed architectures such as multi-head latent attention (MLA), hybrid sliding-window or recurrent state groups, page-size rounding, and shared prefix caching. Notice an essential asymmetry between prompts and outputs: shared system prefixes can alias onto the same read-only physical KV blocks across many requests, whereas newly generated output tokens diverge uniquely per sequence and always demand fresh blocks.

Schedulers bridge the gap between zero-headroom admission and worst-case `max_tokens` reservation by bounding projected peak batch occupancy across time. SOLA projects the active batch's future peak KV curve before admitting waiting prompts (allowing its simplified core scheduler to avoid runtime swapping and preemption under accurate predictions) while SCORPIO couples output-length estimation directly with heterogeneous latency-SLO admission checks. Whenever output-length predictors systematically underestimate long-tail generations, however, a physical preemption fallback remains essential for deadlock safety.

## Method

### Design

Gate new request admission on both current free KV blocks and projected future growth over the overlapping lifetimes of already-running sequences, holding new prompts in the waiting queue whenever admitting them would push projected peak usage past safe watermark headroom. When unpredicted long outputs still exhaust physical blocks, fall back cleanly to the engine's deterministic preemption lifecycle. Victim selection involves an explicit cost trade-off: evicting a long-running generation frees a large contiguous pool of KV blocks in one shot but throws away thousands of tokens of expensive decode work, whereas evicting multiple young requests loses less accumulated compute per victim while disturbing more client deadlines.

Ownership boundaries must stay clean across layers: only the engine core tracks exact physical block reference counts, prefix-cache hits, and deferred asynchronous frees; gateway routers can steer new arrivals away from high-KV-utilization replicas; and cluster autoscalers add replica capacity on minute-scale horizons.

### Implementation

Memory-aware admission and safe preemption recovery follow five engine steps:

1. For each candidate waiting request, compute net new per-rank KV blocks required now (subtracting already-cached prefix blocks) plus projected output-growth blocks over its expected decode horizon.
2. Admit the candidate into the running set only if aggregate projected peak blocks stay within the instance's watermark memory envelope and step token budgets.
3. During active iteration scheduling in vLLM V1 (`vllm/v1/core/sched/scheduler.py`), invoke `allocate_slots` for each running sequence's newly generated tokens; if block allocation fails, invoke `_preempt_request` on a victim whose blocks are physically reclaimable, selecting the numerically largest `(priority, arrival_time)` tuple (lowest priority, latest arrival) under priority scheduling, or popping from the tail of the running list under default first-come-first-served scheduling.
4. On preemption, release the victim's unique KV blocks and multimodal encoder cache entries, reset its computed-token counter, discard unverified speculative draft tokens, push the request back to the waiting queue, and credit back any step token budget already tentatively assigned to that victim in the current tick.
5. When KV headroom recovers, re-admit the preempted request by reusing any surviving shared prefix-cache blocks and recomputing only the uncached suffix (prompt plus previously emitted output tokens), respecting in-flight asynchronous execution fences and deferred block-free queues before reusing physical memory slots.

## Results and Boundaries

- Measured and structural outcomes: Peak-memory-aware batch admission prevents repeated preemption-and-recompute cycles under bursty load, preserving high effective token throughput without locking capacity to worst-case `max_tokens` limits. Note that vLLM V1 defaults to fast recomputation preemption rather than host-CPU PCIe block swapping, and automatic prefix caching salvages surviving prefix blocks so resetting `num_computed_tokens` does not always force full-history recomputation from token zero.
- Trade-offs and boundaries: Overly conservative length watermarks underfill the KV cache and leave throughput on the table, whereas optimistic length predictors admit excess concurrency until long-tail reasoning or code-generation outputs collide mid-generation and trigger fallback `_preempt_request` evictions. Operators should monitor live engine preemption counters alongside KV cache utilization to calibrate watermark margins against actual workload output-length variance.

## References

- [vLLM V1 core scheduler (`vllm/v1/core/sched/scheduler.py`), commit 6849ca69](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/v1/core/sched/scheduler.py): `allocate_slots`, `_preempt_request`, priority vs tail victim selection, and deferred-free lifecycles.
- [vLLM configuration and optimization guide](https://docs.vllm.ai/en/latest/configuration/optimization/): recomputation preemption telemetry and memory headroom tuning.
- [SOLA, MLSys 2025, Section 5.1](https://proceedings.mlsys.org/paper_files/paper/2025/file/bc82dbfbfa43232be85b8d9838f49c3e-Paper-Conference.pdf): projected peak-memory feasibility checks at batch admission.
- [SCORPIO (arXiv:2505.23022v2)](https://arxiv.org/html/2505.23022v2): output-length-predicted admission control under heterogeneous TTFT and TPOT objectives.

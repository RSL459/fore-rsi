<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce KV Transfer Overhead Through Coalesced Layouts and Pre-Registered Connectors

Disaggregated prefill-decode serving and tiered key-value (KV) cache pools frequently bottleneck on per-page descriptor construction, on-demand memory pinning, and tensor layout transposes long before saturating RDMA or NVLink wire bandwidth. Coalescing contiguous or cross-layer physical block layouts, pre-registering stable memory pools once at startup, and enforcing completion-ordered buffer lifetimes across Mooncake, LMCache, Dynamo, and vLLM connectors eliminate small-transfer CPU and copy overhead. Upstream connector source analysis and analytical transfer modeling define both the latency savings and exact layout compatibility constraints.

## Motivation

In prefill-decode (P/D) disaggregation or remote KV caching, engineers often estimate transfer time simply by dividing KV byte volume by a 100–400 Gbps RDMA NIC or NVLink rating. In real paged-attention engines, however, a single request's KV cache is fragmented across dozens of transformer layers and hundreds of non-contiguous 16-token virtual blocks. Naively issuing one RDMA work request per `(layer, page)` slice (or registering host/device buffers on the critical path) drowns the CPU and NIC doorbell queue in thousands of tiny descriptors, achieving a small fraction of peak link throughput.

At the same time, matching raw byte counts between a prefill producer and a decode consumer does not guarantee valid tensor contents. When endpoints differ in tensor-parallel degree, block size, dimension ordering, attention architecture (such as grouped-query attention versus multi-head latent attention or Mamba recurrent states), or FP8 quantization scale layouts, blindly copying memory slabs either silently corrupts decoded tokens or forces expensive staging-buffer gather and transpose passes that negate the fast interconnect.

## Principles and Analysis

For a serialized KV transfer moving `D` total payload bytes across `n` discontiguous memory ranges at effective link bandwidth `B`, end-to-end latency decomposes into:

```text
T = T_register + n * T_descriptor + T_submit + D / B + T_completion + T_relayout
```

Here `T_register` covers OS/NIC memory pinning and MR registration, `n * T_descriptor` covers CPU range translation and scatter-gather descriptor building, `T_submit` and `T_completion` cover queue doorbell submission and completion polling, and `T_relayout` covers any staging gather or dimension transpose. On a 64-layer model with separately allocated per-layer page tables, even a modest 16-page request generates `64 * 16 = 1,024` tiny slices per K/V tensor unless adjacent pages or cross-layer slabs are coalesced.

Two physical strategies reduce `n`:

- Pre-registering the entire KV arena at worker initialization eliminates `T_register` from per-request latency, and merging virtually or physically adjacent page allocations collapses contiguous runs into single descriptors.
- Adopting a block-outer, cross-layer physical memory layout (`BLHNC`, placing all layers of a logical block contiguously) reduces descriptor count by a factor of `L` relative to layer-outer layouts (`LBHNC` or `LBNHC`), provided the active attention kernel natively accepts strided cross-layer pointers; otherwise, gathering scattered pages into a temporary contiguous staging buffer trades reduced `n * T_descriptor` against added HBM copy bandwidth (`T_relayout`) and extra memory capacity.

## Method

Design the KV arena and connector lifecycle jointly so that attention kernels and network transports share one pre-registered physical layout without bounce buffers whenever producer and consumer geometries match, and enforce strict completion ownership before recycling or reading any block.

Before enabling direct zero-relayout transfers over vLLM's NVIDIA Inference Transfer Library (NIXL) connector, verify every dimension of the upstream NIXL compatibility matrix across producer and consumer workers:

- Model architecture, data type, attention backend, and transfer direction must match. Certain heterogeneous tensor-parallel (TP) ratios are supported for standard attention by splitting or slicing heads, where `LBHNC` and `LBNHC` physical layouts exhibit different head-sharding stride behavior, and cross-layer single-descriptor transfers require `BLHNC`.
- Hybrid or state-space architectures such as Mamba require identical TP degrees on both endpoints; heterogeneous block sizes are supported only on non-hybrid models without Hybrid Memory Allocator (HMA) layouts when producer blocks are smaller than consumer blocks; DeepSeek-style multi-head latent attention (MLA) uses replicated compressed latent KV rather than standard head sharding; and static or packed FP8 KV scale compatibility does not imply support for runtime dynamic per-block scaling.

At runtime, a Mooncake Transfer Engine connector executes transfers in four completion-safe stages:

1. Pre-register local HBM/DRAM arenas once at startup, open the remote peer's segment handle, and translate matched logical cache block IDs into physical source and destination byte intervals.
2. Sort and coalesce adjacent source-destination intervals, allocate a transfer batch handle, and submit the merged descriptor list.
3. Keep both source eviction locks and destination block reservations pinned while the batch is in flight, publishing destination block readiness to the scheduler only after hardware completion notifications arrive.
4. Release the batch handle and memory protections strictly after terminal completion (even on request timeout or cancellation) so an evicted or reassigned page is never overwritten mid-DMA.

When composing tiers via vLLM's `MultiConnector`, every sub-connector is queried on lookup: any pending sub-lookup holds the composite lookup pending, loads pull exclusively from the first sub-connector in configuration order that reports matched tokens (neither unioning partial prefix hits across tiers nor racing for fastest bandwidth), and saves fan out across all sub-connectors while aggregating asynchronous completion. LMCache's multiprocess retrieval path similarly pairs token-scatter kernels with CUDA stream-ordered lock release, while NVIDIA Dynamo's `kvbm-physical` transfer crate isolates transport executors and event notifications behind explicit ownership handles.

## Results and Boundaries

- Measured outcome: Upstream implementation analysis across Mooncake, vLLM NIXL, LMCache, and Dynamo KVBM confirms that arena pre-registration removes millisecond-scale per-request `ibv_reg_mr` / `cudaHostRegister` stalls entirely, while contiguous range coalescing and `BLHNC` cross-layer block packing collapse descriptor counts by 10x to 64x on multi-layer paged caches, shifting small-to-medium prefix transfers from CPU/doorbell-bound back toward wire-bandwidth scaling.
- Trade-offs and boundaries: Descriptor coalescing yields the largest latency drop on fragmented multi-layer transfers of small pages, whereas multi-megabyte contiguous chunks are already bandwidth-bound (`D / B`). Cross-layer `BLHNC` layouts save packing copies only when the chosen FlashAttention or FlashInfer backend supports those strides natively. Stacking tiers under `MultiConnector` broadens hit coverage at the cost of write amplification across every registered backend and lookup latency gated by the slowest asynchronous index query.

## References

- [Mooncake Transfer Engine C++ interface](https://github.com/kvcache-ai/Mooncake/blob/342c8aeece6b4eefb76c6b8b31ccfac8dde07aa3/mooncake-transfer-engine/include/transfer_engine.h)
- [vLLM NIXL connector compatibility matrix](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/docs/features/nixl_connector_compatibility.md)
- [vLLM V1 NIXL connector worker implementation](https://github.com/vllm-project/vllm/tree/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/distributed/kv_transfer/kv_connector/v1/nixl)
- [vLLM V1 MultiConnector implementation](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py)
- [LMCache multiprocess retrieval and lock-release design](https://github.com/LMCache/LMCache/blob/4d69cdc43ac9bab9c0c1cd5cac380c480cb32224/docs/design/v1/multiprocess/modules/blend.md)
- [NVIDIA Dynamo KVBM physical transfer layer](https://github.com/ai-dynamo/dynamo/tree/7708f041a965e35374af976ab8ad610b9537e3bc/lib/kvbm-physical/src/transfer)

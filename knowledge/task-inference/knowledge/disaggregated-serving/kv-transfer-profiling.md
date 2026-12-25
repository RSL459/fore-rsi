<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Diagnose KV Handoff Stalls Through Fan-In Transfer Profiling

Datasheet point-to-point network bandwidth rarely predicts real key-value cache transfer latency in disaggregated prefill-decode serving, where many-to-one receiver congestion, memory registration, layout repacking, and decode slot queueing dominate exposed stall time. Profiling end-to-end fan-in transfer stages separates true link saturation from host staging and consumer readiness delays. This diagnostic framework draws on NIXLBench transport benchmarks, payload-latency analysis, and published disaggregation evaluations.

## Motivation

In prefill-decode (P/D) or encoder-prefill-decode (E/P/D) disaggregated serving, dedicated prefill workers process incoming prompts and transmit the resulting key-value (KV) cache blocks across the network to decode workers that stream output tokens. Operators frequently size this link by dividing a single request's KV byte count by a network interface card's (NIC's) peak pairwise remote direct memory access (RDMA) or NVLink line rate, expecting sub-20-millisecond handoffs; only to observe hundreds of milliseconds of exposed pause between prefill completion and the first decoded token under production load.

Pairwise peak benchmarks miss what actually happens during live handoffs. Multiple prefill replicas often finish long prompts simultaneously and fan into the same destination decode GPU, saturating the receiver's single NIC or PCIe root complex; asymmetric tensor-parallel (TP) layouts require paged-block gathering, quantization-scale packing, or shard slicing; unpinned memory or host-staged TCP fallbacks add GPU-to-DRAM copies; and destination decode workers delay pulls whenever their local KV pools are full. Stage-by-stage fan-in profiling isolates which of these bottlenecks actually owns the exposed stall.

## Principles and Analysis

For standard dense or grouped-query attention (GQA) over sequence length `S`, `L` transformer layers, `H_KV` key-value heads, head dimension `d`, and `b` bytes per element, the raw logical KV payload is:

```text
K_bytes ≈ 2 * S * L * H_KV * d * b
```

where the factor `2` accounts for `K` and `V` tensors. Page alignment padding, block-quantization scales, redundant TP KV replication, and transport headers add overhead above `K_bytes`, whereas compressed architectures such as multi-head latent attention (MLA), sliding-window layers, or hybrid recurrent states follow their own compact state formulas.

To anchor physical intuition with an exact arithmetic bound: at `S = 32,768` tokens, `L = 32` layers, `H_KV = 8` heads, `d = 128`, and BF16 (`b = 2`), a single prompt produces `4 GiB` (`4.295 GB`) of KV state. Even at a sustained effective link rate of `50 GB/s`, wire transmission alone requires ~`86 ms`, and sustaining `10` such long-context handoffs per second into one decode pool consumes ~`43 GB/s` of continuous receiver ingress. Note that quantizing the KV cache itself to FP8 (`b = 1`) cuts wire payload roughly in half, whereas running FP8 model weights with a BF16 KV cache saves zero KV transfer bytes.

End-to-end exposed handoff delay `T_X` decomposes into six distinct intervals:

```text
T_X = Q_X + T_setup + T_pack + (K_bytes / B_effective) + T_unpack + T_completion
```

covering consumer slot/queue wait (`Q_X`), descriptor and memory registration (`T_setup`), non-contiguous paged-block gathering (`T_pack`), congested wire transfer (`K_bytes / B_effective`), destination layout conversion (`T_unpack`), and completion signaling (`T_completion`).

## Method

### Design

Instrument KV handoffs with request-correlated timestamps spanning producer shard readiness, descriptor creation, contiguous packing or TP layout slicing, transport enqueue, per-shard wire completion, and decode scheduler activation. Separating `Q_X`, `T_setup`, and `T_pack` from wire duration prevents memory-registration thrashing or scattered small-page gathers from being misdiagnosed as slow network hardware.

Buffer lifecycle safety must hold under concurrency and aborts: the prefill worker pins source KV pages until hardware transport confirms completion, and the decode worker reserves destination KV pages before pull/push starts. Layer-by-layer streaming during prefill overlaps part of `K_bytes / B_effective` with later prefill layers, at the cost of holding destination KV blocks reserved longer. Hardware topology, GPU-to-NIC PCIe switch affinity, non-uniform memory access (NUMA) socket crossings, multi-rail NIC striping, and GPU-direct RDMA versus host-DRAM-staged TCP, governs achievable `B_effective` under `N:1` fan-in.

### Implementation

Safe instrumented KV handoff execution and fan-in profiling follow nine steps:

```text
compute exact shard transfer segments from source/destination TP and paged KV layouts
reserve destination KV pages on decode worker and increment source page refcounts
log timestamps for slot reservation (Q_X), buffer registration (T_setup), and packing (T_pack)
submit RDMA/NVLink/TCP shard descriptors tagged with (request_id, src_rank, dst_rank)
record per-shard transport completion timestamps and any destination unpack/re-layout time
mark request decode-eligible strictly after all required KV shards verify completion
decrement source KV page refcounts once transport hardware releases source reads
on client abort or peer timeout: quiesce in-flight DMA descriptors before freeing pages
aggregate effective bandwidth and stage stall breakdowns bucketed by fan-in degree and S
```

For standalone transport characterization prior to full serving runs, NVIDIA Inference Xfer Library's benchmark suite (`NIXLBench`) measures pairwise (`1:1`), fan-in (`M:1`), and fan-out (`1:N`) transfers across GPU VRAM and host DRAM segments over UCX/RDMA, GDS, and NVLink backends, reporting tail latency percentiles across block sizes. Keep in mind that `NIXLBench` isolates raw transport mechanics without modeling engine scheduler slot contention. In full E/P/D deployments (such as combining shared multimodal encoder storage with Mooncake RDMA or host-staged TCP KV transport) the request coordinator must also propagate cancellation fences across all stages so aborted transfers never write into recycled KV pages.

## Results and Boundaries

- Diagnostic outcomes: Stage-resolved fan-in traces pinpoint whether handoff tail spikes come from `M:1` receiver NIC saturation, on-the-fly memory registration (`T_setup`), fragmented tiny-page scatter-gather (`T_pack`), host-DRAM TCP bounce copies, or downstream decode KV exhaustion (`Q_X`).
- Trade-offs and boundaries: Increasing concurrent in-flight transfers raises link utilization up to receiver bandwidth saturation, after which extra concurrency simply inflates `Q_X` and holds scarce prefill source KV blocks hostage. Layerwise overlapped streaming hides only the transfer fraction covered by remaining prefill compute, and admitting a request into the decode loop before its final KV shards arrive merely converts external handoff time into an active decode-batch stall. Finally, keep literature numbers in context: the AFD design-space paper's `450 GB/s` versus `25 GB/s` comparison reflects modeled NVLink-versus-InfiniBand placement regimes rather than a portable P/D KV benchmark, and MegaScale-Infer's BF16 `M2N` transport numbers measure per-layer MoE activations rather than one-shot P/D KV cache handoffs.

## References

- [NIXLBench benchmark suite README (`ai-dynamo/nixl`), commit 01656768](https://github.com/ai-dynamo/nixl/blob/01656768741dc87922a2045feff72921e193d981/benchmark/nixlbench/README.md): pairwise, many-to-one fan-in, and one-to-many fan-out VRAM/DRAM transfer profiling.
- [AFD design-space analysis (arXiv:2605.28302v1)](https://arxiv.org/html/2605.28302v1): modeled high-bandwidth NVLink versus inter-node InfiniBand interconnect sensitivity.
- [MegaScale-Infer (arXiv:2504.02263)](https://arxiv.org/html/2504.02263): custom many-to-many (`M2N`) RDMA communication design and congestion avoidance.

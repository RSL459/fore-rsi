<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Increase Expert Batch Utilization Through Attention-FFN Disaggregation

Colocated mixture-of-experts replicas store bulky expert weights alongside attention caches on every GPU group, squeezing key-value cache capacity while feeding each expert tiny, memory-bound token batches during decode. Attention-FFN disaggregation separates key-value-rich attention replicas from consolidated expert servers across high-bandwidth fabrics to expand both resident decode concurrency and per-expert matrix batch sizes. This mechanism is backed by FastAFD GB200 NVL72 hardware benchmarks, MegaScale-Infer evaluations, and upstream FastAFD source analysis.

## Motivation

In a large sparse mixture-of-experts (MoE) model, such as `Qwen3-235B-A22B`, which stores `235B` total parameters across `128` routed experts per layer while activating only `8` experts (`22B` parameters) per token, standard colocated deployments place both self-attention and feed-forward network (FFN) expert weights onto the same GPU group. That colocated layout creates a double penalty during autoregressive decode. First, reserving tens of gigabytes per GPU for static expert weights leaves little high-bandwidth memory (HBM) for the paged key-value (KV) cache, capping concurrent active requests (`B`). Second, routing those limited `B` tokens across `128` sparse experts leaves each expert with only a few tokens per step, forcing expert general matrix multiplications (GEMMs) deep into a low-utilization, memory-bandwidth-bound regime.

Attention-FFN disaggregation (AFD) breaks this coupling by splitting GPUs into dedicated attention replicas (which hold zero MoE expert weights and dedicate nearly all free HBM to huge KV caches) and consolidated shared expert servers (which hold zero KV caches and aggregate routed tokens from multiple attention replicas into dense, compute-efficient expert batches).

## Principles and Analysis

With `B` active decode tokens on an attention replica, `top-k` expert selection, and `E` uniformly loaded experts, each expert receives an average batch size of:

```text
tokens_per_expert ≈ B * k / E
```

For `B = 256`, `k = 8`, and `E = 128`, a standalone replica feeds only `16` tokens to each expert, well below the `64–128` row threshold needed to saturate modern Tensor Cores. Aggregating routed activations from `4` high-KV attention replicas into one consolidated expert pool raises the average load to `64` tokens per expert while simultaneously allowing each attention replica to grow `B` using the HBM freed from removing local expert weights. Note that real routing skew still makes the hottest expert in a layer pace group completion.

Because every transformer block now crosses the network twice (`attention -> dispatch -> expert FFN -> combine`), running a single synchronous batch would leave attention GPUs idle during expert FFN execution and expert GPUs idle during attention. Pipelining `M` interleaved microbatches overlaps microbatch `1`'s expert FFN and dispatch/combine communication with microbatch `2`'s local attention. However, splitting a step into more microbatches divides `B` by `M`, shrinking per-microbatch GEMM shapes and adding bucket-padding overhead, so net throughput is governed by the balanced critical path across attention, network transfers, and expert compute rather than serial latency divided by `M`.

## Method

### Design

In FastAFD's architecture (built on the standalone `minisgl` runtime), a central coordinator (`afd_coordinator.py`) generates lockstep execution plans across multiple attention groups and a shared expert group:

- Attention workers (`afd_scheduler.py`) manage request-local KV caches (using a simplified contiguous/naive KV allocator in the cited prototype), balance prefill microbatches by token count, and balance decode microbatches by sequence count. Whenever an attention lane temporarily lacks live traffic, the coordinator injects dummy batches so cross-group collectives execute in identical order across all lanes, padding payloads to a shared dispatch capacity bucket for CUDA-graph compatibility.
- Expert workers (`afd_expert_worker.py`) receive aggregated routed activations, run grouped expert FFNs, and return outputs via either an event-synchronized graph-compatible `dispatch -> expert -> combine` pipeline or a persistent kernel (`MegaMoE`) execution path.

Keep per-layer AFD distinct from phase-level encoder-prefill-decode (E/P/D) disaggregation: E/P/D hands a request off once between prefill and decode engines, whereas AFD exchanges activations on every single MoE transformer layer (`2 * num_layers` network crossings per generated token), demanding ultra-low-latency NVLink/NVSwitch or tuned multi-rail RDMA fabrics. Also note ecosystem status: the AFD design-space study's upstream vLLM prototype (vLLM PR #29772) was closed without merging into mainline vLLM.

### Implementation

One coordinated multi-lane AFD decode step executes as follows:

```text
coordinator gathers ready batch counts across attention groups and picks common dispatch bucket
inject dummy placeholder batches on any idle attention lane to preserve collective symmetry
attention workers allocate KV slots and partition active sequences into M ordered microbatches
for each transformer layer l = 1 .. L and interleaved microbatch m = 1 .. M:
    attention workers compute self-attention against resident request-local KV
    dispatch routed token activations across NVLink/RDMA to consolidated expert workers
    expert workers run grouped MoE FFN GEMMs while attention workers advance microbatch m'
    combine expert outputs back to origin attention lanes and synchronize device events
retire finished real requests and release their KV pages; discard dummy-lane outputs
```

Both non-persistent CUDA-event/CUDA-graph execution and persistent `MegaMoE` kernels consume standard pretrained MoE checkpoints without retraining. In published evaluations, FastAFD benchmarks native FP8 `Qwen3-235B-A22B` and `MiniMax-M2.5` within a single NVIDIA GB200 NVL72 rack domain, whereas MegaScale-Infer evaluates BF16 MoE models across multi-node networks with `3` to `4` interleaved microbatches.

## Results and Boundaries

- Measured outcomes: On one NVIDIA GB200 NVL72 NVLink/NVSwitch domain at ~`85%` KV cache utilization with `2` interleaved microbatches in FP8, FastAFD reports `1.35x–1.45x` higher per-GPU steady-state decode throughput than tuned colocated vLLM: specifically `1.41x` at `8K` context and `1.44x` at `16K` context on `Qwen3-235B-A22B`, and `1.45x` at `8K` and `1.35x` at `16K` on `MiniMax-M2.5`. Crucially, FastAFD normalizes throughput by total GPUs across both attention and FFN pools (counting expert GPUs that host zero requests directly), and measures post-prefill steady-state decoding rather than online dynamic-arrival traffic.
- Trade-offs and boundaries: Much of AFD's per-GPU gain stems from unlocking larger KV batch sizes on attention GPUs by stripping away duplicated expert weights, not solely from faster expert GEMM tiles. At low request concurrency, per-layer `dispatch`/`combine` hops, dummy-lane padding, and expert routing skew add latency without filling expert batches. Finally, distinguish physical hardware measurements from simulator sweeps: the B200 AFD design-space study pairs measured kernel timings with AstraSim network simulation, so its strict-SLO Pareto curves are modeled projections rather than live NVL72 cluster runs.

## References

- [FastAFD technical report](https://haoailab.com/blogs/fastafd/): GB200 NVL72 FP8 steady-state decode benchmarks on `Qwen3-235B-A22B` and `MiniMax-M2.5`.
- [MegaScale-Infer (arXiv:2504.02263)](https://arxiv.org/html/2504.02263): multi-microbatch ping-pong AFD pipelining and custom M2N communication analysis.
- [AFD design-space analysis (arXiv:2605.28302v1)](https://arxiv.org/html/2605.28302v1): B200 kernel profiling plus AstraSim interconnect design-space modeling.
- FastAFD `minisgl` reference implementation, commit `3c716194`: [afd_coordinator.py](https://github.com/hao-ai-lab/FastAFD/blob/3c7161949310b6d59d6b4cf9bf997a4935c8113b/python/minisgl/afd_coordinator.py), [afd_scheduler.py](https://github.com/hao-ai-lab/FastAFD/blob/3c7161949310b6d59d6b4cf9bf997a4935c8113b/python/minisgl/afd_scheduler.py), and [afd_expert_worker.py](https://github.com/hao-ai-lab/FastAFD/blob/3c7161949310b6d59d6b4cf9bf997a4935c8113b/python/minisgl/afd_expert_worker.py).
- [vLLM PR #29772](https://github.com/vllm-project/vllm/pull/29772): experimental AFD prototype PR (closed without merge).

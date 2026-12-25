<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Match Tensor Parallelism, Custom Collectives, NUMA Pinning, and Async Streaming to Cluster Topology

Multi-GPU parallelism, collective reduction kernels, CPU socket affinity, and HTTP/SSE detokenization must match the live host's physical interconnect (`nvidia-smi topo -m`) and deployment budget. Eliminating unnecessary cross-GPU synchronizations when weights and target-context KV fit on fewer ranks, tailoring peer-to-peer (P2P) reductions to NVLink versus PCIe topology, and keeping host streaming off the GPU launch path prevent multi-millisecond communication stalls. Hardware topology modeling, upstream collective implementations, and multi-GPU serving benchmarks confirm that removing barriers and cross-socket CPU skew consistently outperforms blind `TP` scaling.

## Motivation

Applying multi-GPU tensor parallelism (`TP=2, 4, 8`) or default NCCL collectives blindly without inspecting physical topology and model footprint wastes massive latency and bandwidth. A 35B BF16 model (~70 GB weights) or quantized checkpoint that fits on a single 80 GB GPU (`TP=1`) (or runs as two independent `DP=2, TP=1` replicas within a 2-GPU deployment budget) incurs `2 * num_layers` blocking `all_reduce` barriers per generated token when run at `TP=2`. On PCIe-only hosts (`PIX`, `PHB`, `NODE`, or cross-socket `SYS` in `nvidia-smi topo -m`), each small-payload `all_reduce` adds 15–50 us of latency (~1.5–4 ms per token across 60–80 layers), crippling `C=1` TPOT while halving per-chip GEMM tile dimensions. Even at high token rates on single-GPU or NVLink setups, synchronous Python detokenization, per-token JSON serialization, and cross-NUMA CPU thread scheduling can saturate one CPU core and introduce millisecond GPU launch bubbles.

## Principles and Analysis

1. Parallelism elimination beats collective optimization whenever memory allows: if weights + CUDA Graph buffers + peak target-context KV fit within fewer GPUs under `deployment_resources`, reducing `TP` eliminates inter-rank barriers entirely and enlarges per-GPU GEMM `N/K` dimensions toward the Tensor Core ridge point; when multiple GPUs are deployed for throughput, data-parallel (`DP`) replicas with prefix-aware routing scale `C=16+` linearly with zero per-layer communication.
2. Interconnect physics (`nvidia-smi topo -m`) dictates collective choice when `TP > 1` or `EP > 1` is required:
   - NVLink (`NV4`–`NV18`): low-latency direct P2P loads/stores make custom 1-shot (`<= 256 KB` decode payloads) and 2-shot (`256 KB–4 MB` payloads) P2P `all_reduce` kernels 2–4x faster than generic NCCL ring/tree launches, and allow fusing post-all-reduce `residual_add + RMSNorm` into the reduction read pass.
   - PCIe switch (`PIX`/`PXB`) vs host bridge / dual-socket (`PHB`/`NODE`/`SYS`): direct P2P writes across root complexes (`NODE`/`SYS`) often trigger severe PCIe credit/cacheline thrashing; host-staged shared-memory reductions, 2-stage hierarchical collectives, or standard tuned NCCL (`NCCL_ALGO`, `NCCL_PROTO=LL/LL128`) paired with strict GPU-to-NUMA CPU pinning must be benchmarked directly on the live GPU pair.
3. Host streaming critical path: at `2,000+ tok/s` aggregate output or sub-10 ms ITL, uvicorn HTTP handling, incremental UTF-8 detokenization, ZMQ IPC serialization, and verbose request logging compete on host cores unless decoupled from the GPU scheduler thread and pinned to local NUMA cores.

## Method

1. Audit live topology and memory budget first: read `nvidia-smi topo -m`, `lscpu`, and `deployment_resources` in `experiment_runbook.md`. If `TP` is not fixed by task constraints, calculate `Weight_GB + Graph_GB + Required_KV_GB` to check whether `TP=1` (or `DP=N, TP=1`) is viable; when `TP` is fixed, select NVLink- or PCIe-matched GPU pairs on the same NUMA node.
2. Specialize collectives and compute-communication overlap for `TP > 1` / `EP > 1`:
   - Enable and calibrate custom P2P `all_reduce` thresholds on NVLink or single-switch PCIe (`PIX`), benchmarking against NCCL on cross-root PCIe (`NODE`/`SYS`) rather than assuming custom P2P always wins.
   - Fuse `all_reduce + residual_add + RMSNorm` where supported to save one HBM round-trip per block, and overlap independent work (such as MoE shared-expert projections or router metadata prep) on a secondary stream when profitable.
3. Enforce NUMA affinity and lean host streaming:
   - Pin scheduler/model-worker processes and PyTorch/OMP threads (`numactl --cpunodebind --membind` or `os.sched_setaffinity`) to the CPU NUMA node directly attached to the leased GPUs.
   - Coalesce detokenizer IPC micro-batches sensibly (preserving low P95 ITL while avoiding per-token Python IPC storms at `C=16+`), silence per-request debug/info logs on hot serving routes, and disable unused telemetry exporters during timed runs.

## Results and Boundaries

Switching an eligible two-GPU PCIe deployment from `TP=2` to `DP=2, TP=1` (or single-GPU `TP=1` when memory fits) routinely improves `C=1` TPOT by `25–45%` and `C=16` aggregate throughput by `30–70%`; when `TP >= 2` is mandatory, topology-matched custom P2P all-reduce + fused residual/RMSNorm + NUMA pinning typically saves `8–20%` of decode step latency. Never reduce `TP` if the resulting single-GPU KV pool forces context truncation or request preemption on long-context workloads (`128K–256K`), and verify custom P2P reductions under CUDA Graph replay across multiple consecutive runs to ensure IPC buffer pointers remain valid.

## References

- [vLLM CustomAllReduce P2P implementation](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/distributed/device_communicators/custom_all_reduce.py) and [SGLang custom all-reduce & detokenizer managers](https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/distributed).
- [FlashInfer communication kernels](https://docs.flashinfer.ai/) and [NCCL Topology and CUDA Graph User Guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html).
- Related entries: [shape-aware TP collective selection](tp-collective-selection.md) and [NUMA-aware host placement](../host-streaming/rank-numa-placement.md).

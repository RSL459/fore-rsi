<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Rank Stalls Through NUMA-Aware Host Placement

In multi-GPU tensor and expert parallelism, every transformer layer synchronizes across all participating GPUs, so a single host worker delayed by cross-socket memory traffic, sibling-hyperthread contention, or container CPU throttling stalls the entire GPU group inside collective calls. Binding each GPU worker's physical CPU cores and non-uniform memory access (NUMA) policy to its local PCIe socket prior to buffer allocation (while budgeting dedicated cores for API, scheduler, and tokenizer tasks) eliminates host-induced collective skew. This entry is backed by Linux kernel NUMA/cgroup subsystem analysis, vLLM optimization guidance, SGLang CPU-overlap source inspection, and Nsight Systems distributed profiling methodology.

## Motivation

Consider serving a 70B or 405B language model with 8-way tensor parallelism (`TP = 8`) across a dual-socket server where GPUs 0–3 attach to CPU Socket 0 (NUMA node 0) and GPUs 4–7 attach to CPU Socket 1 (NUMA node 1). Scaling from 1 GPU to 8 GPUs shrinks per-GPU matrix sizes eight-fold, making individual GPU layer steps finish in tens of microseconds, while simultaneously spawning far more host-side OS processes and threads: HTTP/gRPC API servers, batch schedulers, incremental detokenizers, background ZMQ/IPC communicators, OpenMP/PyTorch thread pools, and eight Python GPU-worker processes launching kernels or updating step metadata.

Operators investigating mysterious `NCCL all_reduce` slowdowns frequently see overall machine CPU utilization sitting below 25% in `top` and assume the network or NVLink fabric is misbehaving. In reality, low machine-wide CPU averages routinely mask three host-level bottlenecks that hit one unlucky rank on a given step: the OS scheduler migrates Rank 5's worker thread onto Socket 0 so every pinned host-to-device metadata read crosses the inter-socket interconnect, two busy polling loops land on sibling Simultaneous Multithreading (SMT / hyperthread) logical CPUs sharing one physical core, or a Kubernetes container hits its `cgroup` CPU quota mid-period and freezes one rank for tens of milliseconds. Because `all_reduce` and `all_to_all` are global barriers across all `R` ranks, delaying any single worker by 4 milliseconds forces the other seven GPUs to spin inside NCCL kernels for those exact 4 milliseconds, misattributing pure host scheduling jitter as GPU communication time.

## Principles and Analysis

Linux CPU quota, CPU affinity, and NUMA memory placement govern three orthogonal kernel mechanisms that are often conflated:

1. `cgroup` CFS bandwidth quota vs. `cpuset` affinity: a container configured with `cpu.max = "200000 100000"` (200 ms of CPU runtime per 100 ms accounting window) possesses only 2.0 core-equivalents of aggregate runtime per period, even if its `cpuset` affinity mask permits threads to run across 8 or 64 logical CPUs. If 8 worker loops burn 25 ms each in the first 25 ms of the window, the kernel throttles every runnable thread in that cgroup for the remaining 75 ms. Conversely, pinning affinity (`sched_setaffinity`) restricts where threads may run without reserving exclusive cores or raising cgroup quota.
2. First-touch NUMA page placement: under Linux's default local-allocation policy, physical DRAM pages are allocated on whichever NUMA socket first faults (writes/touches) the virtual memory page, not when `mmap` reserves virtual space, and not automatically migrated if `sched_setaffinity` moves the worker thread to another socket later. Setting CPU affinity after allocating and zeroing pinned host-to-device staging buffers leaves those buffers stranded permanently on the remote NUMA node unless recreated or explicitly migrated (`move_pages` / `mbind`).
3. Collective arrival-skew amplification: if rank `r` enters a collective barrier at wall-clock timestamp `a_r` and actual NVLink/InfiniBand payload transfer takes `T_xfer`, no rank can exit the collective earlier than `max_r(a_r) + T_xfer`. Suppose Ranks 0–2 arrive at `1.0 ms`, straggler Rank 3 arrives at `5.0 ms` due to a host stall, and payload transfer takes `1.0 ms`: all four ranks exit at `6.0 ms`. Standard GPU kernel profilers report Ranks 0–2 spending `5.0 ms` inside `ncclDevKernel_AllReduce` while late Rank 3 spends only `1.0 ms`, making `max_r(a_r) - min_r(a_r) = 4.0 ms` of host arrival skew masquerade as slow collective communication on the healthy ranks.

## Method

Eliminating host-induced rank stalls combines topology-aligned pre-allocation core/NUMA binding with per-collective arrival-skew telemetry.

### Design

Partition physical CPU cores (ignoring sibling hyperthreads for latency-critical dispatch loops) explicitly across competing host roles on each NUMA socket: bind each GPU rank's device worker exclusively to physical cores on the NUMA node directly attached to its GPU's PCIe root complex, while carving out separate physical cores for the frontend API server, central engine scheduler, detokenizer workers, and background IPC threads (matching vLLM's physical-core sizing guidance so busy-loop schedulers never preempt GPU kernel-launch threads). Apply both CPU affinity and `MPOL_BIND` / `MPOL_PREFERRED` NUMA memory policies inside each worker process before initializing CUDA contexts, allocating `cudaHostAlloc` pinned staging buffers, or touching Python/C++ step metadata arrays; reserve `MPOL_INTERLEAVE` strictly for large read-mostly host buffers shared evenly across both sockets.

When diagnosing live multi-GPU replicas, avoid trailing container-average CPU gauges. Instead, correlate per-rank `cgroup` throttling counters (`cpu.stat` `nr_throttled`, `throttled_usec`), OS scheduler runqueue delay (`schedstat`), NUMA remote-access hardware counters, and step-indexed NCCL entry timestamps aligned onto a common monotonic or PTP-synchronized clock.

### Implementation

Configuring and verifying NUMA-clean multi-rank serving on a Linux host proceeds in five concrete steps:

1. Query PCIe-to-NUMA topology (`nvidia-smi topo -m` and `/sys/bus/pci/devices/<bdf>/numa_node`) alongside physical core maps (`lscpu -e=CPU,CORE,SOCKET,NODE`), intersecting available cores with the container's effective `/sys/fs/cgroup/cpuset.cpus.effective` and `cpuset.mems.effective`.
2. Audit the full `cgroup` v2 `cpu.max` hierarchy (including parent pod/slice limits) and verify that aggregate unthrottled core quota exceeds simultaneous active threads across API, engine core, `TP * PP` GPU workers, and `OMP_NUM_THREADS` / PyTorch intra-op pools (`torch.set_num_threads(1)` inside GPU workers).
3. Inside each rank worker startup hook (prior to tensor, communicator, or pinned-buffer allocation) apply `os.sched_setaffinity` and `numactl` / `set_mempolicy` to the GPU's local NUMA node, then fault/zero pinned copy buffers locally (re-allocating or explicitly migrating pages if topology rebinds dynamically).
4. Minimize host-device synchronization per step: for example, SGLang's CPU/GPU overlap scheduler (`overlap_utils.py`) updates host-side sequence-length mirror arrays lazily only for consumers that actually read them on CPU rather than synchronizing metadata unconditionally every layer.
5. In Nsight Systems (`nsys`) traces, group collective events by `(communicator_id, collective_seq_num)`, compute per-step arrival skew `max_r(a_r) - min_r(a_r)`, and inspect the latest-arriving rank's preceding CPU thread timeline to separate `cgroup` quota stalls, OS runqueue preemption, and slow cross-socket `cudaMemcpyAsync` staging.

## Results and Boundaries

- Measured outcome: Pre-allocation socket-local NUMA binding, `torch.set_num_threads(1)` worker thread capping, dedicated physical-core separation between busy-polling engine cores and GPU workers, and non-throttling `cgroup` CPU quotas eliminate cross-socket pinned-DMA penalties and multi-millisecond host arrival skew (`max(a_r) - min(a_r)`) that otherwise inflate apparent `all_reduce` / `all_to_all` duration across all peer GPUs.
- Trade-offs and boundaries: Reserving dedicated physical cores per rank plus separate cores for API, engine-core, and detokenizer processes bounds how many small independent replicas can pack onto CPU-lean GPU servers, and treating logical SMT sibling hyperthreads as independent physical cores reintroduces execution-port jitter under busy polling. Strict single-node `MPOL_BIND` can trigger host OOMs if a worker allocates large checkpoint staging buffers exceeding one socket's free DRAM (prefer `MPOL_PREFERRED` or explicit host-checkpoint interleaving during model load before switching runtime pinned buffers to local binding). Finally, when `min_r` and `max_r` arrive simultaneously (`arrival_skew ≈ 0`) yet collective duration remains high, the bottleneck is genuine interconnect bandwidth, topology routing, or message-size latency rather than host placement.

## References

- [vLLM Performance Optimization and Tuning guide](https://docs.vllm.ai/en/latest/configuration/optimization/): physical-core budgeting across API, EngineCore, and GPU worker processes and busy-loop scheduler contention guidance.
- [Linux Kernel `cgroup` v2 documentation](https://docs.kernel.org/admin-guide/cgroup-v2.html) and [Linux NUMA Memory Policy guide](https://docs.kernel.org/admin-guide/mm/numa_memory_policy.html): `cpu.max` bandwidth throttling, `cpuset.*.effective` inheritance, first-touch page fault allocation, and `MPOL_BIND` / `MPOL_PREFERRED` / `MPOL_INTERLEAVE` semantics.
- [SGLang `overlap_utils.py` at `e9400c5`](https://github.com/sgl-project/sglang/blob/e9400c5a8f3a0d0312a37aecef694f5edfd69341/python/sglang/srt/managers/overlap_utils.py): selective host mirror updates minimizing CPU-device synchronization overhead across ranks.
- [NVIDIA Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html): OS scheduler trace collection, CPU-to-CUDA launch correlation, and multi-node/multi-process timestamp alignment.

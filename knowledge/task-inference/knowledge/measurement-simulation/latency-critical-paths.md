<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Diagnose Latency Bottlenecks Through Causal Trace-Path Reconstruction

Ranking GPU or CPU profiler operators by summed duration misleads inference optimization whenever asynchronous host launches, overlapped secondary streams, nested parent spans, or multi-GPU rendezvous waits hide which events actually delay token completion. Reconstructing the causal dependency critical path across host dispatch, CUDA stream and event fences, and last-arriving collective ranks isolates true exposed wall-clock bottlenecks. Analytical directed acyclic graph (DAG) scheduling models alongside NVIDIA Nsight Systems, Perfetto, and SGLang overlap-scheduler trace analysis ground this diagnostic method.

## Motivation

When profiling an inference engine step, summary tables routinely report summed durations across every recorded CPU annotation and GPU kernel. In modern pipelined engines, however, Python/C++ host threads enqueue dozens of CUDA kernels microseconds ahead of execution, background DMA streams transfer key-value (KV) pages or next-step inputs concurrently with matrix multiplications, high-level NVTX annotations inclusively wrap child spans, and fast tensor-parallel ranks spin inside NCCL collectives waiting for a straggler peer.

Summing raw span durations double-counts nested and overlapped intervals, often flagging a background transfer or an early rank's collective wait as the top hotspot even when shrinking that kernel by 50% saves zero microseconds of request latency. Conversely, a brief `150 us` Python GIL stall or synchronous `cudaStreamSynchronize` call barely registers in a cumulative duration table while leaving the entire GPU idle on the critical path. Optimizing real wall-clock latency requires tracing backward from the target completion event along true causal dependencies.

## Principles and Analysis

Separate two distinct timeline reductions that answer different physical questions:

- Occupied busy-time union removes double-counted nesting and stream overlap (`|A ∪ B| = |A| + |B| - |A ∩ B|`), revealing true active device utilization versus idle gaps, yet still cannot tell which of two overlapping branches gated downstream progress.
- Causal DAG critical-path analysis models each operation `v` with execution duration `d_v`, earliest external release time `r_v`, and causal predecessors `u`, yielding completion time:

```text
c_v = d_v + max(r_v, max_{u in pred(v)} c_u)
```

Under a fixed resource schedule, end-to-end latency to sink event `S` equals the longest dependency chain terminating at `S`. Suppose a `4 ms` compute kernel overlaps on stream A with a `3 ms` communication collective on stream B ahead of a `1 ms` consumer stage that waits on both streams. Total elapsed wall time is `max(4, 3) + 1 = 5 ms` (not `4 + 3 + 1 = 8 ms`). Optimizing communication from `3 ms` down to `2 ms` yields `max(4, 2) + 1 = 5 ms` (`0 ms` end-to-end gain), whereas optimizing compute from `4 ms` to `2 ms` lowers completion to `max(2, 3) + 1 = 4 ms` (shifting the critical path onto communication). Keep hardware contention in mind when predicting overlap gains: concurrent compute and communication sharing HBM bandwidth or streaming multiprocessors (SMs) often stretch both `d_compute` and `d_comm` relative to solo microbenchmarks.

## Method

Define the target completion sink explicitly before inspecting traces (such as first engine token emission, detokenized HTTP/SSE chunk flush, final stream completion, or post-cancellation KV block reclamation) and retain process, OS thread, rank, CUDA stream, scheduler step, and runtime correlation IDs on every trace slice. Construct directed edges strictly from true causal mechanisms: CPU `cudaLaunchKernel` / `cudaGraphLaunch` correlation IDs to device execution, intra-stream FIFO ordering, explicit `cudaEventRecord` -> `cudaStreamWaitEvent` fences (as structured in SGLang's `overlap_utils.py`), cross-rank collective rendezvous matched by collective sequence ID on clock-aligned hosts, and same-stream/same-thread resource serialization, never inferring causal edges merely because one slice happened to end shortly before another started.

Keep cold warmup, TorchInductor compilation, and CUDA Graph capture windows strictly separated from steady-state serving steps, and note that default graph-level CUDA Graph launches appear as single opaque spans unless graph-node-level tracing is enabled.

Run busy-interval union and backward critical-path reconstruction together:

```text
busy_union(intervals):
    sort intervals by start timestamp
    merge overlapping intervals where next.start <= current_end
    return sum of merged interval lengths

critical_path(nodes, edges, sink):
    restrict graph to causal ancestors of sink
    for v in topological_order(ancestors):
        u = argmax_{p in predecessors(v)} completion[p]  # None if no predecessors
        start[v] = release[v] if u is None else max(release[v], completion[u])
        completion[v] = start[v] + duration[v]
        parent[v] = u only if u determines start[v] (completion[u] >= release[v])
    backtrack parent pointers from sink to root, recording exposed waits and releases
```

Before running DAG propagation, split inclusive parent annotations into pure self-time segments and child spans so parent wrappers do not shortcut or double-count children, and represent OS thread descheduling or unrecorded host gaps explicitly rather than treating uninstrumented wall time as free. Always cross-check `completion[sink]` against measured wall-clock sink latency: a large shortfall pinpoints an uninstrumented layer (for example, PyTorch Profiler misses out-of-process HTTP frontend serialization that system-wide Nsight Systems or Perfetto captures, while vendor tracers like `rocprofv3` and `mcTracer` expose platform-specific runtime and collective correlation hooks). Missing cross-process correlation IDs must be flagged as an instrumentation boundary rather than bridged with guesswork.

## Results and Boundaries

- Measured outcome: Trace reconstructions using Nsight Systems CUDA-API correlation, Perfetto Trace Processor SQL interval algebra, and SGLang's explicit event-fenced overlap scheduler reliably separate real exposed bottlenecks (such as CPU metadata preparation gaps, stream-synchronization stalls, and last-arriving collective straggler ranks) from hidden background transfers and early-rank rendezvous spin time.
- Trade-offs and boundaries: Enabling fine-grained CPU call stacks, per-node CUDA Graph tracing, or Python function hooks inflates host CPU dispatch overhead enough to manufacture artificial launch-bound bottlenecks on fast decode steps, collect lightweight step markers first, capture short 1–3 second steady-state windows, and re-verify headline latency with tracing disabled.

## References

- [NVIDIA Nsight Systems User Guide: CUDA API correlation, graph tracing, and clock alignment](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)
- [Perfetto Trace Processor SQL slice and interval analysis documentation](https://perfetto.dev/docs/analysis/trace-processor)
- [SGLang overlap scheduler event and stream fence utilities (commit e9400c5a)](https://github.com/sgl-project/sglang/blob/e9400c5a8f3a0d0312a37aecef694f5edfd69341/python/sglang/srt/managers/overlap_utils.py)

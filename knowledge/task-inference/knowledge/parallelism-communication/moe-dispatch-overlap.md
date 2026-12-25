<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Hide MoE Communication Through Microbatch and Block-Level Overlap

In expert-parallel mixture-of-experts serving, cross-GPU token dispatch and combine collectives sit directly on every layer's critical path unless independent work runs concurrently. Dual-batch ping-pong scheduling and fine-grained per-block completion pipelining hide inter-rank transfers behind matrix computation while controlling streaming multiprocessor contention. These mechanisms are established through upstream vLLM design analysis and DeepEP transport implementation inspection.

## Motivation

When a mixture-of-experts (MoE) model runs with expert parallelism (EP) across dozens of GPUs, each layer must scatter token activations to the GPUs hosting their selected experts (`dispatch`), run grouped general matrix multiplications (GEMMs), and gather weighted outputs back to the tokens' home ranks (`combine`). During low-latency decode, each GPU processes relatively few tokens per step, so `all-to-all` dispatch and combine latency often matches or exceeds actual expert compute time.

Simply switching from synchronous collectives to asynchronous GPU stream APIs does not hide this delay. Within a single batch, expert GEMMs have a strict data dependency on `dispatch` finishing, and the following transformer layer cannot start until `combine` returns the summed activations. Furthermore, GPU-driven communication kernels occupy streaming multiprocessors (SMs) and high-bandwidth memory (HBM) ports, so carelessly running communication alongside GEMMs can slow both down. Hiding MoE communication therefore requires either splitting work into two independent microbatches or streaming sub-batch tiles out as soon as individual GEMM thread blocks finish.

## Principles and Analysis

Overlapping communication with compute shortens wall-clock layer latency only when the concurrent compute has zero data dependency on the in-flight transfer and hardware contention stays bounded:

- Across batches, two independent microbatches (`A` and `B`) break the serial dependency chain: while microbatch `A` waits on `dispatch` or `combine` over NVLink and remote direct memory access (RDMA), the GPU's compute SMs execute attention or expert GEMMs for microbatch `B`.
- Within a single batch, waiting for an entire grouped-GEMM kernel to terminate leaves communication links idle until the last tile writes back. Emitting per-block completion signals from inside the producer GEMM allows the `combine` sender to transmit finished token blocks immediately, shrinking the exposed tail after compute ends.

Because GPU communication channels consume SMs, register files, and HBM bandwidth alongside compute kernels, actual overlapped step time exceeds `max(T_compute, T_comm)` whenever SM partitioning starves either side. A waiting consumer kernel that spins across too many SMs can even deadlock or throttle its own producer.

## Method

### Design

Engines expose overlap at two granularities:

- Dual-batch overlap (DBO) partitions an incoming step into two legal microbatches and interleaves their `dispatch`, attention/expert compute, and `combine` phases across dedicated compute and communication streams. Note that a single non-speculative decode request supplies only one token and cannot populate two non-empty microbatches on its own.
- Single-batch overlap (SBO) keeps one batch intact but couples a cooperating expert GEMM producer with a block-pipelined communication consumer so finished expert output tiles begin `combine` transmission before trailing GEMM blocks complete.

In both modes, explicit CUDA events or device memory barriers enforce `dispatch -> expert GEMM -> combine` ordering, and SM allocations are capped so communication warps leave enough SMs for full-wave GEMM tiles.

### Implementation

On mainline DeepEP V2.5 (`93eb6eb2`), asynchronous stream overlap follows four steps:

1. Enqueue asynchronous `dispatch` on the dedicated communication stream, execute independent compute on the main stream, and synchronize only immediately before expert GEMMs read their routed inputs.
2. Read the unpacked expert input rows, routing indices, and communication handle. When host CPU synchronization is disabled (such as inside captured graphs), downstream kernels must read device-side received token counts rather than assuming the entire worst-case preallocated buffer contains valid tokens.
3. Run expert projections and apply router gating weights at the documented compute boundary so mainline `combine` performs a direct sum over incoming expert outputs.
4. Enqueue asynchronous `combine` on the communication stream, overlap any remaining independent branch work, and wait on the completion event before the next residual addition or normalization reads the combined tensor.

In vLLM's DBO architecture (`docs/design/dbo.md`), all data-parallel (DP) ranks coordinate via a collective check to agree on whether to split the step, alternate the two microbatches' phases in lockstep, and capture eligible schedules inside full CUDA graphs; if the second microbatch would be empty, splitting is skipped cleanly. In DeepEP's `antgroup-opt` SBO implementation (PR #483), the expert GEMM writes release signals as each row block completes, while the combine kernel acquire-waits on per-block thresholds, transmits ready blocks immediately, and flags layer completion once all blocks flush.

Mainline DeepEP V2.5 on NVIDIA hardware requires Hopper or newer GPUs, CUDA 13.1+, PyTorch 2.10+, and NCCL 2.32.3+ over intra-node NVLink and inter-node RDMA; `dispatch` accepts BF16 or scaled FP8 activations whereas `combine` consumes BF16. Legacy V1/NVSHMEM branches expose distinct buffer APIs and are not drop-in interchangeable.

## Results and Boundaries

- Structural outcomes: DBO hides cross-rank `dispatch` and `combine` transfers behind independent attention and expert compute when batch concurrency supports two balanced microbatches, while SBO trims exposed `combine` latency on single batches by streaming completed tiles early.
- Trade-offs and boundaries: Both techniques pay synchronization and device-signaling overhead. If communication kernels steal enough SMs to cause GEMM wave quantization, overlapping a larger region can increase total layer time instead of reducing it. In addition, DeepEP V2.5 `main` actively uses GPU SMs for EP dispatch/combine rather than zero-SM background RDMA, SBO PR #483 lives on the `antgroup-opt` branch rather than V2 `main`, and PR #453 remains unmerged at the referenced snapshot, so operators must verify exact branch and batch-size eligibility before assuming overlap is active.

## References

- [DeepEP main branch, commit 93eb6eb2](https://github.com/deepseek-ai/DeepEP/tree/93eb6eb238127e96c6d7a4a625a6dad158348509): V2.5 asynchronous dispatch/combine stream APIs, device receive counts, and Hopper/CUDA/NCCL requirements.
- [vLLM Dual-Batch Overlap (DBO) design doc, commit 6849ca69](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/docs/design/dbo.md): cross-DP split agreement, ping-pong interleaving, and CUDA graph capture rules.
- [DeepEP PR #483 (`antgroup-opt`)](https://github.com/deepseek-ai/DeepEP/pull/483): single-batch block-completion signaling between expert GEMM and combine send.
- [DeepEP PR #453](https://github.com/deepseek-ai/DeepEP/pull/453): related overlap proposal (unmerged at cited snapshot).

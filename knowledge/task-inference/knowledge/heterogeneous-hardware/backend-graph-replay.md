<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Launch Overhead with Backend-Aware Graphs and Streams

During low-batch token generation, host CPU kernel submission often takes longer than actual GPU matrix execution, yet graph capture and multi-stream overlap behave differently across NVIDIA CUDA, AMD ROCm, and MetaX runtimes. Matching graph capture modes, persistent workspace lifetimes, and auxiliary-stream event joins to each vendor's actual communicator implementation prevents silent eager fallbacks and stale-buffer data races. These invariants are grounded in upstream vLLM, NCCL, AMD ROCm, and vLLM-metax source analysis and runtime documentation.

## Motivation

Suppose an inference server decodes a small batch of active requests where each transformer block launches dozens of short normalization, rotary-embedding, attention, projection, and collective kernels. On fast accelerators, individual decode kernels finish in a few microseconds, leaving the GPU idle between kernels whenever the host CPU dispatches them one by one. Execution graphs solve this by recording a sequence of GPU operations once and replaying the entire graph with a single host launch, while auxiliary streams overlap independent branches such as shared mixture-of-experts (MoE) projections.

However, porting a CUDA-graph setup unaltered onto AMD ROCm's Heterogeneous-Compute Interface for Portability (HIP) or MetaX Compute Architecture (MACA) regularly breaks or degrades quietly. Although all three platforms expose similar graph and stream APIs, their collective communication libraries, NVIDIA Collective Communications Library (NCCL), ROCm Communication Collectives Library (RCCL), and MetaX Collective Communications Library (MCCL), impose different rules on multi-communicator capture, internal stream forks, and buffer address stability. Even worse, a single successful warmup pass does not prove replay safety: unjoined auxiliary streams or recycled workspace pointers often surface only as intermittent numerical corruption on subsequent decode steps.

## Principles and Analysis

Launching `n` small kernels eagerly incurs roughly `n * t_launch` of host submission overhead per step. Replaying a captured graph collapses submission cost toward a single graph launch without changing underlying GPU arithmetic. Because static graphs require fixed tensor shapes and memory addresses, replaying a graph captured for bucket size `G` on an actual batch of `M` query tokens (`M <= G`) processes `G - M` padded rows and pins all graph input, output, and scratch buffers in device memory.

For example, replaying a `16`-token captured graph for an actual batch of `9` tokens executes `7` padded rows; the extra padded compute must cost less than the avoided host launch gap for replay to win. Notice also that shape keys must count total query tokens rather than request count alone, because speculative decoding submits multiple verification tokens per request.

When an auxiliary stream runs concurrent work (for instance, `main` prepares layer activations, `aux` computes a shared expert branch, and `main` sums the combined output) correctness inside a captured graph requires two explicit event edges: `main -> aux` before `aux` reads the input buffer, and `aux -> main` before `main` reads the shared-expert output. Every intermediate workspace buffer touched by either stream must remain live and unaliased across the full fork-join span and across repeated replays.

## Method

### Design

Engines should drive capture through a unified graph dispatcher keyed by query-token count, attention-backend capability, and execution phase rather than scattering ad-hoc capture wrappers around individual layers. vLLM decouples torch compilation from hardware graph capture and exposes tiered modes: `FULL_DECODE_ONLY` captures full model passes strictly for uniform decode batches while running prefill eagerly, whereas `FULL_AND_PIECEWISE` combines full decode graphs with piecewise-captured subgraphs around dynamic attention operations. Any batch key outside the captured table falls back cleanly to eager or piecewise execution.

Distributed ranks must enter captured collectives in identical order across all participating devices, including mixed steps where one batch shape hits a captured graph while another takes an eager fallback. Operators must verify vendor-specific library rules rather than assuming cross-vendor parity: for example, NCCL documents specific ordering constraints when capturing multiple communicators inside one graph that do not automatically transfer to RCCL or MCCL.

### Implementation

Safe cross-backend graph capture and multi-stream replay follow five steps:

1. Map the current step's query-token count and attention-backend mode to a supported capture bucket, and allocate persistent device buffers for inputs, outputs, and operator scratch workspaces owned by that bucket.
2. Run warmup iterations to initialize lazy operator states and communicator channels, then record the graph across all ranks in lockstep while keeping every internal stream fork and join anchored inside the captured DAG.
3. On each replay step, copy live batch inputs into the persistent input buffers, zero or mask padded positions (`G - M`) as required by normalization, attention, and MoE routing, and launch the graph; dispatch uncovered shapes directly to the eager or piecewise path.
4. Across auxiliary branches, record an `input_ready` event on `main`, make `aux` wait on `input_ready` before computing and recording `output_ready`, and make `main` wait on `output_ready` before merging results, never sharing scratch memory between `main` and `aux` without an ordering barrier.
5. Keep all graph-registered buffers allocated until explicit graph teardown, slicing outputs back to the `M` valid rows before downstream consumption.

Backend details govern which paths are actually capture-safe: AMD's vLLM optimization guide selects full versus piecewise graph modes per ROCm attention backend, while MetaX's `vLLM-metax` plugin (`cuda_communicator.py`) routes operations such as `all-gather` through its base `ProcessGroup` path rather than a custom direct wrapper, meaning graph compatibility is determined by that underlying communicator call chain.

## Results and Boundaries

- Structural outcomes: Backend-verified graph replay eliminates per-kernel host dispatch bubbles during short decode iterations, while event-synchronized auxiliary streams overlap independent branches without stale reads or workspace corruption.
- Trade-offs and boundaries: Bucket padding (`G - M` rows) wastes matrix compute when batch sizes sit just above a bucket boundary, and preallocated per-bucket workspaces reduce free memory available for the key-value cache. If an unsupported operator forces frequent breaks to eager host synchronization, a single uncovered segment can dominate step time, whereas inserting defensive `synchronize()` calls after every layer destroys stream overlap completely. Always verify graph capture and multi-step numerical parity on the exact vendor runtime, attention backend, and collective library version deployed.

## References

- [vLLM CUDA-graph architecture design, commit 6849ca69](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/docs/design/cuda_graphs.md): compilation vs capture separation, `FULL_DECODE_ONLY`, and `FULL_AND_PIECEWISE` dispatch.
- [NCCL User Guide: Using NCCL with CUDA Graphs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html): rank participation and multi-communicator capture contracts.
- [AMD ROCm vLLM V1 optimization guide](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/optimization/vllm-v1-optimization.html): attention-backend-specific graph mode selection on ROCm.
- [vLLM-metax device communicator (`cuda_communicator.py`), commit cec91763](https://github.com/MetaX-MACA/vLLM-metax/blob/cec91763dbe968fe4478fc066f57ecf5877c3965/vllm_metax/distributed/device_communicators/cuda_communicator.py): MACA plugin communicator routing and base process-group paths.

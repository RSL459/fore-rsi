<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Collective Delays Through Backend-Specific Algorithms and Compute Overlap

Running cross-GPU collective transfers concurrently with matrix multiplications reduces end-to-end layer latency only when communication kernels neither starve compute cores nor stall behind straggler ranks. Selecting backend-specific collective protocols, bounding communication core budgets, and staging layout-compatible buffers across NVIDIA, AMD ROCm, and MetaX fabrics ensures overlap shortens the full serving step rather than slowing both streams. This analysis synthesizes upstream NCCL, RCCL, AMD ROCm, and vLLM-metax communicator implementations and documentation.

## Motivation

Scaling large dense or mixture-of-experts (MoE) models across multiple accelerators with tensor parallelism (TP) or expert parallelism (EP) shifts a growing share of step time from general matrix multiplications (GEMMs) into cross-device collectives (`all-reduce`, `reduce-scatter`, `all-gather`, and `all-to-all`). A natural reaction is to benchmark the collective in isolation, pick the highest-bandwidth ring or tree setting, and place it on a secondary GPU stream alongside compute.

In live serving, that isolated optimum frequently backfires. Collective kernels on NVIDIA CUDA, AMD ROCm, and MetaX Compute Architecture (MACA) (implemented respectively by NCCL, RCCL, and MCCL) execute GPU-resident communication threads on streaming multiprocessors (SMs) or compute units (CUs) and read/write high-bandwidth memory (HBM). An aggressive collective that claims dozens of SMs/CUs can starve a concurrent GEMM of wave slots and HBM bandwidth, making the overlapped pair slower than running them back to back. Moreover, although NCCL, RCCL, and MCCL share similar C APIs, they differ substantially in low-latency protocols, custom low-precision reduction paths (such as AMD Quick Reduce), process-group routing, and graph-capture rules.

## Principles and Analysis

Point-to-point and collective completion time follows a first-order latency-plus-bandwidth relationship:

```text
T_comm ≈ alpha * steps + payload_bytes / beta
```

where `alpha` captures per-hop startup and synchronization latency and `beta` represents effective link bandwidth. Across `p` ranks, a ring `all-reduce` transmits `2 * (p - 1) / p` times the tensor byte size per rank across `2 * (p - 1)` hops. Small decode payloads sit in the `alpha * steps` latency regime, whereas multi-thousand-token prefill tensors sit in the `payload_bytes / beta` bandwidth regime. For concrete scale, a BF16 activation of hidden width `4096` occupies `8,192` bytes (`8 KiB`) for a single decode token, versus `8 MiB` for a `1,024`-token batch, spanning three orders of magnitude in message size across normal serving traffic.

When genuinely independent compute (`T_compute`) overlaps with a collective (`T_comm`), ideal wall-clock time approaches `max(T_compute, T_comm) + T_unoverlapped`. Three effects degrade this bound in practice:

1. Shared SM/CU and HBM contention stretches both `T_compute` and `T_comm` simultaneously.
2. Assigning dependent operations to a second stream provides zero concurrency because device events serialize them anyway.
3. Under skewed MoE expert routing, every rank waits in the collective barrier for the most heavily loaded straggler rank.

## Method

### Design

Keep all distributed collectives anchored inside the engine's communicator owner so every rank enqueues collectives in identical sequence per communicator. Overlap strictly independent computation (such as a parallel shared-expert branch, a non-dependent projection, or a chunked microbatch) and synchronize consumer kernels using device-side events rather than host CPU enqueue order.

Select transport protocols and channel counts according to payload bytes and vendor interconnect capabilities:

- On AMD ROCm, AMD's vLLM V1 optimization guide configures custom Quick Reduce paths for latency-sensitive TP reductions (including optional low-bit quantized transport schedules where numerical accuracy tolerances permit) alongside `all-gather`/`reduce-scatter` EP strategies.
- On MetaX MACA, `vLLM-metax` (`cuda_communicator.py`) dispatches specialized `all-to-all` managers for MoE while routing MACA `all-gather` through its base PyTorch `ProcessGroup` path.
- On NVIDIA CUDA, NCCL protocol selection (`LL`, `LL128`, `Simple`) and SM channel caps govern the balance between small-message latency, peak NVLink/RDMA bandwidth, and compute-SM preservation.

### Implementation

Overlapping a collective on payload `A` with an independent compute branch `B` follows a strict event-ordered lifecycle:

```text
main stream computes and packs contiguous payload A
record event A_ready on main stream
comm stream waits on A_ready
comm stream enqueues collective in identical rank order across communicator
main stream executes independent compute branch B
comm stream records event collective_done
main stream waits on collective_done before merging (A_reduced, B)
release or reuse A's workspace only after final consumer kernel completes
```

For EP `dispatch -> expert GEMM -> combine` pipelines, all ranks (including ranks receiving zero local routed tokens) must preserve identical collective ordering, expert token counts, padding metadata, and inverse-routing indices. When low-bit collective compression (such as INT8/FP8 Quick Reduce) is enabled, the sender packs quantized payloads and block scales prior to transmission and dequantizes the reduced sum before residual accumulation. Always pair CUDA with NCCL, ROCm with RCCL (`rocm-systems/projects/rccl`), and MACA with `vLLM-metax`'s matched MCCL/process-group stack without copying environment flags blindly across vendors.

## Results and Boundaries

- Structural outcomes: Overlapping collectives with genuinely independent branches removes serial link idle time, packing activations directly into communicator-compatible layouts eliminates intermediate transpose copies, and tuning backend protocols (such as Quick Reduce on ROCm or low-channel LL protocols for small decode tensors) lowers small-payload barrier latency.
- Trade-offs and boundaries: Overlap gains vanish or turn negative whenever communication channels steal enough SMs/CUs or HBM bandwidth to slow concurrent GEMMs, when MoE straggler skew dominates barrier arrival time, or when pre-collective packing and quantization cost more than the saved link transfer. Reduced-precision collective transport lowers byte traffic but alters floating-point reduction accuracy and must be validated on model quality benchmarks. Faster isolated collective bandwidth therefore never guarantees a faster end-to-end serving iteration without full-step timing.

## References

- [ROCm RCCL source (`rocm-systems/projects/rccl`), commit f1b316f1](https://github.com/ROCm/rocm-systems/tree/f1b316f12c75430787032e99405834f59a026ae1/projects/rccl): ROCm collective algorithms, topology rings/trees, and CU channel usage.
- [AMD ROCm vLLM V1 optimization guide](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/optimization/vllm-v1-optimization.html): Quick Reduce configuration and ROCm collective tuning for vLLM.
- [vLLM-metax communicator (`cuda_communicator.py`), commit cec91763](https://github.com/MetaX-MACA/vLLM-metax/blob/cec91763dbe968fe4478fc066f57ecf5877c3965/vllm_metax/distributed/device_communicators/cuda_communicator.py): MACA `all-to-all` manager dispatch and base process-group routing.
- [NCCL User Guide: CUDA Graph and Rank Participation Contracts](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html): communicator ordering and stream-event capture rules.

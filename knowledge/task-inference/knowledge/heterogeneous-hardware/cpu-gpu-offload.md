<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Balance Capacity and Latency Through CPU/GPU Placement

Spilling model layers, key-value cache pages, or sparse experts onto host system memory or slower secondary GPUs lets an engine load models and contexts that exceed primary GPU memory, yet naive splits can slow token generation by an order of magnitude. Distinguishing contiguous layer partitioning, streaming PCIe weight prefetch, CPU-resident execution, and heterogeneous tensor sharding separates genuine latency-hiding placements from capacity-only fallbacks. This analysis is grounded in memory-bandwidth bounds and upstream `llama.cpp` and vLLM CPU/multi-GPU documentation.

## Motivation

Suppose a 70B-parameter model or a long-context serving session exceeds the high-bandwidth memory (HBM) of a workstation or mixed-GPU node, while plenty of host dynamic random-access memory (DRAM) or an older companion GPU sits available over Peripheral Component Interconnect Express (PCIe). Moving excess weights or key-value (KV) state into that extra memory makes the model runnable instead of crashing with an out-of-memory error.

However, "making it fit" and "making it fast" obey very different physical bottlenecks. Splitting layers across two mismatched GPUs purely in proportion to their VRAM sizes leaves the fast GPU idling behind the slower GPU or waiting on repeated per-layer collectives. Worse, streaming unresident layer weights from host DRAM across PCIe on every generated token forces gigabytes of bus traffic per decode step, whereas running those offloaded layers directly on the host CPU avoids PCIe weight copies at the cost of DRAM-bandwidth-bound CPU matrix execution. Choosing the right placement requires separating memory feasibility from per-token transfer and compute bounds.

## Principles and Analysis

First, memory feasibility requires every participating device `j` to satisfy:

```text
weights_j + kv_state_j + scratch_workspace_j + graph_buffers_j <= usable_memory_j
```

Meeting this inequality guarantees capacity, not balanced execution speed. Execution latency depends on which offload mechanism runs:

- Contiguous sequential layer partitioning assigns whole blocks of consecutive transformer layers (along with their local KV caches) to separate GPUs or to the host CPU. Only compact inter-layer activation tensors cross the PCIe boundary at partition edges, so total step time equals the sum of partition execution times plus a handful of small activation transfers.
- Streaming weight offload keeps compute on the GPU while copying `S` bytes of unresident weights over a link of sustained bandwidth `B` on every forward step, imposing a hard transfer floor of `S / B` per token. For concrete scale, streaming `4 GiB` of weights over a `32 GiB/s` PCIe Gen4 x16 link adds at least `125 ms` to every single generated token before counting GPU compute or stream synchronization, unless a large batch or long prefill amortizes that copy across many tokens.
- Heterogeneous tensor parallelism shards every individual layer across multiple GPUs, enabling concurrent intra-layer execution at the cost of two cross-device collective reductions per layer and strict slowest-shard pacing.

## Method

### Design

When expanding memory capacity is the primary goal (especially across asymmetric GPUs or CPU+GPU hosts) contiguous layer placement minimizes cross-link boundary crossings by keeping each layer's weights and KV cache colocated on its executing device. Tensor splitting across multiple GPUs pays off only when all participating GPUs share compatible kernel architectures, fast peer interconnects, and shard-aligned dimensions so parallel compute savings exceed per-layer reduction overhead.

In upstream `llama.cpp` (`docs/multi-gpu.md`), layer-split mode (`--split-mode layer`) partitions contiguous layers across GPUs (and optional CPU layers via `-ngl`) according to device split proportions, whereas its experimental row/tensor split mode requires supported GPU architectures with FlashAttention enabled, excludes quantized KV cache formats in the referenced documentation, and performs no automatic speed-based fitting (with tuning notes focused on CUDA rather than ROCm HIP/RCCL defaults). For CPU-resident execution, vLLM's CPU backend binds worker processes to non-uniform memory access (NUMA)-local DRAM nodes and dispatches architecture-matched matrix instruction-set extensions (such as AMX or AVX-512 BF16/VNNI).

### Implementation

For contiguous sequential CPU/GPU or multi-GPU layer placement:

1. Budget per-device memory across static weights, target-context KV/recurrent state, operator scratch workspaces, and captured graph buffers, then map contiguous layer ranges into each device's budget.
2. Convert and pin each layer's weights once in its owning backend layout; for CPU-resident partitions, allocate weights and KV pages on the worker's local NUMA node and pin dedicated physical CPU cores away from host I/O threads.
3. Run each contiguous partition to completion, copy only the boundary activation tensor to the next device, synchronize on the copy-completion event, and proceed through the final sampling stage.

When GPU streaming weight offload is used instead of CPU-resident compute, preallocate double-buffered GPU staging slots and page-locked (pinned) host DRAM buffers: enqueue layer `l + 1`'s host-to-device weight DMA on a dedicated transfer stream while the compute stream executes layer `l`, guard compute entry with a `weight_ready` event, and guard staging-slot overwrite with a `last_compute_use` event. Remember that sequential layer placement and intra-layer tensor sharding have incompatible state layouts and collective contracts and cannot be swapped without reinitializing weights and KV caches.

## Results and Boundaries

- Structural outcomes: Contiguous GPU/CPU layer partitioning and NUMA-pinned CPU execution unlock models and context lengths beyond single-GPU HBM while restricting PCIe traffic to kilobyte-scale activations, and double-buffered asynchronous DMA hides weight-streaming transfers during compute-heavy prefill batches.
- Trade-offs and boundaries: During low-batch decode, streaming gigabytes of unresident weights over PCIe hits the `S / B` bandwidth floor regardless of double-buffering because GPU compute finishes far faster than PCIe DMA, while CPU-resident layers remain capped by host DDR bandwidth. Weight quantization shrinks `S` and host DRAM reads only when the target CPU ISA or GPU kernel natively executes that quantized format without expensive on-the-fly dequantization copies. Always report capacity expansion separately from per-token latency: making a larger model fit at slower generation speed is a capacity trade-off, not a latency speedup.

## References

- [llama.cpp multi-GPU execution guide, commit 77c4540](https://github.com/ggml-org/llama.cpp/blob/77c4540ce4667f4577753fe034a3a8042f510b8f/docs/multi-gpu.md): contiguous layer splits versus experimental tensor-split prerequisites and KV quantization restrictions.
- [vLLM CPU installation and tuning guide](https://docs.vllm.ai/en/latest/getting_started/installation/cpu/): CPU ISA selection, data types, NUMA memory binding, and thread pinning.
- [llama.cpp token-generation performance tips, commit 77c4540](https://github.com/ggml-org/llama.cpp/blob/77c4540ce4667f4577753fe034a3a8042f510b8f/docs/development/token_generation_performance_tips.md): CPU/GPU offload bottleneck analysis (illustrative timings reflect historical hardware snapshots rather than current GPU baselines).

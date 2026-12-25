<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce TP Synchronization Through Shape-Aware Collective Selection

Tensor parallelism inserts two cross-GPU synchronization barriers into every transformer block, and the fastest transport shifts dramatically between small latency-bound decode payloads and large bandwidth-bound prefill tensors. Dispatching collective algorithms dynamically by message shape, hardware peer topology, and graph-registered memory addresses cuts exposed barrier time across both serving phases. This guidance is derived from upstream vLLM custom-communicator source analysis and bandwidth-latency modeling.

## Motivation

Splitting a large language model with tensor parallelism (TP) divides attention and feed-forward weight matrices across GPUs so each rank stores a fraction of the parameters and computes smaller local general matrix multiplications (GEMMs). In exchange, every transformer layer must synchronize partial activation sums twice, once after self-attention output projection and once after the feed-forward down-projection.

No single collective implementation performs well across an entire serving workload. During low-batch autoregressive decode, a layer might reduce just a few kilobytes of activation data (`1` to `16` tokens), where NVIDIA Collective Communications Library (NCCL) ring startup latency and host/buffer staging dominate total layer runtime. During long-prompt prefill, the exact same layer reduces tens of megabytes (`2,048+` tokens), saturating interconnect bandwidth where custom low-latency peer-to-peer (P2P) one-shot kernels waste redundant traffic. Widening TP blindly without matching the collective algorithm and buffer registration strategy to actual tensor shapes and hardware fabrics can leave GPUs spending more time in barriers than in matrix compute.

## Principles and Analysis

In Megatron-style TP, a column-parallel linear projection produces disjoint slices of output features without communication, followed by a row-parallel linear projection that computes partial sums over disjoint slices of input features. Ranks combine those partial sums in one of two ways:

- `all-reduce` sums the partials and leaves a full replicated `[T, H]` activation tensor on every rank.
- `reduce-scatter` sums partials while partitioning the token dimension so each rank retains only `T / p` rows (for example ahead of sequence-parallel layer normalization), paired with a later `all-gather` when full replicated rows are needed again. Because `reduce-scatter` changes downstream tensor ownership, an engine cannot swap `all-reduce` for `reduce-scatter` unless the consuming operator explicitly expects sequence-sharded inputs.

For `T` tokens, hidden dimension `H`, and element width `s` bytes, a replicated activation occupies `B = T * H * s` bytes. Across `p` ranks, a bandwidth-optimal ring `all-reduce` transfers `2 * (p - 1) / p * B` bytes per rank over `2 * (p - 1)` sequential steps. While ring algorithms minimize byte volume when `B` is large, their `O(p)` hop count penalizes tiny payloads (`T = 1`), where direct P2P inter-process communication (IPC) reads or hardware NVLink multicast (`multimem`) finish in one or two hops despite higher aggregate link reads.

## Method

### Design

The distributed execution layer selects the collective path at each producer-consumer boundary using known runtime tensor shape, output ownership (`replicated` vs `sequence-sharded`), accumulation data type, and physical peer reachability. Crucially, physical domains must not be conflated: single-node PCIe/NVLink IPC pointers are distinct from multi-node NVLink (MNNVL) fabric memory, and standard multi-node InfiniBand clusters do not support NVLink hardware multicast.

When deterministic batch-invariant numerics are enabled, dynamic shape-triggered algorithm switching must be locked down because floating-point reduction order differs across tree, ring, P2P, and multicast kernels. In addition, collective bucketing may coalesce multiple independently ready tensors, but can never fuse reductions separated by a dependent nonlinear operator such as RMSNorm or SiLU.

### Implementation

vLLM's device communicator stack (`vllm/distributed/device_communicators/custom_all_reduce.py` and sibling MNNVL communicators) evaluates five checks per collective:

1. Resolve the required collective semantic (`all-reduce`, `reduce-scatter`, or `all-gather`) from the producer and consumer layers' sharding contract.
2. Verify data-type support, pointer byte alignment, tensor contiguity, world size `p`, GPU architecture capability, and verified P2P or MNNVL multicast buffer initialization.
3. Enforce implementation-specific rank caps and buffer registration: vLLM's legacy IPC custom `all-reduce` rejects group sizes above `8` ranks even when the surrounding communicator object manages larger groups for other collectives. During eager execution, unregistered activations copy into pre-registered IPC staging buffers, whereas CUDA-graph capture registers the persistent graph tensor addresses directly to eliminate extra staging copies.
4. On MNNVL-capable systems running `reduce-scatter` or `all-gather`, dispatch among Lamport low-latency signaling, low-streaming-multiprocessor (`multimem`) hardware multicast, or standard NCCL according to payload byte thresholds, unless batch-invariant mode disables dynamic switching.
5. Launch the selected kernel on the active compute/communication stream and hold input/staging buffers alive until device completion before downstream layers overwrite or consume them.

Note that FP16, BF16, FP32, and dequantized INT8/FP8 GEMM outputs carry different accumulation precision behaviors across custom P2P and multicast instructions and must match each kernel's verified dtype table.

## Results and Boundaries

- Structural outcomes: Dispatching custom IPC or MNNVL multicast kernels on small decode payloads cuts multi-hop barrier latency, switching back to bandwidth-efficient ring/tree NCCL on large prefill batches prevents link amplification, and registering CUDA-graph tensor pointers removes eager host/device staging copies.
- Trade-offs and boundaries: Increasing TP degree shrinks per-GPU weight footprint and local GEMM latency, but adds fixed per-layer synchronization floors that eventually make single-token decode latency-bound. Coalescing reductions into larger buckets saves kernel launches at the cost of delaying the earliest consumer and extending buffer residency. Across multiple servers without MNNVL, replacing cross-node TP with [pipeline parallelism](pipeline-microbatch-balance.md) trades per-layer barrier latency for multi-stage microbatch scheduling.

## References

- [vLLM custom all-reduce communicator (`vllm/distributed/device_communicators/custom_all_reduce.py`), commit 6849ca69](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/distributed/device_communicators/custom_all_reduce.py): P2P IPC eligibility, 8-rank cap, and CUDA-graph pointer registration.
- [vLLM parallelism and scaling guide, commit 6849ca69](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/docs/serving/parallelism_scaling.md): intra-node TP sizing and interconnect guidance.
- Related entry: [pipeline microbatch balance](pipeline-microbatch-balance.md).

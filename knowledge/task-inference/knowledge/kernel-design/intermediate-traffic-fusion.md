<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Intermediate Traffic Through Layout-Aware Operator Fusion

In transformer inference layers, chains of lightweight elementwise, normalization, rotary-embedding, and layout-reshape operations frequently spend far more wall-clock time reading and writing intermediate tensors to GPU global memory than performing arithmetic. Fusing adjacent operators along compatible thread-register and shared-memory layouts eliminates intermediate global-memory round-trips and kernel-launch gaps without degrading surrounding matrix-multiply efficiency. This entry is backed by source analysis of vLLM v0.31.0 compiler fusion passes, NVIDIA CUTLASS epilogue design, and PyTorch custom-operator graph contracts.

## Motivation

Between the large dense matrix multiplications of a modern transformer block sit tight sequences of smaller operations: splitting packed `QKV` projections into query, key, and value tensors, reshaping hidden vectors into attention heads, applying per-head root-mean-square layer normalization (RMSNorm), rotating query and key pairs with rotary position embeddings (RoPE), quantizing or casting activations, and transposing layouts for attention kernels. Individually, each of these short kernels performs only a handful of floating-point operations per element.

Executed eagerly as separate PyTorch operators, however, every boundary between two tiny kernels forces the GPU to write the entire intermediate activation tensor out to high-bandwidth memory (HBM) or L2 cache, return control to the CUDA stream dispatcher, launch the next kernel, and read the exact same bytes right back into Streaming Multiprocessor (SM) registers. During latency-sensitive decode steps or high-throughput medium batches, those back-to-back launch gaps and memory round-trips easily exceed the arithmetic cost of the operators themselves. Conversely, naively stuffing mismatched operations into a surrounding general matrix multiply (GEMM) kernel without respecting warp-lane data layouts or register pressure can force expensive shared-memory shuffles or spill registers, slowing down the dominant GEMM by more than the eliminated memory pass saved.

## Principles and Analysis

Eliminating an intermediate materialization boundary between a producer and consumer over an `N`-element tensor stored at `s` bytes per element removes `N * s` bytes of logical writes plus `N * s` bytes of logical reads, roughly `2 * N * s` bytes of logical memory traffic, along with one kernel-launch boundary. How much physical HBM bandwidth that saves depends on working-set size relative to L2 cache: large prefill tensors spill to HBM and recover full DRAM bandwidth savings, whereas tiny single-token decode tensors often hit in L2 cache and benefit primarily from eliminating kernel-launch latency and L2 read/write port traffic.

Profitable kernel fusion must also satisfy layout compatibility and resource bounds across the boundary:

- Warp and register layout alignment: Tensor Core matrix instructions leave output fragments distributed across warp lanes in hardware-specific register tiles rather than contiguous row-major order. Epilogue fusions (as in CUTLASS) apply point-wise scaling or activation functions directly in fragment registers before staging through shared memory for coalesced global stores, whereas cross-lane reductions (like RMSNorm over head dimension `d_head`) or paired-coordinate rotations (NeoX half-split vs. interleaved RoPE) require all participating coordinates of a head to reside inside the same warp or thread block.
- Live-range and occupancy budget: fusing extra state or weight loads into a kernel widens live register ranges and shared-memory footprints; if extra registers drop a compute-bound GEMM below critical SM occupancy, net layer latency worsens.

## Method

Effective operator fusion pairs layout-matched native kernels with compiler graph-pattern passes that preserve functional aliasing and surrounding compiler optimizations.

### Design

Rather than invoking opaque custom kernels eagerly in Python, which prevents `torch.compile` from inspecting or normalizing view/reshape sequences around them, upstream vLLM v0.31.0 applies pattern-matched post-tracing graph passes. A concrete production example is fused per-head Q/K RMSNorm plus RoPE operating directly on a packed `QKV` projection tensor (used in architectures such as Qwen3 and Gemma-family variants with QK-norm): queries `Q` and keys `K` undergo per-head RMSNorm and positional rotation in a single kernel launch over the packed buffer while leaving value slices `V` untouched in place.

To preserve sound graph semantics when substituting an in-place mutating CUDA kernel into a functional FX compiler graph, the fusion pass wraps the native custom operator via PyTorch's `auto_functionalized` higher-order operator. That wrapper presents a pure functional tensor return value to downstream Inductor passes while letting the underlying runtime reuse the physical packed `QKV` buffer safely whenever alias and consumer liveness checks permit.

### Implementation

The unfused subgraph pattern matched and replaced by vLLM's `qk_norm_rope_fusion.py` pass corresponds logically to:

```text
// Unfused graph sequence (multiple views, kernels, and intermediate writes)
q, k, v = split_packed_qkv(qkv)
q_heads, k_heads = reshape_to_heads(q), reshape_to_heads(k)
for h in q_and_k_heads:
    normed = h * rsqrt(mean(h * h) + eps) * rms_weight
    rotated = apply_rope(normed, positions, cos_sin_cache, is_neox)
return rotated_q, rotated_k, unchanged_v

// Fused pattern-pass replacement
qkv_updated = auto_functionalized(fused_qk_norm_rope_inplace, qkv, q_weight, k_weight, positions, cos_sin_cache, eps)
return split_packed_qkv_views(qkv_updated)
```

Before replacing a candidate subgraph, vLLM's pattern matcher canonicalizes equivalent `view`/`reshape`/`slice` chains and verifies strict hardware support guards: FP16 or BF16 activation types, head widths of 64, 128, or 256, RMSNorm epsilon of `1e-5` or `1e-6`, and either NeoX-style (half-rotated) or interleaved rotary conventions. When a subsequent consumer (such as paged-attention cache insertion or FlashAttention) accepts the packed strided views directly, no secondary contiguous copy is needed; if any parallel graph branch still reads the un-rotated pre-norm tensor, functionalization preserves a clean copy so consumers never see corrupted mutated inputs.

## Results and Boundaries

- Measured outcome: Replacing split-reshape-RMSNorm-RoPE subgraphs with a single layout-matched packed-QKV kernel eliminates intermediate Q/K norm activation writes/reads (`2 * (N_Q + N_K) * s` logical bytes) and collapses multi-kernel launch chains into one fused call across supported FP16/BF16 head widths (64, 128, 256) in vLLM v0.31.0.
- Trade-offs and boundaries: Fusion pays off only when intermediate memory traffic or launch latency actually bottlenecks the sequence, and only when TorchInductor does not already fuse the exact same elementwise chain automatically. Over-fusing heavy multi-pass reductions into an adjacent dense GEMM epilogue can inflate register counts and degrade Tensor Core tile throughput, and optimal fusion boundaries differ between latency-bound small-batch decode (where launch elimination dominates) and bandwidth/compute-bound large-batch prefill (where DRAM traffic and SM occupancy dominate). Any unsupported head dimension, custom epsilon, or unaligned stride falls back cleanly to the unfused compiled path.

## References

- [vLLM `qk_norm_rope_fusion.py` at `db9527a`](https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/compilation/passes/fusion/qk_norm_rope_fusion.py) and [vLLM compiler fusion passes directory at `db9527a`](https://github.com/vllm-project/vllm/tree/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/compilation/passes/fusion): graph canonicalization, head-geometry/dtype guards, and `auto_functionalized` packed-QKV replacement in vLLM v0.31.0.
- [NVIDIA CUTLASS Efficient GEMM guide](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md): warp-fragment register layouts, shared-memory epilogue staging, and coalesced output stores.
- [PyTorch Custom C++ and CUDA Operators guide](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html): schema registration, mutation/alias annotations, and `auto_functionalized` compiler lowering.

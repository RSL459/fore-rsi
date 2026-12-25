<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Parallelize KDA Prefill with Chunked Recurrence

Running channel-gated linear attention step by step across thousands of prompt tokens starves GPU Tensor Cores during prefill, even though single-token state updates fit autoregressive decode naturally. Reformulating Kimi Delta Attention (`KDA`) into fixed-size intra-chunk matrix multiplications paired with sequential inter-chunk boundary handoff converts long-prompt prefill into high-utilization Tensor Core work while preserving exact constant-size decode state. This formulation is backed by the Kimi Linear architectural paper and Flash Linear Attention (`FLA`) kernel source analysis.

## Motivation

Linear and recurrent attention layers replace a growing per-token key-value (`KV`) cache with a fixed-size state matrix `S` per sequence and head. During single-token decode, updating `S` once per generated token keeps memory footprint independent of context length. During a 16K- or 64K-token prompt prefill, however, executing that same recurrence literally (reading `S`, applying decay, computing a prediction residual, and writing `S'` back one token after another) creates a serial dependency chain of tens of thousands of tiny vector-matrix operations.

On modern GPUs built around wide matrix multiply-accumulate (`MMA`) Tensor Cores, sequential token-by-token recurrence leaves arithmetic units nearly idle and makes prefill far slower than standard FlashAttention. Simply dropping the state-dependent residual term to parallelize prefill like basic additive linear attention ruins language modeling quality because repeated keys pile up unchecked, whereas scalar-decay delta networks (`GDN`) apply one uniform forget gate across an entire head and cannot retain long-term channels alongside rapidly updated local channels. Kimi Delta Attention (`KDA`) solves both problems by pairing per-channel forget gates with an algebraically exact chunked matrix decomposition for prefill.

## Principles and Analysis

For a key-first recurrent state matrix `S[K, V]`, normalized key column vector `k` and output-scaled query column vector `q` of length `K`, value `v`, residual `r`, and output `o` of length `V`, per-channel decay vector `alpha[K]`, and scalar write strength `beta`, single-step KDA updates state as:

```text
A  = diag(alpha)
Sd = A * S
r  = v - transpose(Sd) * k
S' = Sd + beta * k * transpose(r)
o  = transpose(S') * q
```

Substituting `r` yields the compact transition `S' = (I - beta * k * k^T) * A * S + beta * k * v^T`. Subtracting the predicted value `transpose(Sd) * k` implements the delta rule: writing an existing key updates its associated value toward `v` instead of accumulating unbounded additive memory. Meanwhile, channel-wise decay `A = diag(alpha)` allows heterogeneous timescales inside a single head: for example, `alpha = [0.99, 0.10]` preserves row 0 across long spans while rapidly resetting row 1, which scalar-decay Gated DeltaNet (`GDN`) cannot express within one head. Crucially, diagonal decay `A` must be applied before computing the residual `r` because `diag(alpha)` generally does not commute with the rank-1 projector `k * k^T`.

## Method

To parallelize prefill without altering this exact recurrence, KDA partitions an input sequence into fixed-size chunks (such as `32` or `64` tokens). Inside each chunk, unrolling `(I - beta_t * k_t * k_t^T) * diag(alpha_t)` produces cumulative diagonal decays combined with a causal strictly lower-triangular system of rank-1 Householder-like corrections. Solving that small triangular system yields auxiliary chunk matrices (`WY`-style representations) so all token outputs and intra-chunk key-value contributions run as parallel matrix multiplications (`GEMMs`) on Tensor Cores, while only the `[K, V]` state matrix at each chunk boundary passes sequentially to the next chunk. Once prefill finishes, decode switches seamlessly to a fused single-token recurrent kernel using the exact same state orientation and scaling.

This execution path requires checkpoints trained with KDA weights. In the Kimi Linear hybrid architecture, three KDA layers alternate with one global Multi-head Latent Attention (`MLA`) layer, meaning total serving memory still grows slowly via the MLA layers even though the KDA layers hold fixed-size state.

Concrete prefill-to-decode execution proceeds in four steps:

1. Project and normalize queries `Q` and keys `K`, compute values `V`, and evaluate per-channel decay gates and scalar `beta` according to the model's projection and gating rules.
2. Pack variable-length batch prompts without padding via cumulative sequence lengths (`cu_seqlens`), compute cumulative log-space channel decays inside each chunk, and assemble the causal triangular correction matrix.
3. Invert the chunk-local triangular dependency system, combine intra-chunk parallel matrix products with the incoming chunk-boundary state to emit all token outputs, and materialize the chunk's outgoing `[K, V]` state.
4. Advance sequentially across chunk boundaries until prompt completion, then pass the final FP32/BF16-compatible state tensor directly into the fused single-step recurrent decode kernel.

In the pinned Flash Linear Attention (`FLA`) repository (`fla/ops/kda/chunk.py` and `fla/ops/kda/fused_recurrent.py` at commit `1fe52b5d05c53601885610fab3d39157647d836d`), the chunk kernel supports chunk sizes `32` or `64` and key head dimensions `K <= 256`. Initial state tensors use `FP32` while activations commonly use `BF16`, with default tensor layout `[N, HV, K, V]` (plus an optional value-first layout). Callers must distinguish pre-computed log-space gates from raw gates transformed in-kernel and post-sigmoid `beta`. Furthermore, FLA's public recurrent wrapper does not expose every lower-level paged slot-indexing or speculative accepted-token argument, leaving continuous-batching slot management to the serving engine.

## Results and Boundaries

- Execution trade-off: chunked recurrence eliminates `O(L)` serial kernel steps during prefill in favor of Tensor Core GEMMs and `L / chunk_size` sequential state handoffs, while retaining fixed per-request KDA memory independent of prompt length.
- Operational boundaries: chunking allocates temporary workspace for cumulative log-decays and triangular auxiliary matrices during prefill, and decode remains memory-bandwidth-bound because every active request still reads and updates its `[K, V]` state matrix per step. Ragged `cu_seqlens` packing is required so packed prompts do not bleed recurrent history across request boundaries. Separate CUDA and Ascend kernel implementations exist in FLA with distinct tile schedules. Finally, while [replay buffers](state-write-replay.md) reduce decode state-write HBM traffic for scalar-decay GDN layers, scalar-decay replay formulas do not directly carry over to KDA's non-commuting per-channel decay gates.

## References

- [Kimi Linear, 2025-10-30, v1](https://arxiv.org/html/2510.26692v1): KDA recurrence, diagonal-plus-low-rank chunk execution, and hybrid architecture.
- [FLA chunk API at `1fe52b5d05c53601885610fab3d39157647d836d`](https://github.com/fla-org/flash-linear-attention/blob/1fe52b5d05c53601885610fab3d39157647d836d/fla/ops/kda/chunk.py): gate contracts, state precision, packing, and chunk restrictions.
- [FLA fused-recurrent implementation at the same revision](https://github.com/fla-org/flash-linear-attention/blob/1fe52b5d05c53601885610fab3d39157647d836d/fla/ops/kda/fused_recurrent.py): update order, state orientation, and public/lower-level API distinction.

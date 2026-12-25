<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Accelerate LoRA Inference with Compact Tiles and Split-K

Batched multi-adapter kernels such as Punica and S-LoRA let multiple low-rank adaptation (LoRA) tenants share a single dense base matrix multiplication, yet unequal packed QKV slice widths still launch thousands of idle thread blocks during expand projections while small decode batches starve GPU streaming multiprocessors during shrink reductions. Flattening expand launches over valid slice tiles only and enabling shape-gated split-K reductions on narrow decode batches cut low-rank kernel overhead in its launch- and parallelism-limited regimes. This entry is backed by source analysis of merged SGLang kernel implementations (PR #41951), vLLM Triton LoRA operators, and S-LoRA design principles.

## Motivation

When an inference server runs multiple LoRA adapters concurrently over one shared base model, every adapted linear layer computes `Y = X W^T + s_i (X A_i^T) B_i^T` for rows belonging to adapter `i`. Systems built on Punica and S-LoRA batch the expensive base general matrix multiply (`X W^T`) across all requests at once, then apply adapter updates through two specialized grouped segmented matrix-vector/matrix kernels: a shrink pass (`Z = X A_i^T`) projecting wide hidden activations `h` down to tiny rank `r` (such as 8 to 64), followed by an expand pass (`Z B_i^T`) projecting rank `r` back out to output width `o`.

On modern grouped-query attention (GQA) architectures such as Llama-3 or Qwen2.5, naive grid construction in those two low-rank kernels hits two concrete hardware inefficiencies. First, engines pack query, key, and value projections (`Q`, `K`, `V`) into one fused low-rank launch even though `Q` has a much wider output dimension than `K` and `V` (for instance, 4096 columns for `Q` versus 1024 columns each for `K` and `V`). Sizing a rectangular 2D CUDA/Triton expand grid to `max(width_Q, width_K, width_V)` spawns large swaths of thread blocks over out-of-bounds `K` and `V` columns that do nothing except wake up on an SM, check bounds, and exit immediately, wasting hardware block-scheduler throughput. Second, during small-batch decode (`m` = 1 to 16 tokens) with small rank `r` (such as 32) and large hidden reduction dimension `h` (4096 or 12288), a standard shrink kernel creates only `ceil(m / BM) * ceil(r / BN)` thread blocks (often fewer than a dozen blocks across more than a hundred GPU SMs) leaving most of the GPU completely idle during the `h`-dimension reduction. SGLang PR #41951 (`c0584cf`) eliminates empty expand blocks via host-precomputed compact tile tables and exposes an opt-in split-K shrink kernel for narrow decode shapes.

## Principles and Analysis

Consider input activations `X` of shape `[m, h]`, shared base weights `W` of shape `[o, h]`, and per-adapter low-rank factors `A_i` of shape `[r_i, h]` and `B_i` of shape `[o, r_i]` scaled by `s_i` (with unadapted base-model rows skipping both low-rank stages).

- Compact expand tiling: for a packed `N`-slice output (such as 3 slices `[o_Q, o_K, o_V]`) tiled at block width `BN`, a naive rectangular grid launches `3 * ceil(max(o_Q, o_K, o_V) / BN)` column programs per row chunk, whereas only `ceil(o_Q / BN) + ceil(o_K / BN) + ceil(o_V / BN)` column tiles correspond to real output elements. Because slice widths are static model constants known on the CPU before launch, precomputing exact flat tile-to-slice indices avoids launching dead blocks without adding any device-to-host synchronization.
- Split-K shrink reduction: in `Z = X A_i^T`, output coordinates `(m, r_i)` are tiny during decode while reduction length `h` is large. Partitioning `h` into `K_splits` independent chunks multiplies active thread-block parallelism by `K_splits`, keeping SMs busy reading `X` and `A_i` slices concurrently. That extra parallelism is not free: each split writes an FP32 partial buffer of shape `[K_splits, m_live, r]` to global memory, followed by a second reduction kernel that sums across `K_splits` and casts back to BF16/FP16. Consequently, split-K wins only when `m * r` is small enough that baseline SM starvation outweighs scratch-buffer memory traffic and the extra kernel launch.

## Method

Compact expand grids and conditional split-K shrink integrate cleanly behind existing chunked segmented-GMV (`csgmv`) dispatchers without altering trained PEFT/LoRA checkpoints or base GEMM execution.

### Design

Before launching the expand kernel for packed projections, the runtime maps flat 1D tile IDs directly to `(slice_id, local_col_offset)` using CPU-known slice boundaries, guaranteeing every launched Triton program performs live output accumulation. For the shrink pass, split-K partitioning writes FP32 partial accumulations and restricts the final cross-split reduction strictly to live active token rows and active rank columns so uninitialized CUDA Graph padding slots are never read or accumulated.

Because split-K trades extra HBM scratch traffic and launch overhead for SM occupancy (and alters floating-point summation associativity slightly) upstream SGLang gates it conservatively behind `SGLANG_ENABLE_LORA_CSGMV_SPLIT_K=1`. When enabled, automatic selection activates only on empirically validated decode shapes (BF16 precision, rank 32, hidden reduction widths 4096 or 12288, and matched tile sizes) and automatically falls back to single-pass shrink whenever deterministic batch-invariant mode is requested or batch sizes grow large.

### Implementation

Within one adapted transformer projection, kernel execution proceeds as follows:

```text
Y = dense_base_gemm(X, W)
group live non-base token rows by adapter_id and build compact_slice_tiles(slice_offsets)

for group in active_adapter_groups:
    if split_k_enabled_and_matches_policy(group.shape, X.dtype, deterministic_mode):
        fp32_partials = csgmv_shrink_split_k(X, A, group, accumulate_dtype=FP32)
        Z = reduce_live_rows_and_ranks(fp32_partials).cast(X.dtype)
    else:
        Z = csgmv_shrink_direct(X, A, group)

    csgmv_expand_compact_grid(Z, B, Y, group, compact_slice_tiles, scale=group.scale)
return Y
```

Standard HuggingFace PEFT adapter checkpoints run directly with no weight conversion; under tensor parallelism (`TP > 1`), local hidden and slice dimensions shrink proportionally per GPU rank, shifting which layers match width thresholds. Upstream contributor benchmarks validate PR #41951 on NVIDIA H200 GPUs. For comparison, vLLM's Triton `lora_shrink_op.py` similarly accumulates in FP32 over FP16/BF16 activations and adapter weights (note that running a quantized FP8/INT4 base model still executes LoRA branches in FP16/BF16 unless a dedicated quantized-adapter kernel is used).

## Results and Boundaries

- Measured outcome: Flattening packed-slice expand grids eliminates 100% of out-of-bounds `K`/`V` thread-block launches on GQA packed QKV projections with zero numerical change, while shape-gated split-K shrink (merged in SGLang PR #41951 at commit `c0584cf` and validated on H200) increases SM utilization on small-batch BF16 rank-32 decode reductions at hidden widths 4096 and 12288.
- Trade-offs and boundaries: Split-K shrink degrades throughput if forced onto large prefill batches where baseline `(m, r)` tiles already fill GPU SMs, because extra FP32 partial-buffer writes and the secondary reduction launch add pure overhead; hence its narrow shape gating and opt-in environment flag. Changing summation tree order across `K` splits introduces standard floating-point non-associativity within BF16/FP16 tolerances, so bitwise-deterministic runs must keep split-K off. Finally, by Amdahl's law, accelerating `shrink` and `expand` speeds up only the low-rank delta fraction of each layer; dense base GEMMs, attention KV bandwidth, and adapter metadata preparation continue to bound end-to-end token latency.

## References

- [SGLang PR #41951](https://github.com/sgl-project/sglang/pull/41951) (merged 2026-10-13 as `c0584cf9afefdb4a3004a57af8b1aec501d44a4a`, PR head `a7deef700821501c37fd1de266d4f1f42848d23a`): [chunked_sgmv_shrink.py](https://github.com/sgl-project/sglang/blob/c0584cf9afefdb4a3004a57af8b1aec501d44a4a/python/sglang/kernels/ops/lora/dense/chunked_sgmv_shrink.py) and [chunked_sgmv_expand.py](https://github.com/sgl-project/sglang/blob/c0584cf9afefdb4a3004a57af8b1aec501d44a4a/python/sglang/kernels/ops/lora/dense/chunked_sgmv_expand.py) compact-grid and split-K implementations.
- [SGLang LoRA documentation](https://docs.sglang.io/advanced_features/lora.html) (`main` at `e9400c5`) and [SGLang PR #42299](https://github.com/sgl-project/sglang/pull/42299) (merged 2026-10-03): CSGMV backend selection, CUDA Graph constraints, and LoRA kernel package layout.
- [vLLM `lora_shrink_op.py` at `6849ca6`](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/lora/ops/triton_ops/lora_shrink_op.py): grouped Triton shrink kernel and FP32 accumulation semantics.
- [S-LoRA, arXiv:2311.03285v1](https://arxiv.org/html/2311.03285v1): unified paging and batched heterogeneous-rank LoRA kernel background.

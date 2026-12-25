<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Multimodal Padding and Waiting Through Compatible Batching

Multimodal serving traffic mixes requests with vastly different image resolutions, video durations, classifier-free guidance modes, and adapter weights, causing strict first-in-first-out (FIFO) batching either to waste compute on zero-padding or to stall behind incompatible head-of-line requests. Grouping compatible requests from a bounded lookahead window and packing variable-length token sequences with isolated attention masks improves tensor utilization while preventing starvation of rare request shapes. This entry draws on model architecture analysis from Qwen2.5-VL, upstream vLLM-Omni diffusion execution documentation, and recent encoder scheduling evaluations.

## Motivation

In text-only language model decode steps, every active request typically contributes one token of identical hidden width, making batch size a reasonable proxy for compute load. Multimodal workloads break that uniformity completely. In a vision-language model (VLM) using dynamic native resolution, a small thumbnail icon might produce 256 visual patch tokens while a full-page document scan in the very next request produces 4,096 tokens. In diffusion image and video serving, concurrent requests can differ simultaneously in spatial aspect ratio, frame count, denoising step schedule, classifier-free guidance (CFG) mode, and active low-rank adaptation (LoRA) weights.

A naive FIFO scheduler hits two immediate bottlenecks under heterogeneous traffic. First, if it batches variable-resolution visual inputs by rectangular padding up to the largest item in the batch, GPU streaming multiprocessors spend a large share of cycles multiplying dummy padding zeros. Second, if a pipeline requires uniform latent dimensions or matching LoRA adapters within each execution wave, a single unusual request at the front of a strict FIFO queue blocks five compatible standard-resolution requests right behind it, collapsing effective batch size to 1. Compatible shape-aware batching and sequence packing address these losses by scanning past head-of-line mismatches within an age bound and concatenating variable-length sequences flatly without cross-request contamination.

## Principles and Analysis

When `n` variable-length visual items with token counts `V_1, ..., V_n` are padded into a dense rectangular `[n, max_i V_i, d]` tensor, useful element utilization is only:

```text
U = (Σ_i V_i) / (n * max_i V_i)
```

Pairing just one 256-token image with one 1024-token image drops rectangular utilization to `U = 1280 / 2048 = 0.625`, wasting 37.5% of linear-layer arithmetic on padding. Flattening items into a packed 1D token buffer of length `Σ_i V_i` with cumulative sequence-offset metadata (`cu_seqlens`) eliminates all padding tokens from linear projections and block-diagonal variable-length FlashAttention, where isolated per-item self-attention scales as `Σ_i (V_i²)` rather than the unmasked cross-contaminated cost `(Σ_i V_i)²`.

Diffusion pipelines impose stricter state boundaries than stateless vision encoders. Every active diffusion request maintains its own noisy latent tensor, solver step index, pseudo-random number generator (PRNG) seed state, text conditioning embeddings, guidance scale, and terminal variational autoencoder (VAE) geometry. Two requests that could share a packed transformer attention call may still be incompatible at the scheduler step update or 3D VAE decode stage. Furthermore, any out-of-order queue selection that groups popular shapes together increases waiting time for bypassed rare shapes unless bounded by an explicit fairness or age limit.

## Method

Shape-compatible batching operates at the scheduler admission boundary while delegating memory layout and mask isolation to packed backend kernels.

### Design

Each pipeline defines an explicit compatibility key covering all execution invariants that must match across a co-scheduled batch: spatial/temporal latent shape (unless variable-length packed kernels are active), CFG mode, requested output count per prompt, active LoRA adapter identity and scale, and execution mode. Two execution granularities exist for diffusion serving:

- Request-level batching collects a compatible group of queued requests and runs their complete multi-step denoising and VAE trajectory together as a lockstep wave.
- Step-level continuous batching admits newly arrived compatible requests at individual denoising step boundaries while maintaining independent per-request timestep indices and solver histories.

To prevent rare resolutions or custom LoRA adapters from starving indefinitely when popular shapes dominate arrivals, the scheduler anchors batch formation on the oldest waiting request once its queue age reaches a configured fairness threshold.

In upstream vLLM-Omni (`37f094a`), compatibility rules enforce concrete backend limits: requests with distinct LoRA adapters or scales execute in separate waves, the Helios pipeline is restricted to batch size 1, MiniMax H3 packed heterogeneous batching requires the FlashAttention backend, and step-level diffusion execution cannot currently be combined with `cache-dit` feature-caching backends (`max_num_seqs` caps active concurrency but does not automatically make a request-only pipeline step-capable).

### Implementation

Age-anchored compatibility selection and packed execution proceed as follows:

```text
anchor = oldest_ready_request(queue)
key = pipeline.compatibility_key(anchor)
batch = [anchor]

for candidate in remaining_ready_requests_in_arrival_order(queue):
    if len(batch) == max_batch_capacity:
        break
    if pipeline.is_compatible(key, candidate):
        batch.append(candidate)

packed_inputs, cu_seqlens, position_ids = pack_tensors(batch)
outputs = execute_wave_or_single_denoising_step(packed_inputs, cu_seqlens, position_ids)
for request, slice_out in unpack_by_offsets(batch, outputs, cu_seqlens):
    update_independent_solver_and_rng_state(request, slice_out)
    if request.completed:
        emit_result_and_free_state(request)
```

Original model checkpoints, tokenizers, and image processors run unaltered; artificially downsampling user images or truncating video clips changes the task contract rather than optimizing batching. Backend tensor-core alignment rules (such as 8- or 16-element multiples in BF16/FP16 or FP8 quantized GEMMs) and static CUDA Graph capture buckets still introduce minor internal alignment padding even inside packed pipelines.

## Results and Boundaries

- Measured outcome: Sequence packing removes rectangular padding waste analytically (recovering the 37.5% wasted elements in the 256-plus-1024-token pair and tightening attention complexity from `n * (max V_i)²` to `Σ_i V_i²`), while compatibility scanning avoids singleton batch-1 waves caused by head-of-line mismatches. However, padding elimination alone does not guarantee end-to-end wall-clock throughput gains: upstream vLLM-Omni's MiniMax H3 documentation explicitly notes that its supported packed-batching path currently shows no measured end-to-end serving throughput speedup over baseline execution, demonstrating that metadata packing, kernel launch structure, and surrounding VAE/scheduler bottlenecks must be benchmarked directly rather than inferred from `U = 0.625` arithmetic ratios.
- Trade-offs and boundaries: Compatibility lookahead cannot accelerate workloads where nearly every request carries a unique LoRA adapter or incompatible pipeline configuration, nor does transformer packing merge downstream VAE calls with mismatched spatial grids. Reordering requests changes floating-point reduction grouping in shared GEMM or attention kernels slightly, so while independent per-request PRNG states and masks preserve semantic equivalence, bitwise output reproducibility across different batch neighbors is not guaranteed unless batch-invariant kernels are used.

## References

- [Qwen2.5-VL Technical Report, arXiv:2502.13923v1](https://arxiv.org/html/2502.13923v1): native dynamic-resolution patch tokenization and packed sequence masking background.
- [vLLM-Omni diffusion execution modes](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/diffusion/execution_modes/) and [pinned documentation at `37f094a`](https://github.com/vllm-project/vllm-omni/blob/37f094a388ba1c79f83c129fda39797c1ebfc2a4/docs/user_guide/diffusion/execution_modes.md): request-level vs. step-level diffusion batching, LoRA/cache-dit compatibility rules, and MiniMax H3 packed-batching observations (following release `v0.30.0`).
- [EAServe, arXiv:2609.31551v1](https://arxiv.org/html/2609.31551v1): multimodal encoder queue formation and batch-wait vs. latency trade-offs.

<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce MetaX INT8 Traffic Through Compatible Stage Fusion

On MetaX MACA accelerators, 8-bit weight and 8-bit activation (`W8A8`) INT8 pipelines incur redundant high-bandwidth memory round-trips whenever layer normalization, dynamic per-token quantization, contiguity copies, and scaled matrix multiplications run as separate kernels. Fusing symmetric dynamic quantization into upstream normalization (and writing outputs directly in the consumer kernel's expected stride and scale layout) eliminates intermediate BF16 materialization while preserving tensor-parallel reductions. This analysis is grounded in `vLLM-metax` plugin source inspection and memory-traffic accounting.

## Motivation

Quantizing both weights and activations to 8-bit integers (`W8A8` INT8) doubles peak matrix-multiply throughput relative to 16-bit floating point while halving weight memory reads. On MetaX Compute Architecture (MACA) GPUs running `vLLM-metax`, however, a naive dense INT8 block often executes a chain of small memory-bound kernels before the main general matrix multiplication (GEMM) even begins: root-mean-square layer normalization (RMSNorm) reads and writes BF16 activations, an explicit `.contiguous()` check may copy non-contiguous views, and a separate dynamic quantizer scans the entire BF16 tensor again to compute per-token scales and emit INT8 inputs. Sparse mixture-of-experts (MoE) blocks amplify this overhead further by adding token routing permutations, SwiGLU/SiLU activation, intermediate requantization ahead of the down-projection, and output combination.

Because decode and small-chunk steps are heavily bound by high-bandwidth memory (HBM) traffic and kernel launch latency, reading and writing full `[M, K]` BF16 tensors between adjacent elementwise stages erodes much of the speedup gained from INT8 GEMMs. At the same time, operators cannot blindly paste CUDA fusion kernels onto MACA: any fused producer must match the exact tensor strides, scale-vector shapes, rounding rules, and cross-rank tensor-parallel (TP) reductions expected by `vLLM-metax`'s native `mctlass`, Triton, or DeepGEMM consumers.

## Principles and Analysis

Under symmetric per-token activation quantization and per-channel weight quantization, a `W8A8` linear layer approximates:

```text
Y[m, n] ≈ sx[m] * sw[n] * sum_k(qx[m, k] * qw[n, k]) + bias[n]
```

where `qx[m, k]` and `qw[n, k]` are signed 8-bit integers (`[-127, 127]`), `sx[m]` is the dynamic floating-point scale for token row `m`, and `sw[n]` is the precomputed offline scale for output channel `n`.

Computing RMSNorm followed by dynamic per-token quantization requires two row-wise reductions across feature dimension `K`: first `sum_k(x[m, k]^2)` for RMSNorm, and second `max_k(|u[m, k]|)` over the normalized values `u` to derive `sx[m] = amax / 127`. Running them as two separate kernels writes `2 * M * K` bytes of normalized BF16 data (`u`) to HBM and immediately reads those `2 * M * K` bytes back. Keeping `u` in on-chip registers or shared memory inside one fused kernel cuts `4 * M * K` bytes of HBM traffic per linear entry while collapsing two launches into one.

Two structural invariants constrain where fusion is legal:

1. If the normalized hidden dimension is sharded across TP ranks (non-replicated), `sumsq` requires an `all-reduce(SUM)` before `u` can be scaled, and any quantization scale spanning sharded `K` slices requires an `all-reduce(MAX)` on `amax`, fusing local GPU loops must never drop required cross-rank collectives.
2. MoE layers permute tokens into padded per-expert buffers with expert-indexed scale layouts, so a dense `[M, K]` producer layout cannot be fed directly into a grouped MoE GEMM unless its padding and scale indexing match the selected MoE backend.

## Method

### Design

Leave the core INT8 GEMM inside `vLLM-metax`'s validated native kernel dispatcher (`mctlass`, Triton, or batched DeepGEMM), and fuse strictly compatible upstream producer stages, such as RMSNorm plus symmetric dynamic INT8 quantization, or redundant contiguity copies when input views are already row-contiguous. In `vLLM-metax` (`vllm_metax/registry/linear_kernels/int8.py`), `MctlassScaledMMLinearKernel` fetches layer weights and scales, enforces input contiguity, invokes quantization (unless static input scales apply or asymmetric zero-point paths are required), and calls its `mctlass` scaled-MM wrapper.

For `compressed-tensors` `W8A8` INT8 MoE (`compressed_tensors_moe_w8a8_int8.py` and `fused_moe/oracle/int8.py`), the plugin requires channelwise INT8 weights paired with dynamic per-token activation quantization. An internal oracle selects among Triton, batched Triton, and batched DeepGEMM execution backends based on hardware and shape, and whichever modular expert kernel wins owns the exact routed buffer and scale tensor layout.

### Implementation

A layout-compatible fused symmetric RMSNorm-plus-INT8-quantization producer computes:

```text
for each token row x[0 .. K-1]:
    sumsq = sum_k(x[k]^2)
    if normalized dimension spans TP shards: all-reduce(sumsq, SUM)
    inv_rms = rsqrt(sumsq / global_K + epsilon)
    for k in 0 .. K-1 (in registers / shared memory):
        u[k] = cast_to_norm_dtype(x[k] * inv_rms * gamma[k])
    amax = max_k(abs(u[k])) over consumer input dimension
    if single scale spans sharded K: all-reduce(amax, MAX)
    sx = amax / 127.0
    qx[k] = 0 if sx == 0 else clamp(round_to_even(u[k] / sx), -127, 127)
    store qx and sx directly in the consumer scaled-GEMM stride/layout
consumer scaled GEMM computes INT32 dot(qx, qw) and applies (sx * sw) + bias
```

Note that this pseudocode specifies the compatible fusion contract for symmetric dynamic `W8A8` inputs rather than claiming `vLLM-metax` already ships a fused RMSNorm-quantize kernel for every model out of the box; any custom fused implementation must match the owning quantizer's exact rounding mode, zero-row handling (`sx == 0`), and residual-output side effects (for example, when an unfused residual branch still reads the BF16 normalized activation, BF16 writeout cannot be elided unless residual addition is fused first). Across MoE layers, preserve valid-token masks, SiLU-multiply intermediate requantization, router-weight scaling, and workspace stream lifetimes on a matched release tuple of vLLM, `vLLM-metax`, MACA SDK, and native operator libraries.

## Results and Boundaries

- Structural outcomes: Fusing symmetric dynamic INT8 quantization into RMSNorm eliminates `4 * M * K` bytes of intermediate BF16 HBM write-then-read traffic and one kernel launch per fused boundary, while eliding no-op `.contiguous()` copies avoids redundant full-tensor HBM copies when tensors already satisfy `mctlass` stride requirements.
- Trade-offs and boundaries: When a downstream residual connection or branched projection still requires the unquantized BF16 normalized tensor, the BF16 write cannot be skipped (reducing the HBM win from `4 * M * K` bytes to `2 * M * K` avoided read bytes). On wide MoE models, expert routing permutation, intermediate SwiGLU requantization, and tile padding often outweigh pre-attention normalization traffic, and overly heavy register usage inside a single fused reduction kernel can lower thread-block occupancy on very large `K`.

## References

- [vLLM-metax dense INT8 linear kernel (`vllm_metax/registry/linear_kernels/int8.py`), commit cec91763](https://github.com/MetaX-MACA/vLLM-metax/blob/cec91763dbe968fe4478fc066f57ecf5877c3965/vllm_metax/registry/linear_kernels/int8.py): `MctlassScaledMMLinearKernel` contiguity, dynamic/static quantization, and scaled-MM invocation.
- [vLLM-metax compressed-tensors W8A8 INT8 MoE config, commit cec91763](https://github.com/MetaX-MACA/vLLM-metax/blob/cec91763dbe968fe4478fc066f57ecf5877c3965/vllm_metax/registry/quant_config/compressed_tensors_moe/compressed_tensors_moe_w8a8_int8.py): channelwise weight and dynamic per-token input contracts.
- [vLLM-metax INT8 MoE backend oracle (`fused_moe/oracle/int8.py`), commit cec91763](https://github.com/MetaX-MACA/vLLM-metax/blob/cec91763dbe968fe4478fc066f57ecf5877c3965/vllm_metax/model_executor/layers/fused_moe/oracle/int8.py) and [vLLM-metax repository release matrix](https://github.com/MetaX-MACA/vLLM-metax): Triton vs DeepGEMM dispatch and MACA SDK version compatibility.

<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Balance MoE Traffic and Error Through Quantized Layouts

Running 8-bit (`FP8`) or 4-bit (`FP4`) Mixture-of-Experts (`MoE`) layers requires exact agreement across checkpoint loaders, communication buffers, and grouped GEMM kernels on packed bit orientation, block-scale granularity, router weight placement, and combine reduction precision. Making quantized tensor and transport layouts explicit alongside FlashInfer and TensorRT-LLM (`TRT-LLM`) MoE kernels prevents silent scale/layout misinterpretation and separates true quantization error from reduction rounding and small-batch return overhead. These execution contracts are established through FlashInfer MoE-EP architecture analysis, `SM100` tuning documentation, and `TRT-LLM` FP4 kernel specifications.

## Motivation

In large Mixture-of-Experts (`MoE`) models with hundreds of experts, reading expert weight matrices from GPU high-bandwidth memory (`HBM`) during decode and shipping routed token activations across expert-parallel (`EP`) interconnects dominate step latency. Compressing weights and dispatched activations to 8-bit (`FP8`) or 4-bit (`FP4`) formats shrinks both HBM reads and network payloads, unlocking higher hardware matrix multiply-accumulate (`MMA`) peak rates on modern accelerators.

However, a checkpoint tag like `"FP4"` or `"FP8"` is far too ambiguous to specify an executable MoE pipeline. Two 4-bit formats can pack nibbles differently, attach different block-scale data types at `16`-element versus `32`-element intervals, transpose or interleave `gate` and `up` projection rows differently, apply router gating weights before or after quantizing `FC2` outputs, and sum expert partials using non-deterministic `BF16` atomics versus deterministic `FP32` accumulation. Mismatching any single stage either triggers hard API rejections (such as passing swizzled activation scales to a kernel expecting linear scales) or silently produces plausible-looking garbage that gets misdiagnosed as inherent 4-bit model degradation.

## Principles and Analysis

Although 4-bit floating-point payloads pack two values per byte, actual memory and interconnect traffic includes block scaling metadata and alignment padding. NVIDIA `NVFP4` attaches one 8-bit scale per `16`-element block (plus per-tensor global scaling), whereas Microscaling `MXFP8` and `MXFP4` attach power-of-two `E8M0` scales per `32`-element block. For block size `b` and `s` scale bytes per block, effective storage adds `s / b` bytes per element on top of the packed data array, and physical swizzling or row alignment (such as `128`-element feature padding) dictates whether Tensor Core MMA instructions can stream scales directly without a conversion copy.

Downstream combine precision operates independently of weight bit-width:

- Accumulation and wire rounding: transporting `FC2` expert partials in `BF16` and accumulating all `K` selected experts per token in `FP32` registers before one final `BF16` cast introduces far less noise than unordered `BF16` atomic additions or re-quantizing `FC2` outputs into `FP8`/`FP4` for combine transport.
- Near-zero cancellation diagnosis: when two selected experts output large opposing values `a` and `-a + delta`, the true combined result `delta` is close to zero while per-expert rounding error scales with `|a|`. Evaluating naive elementwise relative error against `delta` makes normal floating-point cancellation look catastrophic even when every block scale is wired correctly. Similarly, multiplying by scalar `routing_weight` before versus after a low-precision cast changes the effective rounding grid.

## Method

A sound quantized MoE integration freezes immutable packed weights and weight scales once at model load time, while co-selecting per-step activation quantization, EP wire format, and combine accumulation precision as an end-to-end producer-consumer contract. Quantizing hidden states prior to EP all-to-all dispatch cuts network bytes across ranks, whereas quantizing after dispatch keeps the communication layer format-agnostic. Throughout orientation transposes, feature padding, and background expert replication or migration, `gate` and `up` projection row pairing and attached scale tensors must move together as an indivisible representation.

Concrete setup and forward execution proceed in five steps:

1. Load checkpoint weights and block scales, and repack matrix orientation, `gate`/`up` interleaving, and scale swizzling into the target kernel's native layout prior to CUDA graph capture.
2. Evaluate router logits and top-k normalization in standard precision, then quantize hidden states either before or after EP dispatch according to the selected kernel contract (for example, FlashInfer's `trtllm_fp4_block_scale_moe` requires linear hidden-state scale layouts and rejects pre-swizzled activation scales).
3. Run grouped `FC1` with matched activation and weight block scales, evaluate the gated activation (`SwiGLU`), and quantize or format intermediate activations as required by `FC2`.
4. Run grouped `FC2`, apply router gating weights at the backend's designated precision boundary, and emit expert partials in the chosen combine wire format.
5. Accumulate each token's `K` expert partials at the configured reduction precision (preferring `FP32` accumulation) with a single final output cast.

In FlashInfer (commit `a8e747c3c1f7dfe5d51fab3883824b15da6829b7`), quantized MoE backends span `NVFP4`, `MXFP8`, and `FP8`/`FP4` `DeepGEMM` alongside `TRT-LLM` block-scale kernels. Hardware and shape eligibility vary sharply across paths: native `NVFP4` kernels on NVIDIA Blackwell (`SM100` family) do not imply native `FP4` execution on Hopper (`SM90`) or MetaX devices; weight-only `W4A16`, mixed `W4A8`, and native `W4A4` incur different per-step activation quantization work; and specific split `W4A8` kernels require `128`-element feature-dimension alignment that does not apply universally across all MoE backends.

## Results and Boundaries

- Traffic vs schedule trade-offs: low-bit weights and quantized EP dispatch shrink HBM reads and network payloads, yet introduce scale reads, activation quantization kernels, and packing constraints. Shrinking the combine return wire format can even slow down small-batch decode if it forces a less efficient warp return partition inside fused persistent kernels (see [small-batch megakernels](small-batch-megakernels.md)).
- Verification and operational boundaries: comparing kernel output against a reference dequantize-to-`FP32` computation on the exact same quantized tensors validates that bit packing, `gate`/`up` ordering, and scale layouts are interpreted identically, separating kernel wiring bugs from checkpoint quantization loss and combine cancellation noise. Finally, backend packing and scratch workspaces consume HBM that otherwise serves KV cache pages, so optimal format selection depends jointly on batch regime, hardware generation, accuracy tolerance, and memory headroom rather than nominal bit count alone.

## References

- [FlashInfer repository at commit `a8e747c3`](https://github.com/flashinfer-ai/flashinfer/tree/a8e747c3c1f7dfe5d51fab3883824b15da6829b7) and [MoE-EP architecture design doc](https://github.com/flashinfer-ai/flashinfer/blob/a8e747c3c1f7dfe5d51fab3883824b15da6829b7/docs/design_docs/moe_ep_architecture.md): quantized producer-consumer contracts, precision stages, and `SM100` tuning notes.
- [FlashInfer TRT-LLM FP4 block-scale MoE API](https://docs.flashinfer.ai/generated/flashinfer.fused_moe.trtllm_fp4_block_scale_moe.html): linear vs swizzled scale layout requirements and operand contracts.

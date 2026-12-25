<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Choose KV Quantization or Storage Codecs for Compression

Compressing key-value (KV) caches targets two completely different serving bottlenecks depending on whether data remains compressed inside GPU high-bandwidth memory (HBM) or expands upon loading. Resident low-bit KV quantization (such as FP8 or KIVI's asymmetric 2-bit grouping) reduces live HBM footprint and decode attention read traffic, whereas storage and transfer codecs (such as CacheGen) shrink network or disk payloads before decoding back into standard runtime tensors. Published KIVI and CacheGen benchmark evaluations alongside vLLM and LMCache source analysis clarify how matching format choice to the active bottleneck avoids unexpected decode decompression stalls or HBM exhaustion.

## Motivation

During long-context or high-concurrency serving, operators often search for "KV cache compression" without distinguishing where the bottleneck sits. In one deployment, a single 80 GB GPU hits its HBM capacity ceiling at small batch sizes while streaming resident KV tensors repeatedly through attention on every decode step. In another deployment, a disaggregated or tiered cache cluster has ample GPU memory for active requests, yet stalls time to first token (TTFT) while pulling gigabytes of historical prefix KV across a slow network or NVMe link.

Treating resident quantization and storage codecs as interchangeable causes mispredictions in both directions. Applying an entropy-coded storage format like CacheGen shrinks remote bytes over Ethernet or SSD, yet expands every tensor back to FP16, BF16, or runtime FP8 inside GPU memory, saving zero live HBM capacity and adding decode-on-load latency. Conversely, resident ultra-low-bit quantization like KIVI expands batch capacity inside HBM, yet introduces group-scale metadata, full-precision residual windows, and on-the-fly dequantization instructions inside the attention kernel that only pay off when HBM capacity or memory bandwidth dominates execution.

## Principles and Analysis

KIVI observes that transformer key tensors exhibit persistent outlier magnitudes along fixed feature channels across all tokens, whereas value tensors vary smoothly across channels within individual tokens. To bound quantization error without wide bit widths, KIVI quantizes keys per channel across token groups and values per token across channel groups. Within each quantization group of bit width `B`, values reconstruct as `x_hat = s * q + z`, using offset `z = min(x)` and scale `s = (max(x) - min(x)) / (2^B - 1)`. Every group stores packed integers alongside floating-point scale and zero-point metadata.

Because per-channel key quantization requires a full block of tokens before computing group extrema, KIVI buffers newly generated tokens in a full-precision residual window (typically group size 32 with residual length 32 to 128). Although a raw 2-bit payload is nominally one-eighth the size of BF16, group scales, offsets, the uncompressed residual tail, page alignment padding, and temporary workspace reduce net savings, especially on short sequences where the residual window represents a large share of total tokens.

The two compression families alter different latency equations:

- Storage-codec restore latency follows `T_fetch(D_compressed) + T_decode + T_install` before accounting for layerwise overlap, and installed HBM footprint remains equal to the target engine's native KV precision.
- Resident KV quantization changes per-step attention latency to `T_read(D_quantized) + T_dequant + T_compute` plus append-time packing, improving decode speed only when reduced HBM byte traffic outweighs dequantization arithmetic and scale fetches.

## Method

Select the compression representation according to the consumer reading the bytes. Use resident KV quantization when GPU HBM capacity caps batch concurrency or decode attention is bandwidth-bound; use a storage codec when remote cache tiers sit behind constrained network or disk links and decoding finishes faster than recomputing prefill from raw text. Note that a storage codec and resident FP8 KV can compose only if the reconstructed tensors match the target engine's calibrated scale contract.

In vLLM, resident FP8 KV quantization relies on calibrated scaling factors (per-tensor or backend-supported per-head scales, with optional sensitive-layer exclusions) rather than uncalibrated unit scales, and cross-worker transfers over the NVIDIA Inference Transfer Library (NIXL) require compatible scale layouts, support for static or packed scales does not imply automatic dynamic-scale interoperability.

KIVI's resident append-and-attend lifecycle proceeds in three steps:

1. Append each newly generated token's K/V vectors into the full-precision residual window; whenever accumulated residual tokens fill a group (such as 32 tokens), compute per-channel min/max ranges for keys and per-token channel-group ranges for values.
2. Quantize non-constant groups via `q = round((x - z) / s)` clipped to `[0, 2^B - 1]` (assigning zero codes that reconstruct directly to `z` for constant groups), pack the sub-byte integers, and store group scales and offsets.
3. During decode attention, dequantize packed historical blocks in registers/SRAM while attending simultaneously over the uncompressed residual tail.

CacheGen's remote-tier storage codec instead operates across chunked prefix segments (configured in LMCache via `remote_serde: "cachegen"`, where the current multiprocess deployment supersedes the deprecated in-process path):

1. Partition prefix tokens into 10-token locality chunks and quantize each chunk's initial token K/V as an 8-bit anchor tensor.
2. Compute residuals relative to the reconstructed anchor, quantize deltas using layer-sensitivity bit allocations (higher precision in early layers), and entropy-encode the symbol stream with an arithmetic coder.
3. At restore time, compare estimated fetch-plus-decode latency against raw-text prefill recomputation; when fetching wins, arithmetic-decode the stream, add deltas back to anchors, and install uncompressed K/V pages into the engine.

## Results and Boundaries

- Measured outcome: In KIVI's benchmark evaluation of Llama-2-7B on a single 80 GB NVIDIA A100 serving a ShareGPT workload (averaging 161 input and 338 output tokens), 2-bit quantization (`KIVI-2` with residual length 32 or 128) reduces peak GPU memory including model weights by 2.6x relative to FP16, unlocks up to 4x larger batch sizes under the same memory ceiling, and achieves 2.35x to 3.47x higher token throughput. Notice that this throughput gain comes from capacity-enabled batch expansion at the HBM limit rather than a 3x kernel speedup at batch size 1.
- Trade-offs and boundaries: CacheGen substantially cuts remote storage and network transfer volume at the cost of decompression compute and zero live HBM savings, whereas resident quantization cuts HBM usage and attention read bytes at the cost of packing, scale reads, and approximation drift on outlier-sensitive tasks. Short prompts smaller than the residual window gain little HBM compression under KIVI, and uncalibrated unit-scale FP8 KV degrades accuracy on models with wide key-activation ranges.

## References

- [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache (February 2024)](https://arxiv.org/html/2402.02750v1)
- [CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving (October 2023)](https://arxiv.org/html/2310.07240v1)
- [vLLM Quantized KV Cache documentation](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/)
- [LMCache CacheGen compression guide](https://github.com/LMCache/LMCache/blob/4d69cdc43ac9bab9c0c1cd5cac380c480cb32224/docs/source/kv_cache_optimizations/compression/cachegen.rst)
- [vLLM NIXL connector compatibility specification](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/docs/features/nixl_connector_compatibility.md)

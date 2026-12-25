<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Match MLA Decode Kernels to Quantized Cache Layouts

Multi-head Latent Attention (`MLA`) shrinks per-token key-value (`KV`) cache footprint by storing a single shared latent vector alongside decoupled Rotary Position Embedding (`RoPE`) features, shifting decode bottlenecks onto quantized block-scale placement, scattered sparse page gathers, and dequantization layout. Aligning the engine's KV-cache writer byte layout with the exact FlashMLA kernel revision and GPU architecture prevents silent numerical corruption and eliminates on-the-fly layout conversion copies. These byte-level format contracts are established through FlashMLA kernel documentation and DeepSeek-V3.2 sparse attention architecture analysis.

## Motivation

Standard multi-head or grouped-query attention stores separate key and value vectors per KV head, rapidly exhausting GPU high-bandwidth memory (`HBM`) at long contexts. Multi-head Latent Attention (`MLA`) instead compresses each historical token into one low-rank latent vector shared across all query heads plus a small positional RoPE vector, and absorbs the up-projection matrices into the query and output projections during decode so the compressed latent never expands back into per-head KV tensors in HBM.

Once latent compression removes the bulk of KV bytes, further shrinking cache bandwidth with 8-bit (`FP8`) or 4-bit (`FP4`) quantization and sparse top-k token selection exposes tight coupling between the cache writer and the attention kernel. Different model generations and GPU architectures (`SM90` Hopper vs `SM100` Blackwell vs Ascend) pack latent bytes, positional RoPE dimensions, and block scaling factors (`FP32`, `E4M3`, or power-of-two `E8M0`) into completely different per-token row structures. Treating quantized MLA cache formats as interchangeable bit-width toggles either forces expensive runtime repacking or causes the decode kernel to misread scale bytes as positional features and silently corrupt model outputs.

## Principles and Analysis

With compressed latent vector `c_t` and decoupled positional RoPE key `r_t` stored for historical token `t`, matrix-absorption decode evaluates each query head directly in latent space:

```text
score(t) = q_latent · c_t + q_position · r_t
z        = sum_t softmax(score(t)) * c_t
output   = project(z)
```

Here `q_latent` absorbs the key up-projection into the query vector and `project(z)` absorbs the value up-projection into the output projection, keeping HBM reads proportional to the single shared vector `(c_t, r_t)` rather than query head count. Token-level sparse selection restricts `t` to selected indices, while cache quantization compresses `c_t` (and in newer formats `r_t`) using block scales.

When long histories are partitioned across parallel sequence splits (`split-KV`), each split `i` returns a locally normalized partial latent output `o_i` and its log-sum-exp normalizer `L_i`. Correct reduction across splits must reweight partials in log space rather than taking an unweighted average:

```text
L = logsumexp_i(L_i)
o = sum_i exp(L_i - L) * o_i
```

## Method

Cache writer packing must be co-selected with the target model architecture, FlashMLA version, and GPU instruction set because each format fixes exact byte offsets for values, RoPE features, and block scales:

- FlashMLA V3.2 sparse format: packs `512` `E4M3` FP8 latent bytes, `4` `FP32` block scales (`16` bytes, each scaling `128` latent elements), and `64` unquantized `BF16` RoPE values (`128` bytes), totaling `656` bytes per token.
- FlashMLA V4.1 main format: packs `512` `FP8` values (with the `64` RoPE dimensions quantized inside those `512` elements) plus `16` `E8M0` power-of-two block scales, totaling `528` bytes per token. Its optional `FP4` `extra_k_cache` packs `512` `E2M1` 4-bit values into `256` bytes alongside `32` `E4M3` scales (`288` bytes total) as an auxiliary cache paired with (not replacing) the `528`-byte FP8 main cache.
- FlashMLA V4.0 format: uses its own distinct dimension split and page-level scale placement incompatible with both V3.2 and V4.1.

End-to-end quantized MLA decode executes in four steps:

1. Quantize and pack each incoming token's latent vector, positional RoPE slice, and block scales directly into the target kernel's physical paged-cache row layout during cache insertion.
2. Build physical token/page index tables and invoke `get_mla_metadata` for the batch's sequence lengths, sparse top-k budget, query token count, and head geometry.
3. Run `flash_mla_with_kvcache` to gather selected cache rows, decode their block scales, evaluate `q_latent · c_t + q_position · r_t`, and accumulate latent-weighted partial outputs per split (preserving exact alignment between reordered physical indices, latent bytes, and RoPE features).
4. Merge split-KV partial outputs using their `L_i` log-normalizers and apply the absorbed output projection.

Upstream FlashMLA introduced a breaking repository split on September 30, 2026: deployments serving V3, V3.2, or V4.0 models, or running on NVIDIA Hopper (`SM90`), must pin the earlier revision (`ba89a3466e9470ad08ab39738d4e7bb66989e1e7`, whose sparse decode path supports `SM90` and `SM100`), whereas current V4.1 (`2e5429fc5653bab6e081f09477126f731882a6a9`) targets NVIDIA Blackwell (`SM100`/`SM103`) and Huawei `Ascend 950` exclusively with quantized-only decode and newer toolkit dependencies. When sparse token selection itself dominates latency ahead of MLA decode, pair layout matching with [indexer head routing](indexer-head-routing.md).

## Results and Boundaries

- Storage footprint breakdown: the documented `656`-byte (V3.2 FP8 + BF16 RoPE), `528`-byte (V4.1 FP8), and `288`-byte (V4.1 auxiliary FP4 `extra_k_cache`) row sizes describe exact per-token HBM storage contracts across distinct model architectures rather than interchangeable compression ratios or linear decode speedups.
- Operational boundaries: quantizing cache rows lowers value bandwidth at long contexts, but scattered sparse gathers across non-contiguous physical pages can still underutilize HBM cache lines, and tiny batch sizes remain kernel-launch-bound. Scheduling metadata (`get_mla_metadata`), split-KV log-sum-exp reduction, cache write quantization, and absorbed output projections remain outside the core FlashMLA kernel inner loop and continue contributing to end-to-end step time.

## References

- [FlashMLA current README](https://github.com/deepseek-ai/FlashMLA/blob/2e5429fc5653bab6e081f09477126f731882a6a9/README.md): V4.1 formats, hardware scope, API, and September 30 breaking change.
- [Explicit earlier revision `ba89a3466e9470ad08ab39738d4e7bb66989e1e7`](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/README.md): V3.2/V4.0 layouts and earlier dense/sparse decode contracts.
- [DeepSeek-V3.2 report, v1](https://arxiv.org/html/2512.02556v1): DSA's use of MLA MQA and model-level sparse selection.

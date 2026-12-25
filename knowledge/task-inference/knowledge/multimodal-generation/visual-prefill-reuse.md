<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Visual Prefill Through Encoder and KV Reuse

Interactive visual assistants frequently answer multiple follow-up questions about the same high-resolution image or document page, yet standard prefix caching breaks whenever preceding system instructions or turn positions shift before the image tokens. Combining exact vision-encoder embedding caches with selective pre-RoPE visual KV recomputation (as in VLCache) slashes repeated-image time to first token (TTFT) while keeping accuracy loss tightly bounded. This entry is backed by upstream vLLM cache-manager source analysis, Qwen2.5-VL tokenization rules, and published VLCache benchmark evaluations.

## Motivation

Imagine a user uploading a high-resolution architectural diagram, financial table, or multi-panel medical scan and asking five successive questions about it, or multiple enterprise workflows querying the same shared reference image under different system prompts. Each high-resolution image expands into thousands of visual tokens inside a vision-language model (VLM): first a vision transformer (ViT) and MLP projector encode raw pixels into visual embeddings, and then the multi-billion-parameter language decoder runs prefill attention across all of those visual token positions alongside the user's text prompt.

Standard serving engines already optimize two partial cases that still hit a wall on general multi-turn or cross-prompt visual queries. First, an exact encoder embedding cache skips the ViT pass on a repeated image, yet for large language backbones (such as a 32B decoder processing 10,000 to 20,000 visual tokens), language-side prefill over the visual tokens still dominates TTFT even when ViT time drops to zero. Second, standard language prefix KV caching only hits when every single token preceding the image matches byte-for-byte; as soon as an image appears after a changed conversation turn, modified system instruction, or different few-shot prefix, exact prefix matching misses completely and recomputes all 20,000 visual KV states from scratch. That gap motivates decoupling exact position-independent encoder reuse from selective position-adjusted decoder KV reuse.

## Principles and Analysis

Repeated visual processing spans two mathematically distinct state boundaries:

- Encoder output `E(image)`: depends solely on deterministic image preprocessing and vision-tower weights. Whenever the exact same processed image reappears under the same checkpoint revision, `E(image)` is bit-identical and can be reused losslessly regardless of surrounding text.
- Layer-`l` decoder key-value states `KV_l(image, preceding_text, positions)`: under causal language-model attention, visual tokens attend to every preceding text token and receive position-dependent rotary position embeddings (RoPE). Changing the preceding text shifts both the visual tokens' absolute sequence offsets and their cross-attended prefix context, making blind reuse of raw post-RoPE visual KV states both positionally misaligned and contextually approximate.

High-resolution tokenization magnifies why decoder-side KV reuse matters so much. In Qwen2.5-VL, the vision processor slices an image into 14x14-pixel patches and merges 2x2 neighboring patch features into one language-model token, producing roughly `(H * W) / 784` visual tokens (before frame padding or video temporal grouping): a modest 448x448 image yields 256 tokens, doubling resolution to 896x896 yields 1,024 tokens, and multi-page or high-DPI inputs easily reach 10,000–20,000 visual tokens against just 20–50 text question tokens.

VLCache exploits two structural properties of transformer visual attention across layers: saving visual keys prior to applying RoPE allows exact re-rotation to new token offsets on a cache hit, and cross-token contextual drift from altered preceding text concentrates heavily in shallow layers and early visual token positions, meaning recomputing only a small calibrated fraction of visual tokens per layer recovers nearly full-recomputation attention fidelity.

## Method

The serving runtime separates lossless exact-image embedding lookup from calibrated, partial contextual KV recomputation inside the language decoder.

### Design

When an unseen processed image enters the server, the runtime computes and caches its vision-encoder output `E(image)` together with each decoder layer's pre-RoPE visual key-value tensors (`K_pre_rope`, `V`). On a subsequent exact-image hit (keyed by processed image identity and model/adapter revision, not fuzzy perceptual similarity across different pictures), the engine skips the ViT entirely, binds `E(image)` into the current prompt layout, and runs a hybrid prefill pass across decoder layers.

In each layer `l`, only a calibrated prefix fraction `α_l` of visual tokens (such as 3%–10% on average, constrained offline so recomputation fractions are non-increasing with layer depth `α_1 >= α_2 >= ... >= α_L`) is recomputed fresh against the new preceding text context; the remaining `1 - α_l` visual tokens fetch their cached pre-RoPE keys and values, apply RoPE for their current sequence positions, and participate immediately in causal attention for downstream visual and text queries. Offline calibration selects `α_l` on a small held-out sample using unmodified released model weights. Upstream vLLM (`EncoderCacheManager`) currently implements the exact `E(image)` cache layer, whereas VLCache's paper prototypes selective pre-RoPE KV reuse on SGLang backed by Tair KVCache Store (without linking a public source repository).

### Implementation

The two-tier lookup and selective layer-wise visual prefill execute as follows:

```text
processed_img = checkpoint_image_processor(raw_image)
cache_key = exact_digest_or_id(processed_img, model_and_adapter_revision)
entry = visual_store.lookup(cache_key)

if entry is absent:
    embedding = run_vision_encoder_and_projector(processed_img)
    pre_rope_visual_kv = run_full_prefill_capturing_pre_rope_kv(text_tokens, embedding)
    visual_store.insert(cache_key, embedding, pre_rope_visual_kv)
    return generate_first_token()

bind_visual_embeddings(text_tokens, entry.embedding)
for layer_l in range(num_decoder_layers):
    m = calibrated_recompute_count(layer_l, num_visual_tokens)
    compute_fresh_kv(current_prefix_and_first_m_visual_tokens, layer_l)
    load_cached_pre_rope_kv(entry.pre_rope_visual_kv[layer_l], start=m)
    apply_current_positions_rope(all_visual_keys, current_visual_offsets)
    attend_fresh_queries_against_combined_kv(layer_l)
return generate_first_token()
```

The released checkpoint and exact companion image processor must stay paired; changing dynamic-resolution bounds, vision-tower LoRA adapters, or multi-image interleaving invalidates cached entries. Operating in BF16 or FP16 does not remove the underlying contextual approximation when preceding text changes.

## Results and Boundaries

- Measured outcome: Evaluating repeated-image queries with 20 text tokens and up to 20,000 visual tokens on NVIDIA H20-3e GPUs, VLCache v1 reports peak TTFT speedups of 1.88x on Qwen3-VL-8B and 3.94x on Qwen3-VL-32B at 20K visual tokens. For Qwen3-VL-8B, dynamic selective recomputation refreshes an average of 3.5% of visual tokens while achieving 74.49 mean multimodal benchmark accuracy compared to 74.48 under full recomputation.
- Trade-offs and boundaries: Contextual KV reuse is an approximation rather than a lossless equivalence: on Qwen2.5-VL-7B with a dynamic 10% recomputation budget, mean benchmark score slips from 65.37 (full recomputation) to 64.72, and dense small-font OCR or localized spatial-grounding questions sensitive to prompt-guided early visual attention can degrade more than aggregate suite averages indicate. Storing per-layer pre-RoPE visual KV tensors across thousands of tokens also consumes substantial DRAM or distributed KV-store capacity compared to caching compact encoder output embeddings `E(image)` alone.

## References

- [VLCache, arXiv:2512.12977v1](https://arxiv.org/html/2512.12977v1) (December 2025): layer-monotonic selective pre-RoPE visual KV recomputation and H20-3e evaluations on Qwen2.5-VL and Qwen3-VL (no public author repository linked in v1).
- [Qwen2.5-VL Technical Report, arXiv:2502.13923v1](https://arxiv.org/html/2502.13923v1): 14-pixel patch extraction, 2x2 spatial token merging (`HW / 784`), and dynamic-resolution processing.
- [vLLM `EncoderCacheManager` at `6849ca6`](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/v1/core/encoder_cache_manager.py): upstream exact vision-encoder embedding reuse implementation.

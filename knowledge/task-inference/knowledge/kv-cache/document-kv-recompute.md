<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reuse Non-Prefix Document KV Through Selective Recomputation

Retrieval-augmented prompts frequently assemble the same reference passages in different orders across requests, breaking standard prefix caching because any passage placed after new context lacks causal cross-attention to the tokens now ahead of it. Selective key-value (KV) recomputation loads precomputed per-document KV caches, shifts their positional encodings, and recomputes only the small fraction of tokens whose representations drift most across layers. Published CacheBlend benchmark evaluations and upstream LMCache source analysis show that this reduces time to first token (TTFT) by 2.2x to 3.3x over full prefill with minimal answer-quality degradation.

## Motivation

In retrieval-augmented generation (RAG) and multi-document question answering, a serving engine repeatedly sees popular knowledge-base passages combined in fresh permutations, such as `[Doc A, Doc B, Question 1]` followed later by `[Doc C, Doc B, Question 2]`. Standard left-to-right prefix caching in engines like vLLM only matches identical token prefixes starting from position zero. As soon as `Doc C` precedes `Doc B`, the precomputed KV cache for `Doc B` cannot be reused as an exact prefix because every token inside `Doc B` originally attended to nothing (or to `Doc A`) rather than to `Doc C`.

Falling back to full prefill recomputes every retrieved passage from scratch on every new combination, burning GPU compute and inflating TTFT on long prompts. Conversely, naively stitching independently cached document KV blocks together and only shifting their rotary position embeddings (RoPE) fixes token coordinates while leaving `Doc B` completely blind to instructions or entities introduced in `Doc C`. Selective recomputation bridges these two extremes by separating cheap positional relocation from targeted semantic repair on the small subset of tokens whose attention states actually change.

## Principles and Analysis

Suppose document `B` was precomputed in isolation, and a new request arrives with prompt `A | B | question`. At transformer layer 0, the token input embeddings for `B` are unchanged apart from their sequence positions. At layer 1 and above, however, each hidden state in `B` is a function of causal attention over both `A` and earlier tokens in `B`. Rotating cached keys to their new offsets restores the positional encoding convention, yet cannot synthesize the missing cross-attention from `B` back to `A`.

Under standard RoPE, a cached key stored at position `p` satisfies `k_p = R(p) k`, where `R(p)` is the block-diagonal rotation matrix. Shifting the segment by `delta` tokens maps the key cleanly via `R(delta) k_p = R(p + delta) k`, while value vectors are unrotated and remain unchanged. Context-extension RoPE scaling variants, partial rotary dimensions, and multi-head latent attention (MLA) compressions alter which channels carry phase rotations; applying a uniform rotation across every cache dimension corrupts non-rotary channels and must instead match the model's exact rotary geometry.

To see why positional rotation alone fails semantically, consider an instruction or entity definition in `A` that changes how a pronoun or clause in `B` should be interpreted. Recomputing only the trailing `question` repairs question-to-document attention at the final suffix, while leaving `B`'s internal higher-layer value vectors stale. Recomputing the small fraction of tokens inside `B` whose key vectors shift most when exposed to `A` propagates cross-document dependencies forward through subsequent layers. Because unselected tokens retain an approximation of their isolated context, multi-hop reasoning and conflicting cross-document instructions are more sensitive to low recomputation budgets than single-passage fact extraction.

## Method

The prompt is structured as independently tokenized document segments with explicit token-offset metadata rather than concatenated raw text, because raw string concatenation can merge boundary characters into different byte-pair tokens. Before execution, the cache subsystem matches all required tensor-parallel rank or read-group segments, fetches the stored KV blocks, and applies RoPE phase shifts to moved key tensors. During the forward pass, the engine dynamically identifies high-drift tokens at designated check layers and restricts dense projection and attention updates to those selected positions plus newly appended suffix tokens.

Rather than fixing a static token mask before layer 0, dynamic check-layer scoring inspects actual representation drift. In LMCache, `blender.py` implements the in-process token selection and KV replacement loop, while the multiprocess (MP) architecture splits segment matching, sparse retrieval, and positional rotation across `lookup.py`, `retrieve.py`, and `rope.py` (the path recommended by current LMCache documentation):

1. Assemble pre-tokenized segment IDs and explicit separator tokens so segment boundaries match the cached chunks byte-for-byte.
2. Fetch each layer's cached K/V blocks and apply key-only RoPE rotation (`R(delta)`) to segments whose starting offsets changed.
3. Run fresh Q/K/V projections on active tokens; at configured check layers, score each candidate token `t` by its squared L2 key drift `score[t] = sum((K_new[t].float() - K_cached[t].float()).pow(2))`.
4. Select the top-k token indices according to the configured recomputation ratio, sort them back into causal sequence order, and overwrite their cached K/V slots.
5. Execute causal attention for the selected queries against the full combined K/V sequence, propagate their updated hidden states into the next layer, and always compute trailing question tokens in full.

Transport-only subsystems (including Mooncake KV transfer, NVIDIA Dynamo tier onboarding, and standard vLLM prefix caching) move verbatim prefix blocks and do not perform this cross-document semantic repair.

## Results and Boundaries

- Measured outcome: In CacheBlend's benchmark evaluations across Mistral-7B, Yi-34B (8-bit weights), and Llama-70B (8-bit weights) on a server with two NVIDIA A40 GPUs (one GPU for 7B/34B, two GPUs for 70B), 128 GB host RAM, and 4.8 GB/s NVMe storage, selective recomputation at a 15% token repair ratio delivers 2.2x to 3.3x lower TTFT than full prefill recomputation. Across six retrieved 512-token passages per query on 2WikiMQA, Musique, SAMSum, and MultiNews, generation quality drops by no more than 0.02 in F1 or ROUGE-L relative to exact full prefill.
- Trade-offs and boundaries: Latency gains come from replacing dense prefill over thousands of cached tokens with storage or DRAM reads plus 15% partial compute; if storage bandwidth is saturated, I/O stalls can erode the compute savings. Because unselected tokens keep isolated representations, tasks requiring dense token-by-token cross-document comparison need higher recomputation ratios than standard RAG summarization, and prompts must be pre-segmented cleanly at caching time.

## References

- [CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion (May 2024)](https://arxiv.org/html/2405.16444v1)
- [LMCache in-process blender implementation](https://github.com/LMCache/LMCache/blob/4d69cdc43ac9bab9c0c1cd5cac380c480cb32224/lmcache/v1/compute/blend/blender.py)
- [LMCache multiprocess blend module design](https://github.com/LMCache/LMCache/blob/4d69cdc43ac9bab9c0c1cd5cac380c480cb32224/docs/design/v1/multiprocess/modules/blend.md)
- [LMCache KV blending user guide](https://docs.lmcache.ai/kv_cache_optimizations/blending.html)

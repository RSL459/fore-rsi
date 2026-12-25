<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reuse Hybrid Prefixes with Aligned State Checkpoints

Hybrid language models that interleave standard key-value (`KV`) attention layers with recurrent state-space or short-convolution layers cannot safely resume a cached prompt prefix unless every layer family stops at the exact same token position. Recording immutable recurrent and convolutional state snapshots at block-aligned boundaries (paired with copy-on-write state cloning) enables multi-turn and shared-prompt prefix reuse without saving full state tensors after every single token. This operational architecture is established through upstream vLLM cache-manager source analysis and hybrid allocation design documentation.

## Motivation

Consider a multi-turn chat or agent service hosting a hybrid model (such as Jamba, Qwen3-Next, or Nemotron-H) where dozens of requests share a 4,000-token system prompt or branch off an earlier assistant turn. In a pure Transformer, automatic prefix caching is straightforward because every token's key-value (`KV`) vectors sit independently in paged GPU memory: to branch from token 89 of a previous 150-token conversation, the engine simply points the new request at the first 90 KV positions.

In a hybrid architecture, recurrent layers (such as Mamba or gated delta networks) and short causal convolutions compress the entire past sequence into a single fixed-size state matrix and a rolling activation window that are overwritten in place as generation advances. Once the previous request moves past token 89 to token 150, its final recurrent matrix already reflects tokens 90 through 149 and cannot be rewound to resume a new branch at token 89. Saving a separate copy of the recurrent state after every single token would explode high-bandwidth memory (`HBM`) consumption and copy traffic, while discarding prefix caching altogether forces every turn to recompute the entire shared history from scratch.

## Principles and Analysis

Suppose two requests share tokens `0–89` (90 shared tokens). Paged attention KV blocks already cover all 90 tokens, while recurrent checkpoints were saved periodically after tokens `64` and `128` of the earlier request:

```text
Request A processed: [0 .......... 63][64 ..... 89 ... 127][128 .. 149]
Saved recurrent snapshots:            ^64                  ^128
Request B shares prefix: [0 ................... 89] + new suffix [90 ...]
```

The snapshot at token `128` is unusable for Request B because tokens `90–127` come from Request A's divergent continuation. Instead, the engine rewinds to the latest valid common boundary at token `64`, clones that recurrent and convolutional state, and replays tokens `64–89` (26 tokens) through both the attention and recurrent layers before processing Request B's new suffix.

More generally, usable prefix coverage is the strict intersection of valid boundaries across all attention cache groups, recurrent state layers, and convolution buffers. With a logical checkpoint interval of `C` tokens, resuming from the nearest preceding aligned snapshot requires replaying at most `C - 1` shared tokens. Shrinking `C` cuts replay compute at the cost of extra snapshot memory and copy bandwidth, having a history-independent decode state size does not make per-block state snapshots free.

Physical memory management introduces a second trade-off. Because vLLM's unified allocator groups cache tensors into equal-byte physical pages across layer types, a large recurrent state matrix per layer can force wider logical block sizes on the attention side or introduce page padding. Physical page byte size and logical checkpoint interval `C` therefore pull memory capacity and prefix-hit granularity in opposite directions.

## Method

The cache manager treats aligned state snapshots as immutable, token-indexed records whose publication, remote transfer, and writable execution states remain strictly separated. When a request arrives, prefix lookup intersects all cache groups to locate the furthest token boundary that every attention, recurrent, and convolution group can supply. Before the model mutates any recurrent buffer, any pending remote connector transfers (which must move recurrent and convolution snapshots alongside attention KV pages) complete, and copy-on-write (`CoW`) allocates an independent writable state slot for the new continuation while preserving the immutable snapshot for future siblings.

In concrete engine execution, aligned hybrid prefix reuse follows four steps:

1. Intersect prefix matches across every attention and state cache group to select the highest mutually resumable token checkpoint boundary.
2. Pin the matched attention KV pages alongside the recurrent and convolution snapshots at that boundary, complete any asynchronous connector transfers, and materialize a writable recurrent buffer via copy-on-write before forward mutation.
3. Replay the shared tail tokens between the checkpoint boundary and the end of the shared prefix through all layers in lockstep so attention KV and recurrent matrices stay synchronized, then continue into the request's divergent suffix.
4. At eligible scheduler block boundaries, publish new immutable state snapshots tagged by processed-token count and manage retention or eviction through the unified block manager (since router affinity alone cannot reconstruct evicted recurrent state).

In vLLM (`vllm/v1/core/single_type_kv_cache_manager.py` at commit `6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9`), `MambaManager` implements aligned block lookup, internal periodic checkpoints, partial-tail caching, and pending copy tracking. Enabling vLLM `v0.30.0`'s sub-block fine-grained matching mode specifically requires setting `mamba-cache-mode=align`, enabling EAGLE or single-module multi-token prediction (`MTP`) on the Mamba group, and configuring an explicit `prefix-match-unit` that is smaller than the Mamba block size and evenly divides all applicable group block sizes (multi-module MTP is excluded in that release's fine-grained mode, though standard block-boundary hybrid prefix reuse does not require speculative decoding).

## Results and Boundaries

- Analytical replay reduction: in the 90-token shared-prefix example with `C = 64`, resuming from the 64-token aligned snapshot cuts shared-prefix recomputation from 90 tokens down to 26 replayed tokens. These figures describe exact boundary arithmetic from the cache design rather than an end-to-end latency benchmark.
- Trade-offs and workload boundaries: finer checkpoint intervals reduce replay FLOPs during prefill but consume HBM blocks for retained recurrent matrices, increase copy-on-write traffic, and reduce capacity available for active KV pages. Workloads with shared system prompts, tree search, or multi-turn continuations amortize snapshot retention well, whereas traffic with unshared single-turn prompts spends memory storing snapshots that never hit before eviction. Enforcing the cross-group intersection rule prevents an attention-only cache hit from silently pairing with stale recurrent history.

## References

- [vLLM v0.30.0 automatic prefix caching](https://docs.vllm.ai/en/v0.30.0/features/automatic_prefix_caching/): fine-grained checkpoint option and exact documented prerequisites.
- [vLLM hybrid cache design](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager.html): shared pages, group allocation, prefix intersection, and documented experimental limits.
- [`MambaManager` at `6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9`](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/v1/core/single_type_kv_cache_manager.py): implemented aligned/fine-grained lookup, checkpoint retention, and copy-on-write lifecycle.

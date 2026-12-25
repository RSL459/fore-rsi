<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce KV Reads Through Query-Aware Page Selection

Permanent token-eviction policies shrink long-context memory traffic by discarding low-score tokens irreversibly, which breaks multi-turn conversations whenever a follow-up question asks about details dropped on an earlier turn. Query-aware page selection (such as Quest) retains the entire paged key-value (KV) cache in memory while scoring compact per-page min/max bounding boxes at each decode step to read only the top-k relevant pages. Published Quest benchmark evaluations and upstream cache-architecture analysis show up to 7.03x faster self-attention kernels and 1.74x to 2.23x end-to-end decode speedups at 32K context without permanent context loss.

## Motivation

During long-context autoregressive decoding (such as 32K to 128K tokens of code, logs, or books), generating each new token forces standard attention kernels to stream every historical K and V page out of GPU high-bandwidth memory (HBM), making decode inter-token latency heavily memory-bandwidth-bound. Even though softmax attention weights concentrate almost all probability mass on a few dozen tokens for any single query vector, which tokens matter shifts dynamically from step to step and across multi-turn user questions.

Heuristic eviction schemes (such as heavy-hitter or sliding-window pruning) permanently delete unselected KV entries after prefill or early decode steps. Once an entry is evicted to save memory, any later turn asking for a needle-in-a-haystack fact buried in that region fails outright. The core challenge is separating KV read-bandwidth reduction from permanent KV deletion so each decode query touches only a small fraction of HBM bytes while keeping every historical page recoverable for future turns.

## Principles and Analysis

Quest partitions the retained KV cache into fixed-size blocks of `S` tokens and maintains two summary metadata vectors per key page `p` and attention head: the coordinate-wise minimum `min_p(k_i)` and maximum `max_p(k_i)` across all tokens stored in that page. For a live decode query vector `q`, Quest computes a coordinate-wise upper bound on the maximum dot product achievable by any key inside page `p`:

```text
U_p(q) = sum_i max(q_i * min_p(k_i), q_i * max_p(k_i))
```

Because `q_i * k_i <= max(q_i * min_p(k_i), q_i * max_p(k_i))` holds along every feature coordinate `i`, no individual key inside page `p` can have a true attention logit `q · k` exceeding `U_p(q)`. However, because the coordinate minima and maxima inside a page typically come from different tokens, `U_p(q)` is a conservative bounding-box estimate rather than an exact max-dot-product search, and ranking pages by `U_p(q)` provides approximate sparse attention without a formal bound on omitted softmax probability mass.

For page size `S`, total context length `N`, and selected page budget `K`, the HBM read traffic for min/max metadata plus selected K/V pages relative to a full K/V scan (assuming matching element precision and excluding workspace overhead) is approximately:

```text
traffic_ratio = 1 / S + (K * S) / N
```

At `S = 16`, `N = 32768`, and `K = 128` pages (a 2,048-token budget), `1/16 + 2048/32768 = 0.0625 + 0.0625 = 12.5%` of full KV read bytes. This 8x reduction in theoretical KV read volume does not translate into an 8x end-to-end model speedup because metadata scoring, top-k sorting, kernel launch overhead, dense early layers, and model weight projections (MLP and QKV GEMVs) remain unchanged.

## Method

Query-aware selection keeps the full paged K/V allocation intact alongside a lightweight `[num_pages, num_heads, head_dim]` min/max metadata table updated incrementally as tokens append. Because attention weights in the earliest transformer layers are diffuse rather than sharply sparse, Quest leaves the first two layers dense and applies page selection from layer 2 onward. Note that page budgets control HBM read bandwidth rather than HBM storage footprint; if unselected pages are offloaded to host DRAM instead of staying in HBM, selection misses incur PCIe fetch latency.

Within each sparse layer and head, decode execution proceeds in four steps:

1. Append the newly generated token's key and value to the active page and update that page's coordinate-wise `min_p` and `max_p` vectors in place.
2. Given current query `q`, evaluate `U_p(q)` across all pages by multiplying each coordinate `q_i` against `max_p(k_i)` when `q_i >= 0` and against `min_p(k_i)` when `q_i < 0`.
3. Select the top-`K` page indices per head within the token budget and gather their valid token slots.
4. Load full K and V vectors exclusively for those `K` pages, compute exact causal dot-product attention and softmax normalization over the selected subset, and accumulate weighted values.

Architecturally, query-time page scoring lives inside the attention kernel execution path (as in Quest's custom FlashInfer-based kernels). General serving cache layers, including vLLM's paged block tables and NIXL connectors, LMCache's multiprocess sparse segment retrieval, NVIDIA Dynamo's KV Block Manager (KVBM), and Mooncake's Transfer Engine, provide block storage and data-movement plumbing rather than per-step query bounding-box selection.

## Results and Boundaries

- Measured outcome: On Llama-2-7B at a 32K-token context length with a 2,048-token active budget (`S = 16`, `K = 128`), Quest benchmarks report a 7.03x self-attention kernel speedup over full-attention FlashInfer on an NVIDIA RTX 4090 (CUDA 12.2). In end-to-end decoding benchmarks on an NVIDIA RTX 6000 Ada at the same 32K context and 2,048-token budget, Quest achieves 1.74x higher decode speed with FP16 weights and 2.23x higher speed with 4-bit AWQ weights (where reduced weight traffic makes KV reads a larger share of step time); note that kernel and end-to-end figures were measured on distinct GPU SKUs.
- Trade-offs and boundaries: Because all KV pages remain resident in HBM so later queries can attend to previously skipped spans, HBM capacity usage actually increases slightly by `2 / S` of key size (`~6.25%` of total KV at `S = 16`) for min/max summaries. Broad aggregation queries (such as counting every occurrence of an event across an entire document) require larger `K` budgets than single-fact passkey retrieval to avoid accuracy loss.

## References

- [Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference (June 2024)](https://arxiv.org/html/2406.10774v1)
- [vLLM NIXL connector compatibility specification](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/docs/features/nixl_connector_compatibility.md)
- [LMCache multiprocess blend and segment retrieval design](https://github.com/LMCache/LMCache/blob/4d69cdc43ac9bab9c0c1cd5cac380c480cb32224/docs/design/v1/multiprocess/modules/blend.md)
- [NVIDIA Dynamo KVBM onboarding architecture](https://github.com/ai-dynamo/dynamo/blob/7708f041a965e35374af976ab8ad610b9537e3bc/lib/kvbm-engine/docs/onboarding.md)
- [Mooncake Transfer Engine C++ interface](https://github.com/kvcache-ai/Mooncake/blob/342c8aeece6b4eefb76c6b8b31ccfac8dde07aa3/mooncake-transfer-engine/include/transfer_engine.h)

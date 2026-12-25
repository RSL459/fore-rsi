<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Indexer Cost with Query-Dependent Head Routing

Token-level sparse attention architectures such as DeepSeek Sparse Attention (`DSA`) cap main attention compute by attending only to a fixed top-k set of historical tokens, yet scanning the entire context with every indexer head still scales linearly with sequence length during decode and quadratically during prefill. Query-dependent indexer head routing (`MISA`) prunes redundant head-key dot products using coarse block-pooled key summaries on frozen pretrained checkpoints without modifying the downstream Multi-head Latent Attention (`MLA`) kernel. This mechanism is backed by published MISA fidelity evaluations and open-source vLLM and TileLang kernel implementations.

## Motivation

When serving long-context models such as DeepSeek-V3.2 or GLM-5 at 64K to 128K context lengths, running dense attention over every historical token dominates prefill FLOPs and decode memory traffic. DeepSeek Sparse Attention (`DSA`) addresses this by splitting attention into two stages: a lightweight multi-head indexer first scores every past token against the current query, and the main Multi-head Latent Attention (`MLA`) kernel then attends only to the highest-scoring `k` tokens (such as `2,048` tokens per query).

Once main MLA work is capped at a constant `2,048` tokens, however, the supposedly cheap indexer stops being negligible as context grows. Because the default indexer evaluates dot products across all `H` indexer heads for every single historical token `s`, indexer scoring grows as `O(H * L)` at every decode step and `O(H * L^2)` across a full prefill of length `L`. At tens of thousands of tokens, evaluating every indexer head before discarding most of the context becomes a major bottleneck, raising the question of whether most head evaluations can be skipped dynamically per query without retraining the base model.

## Principles and Analysis

For query position `t`, historical token `s`, indexer head `j` out of `H`, shared historical index key `k(s)`, per-head query vector `q(t, j)`, and learned head importance weight `w(t, j)`, the DSA indexer computes token relevance scores as:

```text
I(t, s)     = sum_{j=1..H} w(t, j) * ReLU(q(t, j) · k(s))
selected(t) = topk_s I(t, s)
```

During model pretraining, this indexer is distilled against aggregated main-attention weights before sparse fine-tuning; in DeepSeek-V3.2, `selected(t)` retains `2,048` tokens per query. Note that `I(t, s)` uses weighted `ReLU` dot products over a shared index key `k(s)` rather than MLA's per-head softmax logits.

MISA exploits the observation that for a given query `t`, only a subset of indexer heads contribute significant positive `ReLU` activations over the context. By maintaining mean-pooled index keys over contiguous blocks of `B` tokens, MISA first evaluates all `H` query heads against `ceil(L / B)` block summaries to estimate each head's affinity for the current query, then scans the full token history using only the top `h` routed heads (`h < H`). Token-level dot-product arithmetic drops from `H * L` to:

```text
routed_ops(L) = H * ceil(L / B) + h * L
```

Because `k(s)` is shared across indexer heads, scanning history with `h` heads still reads every historical key `k(s)` from memory once. Head routing therefore cuts indexer compute (`FLOPs` and register accumulation) sharply, whereas HBM byte traffic falls much less unless paired with key quantization or block skipping.

## Method

MISA maintains block-pooled key summaries incrementally during index-cache insertion while routing indexer heads independently for each query token. During prefill, block pooling respects each query's causal mask boundary so future keys never leak into head routing; during decode, newly appended keys update the trailing partial block summary.

To guard against approximation loss when aggressive head pruning drops a secondary head, the two-stage `MISA†` variant uses `h` routed heads to shortlist a wider candidate pool first, then re-evaluates the exact `H`-head DSA score exclusively on those shortlisted tokens before taking the final top-k. In the reference configuration (`h = 8` routed heads, pooling block size `B = 1,024` tokens, `8,192` first-stage candidates, and `2,048` final tokens), full-head reranking sharpens ranking accuracy inside the `8,192`-token candidate set, though it still cannot recover an isolated high-affinity token ("needle") if `1,024`-token mean pooling washed out its signal enough to miss the `8,192` shortlist.

Execution proceeds in four steps:

1. Maintain mean-pooled summaries over valid index-key blocks of size `B` and score all `H` indexer query heads against those summaries to estimate per-head affinity.
2. Select the top `h` heads for each query and compute the weighted `ReLU` score across all valid historical keys `k(s)` using only those `h` heads.
3. Either select the final top-k tokens directly (one-stage MISA) or gather the wider candidate set (such as `8,192` tokens) and recompute exact `H`-head DSA scores over those candidates before final top-k selection (`MISA†`).
4. Pass the selected physical KV page indices to the unchanged sparse MLA kernel, keeping index-key quantization scales completely separate from MLA KV-cache formats.

The author patch packages target `vLLM 0.17.0`, `Transformers 5.2.0`, and `TileLang 0.1.7.post3` (one-stage and two-stage packages are mutually exclusive; install only one at a time), with `misa_ops.py` and `indexers.py` owning head routing and candidate reranking. Query-norm head selection is a distinct heuristic. Meanwhile, upstream vLLM (`vllm/model_executor/layers/sparse_attn_indexer.py` at commit `6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9`) already provides quantized index scoring, candidate-block masking, and distributed exact top-k merging; exact distributed merging preserves true full-head DSA rankings, whereas MISA introduces an intentional head-pruning approximation.

## Results and Boundaries

- Measured scope and applicability: MISA applies directly to off-the-shelf `DeepSeek-V3.2` and `GLM-5` checkpoints without fine-tuning, cutting head-key dot-product arithmetic at long contexts under the evaluated `8`-head, `1,024`-block, `8,192`-to-`2,048` two-stage setup (reporting selection compute savings and retrieval fidelity rather than a universal end-to-end serving throughput multiplier).
- Trade-offs and boundaries: maintaining pooled summaries, selecting heads, and running two-stage reranking add fixed kernel stages that short prompts fail to amortize. Once head pruning shrinks dot-product compute, shared-key HBM reads and top-k selection latency become the next ceilings. Furthermore, rare single-token needles averaged across `1,024`-token blocks can diverge from exact full-head DSA selection, an algorithmic approximation separate from `FP8`/`FP4` index-key quantization error and downstream MLA cache quantization.

## References

- [DeepSeek-V3.2 report, v1](https://arxiv.org/html/2512.02556v1): indexer formula, training, top-k, and MLA relationship.
- [MISA, 2026-05-08, v1](https://arxiv.org/html/2605.07363v1): pooled-key head routing, reranking, complexity, and empirical fidelity.
- [Author implementation README at `dc9f3a3b7938bd26e165b0c99e3b6ea627d1ecfc`](https://github.com/MuLabPKU/TransArch/blob/dc9f3a3b7938bd26e165b0c99e3b6ea627d1ecfc/MISA_preprint/README.md), [two-stage kernels](https://github.com/MuLabPKU/TransArch/blob/dc9f3a3b7938bd26e165b0c99e3b6ea627d1ecfc/MISA_preprint/misa_vllm_patch_2stage/misa_vllm_patch/misa_ops.py), and [indexer wrapper](https://github.com/MuLabPKU/TransArch/blob/dc9f3a3b7938bd26e165b0c99e3b6ea627d1ecfc/MISA_preprint/misa_vllm_patch_2stage/misa_vllm_patch/indexers.py): released patch scope and actual routing/reranking.
- [vLLM indexer at `6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9`](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/model_executor/layers/sparse_attn_indexer.py): scoring/quantization/top-k and candidate-block execution at this revision.

<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Allocate Verification Nodes by Draft Path Confidence

Tree-based speculative decoding hedges against early draft mistakes by verifying multiple branching continuations in one target pass, yet every verified node consumes target compute while only a single root-to-leaf path can ever be committed. Allocating a fixed verification node budget dynamically by cumulative root-to-node draft confidence (`EAGLE-2`) concentrates depth on predictable spans and breadth on uncertain branch points without inflating target batch size. This tree-construction discipline is backed by the EAGLE-2 paper and SGLang EAGLE worker source and documentation analysis.

## Motivation

In linear-chain speculative decoding, a single unlucky guess at slot `1` throws away slots `2` through `K` even if the drafter's second-choice token at slot `1` would have matched the target cleanly. Tree-based speculative decoding addresses this by branching into multiple candidate tokens at ambiguous positions and verifying the resulting draft tree in a single target forward pass using a custom tree attention mask.

However, a naive fixed-shape tree (such as branching `3`-ways at every depth) explodes exponentially in node count, while every node admitted into the target pass adds query rows to attention, linear projections, and full-vocabulary LM-head multiplications. Because all sibling branches are mutually exclusive (at the end of the step, the model commits at most one winning path and discards every sibling branch) adding low-probability tree nodes slows down target verification without meaningfully raising expected accepted length. Given a strict hardware budget of `M` total verification nodes, the engine must decide dynamically per step whether to spend those `M` nodes extending one confident chain deeply or hedging sideways across uncertain early tokens.

## Principles and Analysis

`EAGLE-2` observes that well-calibrated draft probabilities provide a direct online proxy for path survival. Because a candidate node at depth `d` can only be accepted if every ancestor from depth `1` to `d - 1` is also accepted, `EAGLE-2` scores each expanded candidate node by the cumulative product of conditional draft probabilities along its unique root-to-node path:

```text
path_score[root] = 1.0
path_score[node] = path_score[parent] * draft_prob(node | ancestors(node))
```

Multiplying along the ancestor chain naturally penalizes "false confidence" deep inside unlikely branches: a token with conditional probability `0.95` beneath a dubious `0.05` root choice receives `path_score = 0.0475`, ranking below a `0.25` second-choice alternative right at the root. Furthermore, because every conditional probability lies in `[0, 1]`, `path_score[child] <= path_score[parent]` always holds. Selecting the global top-`M` nodes by `path_score` with shallow-depth tie-breaking therefore guarantees valid ancestor closure automatically, no child node is ever retained while its parent is pruned. Note that because sibling branches represent mutually exclusive futures, summing `path_score` across a branching tree serves as an effective node-selection heuristic rather than exact expected accepted length under arbitrary stochastic tree verifiers.

## Method

Dynamic tree construction operates over a single target model and a single compatible feature-conditioned `EAGLE` (`EAGLE-2` or [self-conditioned EAGLE-3](draft-rollout-training.md)) draft module, never duplicating models across branches. Over `S` draft expansion steps, the drafter expands only the top-`k` highest-scoring frontier nodes at each depth, then globally reranks all visited candidates to keep the best `M` nodes within the target verification budget. Flattening those `M` nodes into a 1D token array paired with tree depth position IDs and an ancestor-only causal attention mask ensures each candidate node attends strictly to the committed prompt prefix plus its own ancestors, never leaking information across sibling branches.

During target verification, greedy (`temperature = 0`) decoding simply walks down the tree following whichever child matches the target's `argmax` prediction until no matching child exists, then appends the target's `argmax` token at that leaf/mismatch point. Under stochastic (`temperature > 0`) sampling, the verifier must step down the tree sequentially using coupled multi-branch residual rejection sampling (testing siblings at a node against the target distribution and updating the residual distribution as siblings reject), never running independent `p / q` coin flips across every branch and picking the longest surviving path, which would severely bias output probabilities toward long draft branches.

Conceptually, dynamic confidence-budgeted tree speculation executes:

```text
frontier = [committed_root]               # path_score = 1.0
for step in 1 .. num_steps:
    expand frontier with EAGLE draft module -> (token, parent, conditional_prob)
    path_score[child] = path_score[parent] * conditional_prob
    frontier = top_k_by_path_score(current_depth_children)
selected_tree = top_M_global_with_shallow_ties(all_expanded_nodes)
build ancestor-only tree attention mask and tree position IDs
run single target forward pass over flattened selected_tree
walk and verify one valid causal path; commit winning path + correction/bonus; discard all other nodes
```

In SGLang (`python/sglang/srt/speculative/eagle_worker_v2.py` and `docs/docs/advanced_features/speculative_decoding.mdx` at commit `e9400c5a8f3a0d0312a37aecef694f5edfd69341`), three coupled CLI flags govern tree geometry: `--speculative-num-steps` (maximum tree depth `S`), `--speculative-eagle-topk` (branching factor per frontier node), and `--speculative-num-draft-tokens` (total verified node budget `M`). Deployers should either leave all three flags unset so SGLang applies hardware/batch-tuned defaults or set all three explicitly together. When `--speculative-eagle-topk 1` is selected, the tree collapses to a linear chain of capacity `steps + 1`. Crucially, SGLang's CPU/GPU overlap scheduler supports `topk = 1` linear chains, whereas branching trees (`topk > 1`) route through a non-overlapped scheduling path.

## Results and Boundaries

- Adaptive shape vs overhead trade-off: path-confidence budgeting stretches the `M`-node budget into deep chains during deterministic code or formula spans and fans out into wider shallow trees at uncertain clause starts, avoiding deep compute waste under weak roots. In exchange, tree drafting incurs multi-round frontier expansion, custom tree-mask generation, `M` full-vocabulary LM-head rows per request, and post-verification KV page compaction for discarded sibling nodes.
- Scheduling and state boundaries: because enabling `topk > 1` in SGLang forfeits CPU/GPU overlap scheduling (and custom tree attention kernels often run slower per token than contiguous chain kernels), a `16`-node branching tree does not have the same wall-clock iteration cost as a `16`-token linear chain, at medium-to-high concurrency, `topk = 1` with `EAGLE-3` frequently outperforms wider trees in net tokens per second. Finally, while paged KV caches discard rejected sibling branches by dropping unreferenced page/slot indices, hybrid models with recurrent layers require explicit non-KV rollback or [recurrent state replay buffers](../attention-state/state-write-replay.md).

## References

- [EAGLE-2 paper, v2](https://arxiv.org/html/2406.16858v2): context-aware dynamic draft trees, cumulative path-confidence reranking, and ancestor-only tree attention masks (2024).
- [Pinned SGLang speculative decoding guide](https://github.com/sgl-project/sglang/blob/e9400c5a8f3a0d0312a37aecef694f5edfd69341/docs/docs/advanced_features/speculative_decoding.mdx) and [SGLang EAGLE worker v2](https://github.com/sgl-project/sglang/blob/e9400c5a8f3a0d0312a37aecef694f5edfd69341/python/sglang/srt/speculative/eagle_worker_v2.py): tree CLI parameter contracts and `topk = 1` overlap-scheduler boundaries.
- [EAGLE-3 paper](https://arxiv.org/html/2503.01840): self-conditioned multi-layer feature drafter compatible with this outer tree-allocation loop.

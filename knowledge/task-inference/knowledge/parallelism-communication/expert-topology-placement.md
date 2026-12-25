<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Balance Expert and Network Load Through Topology-Aware Replica Placement

Assigning mixture-of-experts weights across GPUs purely to equalize per-GPU token counts can saturate slower inter-node network links or cross-socket buses whenever frequently co-activated experts land in different physical domains. Hierarchical topology-aware placement packs related expert groups into fast intra-node islands and allocates redundant local replicas to hot experts within available memory budgets. This design is supported by upstream vLLM, LPLB, and DeepEP source analysis and communication payload modeling.

## Motivation

Imagine serving a large mixture-of-experts (MoE) model across multiple eight-GPU servers where GPUs inside a server communicate over high-bandwidth NVLink switches, while traffic between servers crosses much narrower remote direct memory access (RDMA) network interface cards (NICs). During each MoE layer, every token is routed to its top-k selected experts, sent across the fabric, processed by expert matrix multiplications, and returned to its origin rank.

A placement solver that looks only at arithmetic token counts per GPU hits a sharp trade-off. Spreading hot experts globally across servers equalizes matrix-multiply work, yet forces a large fraction of token activations (and periodic weight migrations) across the slower inter-node RDMA boundary. Conversely, pinning experts strictly to local islands without redundancy keeps traffic off the inter-node network, but leaves individual GPUs overloaded whenever real traffic concentrates on a few popular experts. Systems such as vLLM's Expert Parallelism Load Balancer (EPLB) and DeepSeek's Linear-Programming Load Balancer (LPLB) must therefore optimize expert compute balance and physical link locality together.

## Principles and Analysis

Replicating a popular expert changes the physical destination graph available to token dispatch without altering the model's trained router scores or logical expert choices. Placing an extra copy on a nearby GPU inside the same high-bandwidth domain absorbs compute hotspots without adding inter-node hops, provided the online token dispatcher actually routes overflow tokens to that nearby replica. By contrast, placing a replica on a remote node balances GPU compute at the cost of extra inter-node dispatch and combine traffic.

To see the scale of boundary traffic, consider one MoE layer with hidden dimension `H = 4096` and BF16 (`2`-byte) activations. If `1000` token-expert evaluations cross a node boundary, the raw activation payload in the dispatch direction alone is `1000 * 4096 * 2 = 8,192,000` bytes (roughly `8.19 MB`), before counting routing metadata, quantization scales, packet headers, or alignment padding. Two structural effects separate real network load from a naive `top-k` multiplier: if a single token selects multiple experts residing on the same remote node, the transport layer can deduplicate the outgoing input vector, whereas the combine phase must always transmit distinct expert outputs back on a separate return leg.

## Method

### Design

Hierarchical physical placement preserves logical routing semantics while aligning expert layout with hardware domains. First, model-defined expert groups are packed onto nodes so co-routed experts stay inside one server where possible. Second, redundant replica slots are allocated inside those nodes to split hot-expert demand, and physical copies are balanced across the node's local GPUs. Because every redundant expert copy consumes high-bandwidth memory (HBM) that would otherwise hold key-value (KV) cache pages, the redundancy budget must fit within the serving memory envelope.

At the per-batch dispatch level, LPLB constructs its replica-to-original (`r2o`) graph using structured topologies such as cube, hypercube, or torus networks. A cube graph connects an eight-GPU intra-node subgroup, whereas a torus topology bridges local NVLink neighbors with adjacent nodes. Physical GPU-to-NIC affinity and shared switch fabrics (not raw server count alone) define the true communication domains.

### Implementation

vLLM's default EPLB policy (`vllm/distributed/eplb/policy/default.py`) executes a four-step hierarchical placement:

1. Sum historical activation demand within each model-defined expert group, sort groups in descending order of demand, and assign each group to the lightest non-full node bin under equal group-count capacity per node.
2. Initialize one physical copy per local logical expert. Iteratively assign each remaining redundant slot within the node to the expert with the highest current `demand / replica_count` ratio, incrementing its replica counter after each assignment.
3. Sort all resulting physical expert copies by their estimated per-copy load (`demand / replica_count`), pack them greedily into the lightest non-full GPU bin inside the node, and publish the updated logical-to-physical mapping table.
4. Fall back to flat global packing across all GPUs when expert-group counts are not evenly divisible by the node topology; note that this fallback sacrifices intra-node locality guarantees.

When newly assigned physical slots require weight updates, DeepEP's `lb_prefetch_weights` primitive transfers expert weights alongside their quantization scale tensors over NVLink into pre-reserved buffers using caller-supplied redundancy mappings. Every rank in the communication domain must invoke the collective (even ranks receiving zero new slots) before token dispatch switches to the new mapping. All physical copies of a logical expert must hold bit-identical weights and scale tensors; modifying router biases or top-k selection rules changes model behavior rather than physical placement.

## Results and Boundaries

- Structural outcomes: Hierarchical group-then-replica packing confines most dispatch and combine bytes to intra-node NVLink switches while splitting hot-expert matrix multiplies across local GPUs. Compared with flat global load balancing, it prevents inter-node RDMA links from becoming the layer bottleneck even when global token histograms look uniform.
- Trade-offs and boundaries: End-to-end MoE layer latency is governed by the maximum of the slowest GPU rank and the most congested interconnect link, not by token-count variance alone. Redundant slots reduce KV cache headroom, and overly frequent rebalancing can spend more bandwidth migrating multi-megabyte expert weights than it saves on routed activations. Finally, mainline DeepEP provides low-level NVLink weight-prefetch primitives rather than a standalone replication policy, and experimental topology extensions in DeepEP PR #500 target the `antgroup-opt` branch rather than `main`.

## References

- [vLLM EPLB default placement policy, commit 6849ca69](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/distributed/eplb/policy/default.py): hierarchical group packing, greedy replica allocation, and global fallback.
- [DeepSeek LPLB repository, commit 0490f794](https://github.com/deepseek-ai/LPLB/tree/0490f79452f7ef277e814449600b1b1dd4c663b3): cube, hypercube, and torus `r2o` replica graphs and online batch assignment.
- [DeepEP main branch, commit 93eb6eb2](https://github.com/deepseek-ai/DeepEP/tree/93eb6eb238127e96c6d7a4a625a6dad158348509): `lb_prefetch_weights` NVLink weight-transfer contract.
- [DeepEP PR #500 (`antgroup-opt`)](https://github.com/deepseek-ai/DeepEP/pull/500): branch-specific topology and rebalancing extensions.
- Related entries: [online batch replica assignment](../moe-execution/batch-replica-assignment.md) and [windowed expert rebalancing](../moe-execution/expert-window-rebalancing.md).

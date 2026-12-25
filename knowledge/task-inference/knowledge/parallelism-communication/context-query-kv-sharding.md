<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Scale Long-Context Attention Through Query and KV Sharding

Long-context transformer serving encounters opposite scaling bottlenecks during prompt processing and token generation: prefill computes attention over tens of thousands of query tokens at once, whereas autoregressive decode evaluates a single new query against a massive stored history. Matching the parallel sharding axis to each phase (causal-balanced query sharding during prefill and distributed key-value history sharding with partial-attention reduction during decode) eliminates rank imbalance and duplicate memory storage. This method is grounded in upstream vLLM and YunChang source analysis alongside published long-context attention evaluations.

## Motivation

Consider serving a 128K-token prompt across an eight-GPU node. During prefill, tens of thousands of query tokens arrive together, saturating attention compute while causal masking gives late tokens far more history to attend to than early tokens. Once generation starts, each decode step has only one new query token per sequence, so arithmetic drops sharply while reading and storing the giant key-value (KV) cache becomes the main bottleneck. If a model uses few KV heads, or tensor parallelism (TP) has already divided those heads down to one per rank, simply duplicating the entire KV history across ranks wastes most of the cluster's memory.

Grouping both phases under a single generic label such as sequence parallelism or context parallelism (CP) obscures which tensor axis is actually split and what messages cross the interconnect. Applying a prefill-oriented query-sharding layout unaltered during decode leaves persistent KV caches duplicated across ranks, whereas applying decode-oriented KV sharding directly to prefill forces heavy query and output traffic without balancing causal attention work. Effective long-context serving therefore requires distinct sharding designs tailored to prefill and decode geometry, coordinated across the shared KV cache.

## Principles and Analysis

Two complementary primitives distribute long-sequence prefill attention:

- DeepSpeed-Ulysses starts with query, key, and value (`Q/K/V`) tensors sharded along the sequence dimension. An `all-to-all` collective transposes ownership so each rank holds the full sequence for a disjoint subset of attention heads, runs local attention on those heads, and applies an inverse `all-to-all` to restore sequence-sharded outputs. Because heads are partitioned across ranks, the number of KV heads restricts how far straightforward Ulysses scaling can go, especially under grouped-query attention or existing TP head splits.
- Ring attention keeps query sequence shards stationary on each rank and circulates KV blocks around a logical ring. Each rank updates a numerically stable running softmax over incoming KV blocks without materializing the full attention score matrix.

Because Ulysses partitions heads via `all-to-all` while ring attention streams KV blocks point to point, combining them separates two orthogonal communication dimensions. Furthermore, pairing an early causal query chunk with a late causal query chunk on each rank ("zigzag" ordering) equalizes total unmasked attention work per rank.

During single-token decode, query-token sharding offers no parallelism for a one-token query. Instead, decode context parallelism (DCP) shards the historical KV sequence across ranks, broadcasts or replicates the small decode query, and merges each rank's partial attention output using its local log-sum-exp normalizer.

## Method

### Design

Unified Sequence Parallelism (USP) arranges ranks into orthogonal Ulysses and ring process groups whose sizes multiply to the total sequence-parallel degree: for example, a 2-way Ulysses group times a 4-way ring group across eight GPUs. Placing frequent `all-to-all` transposes inside the highest-bandwidth local domain and running ring KV circulation across the outer domain allows block-wise attention compute to hide ring transfer latency. Zigzag chunk pairing balances causal prefill compute while preserving each token's true sequence position for rotary position embeddings (RoPE) and causal masks.

For persistent serving caches, prefill context parallelism (PCP) and decode context parallelism (DCP) address different state layouts. DCP partitions stored KV history across ranks inside an existing TP group and exchanges only compact query and partial-output tensors. When a model has a single KV head under 8-way TP, DCP replaces eight identical KV replicas with distributed KV ownership without adding extra GPUs. By contrast, query-sharded PCP alone does not automatically shard persistent KV storage: in vLLM's PCP-only decode path, ranks gather newly produced KV entries to maintain complete local KV replicas, whereas combining PCP with DCP keeps decode queries replicated across distributed KV shards.

### Implementation

For USP prefill execution:

1. Permute input query chunks into the supported causal-balanced zigzag order while keeping original token position IDs intact for RoPE and masking.
2. Execute an `all-to-all` transpose on `Q/K/V` within the Ulysses subgroup to trade sequence shards for head shards.
3. Circulate `K/V` blocks step by step around the ring subgroup. For each causally valid block, update the running row-wise logit maximum, exponential normalization sum, and weighted value accumulator.
4. Normalize the accumulated attention output after the final ring step, execute the inverse `all-to-all` transpose, and invert the zigzag permutation.

For DCP decode execution, each rank `r` computes its locally normalized partial attention output `o_r` and scalar log-normalizer `lse_r` over its owned KV history slice, then combines them across the DCP group:

```text
L = logsumexp_r(lse_r)
o = sum_r exp(lse_r - L) * o_r
```

Ranks holding zero valid tokens for a sequence (`lse_r = -inf`) must be skipped during reduction rather than multiplying undefined local output values. Practical eligibility depends on head divisibility, TP-to-KV-head ratios, paged-cache backend support, and multi-token speculative query handling. Standalone forward-pass libraries such as YunChang implement USP attention kernels without managing paged serving caches, and vLLM's deployment guide notes that several prefill CP combinations remain under active development.

## Results and Boundaries

- Measured and structural outcomes: Query sharding distributes quadratic long-prefill attention across ranks, and zigzag causal pairing eliminates the ~2x work skew between the earliest and latest sequence shards. On the decode side, DCP eliminates redundant KV copies across TP ranks, directly expanding maximum context length and concurrent request capacity.
- Trade-offs and boundaries: USP adds `all-to-all` transposes, ring block traffic, and temporary staging buffers; on short prompts, kernel launch and reshape overhead can exceed the saved attention compute. DCP adds per-step query/output collectives and log-sum-exp merge kernels, meaning it raises batch throughput through higher KV capacity rather than accelerating an isolated single-request decode step. In addition, training-oriented BF16/FP16 benchmarks in the original USP paper should not be extrapolated directly to paged continuous-batching decode without workload-specific measurement.

## References

- [USP: A Unified Sequence Parallelism Approach for Long Context Generative AI (arXiv:2405.07719)](https://arxiv.org/abs/2405.07719): hybrid Ulysses-plus-ring formulation and training/attention benchmarks.
- [YunChang repository, commit a5f8f600](https://github.com/feifeibear/long-context-attention/tree/a5f8f600d435ced180a97c91c68e87ff3cfb8f89): reference USP and zigzag ring-attention kernel implementations.
- [vLLM context-parallel deployment guide, commit 6849ca69](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/docs/serving/context_parallel_deployment.md): PCP/DCP compatibility rules and TP/KV-head constraints.
- [vLLM V1 PCP attention operations (`vllm/v1/attention/ops/pcp.py`), commit 6849ca69](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/v1/attention/ops/pcp.py): cache gathering and PCP/DCP operational boundaries.

<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Balance Batch Load Through Expert Replica Assignment

Even after popular Mixture-of-Experts (`MoE`) weights are replicated across expert-parallel (`EP`) GPUs using historical traffic statistics, bursty single-step token routing can still overload one GPU while leaving sibling ranks idle. Online linear-programming load balancing (`LPLB`) redistributes per-batch token evaluations across already-resident physical expert replicas without migrating weights or altering the model's logical router choices. This runtime mechanism is backed by DeepSeek LPLB planner source analysis, standalone solver latency measurements, and DeepEP communication interface comparisons.

## Motivation

In an expert-parallel (`EP`) MoE deployment, different GPUs host different subsets of expert feed-forward networks, and an all-to-all dispatch step routes each token to the GPUs holding its selected top-k experts. Because every rank must wait at the combine barrier until the busiest GPU finishes its expert matrix multiplications, a single overloaded GPU stalls the entire cluster for that layer.

Windowed replication policies address long-term skew by placing extra physical copies of historically popular ("hot") experts onto multiple GPUs. Within any individual decode or prefill batch, however, momentary prompt content still creates sharp routing spikes, and naively splitting a replicated expert's tokens `50/50` across its two host GPUs ignores how much unreplicated work each GPU already carries in that exact step. If GPU A is swamped with unreplicated local experts while GPU B sits nearly empty, sending half of a shared expert's tokens to GPU A still leaves GPU A bottlenecking the step. Solving an online assignment over the batch's live expert counts lets the engine steer shared-expert tokens selectively toward whichever replica host currently has spare headroom, without moving weights or changing mathematical outputs.

## Principles and Analysis

Given a fixed physical placement of expert replicas across ranks, let `n_e` denote the number of token-expert evaluations routed to logical expert `e` in the current batch, and let `x[e, r]` denote how many of those evaluations are sent to physical rank `r`. Minimizing the worst-case rank load across the batch corresponds to the minimax linear program:

```text
minimize z
subject to sum_r x[e, r] = n_e
           sum_e x[e, r] <= z
           x[e, r] >= 0,  only where replica(e, r) exists
```

Here `z` bounds the maximum total token-expert rows processed by any rank. This formulation illustrates the optimization objective directly (the compiled production solver uses a specialized graph structure and converts fractional ratios into discrete integer row assignments).

To see why global rank-aware assignment outperforms static equal splitting, suppose Rank A initially carries `80` routed rows and Rank B carries `20` rows, where `40` of Rank A's rows belong to a replicated expert that also resides on Rank B. Static `50/50` splitting of that shared expert would leave Rank A with `60` rows and Rank B with `40`. Solving the minimax objective moves `30` of the `40` shared rows to Rank B, equalizing both ranks at `50` rows each, whereas unreplicated experts remain pinned to their sole host rank. Note that top-k routing counts token-expert evaluations (`T * K`) rather than raw request counts, and balancing row totals approximates balancing wall-clock kernel duration only when grouped-GEMM tile utilization and interconnect hops are comparable across ranks.

## Method

LPLB separates slow weight topology setup from sub-millisecond per-batch traffic steering. Before serving batches (or whenever slow [windowed balancing](expert-window-rebalancing.md) refreshes placement), the planner establishes a structured redundancy graph with an equal number of redundant physical slots per rank, where each replicated logical expert occupies exactly two physical copies across the EP group. Every replica slot holds identical expert weights and quantization scales so redirecting a token to an alternate copy produces bit-compatible expert evaluations without touching logical expert IDs or router gating weights.

On every forward pass, online replica assignment runs in four steps:

1. Invoke `count_workload` over the local batch's selected logical expert IDs to tally per-expert demand.
2. Inside `solve_probs`, exchange demand vectors across the EP process group (via standard distributed collectives or an initialized DeepEP buffer channel) and run the compiled minimax solver over the two-copy replica graph to obtain target split probabilities.
3. Run `weighted_select_target` using the solved split ratios and per-SM row counters to map each finite token-expert route deterministically onto a concrete physical replica slot.
4. Dispatch token activations to those assigned physical slots, execute standard grouped expert GEMMs, and combine results back in original token order weighted by the unmodified router scores.

In the pinned LPLB repository (`lplb/planner.py` and `lplb/eplb.py` at commit `0490f79452f7ef277e814449600b1b1dd4c663b3`), the planner binds directly to an earlier DeepEP `Buffer` API and `NVSHMEM`-based device synchronization, whereas newer DeepEP V2.5 (`93eb6eb238127e96c6d7a4a625a6dad158348509`) replaces `Buffer` with `EPBuffer` and drops `NVSHMEM`. Integrating LPLB into a modern DeepEP V2.5 serving stack therefore requires adapting the demand-exchange synchronization boundary rather than upgrading DeepEP in place.

## Results and Boundaries

- Measured solver latency: the LPLB repository reports roughly `100` microseconds per intra-node assignment solve, with higher synchronization latency across multi-node interconnects. This figure is a standalone research solver measurement rather than an end-to-end model throughput benchmark.
- Trade-offs and boundaries: online replica assignment absorbs single-batch routing spikes immediately with zero weight-migration traffic, but its steering freedom is bounded by the pre-allocated two-copy replica graph (unreplicated cold experts that suddenly spike cannot be offloaded), and storing redundant physical copies consumes HBM capacity. At very small decode batch sizes, the `~100` microsecond cost of counting, cross-rank demand exchange, LP solving, and target remapping can exceed the microseconds saved from smoothing minor rank skew. Finally, minimizing maximum row count `z` ignores quantized grouped-GEMM tile step functions (such as jumping from `128` to `129` rows) and asymmetric intra-node vs inter-node dispatch costs.

## References

- [LPLB README and planner](https://github.com/deepseek-ai/LPLB/tree/0490f79452f7ef277e814449600b1b1dd4c663b3), commit `0490f794`, including `lplb/planner.py` and `lplb/eplb.py`.
- [Current DeepEP repository](https://github.com/deepseek-ai/DeepEP/tree/93eb6eb238127e96c6d7a4a625a6dad158348509): `EPBuffer` interface and removal of `NVSHMEM`.

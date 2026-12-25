<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Serving Cost Through Profiled Heterogeneous Stage Placement

Prompt prefill, autoregressive decode attention, and sparse mixture-of-experts layers exhibit sharply different compute-to-memory-bandwidth ratios across accelerator models. Mapping disaggregated serving stages onto profiled compute-oriented versus bandwidth-oriented GPUs (subject to compatible data formats and state-transfer links) raises compliant throughput per dollar over single-SKU clusters. This approach is supported by published MegaScale-Infer and FastAFD system evaluations alongside upstream AIBrix, NVIDIA Dynamo, and `llm-d` planner source analysis.

## Motivation

Buying or renting the GPU stock-keeping unit (SKU) with the highest peak floating-point operations per second (FLOPs) does not yield the lowest dollar cost for every stage of large language model inference. Prompt prefill and heavily batched mixture-of-experts (MoE) feed-forward blocks demand dense matrix compute, whereas single-token decode attention is overwhelmingly bottlenecked by high-bandwidth memory (HBM) read throughput and large key-value (KV) cache capacity. Running bandwidth-starved decode attention on a compute-priced GPU wastes expensive matrix units, while running compute-heavy expert layers on a bandwidth-focused SKU with lower peak FLOPs leaves memory buses underused.

Disaggregated architectures, such as prefill-decode (P/D) separation, encoder-prefill-decode (E/P/D) pipelines, and attention-FFN disaggregation (AFD, which splits attention from feed-forward networks on every layer), let operators assign different GPU SKUs to each stage. However, greedily picking the cheapest isolated GPU per kernel hits an immediate end-to-end bottleneck: if a bargain prefill or interconnect link cannot feed downstream decode replicas fast enough (or if cross-SKU data formats lack compatible transfer connectors) the entire pipeline stalls behind its slowest stage or breaches time-per-output-token (TPOT) service-level objectives (SLOs).

## Principles and Analysis

Heterogeneous stage placement separates hardware feasibility from cost-optimal capacity sizing:

1. Feasibility requires each candidate `(stage, GPU_SKU, dtype, parallelism)` tuple to fit model weights, workspace, and stage state in device memory, execute supported kernels natively, and exchange intermediate activations or KV blocks across a supported network connector.
2. Cost minimization chooses integer worker counts `n_{s, h}` of hardware type `h` (with unit cost `c_h`, including host CPU, DRAM, and NIC share) for each stage `s` to solve:

   ```text
   minimize  sum_{s, h} n_{s, h} * c_h
   ```

   subject to per-stage SLO-compliant throughput capacity, device memory ceilings, interconnect payload bandwidth, and end-to-end latency budgets.

End-to-end pipeline throughput is strictly bounded by the minimum stage capacity along a request's complete path. For example, `1` prefill worker sustaining `8 requests/s` paired with `2` decode workers sustaining `4 requests/s` each forms a balanced `8 requests/s` pipeline. Swapping the prefill GPU for a lower-priced SKU that sustains only `5 requests/s` caps the entire cluster at `5 requests/s`, wasting `37.5%` of the unchanged decode pool, whereas swapping decode onto a small-VRAM SKU shrinks resident KV batch size and drives up TPOT violations.

## Method

### Design

Drive hardware selection from empirically profiled stage-capacity curves measured under target latency SLOs rather than vendor datasheet peak TFLOPs or GB/s numbers. Account jointly for SKU mix, integer replica counts, duplicated weight footprints, precision conversion overhead, staging buffers, switch topology, and cold-start times:

- Under AFD, attention replicas benefit from high HBM bandwidth and large HBM capacity (to host deep KV pools), whereas consolidated expert workers benefit from high dense-matrix FLOPs per dollar once tokens from multiple attention replicas merge into large expert batches. MegaScale-Infer exemplifies this split by placing attention on HBM-rich NVIDIA H20 GPUs and MoE experts on compute-dense NVIDIA L40S GPUs.
- Under P/D or E/P/D disaggregation, compute-dense SKUs can run prefill while bandwidth-rich SKUs run decode, provided P-to-D KV transfer bandwidth keeps exposed handoff latency within the TTFT budget.

In open-source cluster planners, AIBrix's GPU optimizer (`gpu_optimizer/optimizer/optimizer.py`) maps workload length signatures into profiled throughput bins and invokes its Melange integer-linear-programming solver (`solver/melange/solver.py`) to minimize fleet GPU cost across SKU types; NVIDIA Dynamo's throughput planner (`throughput_scaling.py`) sizes P and D replica counts independently; and `llm-d`'s Kueue rebalancing guide manages multi-pool Kubernetes quota borrowing rather than stage-level execution profiling or KV transport.

### Implementation

A profiled heterogeneous stage-allocation search evaluates candidate fleets through nine steps:

```text
enumerate supported (stage, GPU_SKU, dtype, TP/EP) configurations
load SLO-calibrated stage throughput curves and HBM footprints
generate candidate integer replica counts within fleet SKU limits
partition expected arrival load across stage worker pools
verify inter-stage link bandwidth, NIC topology, and connector compatibility
account for weight duplication, staging memory, and host/network share in c_h
discard candidates violating stage memory caps or end-to-end TTFT/TPOT SLOs
select the minimum-cost feasible end-to-end serving configuration
provision per-role deployments and open routing only after readiness probes pass
```

Note that this search procedure describes fleet capacity planning rather than a universal single-flag engine toggle. Production E/P/D or AFD orchestrators configure hardware node selectors, replica counts, and engine tensor/expert parallelism independently per role while keeping precision contracts explicit: BF16 MegaScale-Infer and FP8 FastAFD operate at distinct numerical and bandwidth points, and cross-generation or cross-vendor pairings require verified runtime kernels and RDMA/NIXL connectors rather than matching tensor shapes alone.

## Results and Boundaries

- Measured outcomes: MegaScale-Infer reports that pairing H20 attention workers with L40S expert workers improves steady-state decoding throughput per normalized hardware purchase-cost unit by up to `3.24x` over homogeneous H20 vLLM and up to `1.86x` over homogeneous H20 TensorRT-LLM; when prefill is included end to end, throughput per unit cost improves by up to `1.66x`. Those evaluations run BF16 weights, activations, and KV caches across `Mixtral-8x22B`, `DBRX`, and a scaled MoE architecture under a `150 ms` inter-token latency target on production-derived traffic (median `571` prompt tokens and `159` output tokens), using historical normalized purchase prices rather than live cloud on-demand hourly rates.
- Trade-offs and boundaries: MegaScale-Infer's cost gains reflect the combined effect of heterogeneous SKU matching and AFD expert batching rather than SKU substitution in isolation. FastAFD's physical hardware benchmarks validate homogeneous FP8 MoE serving on NVIDIA GB200 NVL72, whereas heterogeneous next-generation pairings (such as Rubin/LPX projections discussed in design studies) represent analytical models rather than measured deployments. Extra TP ranks on smaller-memory SKUs, underfilled expert batches at low traffic, cross-tier network hops, rack power caps, and fragmented spare-capacity pools can erase nominal per-GPU price savings.

## References

- [MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism (arXiv:2504.02263)](https://arxiv.org/html/2504.02263): H20-attention + L40S-expert heterogeneous AFD deployment and cost-normalized benchmarks.
- [FastAFD technical report](https://haoailab.com/blogs/fastafd/): FP8 AFD physical measurements on GB200 NVL72.
- [AIBrix GPU optimizer (`optimizer.py`), commit d0500b03](https://github.com/vllm-project/aibrix/blob/d0500b0399cf35ad0bf95d073faa83c23308f463/python/aibrix/aibrix/gpu_optimizer/optimizer/optimizer.py) and [Melange cost solver (`melange/solver.py`)](https://github.com/vllm-project/aibrix/blob/d0500b0399cf35ad0bf95d073faa83c23308f463/python/aibrix/aibrix/gpu_optimizer/optimizer/solver/melange/solver.py): workload-signature binning and integer-programming heterogeneous GPU allocation.
- [NVIDIA Dynamo throughput scaling planner (`throughput_scaling.py`), commit b2078c31](https://github.com/ai-dynamo/dynamo/blob/b2078c3127bd2ad3a70a6d39beeb06ff2d0a67fd/components/src/dynamo/planner/core/throughput_scaling.py): independent prefill and decode role capacity sizing.
- [llm-d Kueue workload-autoscaling rebalancing guide, commit 277b34d0](https://github.com/llm-d/llm-d/blob/277b34d062ff954435cf8b1b05efbd75090cf788/guides/workload-autoscaling/kueue-rebalancing/README.md): cluster quota borrowing across heterogeneous resource pools.

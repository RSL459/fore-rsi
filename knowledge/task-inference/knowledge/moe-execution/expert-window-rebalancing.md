<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Balance Expert Hotspots with Windowed Replication and Migration

Expert-parallel (`EP`) Mixture-of-Experts (`MoE`) inference stalls on its busiest GPU rank whenever live traffic domains or specific decoder layers concentrate tokens onto a small subset of popular experts. Windowed Expert Parallelism Load Balancing (`EPLB`) tracks sustained expert activation skew over sliding step windows, assigns extra physical replica slots to hot experts, and schedules background endpoint-disjoint weight migrations without altering logical routing. This architecture is established through upstream vLLM EPLB policy, asynchronous worker, and migration scheduler source analysis.

## Motivation

When a large MoE model (such as DeepSeek-V3) distributes hundreds of routed experts evenly across `8` to `64` GPUs using expert parallelism (`EP`), storing an equal number of experts on every GPU does not yield equal compute load. Coding bursts, multilingual shifts, math reasoning prompts, and layer-specific specialization routinely drive several times more tokens into a handful of "hot" experts than into cold ones. Because every layer's all-to-all combine step blocks until the last GPU finishes its local expert matrix multiplications, persistent hotspots leave most GPUs idling behind a few straggler ranks.

Rebuilding expert placement on every single batch would overwhelm GPU interconnects with multi-gigabyte weight transfers, whereas a static startup placement goes stale whenever production request mixes shift between daytime coding traffic and nighttime batch summarization. Windowed EPLB operates at the intermediate timescale of hundreds to thousands of engine steps: observing sustained activation histograms, replicating persistently hot experts into spare physical slots, and migrating weights asynchronously in the background while forward execution continues uninterrupted.

## Principles and Analysis

Let `w_e` denote the sliding-window activation count for logical expert `e`, and let `r_e >= 1` denote the number of physical copies allocated to expert `e` under the cluster's redundant-slot budget. The greedy replication heuristic scores each logical expert by its estimated per-copy token load `w_e / r_e`. For example, given four logical experts with observed loads `[100, 20, 20, 20]` and one spare physical slot across the EP group, assigning a second copy (`r_1 = 2`) to the first expert cuts its estimated per-copy load from `100` to `50`, reducing the peak load ratio against sibling experts from `5x` to `2.5x`. (This ratio is a placement planning estimate rather than a literal `2x` grouped-GEMM speedup, because tile quantization and dispatch communication add nonlinear floors.)

Choosing the observation window and rebalance interval involves a classical control trade-off. Overly short windows react to momentary prompt noise and trigger wasteful weight transfers for transient spikes that vanish before migration completes; overly long windows lag sustained traffic regime shifts. Note also that engine rebalance intervals are typically configured in forward steps rather than wall-clock seconds, so actual time between rebalances stretches under heavy prefill batches and compresses during light decode load.

## Method

Windowed EPLB decouples placement planning and weight transfer from the synchronous GPU forward loop while keeping CUDA-graph-captured execution memory-safe. Over a sliding window of forward steps, workers record logical expert hit counts and periodically aggregate global load estimates. When model architecture permits hierarchical routing (such as grouped expert selection), vLLM's default policy packs expert groups across multi-GPU nodes first to localize inter-node traffic, greedily assigns redundant replica slots to the highest `w_e / r_e` candidates, and packs resulting physical experts evenly across GPUs, explicitly preserving existing local physical slots wherever an expert stays on the same rank so unchanged experts incur zero copy traffic.

To prevent background weight transfers from stalling live forward passes or corrupting captured device pointers, an asynchronous worker stages migrations one decoder layer at a time (always moving quantization scales alongside packed weight tensors) and publishes the updated physical-to-logical mapping only after device writes finish.

End-to-end windowed rebalancing proceeds in five stages:

1. Accumulate per-layer logical expert activation counts during normal forward passes and pass global windowed load estimates plus the current physical mapping to the placement policy at each rebalance interval.
2. Compute new replica counts by greedy `w_e / r_e` reduction, balance physical slots across nodes and ranks, and pin unchanged local assignments in place.
3. Construct directed rank-to-rank weight transfer plans; when vLLM's migration scheduler is enabled, coalesce transfers for each directed `(src_rank, dst_rank)` pair and partition transfers into endpoint-disjoint sub-batches so each GPU exchanges weights with at most one peer at a time (handling purely local slot copies on device without network traffic).
4. Copy one layer's expert weights and associated quantization scales into dedicated staging buffers, synchronize transfer completion, and mark the layer's placement update ready.
5. At the safe boundary between forward layer invocations, swap the staged weights and updated physical-to-logical routing table into the live CUDA-graph-compatible buffers, acknowledge installation, and recycle the staging buffer for the next layer.

In upstream vLLM (commit `6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9`), `vllm/distributed/eplb/policy/default.py`, `vllm/distributed/eplb/async_worker.py`, and `migration_scheduler.py` own placement calculation, layer-staged background copying, and endpoint-disjoint peer scheduling. For sub-step load fluctuations inside an already-installed replica placement, pair windowed EPLB with [batch replica assignment](batch-replica-assignment.md).

## Results and Boundaries

- Architectural guarantees: windowed EPLB mitigates sustained multi-step expert hotspots while preserving identical logical router outputs, minimizing transfer volume via local-slot preservation, and avoiding interconnect congestion hotspots via endpoint-disjoint peer batching (the `[100, 20, 20, 20]` numerical walkthrough illustrates slot allocation arithmetic rather than an empirical benchmark claim).
- Trade-offs and boundaries: allocating redundant physical expert slots permanently consumes HBM bytes for extra weights and scales, shrinking the memory pool available for KV caches and reducing maximum concurrent batch capacity. Furthermore, even non-blocking background weight transfers share NVLink/InfiniBand and HBM memory controllers with in-flight inference steps, so frequent migrations can noticeably raise tail token-to-token latency (`ITL`). Workloads whose hot experts rotate faster than the observation and layer-by-layer migration cycle gain little or regress from continuous migration churn.

## References

- [vLLM repository at commit `6849ca69`](https://github.com/vllm-project/vllm/tree/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9), specifically [default policy](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/distributed/eplb/policy/default.py), [async worker](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/distributed/eplb/async_worker.py), and `migration_scheduler.py`.
- [vLLM official Expert Parallel deployment guide](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/): configuration parameters and operational prerequisites.

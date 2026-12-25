<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Prefill/Decode Interference Through Conditional Stage Separation

Splitting prompt prefill and token decoding onto dedicated GPU pools eliminates long-prompt generation stalls on decode workers and allows independent parallelism per phase, yet unconditional disaggregation penalizes short or prefix-cached requests with extra queueing hops and key-value cache transfers. Routing requests conditionally (sending heavy uncached prompts to remote prefill workers while keeping lightweight or cache-warm requests local on decode workers) captures phase isolation without paying unnecessary handoff overhead. This design is grounded in upstream NVIDIA Dynamo, `llm-d`, and vLLM Production Stack source analysis.

## Motivation

When a single colocated engine handles both incoming prompts and active token generation, a sudden wave of 32K-token prompts competes directly with active decode streams, either spiking inter-token latency (ITL) or forcing tiny prefill chunks that stretch time to first token (TTFT). Prefill-decode (P/D) disaggregation solves this interference by dedicating one pool of GPUs (`P`) exclusively to compute-heavy prompt prefill (tuned with high batch tokens or wide tensor/context parallelism) and a separate pool (`D`) exclusively to latency-sensitive autoregressive decode (tuned with large batch concurrency or wide expert parallelism, EP).

Forcing `100%` of incoming requests through remote prefill, however, creates a severe penalty on two common traffic patterns: short 100-token chat turns and multi-turn agent requests whose long prefixes are already cached on a decode worker. Sending a 32K-token prompt to a remote `P` worker when `31K` of those tokens already sit warm in a `D` worker's prefix key-value (KV) cache wastes an extra queue hop and transfers gigabytes of redundant KV state across the network to save just `1K` tokens of fast local compute. Conditional stage separation evaluates actual uncached prompt work and live decode slack per request to split only when disaggregation genuinely wins.

## Principles and Analysis

Compare the first-token critical path of executing locally on an aggregate/decode worker (`T_aggregate`) against splitting across remote prefill and KV transfer (`T_split`):

```text
T_aggregate = Q_A + P_A(uncached_tokens) + first_decode_A
T_split     = Q_P + P_P(uncached_tokens) + Q_X + T_transfer(full_needed_KV) + Q_D + first_decode_D
```

Remote prefill pays off strictly when the compute speedup plus avoided local decode-batch ITL interference exceeds the extra queueing (`Q_P + Q_X`) and network KV transfer (`T_transfer`). Prefix-cache locality shifts this balance dramatically: if a `32K`-token arrival matches `31K` cached prefix tokens on candidate decode replica `D_i`, local execution computes only `1K` extension tokens with zero network KV transfer, whereas routing to a cache-cold remote `P` worker computes up to `32K` tokens and ships missing KV blocks across the wire. Notice that reusable prefix hits must be queried against the specific candidate destination worker's live cache index rather than a cluster-wide average hit ratio.

On a slower minute-scale horizon, cluster autoscalers size `P` and `D` pools independently around their service-level objective (SLO)-compliant per-replica capacities (`n_P >= ceil(lambda_remote / mu_P)` and `n_D >= ceil(lambda_total / mu_D)`), recognizing that shifts in conditional offload ratios, prompt lengths, and prefix hit rates dynamically move `lambda_remote` and `mu_D`.

## Method

### Design

Keep three operational mechanisms cleanly separated in architecture and code:

1. Per-request conditional routing decides on each arrival whether to execute prefill remotely on `P` followed by KV transfer to `D`, or execute prefill inline on `D`, using net uncached prompt tokens (`input_tokens - destination_cached_prefix`) and live `D` ITL load (including a "decode-busy" override that offloads moderate prompts whenever `D` has zero spare step slack).
2. Independent role autoscaling adjusts `n_P` and `n_D` replica counts from observed queue pressure and throughput demand, accounting for container startup and weight-load latency before counting pending workers as usable capacity.
3. Live in-place worker role conversion (reconfiguring an already-running `P` GPU into `D` or vice versa without restart) is a separate runtime capability not implied by conditional routing or replica autoscaling.

Across upstream open-source implementations, check exact backend contracts: NVIDIA Dynamo's conditional disaggregation guide (`conditional-disaggregation.md`) supports vLLM and TensorRT-LLM backends (excluding SGLang at commit `b2078c31`) while `throughput_scaling.py` scales `P` and `D` pools independently; `llm-d`'s `prefix_based_pd_decider.go` inspects prefix-cache hit ratios under an `if-available` policy (and can emit HTTP `412` coordination signals to trigger remote prefill); and vLLM Production Stack (`routing_logic.py`) orchestrates P-to-D proxy handoffs. Selecting the target decode replica using fresh load metrics at prefill completion (and propagating client abort cleanup across both `P` and `D`) prevents stale pre-prefill routing snapshots from overloading a newly busy decode worker.

### Implementation

Per-request conditional P/D routing and lifecycle cleanup follow this control flow:

```text
query candidate decode replicas for live batch ITL load, free KV blocks, and matched prefix tokens
effective_uncached_tokens = input_tokens - destination_reusable_prefix_tokens
compare projected local prefill ITL disruption against remote P queue + KV transfer cost
if effective_uncached_tokens > split_threshold or destination_decode_busy_override:
    dispatch prompt to ready P replica and pin generated source KV pages
    upon P completion, select compatible D replica with fresh KV/ITL headroom
    transfer missing KV blocks over supported RDMA/NVLink/TCP connector
    enqueue sequence into D decode loop once destination KV blocks verify ready
else:
    route request directly to selected D replica for inline chunked prefill + decode
release pinned source KV and intermediate handles on completion or propagated client abort
```

Treat `split_threshold` as a hardware- and model-calibrated decision boundary rather than a universal magic token count: dense BF16 grouped-query attention (GQA), sparse MoE, and hybrid recurrent/MLA models carry vastly different compute-to-KV-byte ratios; FP8 weights do not automatically compress BF16 KV transfers; and host-staged TCP shifts the crossover threshold much higher than GPU-direct RDMA or NVLink.

## Results and Boundaries

- Structural outcomes: Conditional P/D separation shields active decode workers from cold long-prompt latency spikes while allowing short prompts and high-prefix-hit multi-turn requests to bypass remote prefill queues and multi-gigabyte KV transfers completely.
- Trade-offs and boundaries: Conditional routing cannot rescue a cluster whose total `D` KV pool or interconnect bandwidth is physically saturated, and under low concurrency, uniformly short prompts, high local prefix-cache hit rates, or slow host-staged TCP networks, a single colocated pool running token-budgeted chunked prefill often achieves higher per-GPU throughput by avoiding split-pool fragmentation and duplicate model weights. Always normalize cost and throughput benchmarks across total `n_P + n_D` GPUs (including startup and idle poolslack) rather than reporting isolated decode-pool token rates, and note that stale router cache/load telemetry can misroute bursts if metrics lag behind sub-second traffic shifts.

## References

- [NVIDIA Dynamo conditional disaggregation developer guide, commit b2078c31](https://github.com/ai-dynamo/dynamo/blob/b2078c3127bd2ad3a70a6d39beeb06ff2d0a67fd/docs/fern/pages/developer-guide/advanced-customizations/conditional-disaggregation.md): local vs remote prefill decision logic and vLLM / TensorRT-LLM backend scope.
- [NVIDIA Dynamo throughput scaling planner (`throughput_scaling.py`), commit b2078c31](https://github.com/ai-dynamo/dynamo/blob/b2078c3127bd2ad3a70a6d39beeb06ff2d0a67fd/components/src/dynamo/planner/core/throughput_scaling.py): independent `P` and `D` pool capacity scaling and startup-readiness accounting.
- [llm-d prefix-based P/D decider (`prefix_based_pd_decider.go`), commit 5253f555](https://github.com/llm-d/llm-d-inference-scheduler/blob/5253f55516f496129248766d1e4b745daba68887/pkg/epp/framework/plugins/scheduling/profilehandler/disagg/prefix_based_pd_decider.go): cache-hit-aware `if-available` P/D split decisions and HTTP `412` remote-prefill signaling.
- [vLLM Production Stack P/D router (`routing_logic.py`), commit 4e076e8d](https://github.com/vllm-project/production-stack/blob/4e076e8de3698a3729b575e3a5ade65ffbb929cf/src/vllm_router/routers/routing_logic.py): orchestrated prefill-to-decode request forwarding.

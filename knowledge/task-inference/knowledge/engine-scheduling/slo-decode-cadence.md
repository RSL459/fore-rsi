<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Improve SLO Attainment Through Slack-Aware Batch Sizing and Decode Cadence

Advancing every running request on every single decode step wastes scarce GPU memory bandwidth on background tasks with relaxed latency budgets while starving urgent first-token prompts and low-latency interactive streams. Pacing each active request's decode frequency and mixed-batch size from its individual first-token and per-token service-level deadlines maximizes total compliant goodput. This approach is backed by published SCORPIO, SOLA, and Andes scheduling evaluations alongside upstream vLLM V1 scheduler analysis.

## Motivation

Production inference clusters routinely multiplex traffic classes with sharply different latency requirements onto the same GPU pool: for example, interactive coding assistants requiring a `50 ms` time per output token (TPOT) alongside asynchronous document summarization jobs that easily tolerate `150 ms` TPOT, while newly arrived user queries wait for a tight time to first token (TTFT).

Standard continuous-batching engines treat every admitted running request identically, stepping `100%` of the running set on every decode iteration while holding new prompts behind running decodes. Under bursty arrivals, that uniform policy fails on two fronts: stepping relaxed `150 ms` background streams every `35 ms` bloats the active decode batch, inflating step latency until `50 ms` interactive streams breach their service-level objectives (SLOs), and blindly prioritizing all active decodes starves queued prefills past their TTFT deadlines. Simply tagging requests with a coarse static integer priority at the ingress router cannot pace per-token cadence once a request is resident in GPU memory. Meeting heterogeneous SLOs requires coordinating admission, prefill deadline ordering, and differentiated per-step decode cadence inside the engine scheduler.

## Principles and Analysis

Three complementary formulations translate heterogeneous latency targets into iteration-level scheduling rules:

- Credit-paced decode cadence (SCORPIO): Define each running request's token requirement proportion (TRP) relative to the strictest active TPOT deadline in the running set:

  ```text
  TRP_i = min_target_TPOT / request_target_TPOT_i
  ```

  For instance, if the tightest active stream requires `50 ms` TPOT and a relaxed stream requires `100 ms` TPOT, their proportions are `1.0` and `0.5`. Adding `TRP_i` credits to request `i` on every decode tick and selecting only requests with `credit_i >= 1.0` (deducting `1.0` upon selection) steps the `50 ms` stream every tick and the `100 ms` stream every second tick, dynamically recomputing proportions whenever the strictest resident target changes. Summing `TRP_i` across resident requests yields the expected virtual decode batch size fed into latency-feasibility admission checks. Two physical caveats always apply: credit arithmetic cannot rescue a `50 ms` target if a single bloated iteration already takes `90 ms`, and meeting mean TPOT over a whole response does not automatically bound individual inter-token pauses.
- Normalized dual-phase pressure (SOLA): Track normalized TTFT and TPOT deadline slack across waiting and running pools, shifting iteration token budgets and phase ordering toward whichever latency dimension has tighter headroom while bounding the other.
- Consumption-curve slack (Andes): Model user quality of experience (QoE) from a client-side token consumption timeline (such as human reading speed). Streams that have already accumulated a healthy unread token buffer on the client can pause for several engine ticks so empty-buffer streams catch up, valid strictly when downstream consumers tolerate bursty buffered token delivery rather than uniform hardware pacing.

## Method

### Design

Couple admission control, deadline-ordered prefill chunking, and cadence-filtered decode selection around a shared calibrated step-latency and KV-memory model. Note that skipping a relaxed request on a decode tick saves active KV-read bandwidth and batch compute on that tick, but does not free its resident paged key-value (KV) cache blocks in GPU memory, so admission checks must budget full physical KV residency alongside the smaller virtual active batch size.

Responsibility splits cleanly between the serving gateway and the engine core: the gateway captures authentic client arrival timestamps, validates authorized SLO tiers, manages ingress queueing before dispatch, and routes requests to replicas with predicted slack; the engine core owns active batch membership, per-tick TRP credit accumulation, prefill chunk sizing, and mid-flight cancellation.

### Implementation

Implementing heterogeneous SLO-paced scheduling inside an engine loop follows five steps:

1. Attach validated `(TTFT_target, TPOT_target)` deadlines to each request at ingress (measured from original gateway arrival, not local replica dequeue) and calibrate step execution time over `(active_decode_tokens, active_kv_bytes, prefill_tokens)` for the deployed model, dtype, attention backend, and parallel topology.
2. Before admitting a candidate request into the running pool, compute the resulting `min_target_TPOT`, per-request `TRP_i`, and virtual active batch size `sum(TRP_i)`, admitting the candidate only when both projected virtual-batch step latency (`<= min_target_TPOT`) and projected peak KV blocks remain feasible.
3. On each decode tick, increment `credit_i += TRP_i` for every resident decode request, include all requests with `credit_i >= 1.0` in the active step batch, and subtract `1.0` credit from each scheduled request.
4. Sort waiting prompts by remaining TTFT slack (`arrival + TTFT_target - now - estimated_prefill_time`) and pack as many prefill chunk tokens into the step as fit without pushing iteration duration past the active decode step budget.
5. Update online step-cost regressions and per-request token progress after every forward pass (or adjust phase budgets via SOLA's measured SLO-pressure controller where uniform cadence is required).

When reading upstream vLLM source (`vllm/v1/core/sched/scheduler.py`), note that `next_decode_eligible_step` tracks sampled-token broadcast readiness across asynchronous V2 pipeline-parallel microbatches rather than implementing a per-request SLO cadence throttle.

## Results and Boundaries

- Measured and structural outcomes: Differentiated decode cadence and slack-aware prefill sizing cut wasted KV-bandwidth reads on relaxed background streams, freeing step headroom for tight interactive TPOT targets and queued TTFT prefills to raise cluster SLO goodput across mixed traffic.
- Trade-offs and boundaries: Skipping decode steps on relaxed streams increases inter-token jitter while keeping their KV blocks pinned in HBM, and mispredicted output lengths still perturb both KV residency horizons and virtual-batch overlap windows. Unconstrained global goodput maximization can also starve a small heavy-prompt request class unless per-class fairness floors are enforced. Always evaluate SLO attainment and goodput (requests/second meeting both declared TTFT and TPOT targets) over total arrived requests, counting gateway rejections, queue timeouts, and mid-flight aborts as failures rather than hiding dropped traffic inside an admitted-only denominator.

## References

- [SCORPIO (arXiv:2505.23022v2)](https://arxiv.org/html/2505.23022v2): token requirement proportions (`TRP`), virtual batch sizing, and joint admission/queue/batch SLO scheduling.
- [SOLA, MLSys 2025, Sections 4–5](https://proceedings.mlsys.org/paper_files/paper/2025/file/bc82dbfbfa43232be85b8d9838f49c3e-Paper-Conference.pdf): normalized TTFT/TPOT pressure balancing and online step-latency calibration.
- [Andes: Defining and Enhancing Quality-of-Experience in LLM-Based Text Streaming Services (arXiv:2404.16283v1)](https://arxiv.org/html/2404.16283v1): client token-buffer QoE curves and slack-driven pause/preemption scheduling.
- [vLLM V1 core scheduler (`vllm/v1/core/sched/scheduler.py`), commit 6849ca69](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/v1/core/sched/scheduler.py): mainline step eligibility (`next_decode_eligible_step`), token budgets, and priority hooks.

<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Limit Decode Stalls Through Token-Budgeted Prefill Chunks

Running an entire multi-thousand-token prompt prefill alongside active token generation stalls ongoing streams for hundreds of milliseconds, whereas slicing prompts into tiny static chunks underutilizes GPU matrix units and rereads cached state and model weights repeatedly. Sizing per-step prefill token chunks from the remaining generation latency budget bounds token-delivery stalls while keeping compute cores saturated. This mechanism is backed by Sarathi-Serve and SOLA benchmark evaluations as well as upstream vLLM V1 scheduler source analysis.

## Motivation

Suppose an online serving engine is actively streaming replies to 64 interactive chat users (each expecting smooth output pacing of roughly 30 to 50 milliseconds per token) when a new user submits an 8,192-token document prompt. In a traditional prefill-prioritizing engine, admitting that entire 8,192-token prompt in a single forward step freezes all 64 ongoing replies for hundreds of milliseconds, causing a visible stutter spike in inter-token latency (ITL) and time per output token (TPOT).

Splitting long prompts into smaller chunks and piggybacking each chunk onto an active decode step breaks that monopoly, yet a naive fixed small chunk size hits the opposite wall. If chunks are too small, every chunk pays repeated kernel-launch, collective-communication, and prefix key-value (KV) attention-read overhead, and in mixture-of-experts (MoE) models, each chunk reloads nearly the full expert weight set from memory, stretching the new request's time to first token (TTFT) and lowering total cluster throughput. Schedulers such as Sarathi-Serve and SOLA (a service-level-objective-oriented latency-aware scheduler) therefore calibrate each iteration's prefill token budget against the live decode batch's remaining delivery headroom.

## Principles and Analysis

Autoregressive decode steps are small-batch and memory-bandwidth-bound (loading model weights and KV histories for one token per request), leaving substantial GPU Tensor/Matrix Core arithmetic unused. Piggybacking compute-dense prefill tokens onto the same step exploits that spare math capacity without proportionally lengthening step time, provided total iteration latency obeys:

```text
iteration_time(decode_population, context_lengths, prefill_tokens) <= delivery_budget
```

Here `delivery_budget` is the maximum allowed step duration after subtracting host scheduling, detokenization, and network response framing from the active streams' next-token deadline. Note that a raw token count is only a first-order proxy for `iteration_time`: two steps with identical total tokens can run at very different speeds depending on historical KV context length (attention reads), sparse MoE expert fan-out, cross-GPU collectives, speculative verification tokens, and GPU GEMM tile wave quantization (where trimming a few tokens can drop a matrix multiply onto a much slower skinny-tile kernel).

As an illustrative token-accounting example (not a latency measurement), suppose an engine configures a total per-step token budget of `512` tokens while `64` active requests each consume `1` decode token. Only `448` token slots remain for prefill, so an `8,192`-token uncached prompt spans at least `ceil(8192 / 448) = 19` engine iterations. Raising the calibrated step budget to `2,048` tokens leaves `1,984` prefill tokens per step and finishes the same prompt in `5` iterations, nearly four times fewer prefix KV rereads and collective barriers.

## Method

### Design

Each scheduler tick reserves token and KV capacity for already-running decode sequences first, then packs uncached prompt suffix chunks into the remaining step budget up to the calibrated latency ceiling. Increasing chunk size shortens TTFT and raises matrix efficiency; shrinking chunk size tightens tail ITL gaps. Sarathi-Serve determines a static token budget offline by profiling mixed-batch iteration time against tail inter-token spacing, whereas SOLA dynamically adjusts per-step token budgets and prefill-versus-decode ordering from live TTFT and TPOT service-level objective (SLO) pressure while correcting its fitted latency model online from measured step durations.

Architectural ownership stays strictly layered: the engine's internal iteration scheduler owns chunk progress counters, paged KV block allocation, and graph/attention batch packing; the request router tracks instance load and dispatches incoming requests; and cluster autoscaling provisions replica counts without micromanaging per-step token chunks.

### Implementation

An adaptive token-budgeted mixed-batch iteration executes five steps:

1. Inspect currently running requests, queued prompt suffixes, configured max-token/max-sequence limits, and free or reclaimable paged KV blocks.
2. Reserve step tokens for active decode requests using the engine's true token footprint, counting speculative draft/verification tokens alongside standard 1-token decodes.
3. Compute the maximum prefill chunk count that fits inside both remaining KV block capacity and the calibrated step-latency surface `(decode_tokens, total_kv_context, prefill_tokens)` for the active model, quantization dtype, attention backend, and TP/EP topology.
4. Allocate paged KV slots for the selected prefill slice, execute the hybrid decode-plus-prefill forward pass, and advance each request's `num_computed_tokens` strictly by the chunk actually executed.
5. When online feedback control (such as SOLA) is active, compare observed wall-clock step time against the cost model to update slope/intercept estimates and feed updated TTFT/TPOT slack into the next step.

Upstream vLLM V1 (`vllm/v1/core/sched/scheduler.py`) natively implements chunked prefill with running-before-waiting token budgeting, multimodal encoder token budgets, and hybrid recurrent/sliding-window state alignment; any custom latency-surface controller must honor those allocation invariants.

## Results and Boundaries

- Measured and structural outcomes: Token-budgeted chunked prefill eliminates multi-hundred-millisecond decode stalls caused by unchunked long prompts while harvesting idle matrix compute alongside memory-bound decode, and SOLA's online cost correction adapts budgets under shifting context lengths (evaluated on a vLLM 0.4.2 integration in MLSys 2025).
- Trade-offs and boundaries: Slicing a long prompt across `K` iterations rereads earlier KV prefix blocks `(K - 1)` extra times during causal attention and multiplies per-step collective launches. On sparse MoE models, small token chunks still touch most experts per layer and multiply HBM expert-weight traffic, motivating [layered prefill](moe-layered-prefill.md) when ITL budgets force small chunks. Finally, pure decode workloads gain nothing from chunking, and under heavy decode concurrency active decode tokens alone can consume `100%` of the step delivery budget, requiring prefill admission throttling or disaggregated prefill workers.

## References

- [Sarathi-Serve: Taming Throughput-Latency Tradeoff in LLM Inference with Stall-Free Scheduling (arXiv:2403.02310v1)](https://arxiv.org/html/2403.02310v1): stall-free hybrid batching, offline token-budget profiling, and GPU tile quantization analysis.
- [SOLA, MLSys 2025, Sections 4–5](https://proceedings.mlsys.org/paper_files/paper/2025/file/bc82dbfbfa43232be85b8d9838f49c3e-Paper-Conference.pdf): SLO-pressure-driven iteration workload sizing and online execution-cost calibration on vLLM 0.4.2.
- [vLLM configuration and optimization guide](https://docs.vllm.ai/en/latest/configuration/optimization/): production `max_num_batched_tokens` chunked-prefill and preemption tuning.
- [vLLM V1 core scheduler (`vllm/v1/core/sched/scheduler.py`), commit 6849ca69](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/v1/core/sched/scheduler.py): `schedule()` running-before-waiting token accounting, encoder budgets, and KV slot allocation.

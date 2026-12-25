<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Diagnose Hidden Queueing Through Arrival-Relative Latency Measurement

Client-side concurrency caps and throttled benchmark generators hold excess requests in local client queues before opening HTTP requests, making server-observed request latency look deceptively flat even when the system is severely overloaded relative to target arrival rates. Measuring latency from scheduled trace arrival timestamps (while accounting for every planned, failed, and unfinished request) exposes hidden upstream queueing (coordinated omission). Classical queueing analysis alongside Azure production LLM trace schemas and NVIDIA AIPerf benchmark metrics specifications ground this measurement contract.

## Motivation

During load testing, engineers frequently replay a `50 QPS` production trace through a benchmark client configured with `--max-concurrency 64` (or a bounded async semaphore) and observe a reassuringly flat `400 ms` server P99 time to first token (TTFT). Behind the scenes, however, whenever the server temporarily slows down to `30 completions/s`, all 64 client slots fill up and newly scheduled arrivals wait tens of seconds inside the load generator's unmeasured local buffer before an HTTP request is ever transmitted.

Recording only "active" wire time (`response_received - http_request_sent`) silently omits every second spent waiting for client admission, a classic measurement trap known as coordinated omission. Replacing bursty real-world traces with synthetic constant-length prompts creates a second blind spot: uniform mean prompt and output lengths erase arrival micro-bursts, length correlations, and multi-thousand-token outlier generations that lock key-value (KV) cache blocks and stall concurrent decode batches.

## Principles and Analysis

For each request `i` with scheduled trace arrival timestamp `t_a`, actual client HTTP transmission timestamp `t_s`, and terminal response timestamp `t_f` (all read from a single monotonic clock), total user-experienced delay decomposes into client admission lag plus active wire latency:

```text
send_delay      = t_s - t_a
request_latency = t_f - t_s
arrival_latency = t_f - t_a = send_delay + request_latency
```

Closed-loop clients fundamentally alter offered load whenever service degrades: `C` concurrent workers experiencing mean response time `R` and client think time `Z` generate an effective arrival rate of approximately `C / (R + Z)`, backing off automatically as `R` grows. True external user traffic (open-loop arrivals) continues arriving on schedule regardless of backend congestion; discarding `t_a` and timing from `t_s` masks unbounded queue buildup whenever offered demand `λ` approaches or exceeds capacity `μ`.

To appreciate why small capacity drops cause massive open-loop latency swings near saturation, consider an illustrative single-server `M/M/1` queue (Poisson arrivals `λ`, independent exponential service `μ > λ`), whose mean response time `1 / (μ - λ)` doubles from `100 ms` at `(λ = 90, μ = 100 req/s)` to `200 ms` when service rate slips by just `5%` to `μ = 95 req/s`. Although continuous-batching GPU schedulers violate `M/M/1` independence assumptions, they exhibit the same sharp nonlinear queue divergence near token or KV capacity ceilings.

## Method

Design benchmark harnesses to preserve every planned request's scheduled arrival offset, actual send timestamp, first-token event timestamp, terminal completion timestamp, HTTP status outcome, and exact `(input_tokens, output_tokens)` pair in original trace order. Separate the active admission window from final drain duration, and retain timed-out, errored, and still-pending requests at benchmark cutoff so survivorship bias never drops the slowest requests from tail percentiles.

Label workload dispatch modes accurately by actual client behavior rather than whether a trace CSV was loaded: distinguish uncapped open-loop scheduled replay, concurrency-capped trace replay (such as AIPerf's credit-gated mode), and pure closed-loop fixed concurrency. Keep dataset limitations explicit as well: public timestamp-and-length traces like the 2024 Azure LLM Inference Dataset omit raw prompt strings for user privacy, meaning synthetic random or padded tokens of matching lengths reproduce batching and KV footprint dynamics without reproducing real multi-turn prefix-cache trees or semantic end-of-sequence (EOS) stopping.

Instrument every replay run from one monotonic clock (`time.perf_counter_ns()`):

```text
for each planned request i:
    scheduled[i] = run_origin + trace_offset[i]
    wait until monotonic_now() >= scheduled[i] and client admission credit is available
    record send[i], first_event[i], and terminal[i] as they occur
    send_delay[i]      = send[i] - scheduled[i]
    request_latency[i] = terminal[i] - send[i]
    arrival_latency[i] = terminal[i] - scheduled[i]
    arrival_ttft[i]    = first_event[i] - scheduled[i]
report counts of planned, sent, completed, failed, and still-pending requests
compute percentile distributions over explicitly declared populations
```

Inspect `send_delay` alongside `request_latency` to pinpoint where queues sit: rising `send_delay` paired with flat `request_latency` proves client-side credit throttling (or load-generator CPU event-loop saturation) hid overload before traffic reached the server, whereas simultaneous climbs in both metrics indicate queueing on both sides of the wire. When cross-checking telemetry via Little's Law (`L = λ * W`), match system boundaries strictly, pair sent-only active concurrency `L_active` with `request_latency`, and pair total arrived-minus-completed backlog `L_effective` with `arrival_latency` (matching AIPerf's distinction between active and credit-relative effective latency).

## Results and Boundaries

- Measured outcome: Upstream AIPerf metric validation and open-loop trace-replay analyses on the 2024 Azure LLM Inference Dataset confirm that arrival-relative timing (`t_f - t_a` and `first_event - t_a`) immediately exposes multi-second overload tails hidden behind concurrency-capped `t_f - t_s` curves, while retaining trace burstiness and `(input, output)` length pairs reveals KV-exhaustion spikes absent from uniform synthetic averages.
- Trade-offs and boundaries: Uncapped open-loop replay above `λ >= μ` intentionally drives unbounded queue growth and connection exhaustion; always verify that the Python/Go/Rust benchmark client itself is not CPU- or socket-starved on `send_delay` when the server still has spare capacity, and never discard incomplete/timed-out requests to report an artificially clean "completed-only" P99.

## References

- [Azure Public Dataset: 2024 LLM Inference Trace schema and privacy omissions](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md)
- [NVIDIA AIPerf Effective versus Active Latency Metrics reference (commit e1daadd1)](https://github.com/ai-dynamo/aiperf/blob/e1daadd10faa395100384358131d784d6858c5ae/docs/reference/effective-vs-active-metrics.md)

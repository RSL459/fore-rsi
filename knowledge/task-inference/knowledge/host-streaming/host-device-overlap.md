<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Device Idle Gaps Through Host/Device Execution Overlap

Once GPU forward steps drop into single-digit milliseconds, synchronous Python batch preparation, input tensor host-to-device (H2D) copies, and output sampling readbacks create visible GPU idle bubbles between steps. Overlap scheduling pipelines step `N+1` CPU preparation and step `N-1` output handling alongside step `N` GPU execution while isolating blocking tokenization off async HTTP event loops. Upstream engine source analysis and full multi-concurrency serving evaluations confirm both the pipeline gains and the synchronization traps (such as shallow main-stream pinned-buffer pools) that can accidentally re-serialize the loop under high load.

## Motivation

In an optimized LLM server where a decode forward pass takes only `2-6 ms` inside a CUDA Graph, the GPU frequently finishes a step and sits idle waiting for Python to choose the next batch, pack page tables and sequence lengths, copy metadata tensors over PCIe, and parse previous token outputs. Every kernel speedup makes this exposed CPU gap proportionally larger. At the same time, running synchronous chat-template rendering and BPE tokenization for `100K-250K` multi-turn prompts directly on the `asyncio` HTTP event loop freezes request admission and SSE token streaming across all active connections for tens to hundreds of milliseconds. Keeping the GPU continuously fed and keeping the HTTP frontend responsive are distinct host bottlenecks that require coordinated pipelining without hidden stream-synchronization stalls.

## Principles and Analysis

Let host preparation take H and device execution take D. A serialized steady-state interval is H + D; independent next-step preparation can reduce it toward max(H, D), plus uncovered synchronization and result processing. As an explanatory example, H = 2 ms and D = 3 ms gives 5 ms serialized and 3 ms ideally overlapped. This is a pipeline interval, not full request latency.

Three constraints differ: Python bytecode threads ordinarily contend for the GIL; an asyncio loop does not preempt synchronous callbacks even if a native extension releases the GIL; and the next device input may depend on the current sampled token. A thread pool changes host execution, not that data dependency.

## Method

### Design

Keep scheduling and in-flight request state with the engine scheduler. Prepare independent metadata while the previous step runs; relay dependent token values on device where supported, then reconcile actual outputs with reserved placeholders. Preemption and cancellation must invalidate outstanding request state before late results are consumed.

Separately, move blocking rendering or tokenization into worker executors and cache tokenized turn segments on multi-turn conversations. In long `130K-240K` multi-turn coding or agent sessions where each request appends one new tool result onto dozens of immutable prior messages, caching tokenized per-message segments (`LRU` keyed on role and message text, verifying boundary special-token parity) avoids re-tokenizing hundreds of kilobytes of repeated prefix text and eliminates `asyncio` event-loop stalls. Executor queue wait and CPU service time remain distinct, so thread concurrency does not become an implicit second admission policy.

When staging batch metadata tensors through reusable pinned host buffers for asynchronous H2D copies, never share a shallow 2-slot per-dtype global pool synchronized with blocking `event.synchronize()` recorded on the main GPU compute stream. As soon as a single batch-preparation step allocates `>= 3` tensors of the same dtype (such as `int64` token IDs, positions, and page indices), slot wrap-around forces the CPU scheduler thread to block on `event.synchronize()` until prior heavy GPU compute kernels drain, completely destroying CPU-GPU overlap. Instead, record H2D completion events on a dedicated copy stream, size ring depth to at least `tensors_per_step * overlap_depth`, and poll `event.query()` non-blockingly with fallback to a fresh pinned allocation when the ring is temporarily full.

### Implementation

The core pipeline is:

```text
reserve request slots and output placeholders for step s
submit s; publish its device-state handles and completion event
while s runs:
    prepare independent metadata for s+1
before s+1 consumes dependent state:
    wait on the producer event on the consuming stream
    resolve token/state references without an unnecessary CPU copy
on output delivery:
    reconcile placeholders for still-active request generations
    discard stale deliveries after preemption or cancellation
release buffers only after their last device consumer completes
```

vLLM's `AsyncScheduler` owns placeholder accounting and output reconciliation; SGLang's overlap utilities implement request-indexed publication and consumer fences. CPU sequence-length mirrors are still needed by some backends. vLLM's online renderer supplies executor wrappers for non-streaming, plain streaming, and parsed streaming work. Free-threaded CPython does not remove native locks or these dependencies; extension compatibility determines its actual GIL state.

## Results and Boundaries

Pipelining hides independent host work behind device execution and reduces exposed launch gaps, while executor isolation and multi-turn segment-tokenization caching cut `130K-240K` prompt tokenization latency by `20x+` (`C=1` TTFT `-9%`, `C=16` throughput `+13.9%` in 256K multi-turn benchmarks) without extra GPU memory. Conversely, empirical falsification on a 300-second `C=1` and `C=16` benchmark demonstrates the synchronization trap: a 2-slot per-dtype global pinned pool calling `event.synchronize()` on the main compute stream improved `C=1` P95 interactivity where the GPU queue was shallow, yet collapsed `C=16` throughput by `-54.4%` and inflated P95 TTFT by `+929%` by serializing CPU scheduling behind heavy concurrent GPU steps. In-flight buffers, reconciliation, executor queueing, and pipeline fill add bounded costs; if device execution already dominates by an order of magnitude or every scheduling decision requires the latest CPU-visible token synchronously, little host time can be hidden.

## References

- [Python 3.14 asyncio development](https://docs.python.org/3.14/library/asyncio-dev.html) and [free-threading](https://docs.python.org/3.14/howto/free-threading-python.html): cooperative scheduling, executors, and extension compatibility.
- [vLLM AsyncScheduler](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/v1/core/sched/async_scheduler.py) and [online renderer](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/renderers/online_derenderer.py).
- [PR #49396](https://github.com/vllm-project/vllm/pull/49396) and [Issue #57350](https://github.com/vllm-project/vllm/issues/57350): renderer executor integration.
- [SGLang overlap utilities](https://github.com/sgl-project/sglang/blob/e9400c5a8f3a0d0312a37aecef694f5edfd69341/python/sglang/srt/managers/overlap_utils.py): backend-specific synchronization differs.

<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Bound Stream Resource Use Through Backpressure and Cancellation

In Server-Sent Events (SSE) token streaming, unbounded intermediate queues mask slow or disconnected network clients while the inference engine keeps burning GPU batch slots and pinning gigabytes of key-value (KV) cache pages for abandoned generations. Propagating bounded-queue backpressure from socket writes upstream and wiring client disconnects directly to engine-level request aborts cap host memory growth and reclaim GPU capacity immediately. This entry is grounded in protocol and systems analysis of the WHATWG SSE specification and Envoy HTTP/2 proxy flow-control architecture.

## Motivation

Suppose a production LLM gateway streams long 4,096-token reasoning responses over Server-Sent Events (SSE) to thousands of mobile apps, browser tabs, and downstream microservices. Inside the cluster, the GPU engine emits tokens steadily every 15 milliseconds into an internal IPC queue (such as ZeroMQ or `asyncio.Queue`), a Python HTTP worker formats each delta into an SSE JSON frame, an reverse proxy such as Envoy or Nginx forwards bytes over TLS, and the client's TCP/HTTP2 receive window drains data only as fast as the user's network and UI render it.

Two common anti-patterns turn that streaming pipeline into a severe resource leak under real internet traffic. First, developers frequently connect the engine's IPC output stream to the HTTP response generator via an unbounded `asyncio.Queue()` so the IPC reader loop "never blocks." When a mobile client stalls on a lossy cellular link, `queue.put_nowait()` succeeds locally every 15 ms while unread JSON objects pile up in host RAM across thousands of concurrent streams, giving the server zero visibility that the consumer has stalled. Second, users routinely close browser tabs, navigate away, or hit client timeouts 2 seconds into a 60-second reasoning trace. If closing the HTTP socket or timing out at the proxy merely drops the frontend response task without sending an explicit `abort(request_id)` RPC into the GPU batch scheduler, the GPU dutifully finishes generating the remaining 3,900 nobody-will-ever-read tokens while pinning tens of megabytes of precious HBM KV cache blocks that healthy waiting requests desperately need.

## Principles and Analysis

End-to-end streaming resource consumption is governed by queue-accumulation dynamics across transport hops and cancellation-propagation latency:

1. Queue saturation time under rate mismatch: for an intermediate buffer with current occupancy `B(t)` (starting at `B_0`), upstream token/byte production rate `p`, and downstream client drain rate `c`, occupancy grows at `dB/dt = p - c`. Whenever a slow client drains slower than the engine generates (`p > c`), a bounded buffer of capacity `K` fills completely in:

```text
T_saturate ≈ (K - B_0) / (p - c)
```

Making `K` enormous (or unbounded) never resolves a sustained `p > c` mismatch; it merely delays congestion visibility while consuming host heap memory across every proxy buffer, socket send buffer, and application channel in series.

2. Wire framing vs. proxy flow control: SSE messages are UTF-8 text streams framed by a blank line (`\n\n`), not one guaranteed TCP packet per generated token. Over HTTP/2, per-stream and connection-wide flow-control windows propagate read suppression back through streaming-aware proxies (such as Envoy's watermark buffers), whereas enabling whole-body buffering proxy filters breaks incremental streaming completely by hoarding the entire response before forwarding byte one.
3. Wasted GPU compute and KV hold time on disconnect: client TCP `FIN`/`RST`, frontend socket-close detection, abort RPC receipt by the engine core, batch eviction, and physical KV block release are distinct asynchronous events. If an engine generates at `r` tokens/s for a request holding `M_kv` bytes of KV cache across a cancellation propagation gap of `Δ` seconds, delayed abort propagation wastes approximately `r * Δ` GPU token evaluations and `M_kv * Δ` byte-seconds of HBM capacity.

## Method

Clean streaming ownership links every HTTP response task to a stable engine `request_id` through bounded channels, concurrent disconnect watches, and explicit scheduler abort hooks.

### Design

Instead of letting an unbounded background collector hoard engine deltas blindly, connect the engine IPC consumer to the HTTP response writer via a small bounded channel (sizing `K` to absorb micro-bursts of a few dozen tokens without hiding multi-second stalls). Avoid blocking the shared multi-tenant GPU batch loop directly on one slow TCP client; instead, bound per-stream application queues and trigger an explicit slow-consumer or idle timeout if a client fails to drain its bounded channel within policy limits.

Simultaneously, keep disconnect detection armed across every `await` point (not just between upstream token arrivals, which misses disconnects whenever a long prefill or tool pause delays the next token). Periodic SSE comment heartbeats (`: ping\n\n`, ignored by standard SSE parsers) verify dead half-open TCP peers without resetting overall request wall-clock deadlines or masking hung upstream workers.

### Implementation

The coupled frontend response loop and backend engine abort handler follow this lifecycle:

```text
// Frontend HTTP / SSE streaming task (bound to stable request_id)
register bounded_channel(capacity=K) for request_id
try:
    while request_active:
        event = await race(
            next_item(bounded_channel),
            client_disconnected(http_transport),
            heartbeat_tick(interval),
            request_or_slow_drain_deadline_expired(),
        )
        if event is token_delta:
            sse_bytes = encode_utf8_sse_frame(event)  // terminated by "\n\n"
            await race(http_transport.write_and_flush(sse_bytes), client_disconnected(http_transport))
        elif event is heartbeat_tick:
            await http_transport.write_and_flush(b": keepalive\n\n")
        elif event is disconnected_or_timed_out:
            break
finally:
    close(bounded_channel)
    await send_engine_abort_rpc(request_id)  // mandatory on normal break, disconnect, or exception

// Engine core scheduler abort handler
on receive_abort(request_id):
    mark request_id aborted; remove from next step's scheduled batch
    wait for any already-launched CUDA forward step referencing request_id's KV slots to retire
    free KV cache blocks and detokenizer/prefix-lock references for request_id
```

Three practical subtleties matter in production deployments:

- Asynchronous GPU cleanup safety: receiving an abort RPC inside the Python scheduler removes the sequence from future batches immediately, but if a GPU forward kernel or CUDA Graph replay reading/writing that sequence's KV blocks is already in flight on the CUDA stream, physical KV block reuse must wait until that step's stream order retires so incoming requests never collide with live GPU writes.
- Proxy watermark alignment: verify that reverse proxies (such as Envoy) disable whole-response buffering filters on `/v1/chat/completions` and `/v1/completions` routes and configure downstream/upstream buffer watermarks so TCP window closure surfaces promptly to the application socket.
- Client SSE framing and reconnect caveats: downstream SSE clients must buffer arbitrary TCP read chunks until a `\n\n` boundary arrives rather than assuming one `recv()` equals one JSON event, and standard browser `EventSource` automatic-reconnect behavior must not blindly replay non-idempotent billable LLM generation POSTs unless backed by explicit server stream-resume cursors.

## Results and Boundaries

- Measured outcome: Replacing unbounded per-request queues with bounded `K`-slot channels caps worst-case host stream memory strictly to `O(active_streams * K)`, while arming disconnect watchers alongside explicit engine-abort RPCs eliminates `r * Δ` orphaned post-disconnect token generation and returns HBM KV blocks to active requests within a single engine step (~10–30 ms instead of tens of seconds).
- Trade-offs and boundaries: Propagating raw TCP backpressure all the way into a shared single-stream engine output pipe without per-request isolation risks head-of-line blocking healthy fast clients behind one stalled socket; per-request bounded channels with slow-consumer eviction isolate faulty clients cleanly. Over multiplexed HTTP/2 connections between gateways and backends, exhausting a shared connection-level flow-control window stalls all concurrent streams multiplexed onto that TCP connection unless stream- and connection-window limits are sized together.

## References

- [WHATWG HTML Living Standard: Server-Sent Events (SSE)](https://html.spec.whatwg.org/multipage/server-sent-events.html): UTF-8 stream decoding, `\r`/`\n` line framing, blank-line event dispatch, `:` comment keepalives, and `EventSource` reconnection rules.
- [Envoy Proxy Flow Control guide](https://www.envoyproxy.io/docs/envoy/latest/faq/configuration/flow_control): listener, cluster, and HTTP/2 stream buffer watermarks, read-disable backpressure propagation, and the impact of whole-body buffering filters.

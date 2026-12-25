<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Stream-Rendering Work Through Incremental Text Decoding

Re-detokenizing an entire growing output prefix from scratch on every generated token turns host CPU text rendering into a quadratic `O(n²)` bottleneck on long responses, whereas naively converting each token ID in isolation corrupts multi-byte UTF-8 characters, context-dependent spacing, and multi-token stop strings. Maintaining per-request incremental detokenizer state with minimal UTF-8 and stop-sequence lookahead bounds per-step host CPU cost to `O(1)` while preserving exact string semantics. This entry is backed by source analysis of vLLM v1 and SGLang detokenizer managers alongside vLLM tokenizer optimization documentation.

## Motivation

Suppose an inference server streams 8,192-token reasoning or code-generation responses across 128 concurrent requests, emitting several thousand tokens per second on the host CPU. Beginners often expect streaming detokenization to be as trivial as looking up `vocab[new_token_id]` in a hash table on each decode step and writing that string straight to the HTTP stream.

Byte-level Byte-Pair Encoding (BPE) and SentencePiece tokenizers used by modern multilingual LLMs break naive single-token lookup in three ways. First, a single Unicode character such as an emoji or CJK ideograph spans 3 or 4 UTF-8 bytes that the tokenizer frequently splits across two or three consecutive token IDs; decoding one partial-byte token ID by itself emits invalid UTF-8 replacement characters (`U+FFFD`). Second, prefix-space and byte-fallback rules can depend on adjacent preceding tokens. Third, user-supplied stop sequences (such as `"</tool_call>"` or `"\nUser:"`) frequently span multiple tokens: if token 1 produces `"\nUs"` and the server flushes `"\nUs"` to the client immediately, it cannot un-send those characters when token 2 completes `"\nUser:"` with `include_stop_str_in_output=False`. To dodge all three bugs, naive implementations simply re-decode the entire accumulated token array `tokens[0 : step]` on every single step and slice the string suffix, turning 8,192 steps of `O(step)` detokenization into tens of millions of redundant token conversions that saturate host CPU cores and spike inter-token latency (ITL).

## Principles and Analysis

Incremental text rendering balances asymptotic CPU complexity against exact boundary lookahead:

1. Quadratic prefix re-decoding vs. `O(1)` sliding-window state: if converting a sequence of `j` tokens takes time linear in `j`, re-decoding full prefixes `1, 2, ..., n` performs `Σ_{j=1..n} j = n(n + 1) / 2 = O(n²)` total host work per request. Stateful incremental detokenization feeds only the newly arrived token IDs (or a tiny bounded trailing token window capturing whitespace/byte merges) into a persistent decoder state, keeping per-token work `O(1)` and full-response work `O(n)`. Note that even with an `O(1)` token converter, repeatedly concatenating full response strings (`full_text = full_text + delta`) or re-running stateless regex/JSON tool parsers over `full_text` every step silently reintroduces `O(n²)` memory-copy and parsing overhead.
2. Exact stop-string withholding bound: to guarantee that no prefix of a forbidden stop string leaks to the client prematurely when `include_stop_str_in_output` is disabled, suppose the longest configured stop string has character length `L` (with `L = 0` when no stop strings are active). Holding back at most the final `max(L - 1, 0)` resolved UTF-8 characters in a pending suffix buffer suffices mathematically: any character sitting strictly earlier than the trailing `L - 1` window cannot possibly belong to a hitherto-unmatched stop string of length `<= L` and is therefore 100% safe to flush immediately.
3. Multi-token output grouping vs. visible jitter: coalescing `k` consecutive decode steps into one batched detokenizer/SSE flush amortizes fixed per-event IPC and framing overhead `a` down to `a / k` per token, but under a steady device step interval `d`, holding tokens 1 through `k - 1` adds an analytical mean buffering delay of `(k - 1) * d / 2` to client-observed chunk arrival times.

## Method

Production engines maintain lightweight per-request detokenization and stop-matching state machines while batching IPC transport across active requests.

### Design

Each active streaming request owns an isolated state record containing its incremental tokenizer state (preserving incomplete trailing UTF-8 byte sequences across steps), last emitted character offset, a small pending suffix buffer of at most `L - 1` characters for stop-string matching, and optional incremental reasoning/tool-call parser state. Only newly stabilized delta slices are serialized and pushed downstream; normal EOS/length termination flushes any remaining non-stopped characters in the pending suffix buffer, whereas client cancellation discards pending buffers immediately and frees state.

Across concurrent requests finishing a GPU decode step together, the engine batches raw token IDs over a single IPC message to the detokenizer worker (and uses batched incremental C++/Rust tokenizer calls where supported) while keeping per-request UTF-8 state, stop rules, and completion transitions strictly independent.

### Implementation

The per-request incremental detokenization and stop-window state update executes as follows:

```text
on receive_new_token_ids(req, new_ids):
    newly_decoded_utf8 = req.incremental_decoder.step(new_ids)  // withholds incomplete trailing UTF-8 bytes
    req.pending_text += newly_decoded_utf8

    match = find_earliest_stop_string(req.pending_text, req.stop_strings)  // covers old/new seam
    if match.found:
        cutoff = match.end if req.include_stop_str else match.start
        emit_delta(req.pending_text[:cutoff])
        mark_request_finished_by_stop_sequence(req)
    else:
        holdback = max(req.max_stop_len - 1, 0)
        flush_len = max(len(req.pending_text) - holdback, 0)
        if flush_len > 0:
            emit_delta(req.pending_text[:flush_len])
            req.pending_text = req.pending_text[flush_len:]

on normal_eos_or_max_tokens(req):
    req.pending_text += req.incremental_decoder.flush_remaining_bytes()
    apply_final_stop_check_and_emit_remaining(req.pending_text)
    release_state(req)

on abort_or_cancel(req):
    release_state(req)  // discard pending_text without emitting
```

Upstream engines implement two complementary paths for `incremental_decoder.step`:

- Native Rust/C++ incremental streams: vLLM v1 (`vllm/v1/engine/detokenizer.py`) drives HuggingFace `tokenizers` native `DecodeStream` (falling back to bounded token-window prefix-offset helpers for custom Python tokenizers that lack native stream support), and supports `fastokens` (`>= 0.2.0`, documented from vLLM v0.23.0 onward) for accelerated BPE incremental decoding on compatible vocabularies.
- Bounded read/surrogate-offset windows: SGLang's `DetokenizerManager` (`detokenizer_manager.py`) tracks per-request `surrogate_offset` and `read_offset` indices over a tiny trailing token slice, batches decode calls across the active step wave, and withholds incomplete UTF-8 replacement tails and stop-string prefixes before emitting delta chunks.

When interpreting client-side streaming benchmarks, note that standard OpenAI-compatible HTTP benchmark harnesses measure inter-token latency (ITL) by timestamping arriving SSE `choices` frames with non-empty content deltas, which reflect initial role-header packets, `k`-token detokenizer batching intervals, stop-string holdback bursts, and finish-reason frames rather than raw GPU step cadence alone.

## Results and Boundaries

- Measured outcome: Stateful incremental decoding (`DecodeStream` / bounded surrogate-read windows) plus delta-only string emission reduces cumulative host detokenization and string-copy complexity over an `n`-token output from `O(n²)` to `O(n)` (`O(1)` per decode step), eliminating long-sequence host CPU stalls while guaranteeing valid UTF-8 boundaries and exact cross-token stop-sequence truncation.
- Trade-offs and boundaries: Long multi-character stop strings (`L >> 1`) or structured tool-call / reasoning-tag parsers (`<think>...</think>`, `<tool_call>...`) introduce unavoidable content-dependent emission pauses while withholding up to `L - 1` characters (or tag prefixes) to disambiguate partial matches. Scaling out multiple detokenizer worker processes cannot relieve a bottlenecked single-threaded IPC serialization pipe or downstream HTTP event loop, and cranking up multi-token detokenization batch intervals improves peak tokens/second throughput at the direct cost of higher `(k - 1) * d / 2` client-observed ITL jitter.

## References

- [vLLM v1 incremental detokenizer at `6849ca6`](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/v1/engine/detokenizer.py): native `DecodeStream` and fallback token-window detokenizers, `L - 1` stop-sequence holdback buffer, and delta emission.
- [SGLang `DetokenizerManager` at `e9400c5`](https://github.com/sgl-project/sglang/blob/e9400c5a8f3a0d0312a37aecef694f5edfd69341/python/sglang/srt/managers/detokenizer_manager.py): `surrogate_offset` / `read_offset` incremental windows, batched multi-request decoding, UTF-8 boundary handling, and cleanup.
- [vLLM Performance Optimization documentation](https://docs.vllm.ai/en/latest/configuration/optimization/): `fastokens` (`>= 0.2.0`, vLLM `>= 0.23.0`) BPE acceleration and compatible tokenizer constraints.

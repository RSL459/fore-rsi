<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Align Prefix Caching, Dynamic Prefill Chunking, and Concurrency-Gated Speculation with the Workload

Serving latency and throughput depend strongly on how memory pools, prefill/decode co-scheduling, CPU-GPU overlap, and speculative decoding match the live workload's turn structure and concurrency levels. Adapting prefill token budgets and speculative draft depth dynamically to active batch size lets single-stream interactivity (`C=1`) and concurrent throughput (`C=16+`) improve together instead of trading off against each other. Upstream scheduler analysis and 256K-context multi-concurrency serving evaluations quantify both the compounding gains and the sharp chunk-size and decode-drain cliffs at each extreme.

## Motivation

Fixed engine defaults force painful compromises across concurrency regimes. On multi-turn coding or chat workloads with 32K–256K contexts, an oversized `chunked_prefill_size` (such as `16384` or `32768`) maximizes `C=1` TTFT speed, but when 16 sessions stream concurrently (`C=16`), one arriving prefill chunk monopolizes the GPU for 150–400 ms and blows up P95 inter-token latency (ITL) across all 15 decoding requests; shrinking `chunked_prefill_size` globally to `2048` protects `C=16` ITL but starves `C=1` prefill Tensor Core efficiency and multiplies KV read passes. Likewise, enabling fixed-depth speculative decoding (MTP, EAGLE, or n-gram/PLD lookup) often delivers `1.4x–2.0x` decode speedups at `C=1` while regressing `C=16` throughput by `15–30%` once `16 * (k + 1)` verification tokens cross the chip's compute ridge point. Meanwhile, hybrid models with recurrent/Mamba state layers sometimes disable radix prefix caching or leak/recompute state on partial turn hits unless page granularity and state snapshots are aligned.

## Principles and Analysis

1. Prefix reuse economics: in multi-turn agentic or chat traces where 70–95% of prompt tokens repeat prior turns plus tool outputs, radix prefix caching converts `O(L_full)` compute-bound prefill into `O(L_delta)` incremental prefill, provided `page_size` is fine enough to capture turn boundaries without excessive tail misses and hybrid recurrent states are snapshotted/cloned at cached prefix nodes.
2. Concurrency-dependent prefill/decode trade-off and chunk-size ridge bounds:
   - When `active_decode_count == 0`, prefill has zero decode victims and should run up to the chip's Tensor Core saturation ridge (typically `4096-8192` tokens; pushing idle chunks past the ridge, such as `8192` vs `4096` on A100 BF16 MoE, yields `< 1%` throughput change while doubling peak activation VRAM by `400-900 MiB`).
   - Conversely, shrinking prefill chunks too aggressively (for example down to `384-512` tokens) multiplies full-model weight reloads per prompt and collapses `C=16` throughput by `> 40%`; at `128K-256K` context lengths, `1536-2048` tokens typically sits at the low-loss knee.
   - Avoid unconditional "drain all short decodes before prefill" (`short_decode_drain`) policies on bursty multi-turn traces, deferring hundreds of prefill steps inflates mean TTFT by `50%-65%` and pushes long tail requests past completion windows. Instead, interleave prefill chunks using closed-loop ITL-SLO debt accounting so decode P95 ITL stays bounded while prefill makes steady forward progress.
3. Speculative decoding break-even condition: verifying `k` draft tokens takes step time `T_verify(B * (k + 1)) + T_draft(B, k)` and produces `(1 + alpha_1 + ... + alpha_k)` accepted tokens on average. When `B * (k + 1)` sits well below the chip's arithmetic intensity ridge point (`C=1..2`), `T_verify(k + 1) ~= T_verify(1)`, so any non-trivial acceptance rate with cheap drafting wins; when `B * (k + 1)` exceeds the ridge point (`C=16+`), `T_verify` scales nearly linearly with `(k + 1)` and wasted rejected-token FLOPs reduce net throughput.

## Method

1. Workload-matched KV and hybrid state pools:
   - Verify radix prefix caching is active for multi-turn/shared-prefix workloads (and verify hybrid recurrent/conv state snapshotting works cleanly across cache hits AND `/flush_cache` resets).
   - Match `page_size` to kernel alignment and turn-delta granularity, and tune `mem_fraction_static` / max running requests / recurrent state pool slots after trimming unused CUDA Graph buckets so peak `C=N` long-context bursts never trigger KV preemption or recomputation thrashing.
2. Concurrency-adaptive `chunked_prefill_size` and zero-overhead overlap:
   - Specialize scheduler token budgeting so empty-decode steps run large prefill chunks for fast TTFT while mixed prefill+decode steps cap prefill chunk tokens to protect P95 ITL/interactivity.
   - Keep overlap scheduling (`enable_overlap_schedule` / async batch prep + output processing) active and verify custom scheduler or model changes introduce zero host-device syncs inside the overlap loop.
3. Batch-gated speculative / MTP / prompt-lookup decoding:
   - When the model provides native MTP heads or the workload (such as code editing / multi-turn agent traces) exhibits strong prompt n-gram/suffix overlap, benchmark acceptance rate and draft latency at `C=1` first.
   - Gate draft token count `k` dynamically on live running batch size `B` (for example `k = 2..4` at `B <= 2`, `k = 1` at `B <= 4`, and `k = 0` pure standard decode at `B >= 8`), ensuring CUDA Graphs are captured for both speculative and non-speculative batch buckets when combined.

## Results and Boundaries

Dynamic prefill chunk sizing and proper static KV/state pool calibration commonly cut `C=16` P95 ITL by `25–60%` and eliminate preemption stalls on 128K–256K traces without sacrificing `C=1` TTFT, while batch-gated MTP or prompt-lookup speculation boosts `C=1` output throughput and interactivity by `1.3x–1.9x` with zero regression at `C=16`. Always verify exact greedy token equivalence (`temperature == 0`) when enabling speculative verification, mismatched RoPE offsets, attention masks, or recurrent state rollbacks on rejected draft tokens silently corrupt generation quality.

## References

- [SGLang RadixAttention, scheduler, and speculative runners](https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/managers): `scheduler.py`, `mem_cache/radix_cache.py`, and `speculative/`.
- [vLLM V1 unified chunked-prefill and KV scheduler](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/v1/core/sched/scheduler.py) and [Sarathi-Serve chunked prefill analysis (OSDI 2024)](https://arxiv.org/abs/2403.02310).

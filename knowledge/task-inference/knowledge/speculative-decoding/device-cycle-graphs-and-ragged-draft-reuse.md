<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Capture Multi-Step Speculative Cycles on Device by Reusing Single-Row Draft Graphs Across Ragged Batches

Multi-step speculative decoding loses substantial low-batch speedup when every draft step synchronizes with the CPU or forces concurrent requests with different confidence levels to draft the same fixed depth. Full-task multi-concurrency evaluations and in-graph kernel benchmarks show that capturing the entire draft-verify-commit cycle on device with in-register confidence gating (and staging continuing high-confidence rows into a single-row static buffer so ragged batches reuse `B=1` draft subgraphs) improves both concurrent throughput and single-stream tail interactivity with negligible VRAM overhead.

## Motivation

In an ideal single-request speculative decode cycle (`B = 1`), a neural drafter (such as EAGLE or native Multi-Token Prediction, MTP) proposes `k` tokens sequentially, the target model verifies `k + 1` positions in one pass, and accepted tokens advance the KV and recurrent state cursors. In standard serving engines, however, two runtime bottlenecks erode this speedup under real multi-turn workloads.

First, orchestrating `k` draft steps, target verification, rejection sampling, and state rollback from Python often triggers `.cpu()` / `.item()` host-device synchronizations and host-side attention-plan rebuilds every few milliseconds, breaking CPU-GPU overlap and stalling GPU streams. Second, as soon as two or three requests decode concurrently (`B = 2..3`), their local prediction difficulty diverges sharply: row `0` may be copying structured code or JSON where `k = 5..7` draft tokens will all succeed, while row `1` is choosing an uncertain reasoning pivot where `k > 1` draft tokens are almost guaranteed to be rejected. A uniform-width batch graph forces a painful compromise: drafting `k = 5..6` across both rows pushes total verification tokens `M = B * (k + 1)` into `12-14`-token weight/compute walls for wasted rejected work, whereas capping both rows at `k = 2..3` throws away row `0`'s `350+ tok/s` speculative streak. Naively capturing separate CUDA Graphs for every `(d_0, d_1)` depth pair (`7 * 7 = 49` combinations) explodes graph workspace VRAM by gigabytes and shrinks the KV cache pool.

## Principles and Analysis

1. Zero-lag in-register confidence gating versus lagging historical EMA switching:
   - Switching draft depth `k` across cycles using a historical exponential moving average (EMA) of past acceptance rates lags abrupt entropy transitions inside a response (such as moving from prose explanation into boilerplate code and back). On real coding traces, EMA step-depth controllers oscillate every `5-6` cycles and degrade net accepted length compared to fixed depth.
   - Computing the current step's exact maximum token probability `p_max = max_i softmax(z_i)` via an online softmax reduction inside the draft `lm_head` registers gives zero-lag confidence for the exact token just proposed, allowing a device conditional node (or masked early exit) to stop drafting immediately when `p_max < tau` without a host round-trip.
2. Graph factorization for heterogeneous ragged batches (`B = 2`):
   - Suppose row `0` and row `1` run step `1` together in a standard `B = 2` draft subgraph, producing per-row continuation flags `(c_0, c_1)` from `p_max >= tau`.
   - If both rows continue, replay the `B = 2` draft subgraph; if both stop, jump straight to target verification; if only one row continues (`c_0 != c_1`, which empirically occurs on `43%-59%` of `B = 2` cycles in long-context coding benchmarks), copy that single active row's hidden state and metadata (`< 32 KiB`) into a dedicated non-aliasing 1-row static staging slot and replay the already-captured `B = 1` draft subgraph for steps `2..k_max`.
   - At target verification, the ragged query lengths `[d_0, d_1]` (`q_seq_lens = [0, d_0, d_0 + d_1]`) depend on total token count `M = d_0 + d_1` rather than the individual pair `(d_0, d_1)` once attention kernels accept variable per-request query offsets. Grouping pairs into `5` small `M`-bucketed verification tail graphs (for example `M in {4, 6, 8, 10, 12}`) covers all asymmetric combinations (`(1, 3)`, `(1, 5)`, `(2, 5)`, `(1, 7)`, `(5, 5)`, etc.) using existing `B = 1` draft graphs plus `5` compact tail captures (`~0.04 GiB` extra VRAM instead of `49` full-cycle graphs).
3. Persistent state-tensor allocation outside `torch.inference_mode`:
   - Full-cycle device graphs hold persistent static state tensors (such as device-only sequence lengths `gpu_only_seq_lens`, speculative accept counters, and ring cursors) that must be reset in place (`.zero_()` or `.fill_()`) during warm-server cache flushes (`/flush_cache`) without invalidating captured CUDA Graph memory addresses. Allocating those persistent buffers under `with torch.inference_mode(False):` prevents PyTorch from raising `RuntimeError: Inplace update to inference tensor outside InferenceMode` during HTTP cache-reset handlers.

## Method

1. Device-resident cycle metadata and persistent buffer setup:
   - Allocate static per-slot device tensors for draft token IDs, cumulative survival flags, `q_seq_lens`, and device sequence-length mirrors under `torch.inference_mode(False)` so `/flush_cache` resets buffers in place while keeping graph pointers stable.
   - Ensure any hybrid recurrent replay ring (`ReplaySSM`) sizes its early-flush threshold against the global maximum step width `D_max` across all dynamic branches (`1 + k_max`) rather than the current cycle's realized width.
2. In-register online-softmax draft confidence gate:
   - Inside the draft output projection epilogue, track per-row `(row_max, row_sum)` across vocabulary tiles in FP32 registers to emit both the greedy/calibrated draft token ID and `p_max = exp(top1_logit - row_max) / row_sum` in one pass.
   - Update each row's active continuation mask on device (`active_i &= (p_max_i >= tau_step)`) without copying scalars to host memory.
3. Solo-row draft continuation and `M`-bucketed ragged verification:
   - Capture `B = 1`, `B = 2`, and (where active) `B = 3` draft step subgraphs sharing the engine's CUDA Graph memory pool, plus a `< 32 KiB` non-aliasing 1-row `solo` staging buffer so single-row continuations never overwrite row `0` or row `1` live slots in the `B = 2` buffer.
   - When `active_0 ^ active_1 == 1` at `B = 2`, launch a tiny device scatter kernel (`< 3 us`) to stage the surviving row into the `solo` buffer, step the `B = 1` draft subgraph while `active` holds, scatter proposed tokens back into `[d_0, d_1]` ragged verification buffers, and dispatch the captured verification tail graph matching `M_bucket >= d_0 + d_1` with balanced page-split GQA verification attention.

## Results and Boundaries

In 300-second full-workload evaluations (`C=1` and `C=16`, 256K multi-turn coding traces on single-GPU A100-80GB, verified with 100,000-trial Monte-Carlo distribution checks showing total variation `< 0.006`):

- Capturing the full multi-step draft-verify-commit cycle on device (`100%` graph hit rate across `12,025` steps, zero `.cpu()` sync fallbacks) reduced `C=16` mean inter-token latency (ITL) by `-24.8%` and lifted `C=16` P95 interactivity by `+68.5%` over step-by-step host orchestration.
- Adding zero-aliasing 1-row solo draft continuation and `5` `M`-bucketed ragged verification tail graphs (`M in {4, 6, 8, 10, 12}`) covered `100%` of heterogeneous `B = 2` pairs (`43.2%` of `C=16` `B = 2` steps and `58.6%` of `C=1` burst steps), consuming only `+0.04 GiB` of VRAM (`0` KV cache slot loss) while lifting `C=16` output throughput by `+8.05%` over uniform-width cycle graphs (`+9.56%` over baseline) and improving `C=1` P95 interactivity by `+39.4%`.

Boundaries: CUDA conditional graph nodes (`cudaGraphConditionalHandle`) require CUDA 12.4+ driver/runtime support; on older runtimes, fixed unrolled device-masked subgraphs avoid host syncs but still pay launch floor on skipped steps. Cap maximum ragged verification sum `M_max` (for example `M <= 12` at `B = 2`) below the batch size where MoE and dense verification GEMMs hit linear weight/power throttling, and pre-warm every `M`-bucketed ragged verification shape before `/flush_cache` so zero lazy Triton kernel compilations fire mid-benchmark.

## References

- [NVIDIA CUDA Graph Conditional Nodes Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#conditional-graph-nodes)
- [Block Verification Accelerates Speculative Decoding (ICLR 2025)](https://arxiv.org/abs/2403.10444)
- SGLang speculative CUDA Graph runners (`python/sglang/srt/speculative/`) and [state-write-replay](../attention-state/state-write-replay.md).

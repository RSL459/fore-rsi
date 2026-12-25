<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Recurrent State Writes with Replay Buffers

Recurrent sequence layers such as Gated DeltaNet (`GDN`) read and overwrite an entire per-request state matrix in GPU high-bandwidth memory (`HBM`) at every decode token, and speculative decoding multiplies that write traffic when saving intermediate step snapshots for rejection rollback. Representing logical recurrent state as a periodic full checkpoint plus a compact ring buffer of rank-1 token replay records (`ReplaySSM`) eliminates per-step full-matrix writes and speculative state snapshots in favor of lightweight window reconstruction. This technique is backed by the ReplaySSM paper, merged SGLang serving pull requests, and production verification kernel analysis.

## Motivation

Linear-attention and state-space layers (such as Gated DeltaNet in hybrid models like Qwen3-Next) replace growing key-value (`KV`) caches with a fixed-size `[V, K]` state matrix per request, head, and layer. Although that matrix does not grow with prompt length, it can still span tens of megabytes per request across all layers. During batched autoregressive decode, naive execution reads the entire `[V, K]` matrix from HBM, applies a rank-1 token update, and writes the entire `[V, K]` matrix back to HBM on every single step, making large-batch decode heavily memory-bandwidth-bound.

Speculative decoding makes this HBM bottleneck dramatically worse. When verifying a chain of `5` draft tokens in one forward pass, any draft token can be rejected, requiring the recurrent layer to roll back cleanly to the last accepted position. Naive speculative verification writes and retains up to `5` full-matrix intermediate state snapshots per request and layer (or copies full state matrices back on rejection), flooding HBM bandwidth and erasing much of the speedup from verifying multiple tokens together.

## Principles and Analysis

For a value-first GDN state matrix `S[V, K]`, value and residual vectors `v_t, d_t` of length `V`, key and output-scaled query vectors `k_t, q_t` of length `K`, and scalar per-head decay and update gates `alpha_t, beta_t`, single-step GDN recurrence updates and reads state as:

```text
d_t = beta_t * (v_t - alpha_t * S_previous * k_t)
S_t = alpha_t * S_previous + d_t * transpose(k_t)
o_t = S_t * q_t
```

Unrolling `h` steps forward from a saved base checkpoint `S0` reveals that the current state `S_h` equals a decayed multiple of `S0` plus a sum of `h` rank-1 outer products:

```text
S_h = (product_{i=1..h} alpha_i) * S0
    + sum_{j=1..h} (product_{i=j+1..h} alpha_i) * d_j * transpose(k_j)
```

Because `o_h = S_h * q_h` distributes across that sum, a decode kernel can read `S0` plus the `h` compact vectors `(alpha_j, k_j, d_j)` and compute `o_h` on chip without ever materializing or writing `S_h` back to HBM. Only after `L` committed steps accumulate does a periodic flush fold those `L` vectors into a new permanent checkpoint `S0`, cutting full-matrix HBM writes by roughly a factor of `L` (while `S0` reads remain once per step). During multi-token speculative verification, because each correction vector `d_t` depends on prior uncommitted updates `d_1 .. d_{t-1}`, the verify kernel solves a small coupled lower-triangular system over the candidate window rather than treating draft updates independently.

## Method

ReplaySSM assigns each active request slot a base checkpoint, a circular replay ring buffer holding recent token vectors, and an explicit committed-record cursor. Speculative rollback becomes a zero-copy cursor update: if the target verifies three draft tokens and accepts two, the engine advances the committed cursor across the accepted positions (following the engine's bonus-token inclusion convention) and leaves rejected trailing ring entries to be overwritten on the next step without copying any `[V, K]` matrix.

To prevent low-precision readout arithmetic from accumulating drift across flushes, ReplaySSM separates a high-precision master recurrence checkpoint (such as `FP32`) from a lower-precision fast readout checkpoint (such as `BF16`) and stores raw `v_t` vectors in the ring buffer. At a flush boundary, folding recomputes the coupled `d_t` corrections cleanly from the high-precision checkpoint and casts the folded state independently into both the master and readout copies, ensuring readout rounding never feeds back into permanent recurrent state.

In production continuous batching, ReplaySSM executes in four steps:

1. Append the current step's (or draft chain's) per-token inputs to the slot's replay ring buffer and evaluate coupled corrections `d_t` and query outputs `o_t` against the readout checkpoint plus uncommitted/committed records inside the active window.
2. After rejection sampling, advance the slot's committed cursor strictly across accepted tokens so rejected tail entries are excluded prior to any state flush.
3. When committed records reach the flush threshold `L`, fold committed raw inputs into the high-precision master checkpoint, refresh both master and readout checkpoints, and recycle the ring window. Under adaptive or variable-width speculative decoding, always size ring capacity and trigger early-flush checks against the global maximum speculative step width (`D_max`) rather than the current step's dynamic draft count; otherwise switching from a short step (`k = 1..2`) to a wide step (`k >= 5`) can wrap the ring buffer before flushing and silently corrupt recurrent state.
4. Before prefix-cache export or remote state migration, either flush the active window to materialize one clean `[V, K]` state tensor or transfer the checkpoint and committed records together; reset cursor and ring ownership whenever a finished request slot is recycled.

SGLang merged standard decode replay in `PR #28451` (commit `a10a24e9a7fdc0ddcc7dc3e90c0d4983707db028`) and speculative chain verification in `PR #28695` (commit `c41c573ce9ed2053d38aa711582e19a67a5e9755`, tracked under closed `RFC #28511`), with `python/sglang/kernels/ops/attention/fla/gdn_replayssm_spec_decode.py` (at commit `e9400c5a8f3a0d0312a37aecef694f5edfd69341`), the GDN attention backend, and the recurrent state pool owning cursor management and ring folding. Note that the separate compact-cache proposal (`PR #27658`) remains open and distinct from this shipped path, and models with channel-wise decay vectors such as [Kimi Delta Attention](kda-prefill-chunking.md) require a different replay derivation because diagonal channel decay matrices do not reduce to scalar products.

## Results and Boundaries

- Measured and architectural effect: ReplaySSM removes per-token full-state HBM writes and eliminates multi-snapshot speculative rollback copies for scalar-decay GDN layers across SGLang's merged ordinary and linear-chain speculative decode paths, trading those HBM matrix writes for compact ring-buffer reads, small triangular window solves, and periodic `L`-step flushes.
- Trade-offs and boundaries: enlarging flush window `L` amortizes full-matrix writes further but increases per-step replay vector reads and on-chip reconstruction compute, while frequent prefix-cache checkpoint publication can force early flushes of partially filled windows. Bandwidth-bound medium-to-large recurrent batches gain the most, whereas batch-size-1 decode is often dominated by kernel launch latency or non-recurrent compute. In hybrid models interleaving GDN with Mixture-of-Experts (`MoE`) and full attention layers, end-to-end speedup is strictly bounded by GDN's share of step time, and dual-precision checkpoints prevent permanent state drift without removing single-step BF16 readout rounding.

## References

- [ReplaySSM v1](https://arxiv.org/html/2610.13778v1), [submission record](https://arxiv.org/abs/2610.13778): submitted 2026-10-09; recurrence, replay, speculation, and precision separation.
- [SGLang RFC #28511](https://github.com/sgl-project/sglang/issues/28511): closed; integration scope and model-dependent reported results.
- [PR #28451](https://github.com/sgl-project/sglang/pull/28451): merged at `a10a24e9a7fdc0ddcc7dc3e90c0d4983707db028`; [PR #28695](https://github.com/sgl-project/sglang/pull/28695): merged at `c41c573ce9ed2053d38aa711582e19a67a5e9755`; [PR #27658](https://github.com/sgl-project/sglang/pull/27658): open, not used as evidence of shipped compact-cache support.
- [Actual verify kernel at `e9400c5a8f3a0d0312a37aecef694f5edfd69341`](https://github.com/sgl-project/sglang/blob/e9400c5a8f3a0d0312a37aecef694f5edfd69341/python/sglang/kernels/ops/attention/fla/gdn_replayssm_spec_decode.py): circular replay, folding, commit conventions, and precision paths.

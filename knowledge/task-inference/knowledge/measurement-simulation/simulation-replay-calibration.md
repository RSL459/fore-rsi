<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Diagnose Simulation Mismatch Through Batch and Arrival Replay

Discrete-event inference simulators such as Vidur can predict isolated operator runtimes within a few percent yet still misrank serving configurations near capacity whenever simulated batching, chunked-prefill splitting, or key-value (KV) block eviction diverges from the real engine. Two-stage replay calibration (evaluating fixed-batch step residuals first before running dynamic open-loop arrival replay) cleanly separates operator cost-model error from scheduler state-transition drift. Published Vidur MLSys 2024 benchmark evaluations across A100 and H100 clusters alongside upstream profiling source analysis establish both accuracy ceilings and calibration boundaries.

## Motivation

Exploring tensor-parallel versus pipeline-parallel topologies, chunked-prefill token budgets, and routing policies directly on large multi-node GPU clusters takes hours of expensive hardware time per sweep point. Simulators like Vidur accelerate search by profiling single-node operator microbenchmarks once and driving a fast discrete-event continuous-batching loop offline in seconds.

Near `80–95%` of cluster capacity, however, an uncalibrated simulator easily steers capacity planners toward the wrong configuration. Even when individual matrix-multiply and attention duration estimates look accurate on average, a `5%` per-step timing bias or a subtle mismatch in how the real engine preempts KV blocks alters which future arrivals get grouped into every subsequent batch, compounding small local discrepancies into 2x–5x tail-latency mispredictions. Validating a simulator exclusively on end-to-end P95 latency cannot tell whether an error lives in the random-forest kernel predictor or in the simulated scheduler's state machine.

## Principles and Analysis

Vidur decomposes per-iteration runtime into token-level linear/MLP operators, sequence-level attention operators, and multi-GPU collective communication, interpolating unprofiled shapes with random-forest regressors. Because causal prefill attention scales quadratically with sequence length across ragged batched prompts `l_1, ..., l_m`, Vidur summarizes prefill attention work via the root-sum-of-squares equivalent length `sqrt(sum_i l_i^2)`, while modeling decode attention from aggregate resident KV pages under its profiled kernel assumptions. Notice where summary features lose fidelity: identical `sqrt(sum_i l_i^2)` or total KV sums can hide extreme prompt-length skew, paged-attention split-K partition thresholds, kernel launch floors, or Mixture-of-Experts (MoE) expert-routing imbalance.

Error propagation differs fundamentally between static batch sequences and open-loop arrival streams:

- Under a fixed sequence of `k` predetermined batches, an unbiased zero-mean step noise cancels out while a systematic per-step bias `δ` accumulates linearly as roughly `k * δ`.
- Under dynamic timestamped arrivals, shifting step completion by `δ` changes when admission slots open, alters future continuous-batching membership and KV memory release times, and shifts queue waiting nonlinearly near saturation. Host CPU scheduling overhead must likewise respect true host-device overlap: omitting CPU dispatch underpredicts fast decode steps, whereas adding overlapped Python bookkeeping serially onto GPU kernel time overpredicts pipelined engines.

## Method

Decouple operator-cost validation from scheduler-dynamics validation by running two distinct replays across the exact target deployment domain (matching execution phase, CUDA Graph mode, precision, context-length distribution, attention backend, and TP/PP topology). Ensure the simulator's feature schema actually represents the mechanism being swept: adding more profiling samples cannot calibrate MoE load skew, speculative-decoding draft acceptance branching, or hybrid recurrent/sliding-window state if the discrete-event loop lacks those state transitions.

Execute the two-stage calibration and diagnosis loop in sequence:

```text
Stage 1 - Fixed-batch step replay (isolates operator cost model without scheduler feedback):
fit operator cost models on profiled training shapes
for each held-out real engine step batch b recorded from live logs:
    predicted_step[b] = dependency_aware_composition(operator_costs, b)
    residual[b] = predicted_step[b] - measured_step[b]
group residuals by phase (prefill/decode/mixed), batch tokens, context skew, and CUDA Graph mode

Stage 2 - Dynamic arrival replay (exposes scheduler, chunking, and KV-lifecycle drift):
initialize simulated request queues, physical KV block capacity, and event priority queue
enqueue recorded open-loop request arrivals (timestamps + exact input/output lengths)
while events remain:
    advance simulated clock to next arrival or batch-completion event
    apply state transition: enqueue arrivals, emit tokens, and free finished KV blocks
    when simulated engine is ready for next step:
        form batch using modeled admission, chunking, and preemption policy
        if batch is nonempty:
            enqueue completion at now + predicted_step(batch)
compare simulated vs real batch-size histograms, KV occupancy trajectories, and completion order
compare predicted vs measured latency percentiles over the identical request cohort
```

When reporting accuracy at tail percentile `q` (such as P50 or P95), always compute relative percentile discrepancy across the full distribution as `100 * (predicted_q - measured_q) / measured_q`, never take the `q`-th percentile of per-request percentage errors, which measures an entirely different statistic. Keep observation boundaries aligned: simulated engine-step completion timestamps exclude HTTP ingress parsing, detokenization IPC, and Server-Sent Events (SSE) socket buffering, so comparing simulator outputs directly against external client HTTP timestamps without accounting for frontend transport introduces systematic negative bias. Note also that Vidur's optional CPU-overhead profiler is specific to its instrumented vLLM fork rather than portable across arbitrary engine versions.

## Results and Boundaries

- Measured outcome: In Vidur's MLSys 2024 benchmark evaluations (Figures 3 and 4) across LLaMA2-7B (`TP1`), InternLM-20B (`TP2`), LLaMA2-70B (`TP4`), and Qwen-72B (`TP4`) on Azure VMs equipped with four 80 GB NVIDIA A100 or H100 GPUs (connected via pairwise NVLink, running an optimized vLLM fork at unspecified weight precision across `Chat-1M`, `Arxiv-4K`, and `BWB-4K` traces), maximum absolute relative error reaches `3.33%` on static P95 output-length-normalized execution time (no queueing) and stays within `8.50%` across dynamic P50 and P95 normalized end-to-end latency under Poisson arrivals at `85%` of measured serving capacity.
- Trade-offs and boundaries: Note that those `3.33%` and `8.50%` figures measure per-output-token normalized request latency up to `85%` load rather than raw unnormalized TTFT, single-step ITL jitter, or `>95%` overload cliffs where tiny capacity errors trigger divergent queue blowups. Stage-1 residuals pinpoint missing kernel features (such as unmodeled CUDA Graph launch shifts or MoE skew), whereas clean Stage-1 residuals paired with diverging Stage-2 batch histograms pinpoint scheduler or KV-eviction policy mismatches; final production candidates must always be confirmed on live hardware.

## References

- [Vidur: A Large-Scale Simulation Framework for LLM Inference (MLSys 2024 PDF, Sections 3–7)](https://www.microsoft.com/en-us/research/wp-content/uploads/2024/05/vidur_mlsys24.pdf)
- [Vidur arXiv paper record (arXiv:2405.05465)](https://arxiv.org/abs/2405.05465)
- [Vidur repository README and support matrix (commit abae7f63)](https://github.com/microsoft/vidur/blob/abae7f63aa857300f5cdc6f5e0d27860cd24721b/README.md)
- [Vidur operator and CPU-overhead profiling guide (commit abae7f63)](https://github.com/microsoft/vidur/blob/abae7f63aa857300f5cdc6f5e0d27860cd24721b/docs/profiling.md)

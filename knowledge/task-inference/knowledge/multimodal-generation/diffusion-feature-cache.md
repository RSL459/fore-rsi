<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Diffusion Compute Through Feature and Solver-Target Reuse

Generating high-resolution images or multi-second video clips with diffusion transformers requires running dozens of full-network denoising passes in sequence, making repeated transformer execution the primary driver of generation latency. Training-free feature caching and solver-target selection methods reuse or forecast slowly changing intermediate states across adjacent denoising steps so the sampler can skip redundant transformer calls while staying within an explicit visual quality budget. This entry synthesizes algorithm analysis, published benchmark evaluations from TeaCache, TaylorSeer, and AutoTarget, and upstream vLLM-Omni runtime documentation.

## Motivation

Consider serving a five-second 512x512 video request or a 1000x1000 image prompt on a single GPU. A standard diffusion pipeline starts from random noise in latent space and runs 50 to 150 sequential solver steps before a variational autoencoder (VAE) decodes the final latent tensor into pixels. At every single step, a multi-billion-parameter diffusion transformer (DiT) processes thousands of spatial or spatiotemporal tokens, pushing request latency to tens of seconds even on high-end datacenter GPUs.

Looking closely at consecutive denoising steps reveals why naive step-by-step execution wastes so much compute: adjacent noise levels lie close together on the trajectory, so the internal hidden features produced by deep transformer blocks change very gradually throughout smooth middle segments of generation. Yet the numerical solver still requires an updated step prediction at every scheduled timestep, so simply dropping steps outright without retraining causes severe blur, structural artifacts, or trajectory drift. Early heuristic step-skipping schedules used fixed uniform intervals that ignored prompt-dependent dynamics, breaking down whenever structure changed rapidly at early noise levels or late detail stages. That tension motivates training-free trajectory approximations: reusing block residuals when inputs barely move (TeaCache), forecasting drifting features from recent finite differences (TaylorSeer), and choosing the cleanest mathematical target quantity to expose to the solver between refreshes (AutoTarget).

## Principles and Analysis

Training-free feature reuse accelerates generation by approximating the hidden trajectory rather than accelerating an unchanged computation losslessly. TeaCache tracks how rapidly the network's internal representation is shifting by measuring the relative L1 change in the timestep-modulated block input, mapping that scalar distance through a model-fitted polynomial proxy, and accumulating predicted output drift since the last full transformer evaluation. While the accumulated drift remains below a chosen threshold, the loop skips the expensive transformer stack and adds the last computed block residual directly to the current modulated input.

Holding a cached residual constant works when features plateau, but loses accuracy when representations drift steadily in one direction. TaylorSeer addresses steady drift by treating hidden features `F(t)` as a locally smooth trajectory and estimating temporal derivatives from finite differences across previously evaluated anchor steps:

```text
F(t + δ) ≈ F(t) + δ F′(t) + (δ² / 2) F″(t)
```

Higher-order Taylor forecasting tracks gradual curvature across longer intervals between full refreshes, though abrupt structural transitions in early denoising steps undermine both constant-residual hold and polynomial extrapolation.

Even with an anchor evaluation at timestep `t_a`, the parameterization handed to the numerical solver between anchors affects discretization error. For a linear flow-matching path `x_t = (1 - t) c + t e` connecting clean endpoint `c` and noise endpoint `e` with velocity `v = e - c`, an exact evaluation `(x_a, v_a)` implies `c = x_a - t_a v_a` and `e = x_a + (1 - t_a) v_a`. Under AutoTarget's deterministic Euler conversion assumptions, reusing velocity `v_a`, reusing clean-endpoint `c`, and reusing noise-endpoint `e` yield equivalent inter-anchor trajectories when converted consistently at each intermediate step. By contrast, naively reusing a pre-multiplied step displacement `h_a v_a` introduces step-size mismatch error proportional to `(h_j - h_a) v_a` whenever the solver schedule changes step width `h_j`.

## Method

Each generation request maintains its own short-lived cache state across solver iterations, storing anchor features or block residuals, finite-difference history, and the accumulated drift counter. No weights are modified or retrained; the original diffusion checkpoint, text encoder, VAE decoder, and noise scheduler run together as released.

### Design

TeaCache exposes a single scalar drift threshold that trades refresh frequency against approximation error, whereas TaylorSeer is parameterized by the refresh interval and finite-difference polynomial order. AutoTarget operates orthogonally on the solver-facing output representation: it calibrates candidate solver targets offline on matched exact trajectory states using decoded RGB pixel error, selects the lowest-error target family, and abstains from target switching when candidate scores are too close to distinguish reliably. Because AutoTarget selects solver targets rather than extrapolating multi-step feature derivatives, it also applies to few-step pipelines where TaylorSeer's multi-anchor derivative warmup is unsuitable.

In upstream vLLM-Omni serving, `cache-dit` acceleration attaches to request-level diffusion execution rather than interleaved step-level cross-request batching, and the upstream user guide explicitly advises against enabling TaylorSeer on few-step distilled checkpoints.

### Implementation

A TeaCache-style adaptive residual loop executes within one generation call as follows:

```text
residual, previous, accumulated = empty, empty, 0
for t in solver.schedule:
    h = patch_embed(x)
    u = timestep_modulate(h, t, conditioning)
    if previous exists:
        accumulated += calibrated_relative_change(u, previous)
    if residual is empty or refresh_required(t, accumulated):
        residual = transformer_blocks(h, t, conditioning) - h
        accumulated = 0
    prediction = project_and_unpatchify(h + residual, t)
    x = solver.step(prediction, t, x)
    previous = u
return VAE.decode(x)
```

Mandatory refreshes at initial and final boundary steps, along with polynomial proxy coefficients, follow each model's calibration profile. A TaylorSeer variant replaces the constant `residual` lookup with a finite-difference forecast computed from the stored anchor ring. Cached hidden tensors remain in the pipeline's native floating-point precision (such as BF16 or FP16), so storing anchor buffers, computing L1 norm reductions, and evaluating linear forecast combinations add non-zero memory and memory-bandwidth work even on skipped steps.

## Results and Boundaries

- Measured outcome: On video generation with OpenSora-Plan (65 frames at 512x512 resolution, 150 sampling steps) on a single NVIDIA A800 80GB GPU, TeaCache v1 reduces end-to-end generation latency from 99.65 s to 22.62 s (a 4.41x speedup) at drift threshold 0.1 while VBench quality moves from 80.39% to 80.32%; raising the threshold to 0.2 lowers latency further to 14.60 s (6.83x speedup) while VBench drops to 79.72%. On image generation with FLUX.1-dev across 200 DrawBench prompts at 1000x1000 resolution and a 50-step baseline on an H800 GPU, TaylorSeer v1 configured with interval 6 and order 1 achieves a 3.53x end-to-end latency speedup alongside a 4.99x transformer FLOPs reduction, with Image Reward measuring 0.9953 compared to 0.9898 without caching.
- Trade-offs and boundaries: Saved transformer FLOPs do not translate one-for-one into service latency because text encoding, final VAE decoding, cache tensor arithmetic, and response delivery remain unaccelerated. Multi-order feature forecasting increases peak GPU memory per active request by holding multiple full-width feature snapshots, reducing maximum batch concurrency under tight HBM budgets. Overly aggressive thresholds or wide forecast intervals degrade fine textures, text rendering, prompt adherence, and fast video motion, and Taylor extrapolation is counterproductive on 1-to-4-step distilled models that lack smooth multi-step trajectories.

## References

- [TeaCache, arXiv:2411.19108v1](https://arxiv.org/html/2411.19108v1) and [TeaCache repository](https://github.com/ali-vilab/TeaCache): timestep-modulated relative-L1 proxy, residual reuse loop, and OpenSora-Plan benchmarks.
- [TaylorSeer, arXiv:2503.06923v1](https://arxiv.org/html/2503.06923v1) and [TaylorSeer repository](https://github.com/Shenyi-Z/TaylorSeer): finite-difference feature forecasting recurrence and FLUX.1-dev DrawBench measurements.
- [AutoTarget, arXiv:2610.03577v1](https://arxiv.org/html/2610.03577v1) (submitted 2026-10-02) and [AutoTarget implementation at `e91a428`](https://github.com/wali1024-offical/AutoTarget/tree/e91a428b8bbc37a6661576a182e39e94e3cc55dd): solver-target equivalence analysis and RGB-calibrated target selection.
- [vLLM-Omni diffusion execution modes](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/diffusion/execution_modes/) and [cache-dit guide at `37f094a`](https://github.com/vllm-project/vllm-omni/blob/37f094a388ba1c79f83c129fda39797c1ebfc2a4/docs/user_guide/diffusion/cache_acceleration/cache_dit.md): request-level execution compatibility and distilled-model constraints (following release `v0.30.0`, published 2026-09-25).

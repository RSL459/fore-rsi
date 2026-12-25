<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Distill Few-Step Generation Through Consistency and Distribution Matching

Standard diffusion samplers need dozens of sequential denoising evaluations per image or video clip, placing interactive generation out of reach through kernel optimization alone. Consistency and distribution-matching distillation train a student generator to jump across wide noise intervals in 1 to 4 steps while self-forcing rollouts suppress temporal drift in causal chunked video. This entry is grounded in upstream training and serving analysis from NVIDIA rCM (including Causal-rCM) and Latent Consistency Models (LCM).

## Motivation

Suppose a creative tool or real-time video service needs to stream synthesized video chunks or high-resolution images within a couple of seconds. Even with fused attention kernels and half-precision arithmetic, evaluating a 14-billion-parameter diffusion transformer (DiT) 50 times per clip (100 network passes when classifier-free guidance runs unconditional and conditional branches separately) consumes tens of seconds of pure matrix multiplication. Hardware-level or runtime-only tuning hits an arithmetic wall because the numerical ODE/SDE solver still demands small step increments to stay on the learned denoising manifold.

Reducing the step count from 50 down to 1–4 therefore requires training a new student predictor capable of taking large single-step leaps rather than running the original teacher checkpoint faster. When generating long videos autoregressively chunk by chunk, naive distillation hits a second wall known as exposure bias: during standard teacher-forced training, each video chunk is conditioned on pristine ground-truth or teacher-denoised past frames, whereas at inference time every new chunk must condition on the student's own slightly imperfect previous chunks. Errors accumulate across chunk boundaries, causing colors to saturate, motion to freeze, or subjects to drift over multi-second rollouts unless training explicitly exposes the student to its own generated history.

## Principles and Analysis

Few-step distillation replaces iterative small-step integration with two complementary training objectives:

1. Consistency distillation: trains the student network so that points sampled at different noise levels along the same teacher probability-flow trajectory map directly to a consistent clean prediction. Classifier-free guidance (CFG) scales can be folded into the student weights during distillation, eliminating the second unconditional forward pass per step at serving time. Low-rank variants such as LCM-LoRA package this trajectory-jumping update as a compact low-rank adapter tied to a specific base checkpoint family rather than a universal plug-in for arbitrary architectures.
2. Self-forcing distribution-matching distillation (DMD): used in Causal-rCM to cure autoregressive video exposure drift. Instead of conditioning on clean teacher history, the student unrolls its own few-step chunks sequentially during training, adds noise `t` to the generated clip, and compares two score estimates, a frozen bidirectional real-score teacher evaluating how realistic the noisy clip looks under the true data distribution, and a trainable fake-score network tracking the student's current generated distribution. Updating the student along the difference between real and fake scores pushes student rollouts toward distributional realism without forcing rigid pixel-by-pixel equality with a single teacher trajectory.

At serving time, both auxiliary score networks are discarded, leaving only the distilled student DiT, text encoder, and variational autoencoder (VAE). However, end-to-end latency is governed by all stages on the critical path:

```text
T_total = N_student * T_DiT + T_context + T_text + T_VAE + T_delivery
```

In chunk-wise causal video generation, refreshing the key-value cache for historical conditioning typically requires an extra clean zero-noise (`t = 0`) context forward pass after each chunk finishes denoising. Consequently, a 4-step chunk schedule actually executes 5 DiT forward passes per chunk unless the student was specifically co-trained to reuse its final noisy-step KV state directly.

## Method

Causal few-step video distillation progresses through staged curriculum adaptation, whereas inference deploys only the final student checkpoint inside a chunk-streaming loop.

### Design

The Causal-rCM pipeline converts a bidirectional base video diffusion model (such as Wan2.1 T2V) in three stages: first adapting bidirectional attention into causal block-wise attention, next running teacher-forced consistency distillation to establish few-step trajectory jumps, and finally running self-forcing DMD over multi-chunk student rollouts. During the DMD stage, three full diffusion networks reside in distributed training memory (student, frozen bidirectional real-score teacher, and trainable fake-score estimator), whereas serving loads only the single student backbone alongside the text encoder (such as umT5) and video VAE. Note that this causal video sequence is distinct from generic image/non-causal rCM recipes (`dCM -> sCM -> DMD-with-sCM`).

### Implementation

The self-forcing DMD training update and corresponding chunked inference path operate as follows:

```text
// Training (self-forcing DMD stage)
initialize student from consistency-distilled causal checkpoint
freeze real_score_teacher; initialize trainable fake_score
history, clip = student.rollout_chunks(prompt, few_step_schedule)
x_t = add_noise(clip, sampled_t)
real_score = real_score_teacher(x_t, prompt)
fake_score_pred = fake_score(x_t, prompt)
update student using DMD gradient direction from (real_score - fake_score_pred)
fit fake_score on detached student clips with standard denoising loss

// Inference (serving path)
retain only student, text_encoder, and VAE
encode prompt once with text_encoder
for each video chunk:
    denoise chunk in N_student steps conditioned on retained KV history
    append clean t=0 context pass to KV history (unless trained for noisy-context reuse)
    decode chunk latents through VAE and stream output frames
```

NVIDIA's `rcm` repository (`ed3cb14`) provides PyTorch/CUDA training code with FSDP2 and FlashAttention support plus asset preparation scripts for Wan2.1 T2V 1.3B and 14B backbones, Wan VAE, and umT5 text encoders. Because the repository documents training configurations without hosting a complete catalog of pre-distilled student weights for every causal variant, deploying Causal-rCM requires either obtaining a matching distilled student checkpoint or running the distillation pipeline, loading the base Wan2.1 teacher weights into a 4-step schedule directly will fail to produce coherent media. For image pipelines, the LCM repository distributes ready-to-run distilled checkpoints and LCM-LoRA adapters.

## Results and Boundaries

- Measured outcome: Distilling a 50-step CFG teacher (100 DiT evaluations) into a guidance-distilled 4-step causal student cuts denoising backbone evaluations per chunk down to 4 denoising forwards plus 1 clean-context refresh pass (5 DiT forwards total, or 4 when trained with noisy-context reuse). Causal-rCM's 2-step and 1-step schedules retain 4 steps on the initial anchor chunk to establish visual scene fidelity before dropping to 2 or 1 denoising steps on subsequent continuation chunks.
- Trade-offs and boundaries: Once `N_student * T_DiT` shrinks by an order of magnitude, previously minor fixed costs (text encoding, clean-context KV passes, spatiotemporal VAE decoding, and frame packaging) often dominate wall-clock latency, so cutting denoising steps from 4 to 2 rarely halves end-to-end delivery time. Distribution-matching objectives optimize perceptual realism at the risk of narrowing output mode diversity or dropping subtle prompt constraints, and very long causal video rollouts can still accumulate subject drift or repetitive motion. Finally, distilled operating points are sensitive to numerical precision and embedded guidance scale; for example, the released `LCM_Dreamshaper_v7` pipeline defaults to FP32 and notes potential visual degradation under naive FP16 casting unless verified on target prompts.

## References

- [NVIDIA rCM repository at `ed3cb14`](https://github.com/NVlabs/rcm/tree/ed3cb14dd936f92cdc9f9381af7369991509b41f): consistency/DMD training codebase, FSDP2/FlashAttention setup, and Wan2.1 1.3B/14B asset instructions.
- [Causal-rCM guide at `ed3cb14`](https://github.com/NVlabs/rcm/blob/ed3cb14dd936f92cdc9f9381af7369991509b41f/Causal_rCM.md): three-stage causal adaptation recipe, clean vs. noisy context pass accounting, and chunked step schedules.
- [Latent Consistency Models (LCM) repository](https://github.com/luosiallen/latent-consistency-model): consistency distillation training scripts and released LCM / LCM-LoRA checkpoint families.

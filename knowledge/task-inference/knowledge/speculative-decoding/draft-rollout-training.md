<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Improve Draft Rollouts Through Self-Conditioned Training

Autoregressive feature-conditioned draft heads trained strictly on ground-truth target hidden states suffer severe exposure mismatch at serving time as soon as they roll out past step one onto their own predicted hidden states. Self-conditioned multi-step rollout training (`EAGLE-3`) aligns draft hidden-state feedback against on-policy target continuations (and pairs with exact chat-template and `BOS` token parity) to sustain acceptance depth in production. This training and deployment discipline is backed by published EAGLE-3 evaluations, SpecForge training recipe analysis, and merged vLLM and SGLang serving fixes.

## Motivation

Feature-conditioned speculative drafters (such as `EAGLE` or single-layer Multi-Token Prediction heads) achieve fast, accurate first-token guesses by conditioning a tiny one-layer Transformer directly on the target model's rich internal hidden representations rather than raw tokens alone. During live multi-step drafting of `K = 4..6` tokens, however, the target model has not run on the unverified future positions yet: step `1` consumes a genuine verified target feature vector, while steps `2` through `K` must feed the draft head's own approximate output hidden vectors back into itself.

If offline training only ever feeds clean, ground-truth target hidden features at every sequence position (standard teacher forcing), the draft head never learns to recover from its own noisy hidden-state approximations. In production serving, first-slot acceptance (`a[1]`) looks strong while acceptance at slots `2`, `3`, and `4` collapses, and scaling up the draft head's parameter count slows down every serial draft step without curing the train-versus-serve input distribution mismatch.

## Principles and Analysis

With conditional acceptance probability `a[j]` at draft offset `j`, expected accepted draft length across a `K`-step chain equals `sum_{j=1..K} (product_{i=1..j} a[i])`. Because conditional probabilities multiply along the prefix, a drop in step-2 and step-3 accuracy (`a[2]`, `a[3]`) cuts total accepted tokens sharply even when `a[1] = 0.85`.

`EAGLE-3` eliminates exposure drift through two structural changes relative to earlier `EAGLE-1`/`EAGLE-2` designs:

- Multi-layer target feature fusion without feature-regression loss: instead of conditioning only on the target's final pre-LM-head hidden layer and constraining draft outputs with an auxiliary `L1` feature-regression penalty, `EAGLE-3` fuses low-, middle-, and high-depth target hidden states at verified anchor positions and drops the restrictive feature-regression target entirely.
- Training-time self-conditioned unrolling (`train-time test`): during training, the draft layer unrolls across multiple steps on its own emitted hidden states and optimizes token cross-entropy (or KL distillation) against target distributions directly on those self-generated hidden trajectories, teaching the head to remain calibrated several steps removed from the last real target feature.

## Method

Deploying multi-step speculative drafting cleanly requires distinguishing three structurally different proposal families while preserving identical draft-verify-commit isolation across all of them (rejected draft tokens and unverified draft KV entries are always rolled back and never persist into future context):

- Standalone token-level draft model: a separate small LLM (`0.5B`–`1B`) maintaining its own independent KV cache without reading target hidden states.
- `EAGLE-3` auxiliary drafter: a separately trained lightweight feature-conditioned module that fuses multi-layer target hidden states and reuses the target's frozen token embeddings and LM head.
- Native Multi-Token Prediction (`MTP`): auxiliary prediction modules trained jointly with the base checkpoint (such as DeepSeek-V3 MTP) and typically loaded directly from the target weights without an external draft repo (though certain assistant wrappers still package separate weights). Note that unrolling a single `1`-step MTP module autoregressively across `K` steps is not equivalent to `K` dedicated offset heads unless that module was trained with multi-step feedback.

End-to-end `EAGLE-3` training and serving follow five aligned steps:

1. Generate on-policy target model responses over representative prompts and capture the designated low-, middle-, and high-level target hidden layers using the exact production tokenizer, chat template, special `BOS` handling, position IDs, and assistant loss masks.
2. Project and fuse captured multi-layer target features with token embeddings at clean verified anchor positions.
3. Unroll the draft module autoregressively across multiple future steps feeding back its own hidden outputs, optimizing token prediction loss against the target model's output distributions across all rollout steps.
4. Export the trained draft weights with target-compatible architecture metadata and vocabulary/embedding bindings.
5. At serving time, unroll a draft chain or [confidence-budgeted tree](tree-confidence-budget.md), verify causally with the target model, and rebuild draft KV/feature state strictly from committed tokens and verified target features.

In the pinned SpecForge toolkit (`docs/sections/basic_usage/training.md` and `README.md` at commit `fdcc2eddf1b56b5b24a5a15d3abcb366adfeb5aa`), `specforge train --config ...` supports both offline `EAGLE3` training from pre-recorded feature shards and online training coupled to a separate SGLang target feature-capture server (keeping full-model inference decoupled from trainer GPU memory). Both vLLM and SGLang load matching `EAGLE3` or native `MTP` checkpoints directly, whereas deploying `EAGLE-3` onto a newly fine-tuned or quantized target without matching weights requires running this capture-and-train loop.

## Results and Boundaries

- Rollout stability vs offline pipeline cost: self-conditioned training raises multi-step survival `a[2..K]` at zero extra serving-time operator overhead compared with standard `EAGLE` inference, at the offline cost of on-policy response generation, multi-layer feature capture, and multi-step unrolled training. Offline feature dumps save repeated target compute across training sweeps but freeze the data distribution; fine-tuning the target model, changing target quantization formats, or switching execution backends can shift internal hidden-state geometry and degrade a frozen `EAGLE-3` checkpoint.
- Formatting and preamble sensitivity: acceptance depth in production is acutely sensitive to prompt preamble alignment independent of offline training loss. Double-applying a chat template or mismatching leading `BOS` tokens between feature capture, benchmark clients, and live serving shifts positional feature alignment and depresses acceptance, as illustrated by merged vLLM `PR #25916` (`2025-10-02`, commit `1cab2f9cad22807150c93b4b5635ff884884ca5a`), which added `--skip-chat-template` specifically so pre-templated benchmark datasets match serving tokenization cleanly.

## References

- [EAGLE-3 paper](https://arxiv.org/html/2503.01840): multi-layer target feature fusion, removal of feature-regression loss, and training-time multi-step self-conditioning.
- [Pinned SpecForge training guide](https://github.com/sgl-project/SpecForge/blob/fdcc2eddf1b56b5b24a5a15d3abcb366adfeb5aa/docs/sections/basic_usage/training.md) and [SpecForge README](https://github.com/sgl-project/SpecForge/blob/fdcc2eddf1b56b5b24a5a15d3abcb366adfeb5aa/README.md): offline vs SGLang-backed online `EAGLE3` training recipes and rollout diagnostics.
- [Pinned vLLM EAGLE guide](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/docs/features/speculative_decoding/eagle.md), [vLLM MTP guide](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/docs/features/speculative_decoding/mtp.md), and [SGLang speculative decoding guide](https://github.com/sgl-project/sglang/blob/e9400c5a8f3a0d0312a37aecef694f5edfd69341/docs/docs/advanced_features/speculative_decoding.mdx).
- [vLLM PR #25916](https://github.com/vllm-project/vllm/pull/25916): merged 2025-10-02 at commit `1cab2f9cad22807150c93b4b5635ff884884ca5a`, adding `--skip-chat-template` to prevent double-templated benchmark preamble mismatches.

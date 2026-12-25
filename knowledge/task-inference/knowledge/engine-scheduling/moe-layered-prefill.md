<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce MoE Weight Traffic Through Layered Prefill

Standard token-chunked prefill slices long prompts into small token windows that run through every transformer layer on each step, forcing sparse mixture-of-experts models to reload nearly their entire expert weight footprint from memory on every single chunk. Advancing larger prompt batches through a contiguous subset of layers per iteration amortizes expert weight reads across many more tokens while still bounding per-step generation stalls. This finding is backed by published H100 hardware memory-traffic measurements and upstream vLLM and Nano-vLLM source analysis.

## Motivation

When an online engine serves both long prompts and active streaming generations on the same GPUs, it cannot run an entire 16K-token prefill in one monolithic pass without freezing ongoing token generation for hundreds of milliseconds. Standard chunked prefill solves that latency spike by slicing the 16K prompt into small chunks (say 512 tokens at a time) and running one 512-token chunk alongside active decode tokens across all `L` layers of the model on each step.

On a sparse mixture-of-experts (MoE) model (for instance `Qwen3-30B-A3B`, which holds `30B` total parameters across dozens of experts per layer while activating only `3B` parameters per token) small token chunks hit a severe high-bandwidth memory (HBM) bandwidth wall. Even a 512-token chunk is statistically diverse enough for top-k routing to touch nearly every expert in every layer, yet each expert receives only a handful of tokens. Running 32 separate 512-token chunks through all `L` layers forces the GPU to stream almost the entire multi-tens-of-gigabytes MoE weight footprint from HBM 32 times over, turning compute-friendly prefill into a memory-bandwidth bottleneck.

## Principles and Analysis

Instead of slicing a prompt purely horizontally along the token axis (`small token chunk x all layers`), layered prefill slices prefill execution vertically along the model depth axis (`large token batch x contiguous layer group`). When a full prompt (or a much larger macro-chunk) executes across layers `1 .. g` in step one and pauses its intermediate activations before executing layers `g + 1 .. 2g` in step two, every visited MoE layer sees the full token population at once. Each expert weight matrix in that layer group is loaded from HBM once for the entire prompt batch rather than reloaded on every tiny token chunk, without dropping any required token-layer arithmetic. Active decode sequences continue traversing all `L` layers on every iteration so they emit one output token per step as usual.

The magnitude of HBM savings depends directly on expert activation overlap across chunks and hardware matrix-tile reuse:

- Sparse MoE models with many experts and tight inter-token latency budgets (which otherwise force small token chunks) see large reductions in total expert-weight bytes read.
- Dense models gain no expert-sparsity amortization from vertical slicing because dense weights are already reused across a moderate token chunk, the authors explicitly report throughput regressions on dense `Qwen3-8B` due to intermediate activation staging overhead.
- Relaxed decode stall budgets allow large conventional token chunks that already saturate expert weight reuse, narrowing the gap, while pure decode traffic has no prefill weight reloads to eliminate.

## Method

### Design

Partition the `L`-layer transformer into `G` contiguous layer windows. On each hybrid engine step, active decode requests execute layers `1 .. L` end to end, whereas admitted prefill work executes only its current scheduled layer window `[l_start, l_end]` and stashes its boundary activations for the next step. For a minimal `4`-layer, `8`-token illustration: standard `4`-token chunking runs `4` tokens across layers `1–4` in step 1 and `4` tokens across layers `1–4` in step 2 (visiting every layer's experts twice with `4` tokens), whereas `2`-layer grouping runs all `8` tokens across layers `1–2` in step 1 and resumes all `8` tokens across layers `3–4` in step 2 (visiting each layer's experts once with `8` tokens).

A prefill request emits its first sampled token only after completing the final layer group `G`. Choosing wider layer groups cuts inter-step activation-stash transitions but lengthens each hybrid iteration; for extreme context lengths, hybrid `macro-token-chunk x layer-group` bounding caps retained hidden-state memory without shrinking per-expert batch sizes back into the memory-bound regime.

### Implementation

Integrating layered prefill into a continuous-batching engine requires five runtime extensions:

1. Decouple scheduler progress state into `(token_offset, current_layer_group)` per request, recognizing that finishing an intermediate layer group produces neither logits nor a sampled output token.
2. Execute full layers `1 .. L` for active decode tokens while joining in-flight prefill tokens strictly inside their active `[l_start, l_end]` layer window during the shared forward pass.
3. Persist boundary hidden states, residual tensors, rotary position IDs, and paged key-value (KV) block mappings at `l_end`; completed layers `[1, l_end]` retain their populated KV cache blocks while downstream layers `(l_end, L]` remain unpopulated until later steps.
4. Reload the stashed boundary activations at `l_end + 1` on the next scheduled tick, marking prefill complete and running the vocabulary LM head and sampler only after layer `L` finishes.
5. Register stashed inter-step activation buffers with the engine's request-cancellation, KV-preemption, batch-regrouping, and CUDA-graph buffer managers so aborted or preempted half-prefilled requests leak zero HBM.

Note the upstream ecosystem boundary: the authors' public prototype implements layered prefill on `Nano-vLLM`. Mainline vLLM V1 at commit `6849ca69` (`vllm/v1/core/sched/output.py` and `vllm/model_executor/models/qwen3_moe.py`) tracks token-chunk counts without per-request layer-group resumption state, and standard multi-GPU pipeline parallelism partitions layers across separate GPUs rather than time-slicing layer windows alongside full-model decode on the same GPU group.

## Results and Boundaries

- Measured outcomes: On two NVIDIA H100 80GB GPUs connected over NVLink running 2-way tensor parallelism (`TP=2`), the Layered Prefill evaluation on `Qwen3-30B-A3B` measures cumulative HBM expert-weight read traffic dropping from `28.5 TB` to `25.1 TB` on ShareGPT (`12%` traffic reduction) and from `35.6 TB` to `21.7 TB` on long-context arXiv workloads (`39%` traffic reduction) compared against conventional token-chunked prefill under mixed serving. Note carefully that `12%` and `39%` quantify HBM expert-weight byte-traffic reductions rather than direct end-to-end throughput or latency percentages.
- Trade-offs and boundaries: Stashing `[batch_tokens, hidden_size]` activations (plus residual streams) across iterations consumes extra HBM workspace proportional to the buffered prefill token batch and introduces cross-step state management and partial-layer graph-dispatch complexity. Avoid layered prefill on dense models (where `Qwen3-8B` regressed) or when relaxed generation latency targets already permit large multi-thousand-token conventional chunks.

## References

- [From Tokens to Layers: Redefining Stall-Free Scheduling for MoE Serving with Layered Prefill (arXiv:2510.08055v2)](https://arxiv.org/html/2510.08055v2): vertical layer-group scheduling formulation, H100 `Qwen3-30B-A3B` HBM traffic measurements, and dense `Qwen3-8B` ablation boundaries.
- [Layered Prefill prototype repository, commit 053f80e5](https://github.com/scale-snu/layered-prefill/tree/053f80e5201a7c0ab56e468e3d578907a2ca9cc3): `Nano-vLLM` implementation, FlashAttention patch, and HBM hardware counter reproduction scripts.
- [vLLM V1 scheduler output schema (`vllm/v1/core/sched/output.py`), commit 6849ca69](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/v1/core/sched/output.py): mainline token-only chunk metadata contract.
- [vLLM Qwen3 MoE model runner (`vllm/model_executor/models/qwen3_moe.py`), commit 6849ca69](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/model_executor/models/qwen3_moe.py): full-layer forward loop without per-request layer-window resumption.

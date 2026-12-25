<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Prune Draft Output Vocabularies In-Place While Keeping Target Verification Heads Decoupled from Top-K

In multi-step speculative decoding on large-vocabulary models, projecting hidden states to 150,000-250,000 vocabulary tokens dominates both drafting latency and verification weight traffic. Controlled cold-L2 CUDA Graph microbenchmarks and full dual-concurrency serving evaluations verify that pruning the draft output head in place to a frequent token prefix cuts draft memory reads by 60%-74% with zero target bias, whereas fusing the full-vocabulary target verification head with Top-K filtering regresses throughput by starving GPU occupancy. On sharp coding distributions, empirical falsification also shows that greedy or low-temperature single-layer drafting outperforms unit-temperature stochastic drafting.

## Motivation

Modern language models frequently use large Byte-Pair Encoding (BPE) vocabularies (`V = 150,000..250,000`) to cover multilingual text, code identifiers, and formatting symbols. For a hidden width `H = 2048..4096` in BF16 (`2` bytes per weight), the final output projection matrix (`lm_head`) occupies `0.6-2.0 GiB` of GPU high-bandwidth memory (HBM). During low-batch speculative decoding (`B = 1..2`), an engine that drafts `K = 3` candidate tokens sequentially reads the draft `lm_head` three separate times per cycle (`1.8-6.0 GiB` of weight reads) before the target model reads its own full `lm_head` once to verify all `K + 1` positions together.

Two intuitive optimization ideas look equally appealing on paper yet behave oppositely on real hardware. First, restricting the draft head to a smaller frequent vocabulary sounds risky if rare code identifiers or special control tokens appear mid-stream and collapse draft acceptance. Second, fusing the target verification `lm_head` matrix multiply directly with per-row `Top-K` filtering (`K = 20..50`) into a single GPU kernel looks like an obvious win to avoid writing and reading `[M, V]` full-vocabulary FP32 logits. In practice, modern GPU L2 cache sizes and streaming multiprocessor (SM) register limits invert that second intuition completely, while a zero-copy prefix view with an in-graph device fallback makes draft vocabulary pruning lossless.

## Principles and Analysis

1. Draft vocabulary pruning obeys lossless target verification and BPE frequency concentration:
   - Speculative verification always checks candidate tokens against the unmodified full-vocabulary target distribution `p(x)`. Approximating the draft proposal `q(x)` can never bias output quality; it only affects acceptance rate and draft step latency.
   - Standard BPE tokenizers assign token IDs in merge-creation order, concentrating over `98%-99.5%` of common English, code, and punctuation frequencies inside the lowest `V_draft = 65,536..98,304` prefix rows while placing chat/tool control tokens (`<|im_end|>`, `<|tool_call|>`) in a small contiguous tail slice at the top of the table. Slicing the existing `[V, H]` row-major draft weight tensor to `[0 : V_draft]` requires zero extra VRAM copy (`stride(0) == H`) and reduces HBM weight traffic per `K`-step draft cycle by `(V - V_draft) / V` (`60%-74%` on a `248K` vocabulary).
2. Why fusing full-vocabulary target verification `lm_head` with `Top-K` fails in practice:
   - At verification token counts `M = B * (K + 1) = 4..28` and `V = 248,320`, the intermediate FP32 logit tensor `[M, V]` occupies `4 * M * V` bytes (`3.8 MiB` at `M = 4` up to `26.5 MiB` at `M = 28`). On modern server GPUs with `40-96 MiB` of L2 cache, that entire logit buffer stays resident in L2 (`3-4 TB/s` bandwidth), so a separate Stage-1 `Top-K` kernel reads it back in only `150-300 us`.
   - Meanwhile, the target `lm_head` matrix multiply must stream `~1.02 GiB` of BF16 weights from HBM (`~650-750 us` at peak bandwidth), which requires high thread-block occupancy and deep asynchronous `cp.async` / TMA memory pipelines across all SMs. Fusing per-row `Top-K` heaps (`34-78 KiB` of shared memory plus sorting registers) into the GEMM thread block halves active blocks per SM, throttling HBM weight-read bandwidth and adding `100-800 us` of memory stall, far exceeding the `150-300 us` L2 read it saved.
3. Entropy mismatch in shallow single-layer drafting:
   - Under stochastic target sampling (`temperature = 1.0`, `top_k = 20`) on structured code or tool-use workloads, the deep target model produces a sharp, confident distribution (`p_top1` high), whereas a shallow 1-layer Multi-Token Prediction (MTP) draft head has higher uncertainty (`q_top1 < p_top1`). Sampling draft tokens stochastically at `T_draft = 1.0` draws noisy low-probability tail tokens that fail residual rejection checks (`min(1, p(x) / q(x))`), whereas greedy (`argmax`) or low-temperature (`T_draft <= 0.75`) point-mass proposals align with the target's sharp mode and achieve higher accepted prefix lengths at lower kernel cost.
4. Last-token pruning during single-layer MTP draft prefill:
   - Unlike multi-layer autoregressive models whose deeper layers attend to earlier layer KV states at every prompt token, a 1-layer native MTP module running draft prefill (`draft_extend`) only uses the final token's hidden output to propose the next speculative token, while populating KV entries for the prompt window. Skipping MoE FFN and non-final query attention projections on the preceding `L - 1` tokens removes `(L - 1) / L` of draft-extend FFN compute without altering subsequent draft decode steps.

## Method

Design the draft and target output paths separately according to their distinct memory footprints and accuracy roles:

1. Zero-copy BPE prefix draft head with single-graph device fallback:
   - Inspect token-ID frequency coverage on representative prompt traces and locate the contiguous special/control token tail `[V_special_start, V_special_end)` in `tokenizer_config.json`.
   - Pass the row-major weight pointer directly with active row count `V_draft` (for example `98,304`, aligned to tile multiples of `256`) plus the compact special-token tail (`32-128` rows) to a fused `draft_lm_head + argmax/p_max` kernel.
   - Maintain a device-resident fallback flag (for example triggered only if the previous token fell outside `V_draft` and special tokens, or disabled when empirical coverage exceeds `99.5%`) that switches the row bound between `V_draft` and `V` on device without `.item()` host syncs or duplicate CUDA Graph captures.
2. Decoupled target verification GEMM + L2-resident sparse `Top-K` sampler:
   - Run the full-vocabulary target verification `lm_head` using a bandwidth-saturated BF16 GEMM (or streaming direct-FP32 small-`M` kernel) with zero `Top-K` shared-memory coupling.
   - Follow immediately on the same stream with a single-pass L2-resident `Top-K` + temperature/top-p verification kernel that reads only the `[M, V]` logits from L2 and performs speculative token acceptance without materializing a full `[M, V]` softmax probability tensor in HBM.
3. Single-layer MTP draft-prefill last-token pruning:
   - When the draft module has `num_hidden_layers == 1`, populate projected K/V cache slots across the prefill chunk so future draft decode attention sees full context, but slice query attention and MoE/FFN execution down to the final token index of each sequence in the batch.

## Results and Boundaries

In 96 MiB cold-L2 CUDA Graph microbenchmarks and 300-second dual-concurrency (`C=1` and `C=16`, 256K context) serving evaluations on a `248,320`-vocabulary hybrid MoE model (`H = 2048`, BF16 on A100-80GB):

- Zero-copy BPE prefix draft pruning (`V_draft = 98,304` + `33` special tail tokens) cut 3-step draft output-head HBM reads from `3.05 GiB` to `1.21 GiB`, saving `1.05-1.36 ms` per speculative superstep across `M = 1..7` (`1,260-1,506 GB/s` sustained bandwidth) with zero drop in mean accepted length (`2.84-3.25` tokens) and zero extra static VRAM. Combined with single-layer draft-prefill last-token pruning (`4096`-token draft-extend accelerated `29.9x`, from `64.6 ms` to `2.16 ms`), `C=16` P95 interactivity improved by `+50.1%`.
- Fusing full-vocabulary target verification `lm_head` with per-row `Top-K` (`K = 20`) degraded latency at every batch size (`0.91x` at `B = 1`, `0.79x` at `B = 2`, and `0.53x-0.58x` at `B = 5..7`) due to SM occupancy loss on the `1.02 GiB` weight read.
- Replacing greedy 1-layer MTP drafting with `T = 1.0` stochastic drafting + exact residual rejection sampling on coding traces (`100K` Monte-Carlo total variation `< 0.0037`) reduced per-token acceptance rate from `0.662` to `0.593` (`accept_len` `2.99 -> 2.78`) while adding `215-424 us` per superstep.

Boundaries: on multilingual or rare-identifier workloads where tokens above `V_draft` occur frequently (`> 5%`), calibrate `V_draft` upward or pack a compact dense frequency remap table (`V_hot` index gather) only after verifying that out-of-vocabulary misses (`> 10%` OOV) do not cap long-chain acceptance below the weight-read savings. If `M * V * 4` exceeds the GPU's physical L2 capacity (for example `M >= 64` on a `40 MiB` L2 chip), logit traffic spills back to HBM and tile-level producer-consumer epilogues should be re-benchmarked with cold L2.

## References

- [FR-Spec: Accelerating Large-Vocabulary Language Models via Frequency-Ranked Speculative Sampling](https://arxiv.org/abs/2502.14856)
- [Leviathan et al., Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
- SGLang EAGLE/MTP draft and verification runners (`python/sglang/srt/speculative/eagle_utils.py`, `eagle_worker.py`) and vLLM rejection sampler (`vllm/v1/sample/rejection_sampler.py`).

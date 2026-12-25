<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Match Low-Bit Formats to Executable Kernel Layouts

A nominal `"4-bit"` or `"8-bit"` checkpoint label does not determine whether inference accelerates Tensor Core compute or merely shrinks weight-read traffic: packed nibble layout, block-scale data type, group size, and activation precision must match native GPU matrix multiply-accumulate (`MMA`) instructions. Co-selecting checkpoint quantization formats with executable vLLM and SGLang kernel backends prevents silent full-matrix dequantization fallbacks and clarifies small-batch versus large-batch performance crossovers. These format-to-kernel mappings are established through vLLM ModelOpt and `MXFP4` loader source analysis alongside SGLang backend dispatch documentation.

## Motivation

Teams deploying large language models frequently assume that switching from an `FP8` checkpoint to an `"FP4"` (`NVFP4` or `MXFP4`) checkpoint automatically doubles compute throughput and halves latency on any modern GPU. In practice, a 4-bit checkpoint label only describes how weights sit on disk, not how the GPU executes `Y = X * W^T` on every forward pass.

Depending on the GPU generation and kernel backend, a 4-bit checkpoint can follow three vastly different execution paths: native `W4A4` hardware Tensor Core instructions (quantizing activations dynamically to 4 bits and running 4-bit MMA on NVIDIA Blackwell or AMD `CDNA4`), fused weight-only `W4A16` kernels such as `Marlin` (streaming 4-bit weights from high-bandwidth memory `HBM`, unpacking them to 16-bit inside registers, and multiplying against `BF16`/`FP16` activations), or a naive fallback that dequantizes the entire `[N, K]` weight matrix back to `BF16` in HBM before calling a standard `16`-bit GEMM, wiping out every bandwidth and latency benefit. Even across native 4-bit formats, `NVFP4` and `MXFP4` use incompatible scale types, block lengths, and partial-model coverage rules.

## Principles and Analysis

For a linear layer `Y = X * W^T` with activation batch `X[M, K]` and weights `W[N, K]`, block-scaled formats reconstruct each weight as `w ~= s_block * q`:

- Microscaling `MXFP4`: pairs `4`-bit `E2M1` payloads with one `8`-bit power-of-two `E8M0` scale per `32` elements, requiring `4 + 8 / 32 = 4.25` ideal bits per weight before row/tile alignment padding.
- NVIDIA `NVFP4`: pairs `4`-bit `E2M1` payloads with one `8`-bit `FP8` (`E4M3`) scale per `16` elements plus a per-tensor outer `FP32` scale, requiring `4 + 8 / 16 = 4.50` ideal bits per weight (excluding outer per-tensor metadata and padding).

Which execution mode wins depends directly on the active token count `M` (batch size times sequence length):

- Small-`M` bandwidth regime (low-concurrency decode): each `[N, K]` weight tile multiplies only a handful of token rows, so HBM weight-read bandwidth dominates runtime. Fused weight-only `W4A16` kernels (`Marlin`) capture nearly the full bandwidth reduction of `4.25`–`4.5` bits per weight without paying per-forward activation quantization kernel launches or 4-bit activation accuracy loss.
- Large-`M` compute regime (long prefill or large-batch decode): loaded weight tiles are reused across hundreds of tokens in SRAM/registers, shifting the bottleneck onto Tensor Core arithmetic (`TOPS`). Here `W4A16` falls back to 16-bit Tensor Core throughput plus in-register upcast instruction overhead, allowing native `FP8` (`W8A8`) or native `W4A4` (`NVFP4` / `MXFP4`) MMA instructions to overtake `W4A16` handily once `M` amortizes dynamic activation quantization.

## Method

Production inference engines separate one-time load-time layout transformation from per-forward execution so compressed weights are never unpacked into a full `[N, K]` HBM matrix during serving. At model load time, the engine inspects checkpoint quantization metadata, selects the highest-throughput kernel supported by the physical GPU, and permanently repacks, pads, and swizzles weights and block scales into that kernel's tile order. On each forward pass, `W4A4` and `W8A8` paths dynamically quantize activations `X` and produce matching activation block scales, whereas `W4A16` paths feed `BF16`/`FP16` `X` straight into the fused dequantize-and-MMA tile loop.

Concrete model loading and per-step execution follow four stages:

1. Parse checkpoint quantization config (format family, group size, scale dtype, and unquantized layer exclusions) and resolve compatible hardware kernels for the active device (`SM80`/`SM89`, `SM90` Hopper, `SM100` Blackwell, or AMD `CDNA4`).
2. Permute, pad, and bit-pack weight nibbles and block scales once during model initialization into the selected kernel's exact operand layout.
3. On each forward pass, run fused dynamic activation quantization and scale packing only when dispatching a low-bit activation (`W4A4` or `W8A8`) kernel.
4. Execute the tiled GEMM applying block/global scales inside the MMA or epilogue pipeline and emit `BF16`/`FP16` outputs directly without materializing full-precision weights in HBM.

Across vLLM and SGLang, format-to-kernel dispatch enforces important hardware and model nuances:

- vLLM's `ModelOpt` integration automatically dispatches native `NVFP4` (`W4A4`) Tensor Core kernels on NVIDIA Blackwell GPUs and transparently falls back to `Marlin` `W4A16` weight-only kernels on older GPUs (such as Hopper or Ampere) that lack native `FP4` MMA instructions.
- In vLLM's pinned `MXFP4` loader (`vllm/model_executor/layers/quantization/mxfp4.py` at commit `6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9`), backend-specific weight conversion, feature-dimension padding, and modular Mixture-of-Experts (`MoE`) dispatch handle heterogeneous checkpoints such as `GPT-OSS` `MXFP4`, where routed MoE experts use `MXFP4` while dense attention and linear projections remain unquantized (`BF16`), meaning an `"MXFP4"` model checkpoint does not run full-model `W4A4`.
- SGLang likewise combines automatic capability-based backend selection with explicit CLI kernel overrides across Blackwell `NVFP4`, AMD `CDNA4` `FP4`, and weight-only `Marlin`/Triton fallbacks.

## Results and Boundaries

- Storage and throughput trade-offs: the `4.25`-bit (`MXFP4`) and `4.50`-bit (`NVFP4`) densities describe ideal unpadded storage arithmetic rather than guaranteed serving speedups; real memory traffic and latency also pay for scale-tensor reads, tile-alignment padding, register upcasting (`W4A16`), or dynamic activation quantization kernels (`W4A4`).
- System capacity vs batch-1 latency: shrinking resident weight footprint frees gigabytes of HBM for paged KV caches, allowing continuous batching to schedule far more concurrent requests and raise total server throughput (`tokens/s`) even on hardware where weight-only dequantization overhead keeps isolated batch-size-1 latency gains modest.

## References

- [vLLM ModelOpt quantization formats and automatic backend selection](https://docs.vllm.ai/en/latest/features/quantization/modelopt/): native `NVFP4` vs `Marlin` `W4A16` fallback behavior.
- [vLLM MXFP4 implementation at commit `6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9`](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/model_executor/layers/quantization/mxfp4.py): weight conversion, padding, `GPT-OSS` dense-layer exclusions, and modular MoE dispatch.
- [SGLang quantization and kernel dispatch guide](https://docs.sglang.io/advanced_features/quantization.html): supported hardware formats and explicit backend overrides.

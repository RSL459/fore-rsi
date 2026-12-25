<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Balance Custom Kernel Control and Compiler-Visible Fusion

Inserting a hand-tuned CUDA or Triton kernel into a `torch.compile`-accelerated model can paradoxically slow down the surrounding transformer layer when an opaque C++ boundary triggers TorchDynamo graph breaks, forces contiguous layout copies, or blocks neighboring prologue and epilogue fusions. Registering complete custom-operator schemas (including `FakeTensor` shape/stride propagation, explicit mutation and alias declarations, CUDA Graph safety tags, and post-tracing pattern replacements) combines native kernel speed with unbroken end-to-end graph compilation. This entry is backed by compiler contract analysis from PyTorch v2.14 custom-operator guides and vLLM v0.31.0's piecewise compilation and fusion passes.

## Motivation

Inference engineers routinely replace hot hotspots (such as paged attention, quantized FP8/INT4 GEMMs, grouped MoE kernels, or fused rotary norms) with hand-written C++/CUDA or Triton kernels that beat generic compiler codegen in standalone microbenchmarks. Trouble starts as soon as that custom kernel is dropped directly into a full-model `torch.compile` pipeline via a raw `pybind11` function or ad-hoc Python wrapper.

Without a formal compiler contract, `torch.compile` hits three immediate hazards. First, an unregistered C++ binding causes a TorchDynamo graph break, splitting one cohesive compiled transformer block into fragmented Python-dispatched subgraphs and destroying surrounding kernel fusions. Second, even if wrapped naively to trace through, hiding an operation like `RMSNorm -> dtype_cast` inside an opaque black box can rob TorchInductor of an activation cast or view transformation that previously fused for free into the adjacent consumer projection, or force an unexpected `.contiguous()` full-tensor memory copy because output strides were misreported. Third, if the custom C++ kernel mutates an input buffer or KV cache tensor in place without declaring that mutation in its operator schema, Inductor may legally reorder operations or reuse buffer storage prematurely, causing silent numerical corruption. Integrating custom kernels cleanly requires co-designing the compiler boundary alongside the GPU arithmetic.

## Principles and Analysis

PyTorch's `torch.library` custom-operator contract bridges opaque native execution and symbolic graph compilation through three explicit declarations:

1. Type and mutability schema: declares exact input/output types alongside any in-place argument mutations or storage aliases (for example, `Tensor(a!) x -> ()` or view aliasing `Tensor(a) -> Tensor(a)`), defining which memory buffers downstream compiler passes are forbidden from reordering or clobbering.
2. Metadata-only `FakeTensor` implementation (`register_fake`): computes exact symbolic output shapes, memory strides, `dtype`, and target device without allocating GPU memory or launching kernels during symbolic tracing.
3. Capture-safety classification: tells the runtime partitioner whether the native kernel is safe to record inside a CUDA Graph or contains forbidden host-synchronizing operations (`cudaStreamSynchronize`, `.item()`, or dynamic host allocations).

Boundary placement directly governs cross-operator optimization visibility. Consider a three-step chain `RMSNorm -> FP8_Quantize -> Linear_Projection`: replacing `RMSNorm` alone with an opaque C++ call forces `RMSNorm` to materialize an intermediate BF16 tensor in global memory even if `TorchInductor` could otherwise have fused `RMSNorm + FP8_Quantize` into a single pass. Similarly, returning inaccurate stride metadata in `register_fake` causes downstream matrix or attention ops to compile for the wrong memory layout or fail stride assertions at runtime.

## Method

Inference engines balance compiler visibility against low-level kernel control by choosing among three integration tiers and validating operator contracts systematically.

### Design

Depending on whether generic codegen or hardware-specific scheduling wins on a target subgraph, engineers select one of three boundary designs:

- Pure PyTorch tensor expressions: leave lightweight elementwise arithmetic, scaling, and activations as standard `aten` ops so TorchInductor fuses them freely across adjacent producers and consumers.
- Direct registered opaque custom ops: wrap inherently specialized kernels that compilers cannot synthesize (such as paged-KV attention, collective communication, or hardware-quantized GEMMs) behind `torch.library` custom ops with accurate schemas, keeping KV cache lifetime owned explicitly by the engine. In vLLM v0.31.0's piecewise compilation architecture, variable-metadata paged attention sits cleanly at registered custom-op split boundaries between compiled graph pieces.
- Post-tracing compiler pattern replacement: trace the model initially as pure decomposed PyTorch ops (preserving full compiler normalization and dead-code/view cleanup), and then substitute a hand-tuned fused native kernel via an FX pattern-matching pass only where exact dtype, head width, and stride preconditions match.

### Implementation

Registering a native kernel and wiring it into a pattern-matched, CUDA-Graph-compatible `torch.compile` pipeline follows six steps:

```text
1. Define torch.library schema declaring every mutated tensor (a!) and view alias
2. Bind CUDA/Triton dispatch implementation and metadata-only register_fake function
3. Validate schema, fake metadata, and autograd/functionalization contracts via torch.library.opcheck
4. Trace model symbolically using decomposed tensor ops where pattern matching applies
5. Match supported FX subgraphs; wrap mutating native ops via auto_functionalized to preserve functional SSA graph semantics
6. Tag any host-synchronizing custom op with torch._C.Tag.cudagraph_unsafe so piecewise/tree capture partitions around it
```

vLLM v0.31.0's `qk_norm_rope_fusion.py` pass illustrates this exact pattern: it traces packed-QKV splitting, per-head RMSNorm, and RoPE symbolically first, matches supported configurations, invokes the in-place native C++/CUDA kernel through `auto_functionalized` so TorchInductor continues working over immutable graph values, and re-exposes the updated `Q`, `K`, and `V` slice views without extra memory copies.

Note that PyTorch assumes registered custom operators are CUDA-Graph-safe by default; any custom op that synchronizes host and device or calls dynamic CUDA allocators unsupported during capture must carry `torch._C.Tag.cudagraph_unsafe` so CUDA Graph Trees or vLLM piecewise compilation automatically splits that op outside captured regions rather than crashing or corrupting replay. Always run `torch.library.opcheck` alongside numerical reference comparisons (`torch.testing.assert_close`); `opcheck` verifies schema mutation honesty and `FakeTensor` stride parity, whereas output comparisons verify kernel arithmetic.

## Results and Boundaries

- Measured outcome: Registering accurate schemas, `FakeTensor` stride propagation, and `auto_functionalized` wrappers in vLLM v0.31.0 and PyTorch v2.14 eliminates unintended TorchDynamo graph breaks across transformer blocks while allowing piecewise compilation and CUDA Graph Trees to automatically isolate `cudagraph_unsafe` operations without losing graph capture on surrounding dense layers.
- Trade-offs and boundaries: Fewer Python-level operator calls do not automatically imply faster GPU execution, an opaque custom operator blocks TorchInductor from fusing epilogue casts, scales, or biases across its boundary, and any hidden `.contiguous()` staging buffer or extra piecewise graph split introduced by an incompatible custom op can erase the standalone kernel's microbenchmark win. Always benchmark the complete compiled producer-to-consumer layer (and verify generated Inductor code / CUDA Graph partition counts) rather than evaluating the custom kernel in eager isolation.

## References

- [PyTorch Custom C++ and CUDA Operators tutorial](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html): `torch.library` schema syntax, `register_fake` metadata rules, mutation/alias annotations, `auto_functionalized`, and `torch.library.opcheck` verification.
- [vLLM v0.31.0 `torch.compile` design documentation](https://docs.vllm.ai/en/v0.31.0/design/torch_compile/): custom attention op boundaries and piecewise subgraph compilation.
- [vLLM `qk_norm_rope_fusion.py` at `db9527a`](https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/compilation/passes/fusion/qk_norm_rope_fusion.py): production FX pattern matching and `auto_functionalized` replacement over mutating packed-QKV kernels.
- [PyTorch v2.14 CUDA Graph Trees guide](https://github.com/pytorch/pytorch/blob/v2.14.0/docs/source/user_guide/torch_compiler/torch.compiler_cudagraph_trees.md): `torch._C.Tag.cudagraph_unsafe` tagging and automatic graph partitioning around unsafe custom ops.

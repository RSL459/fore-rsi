<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Balance Compilation Cost with Targeted Shape Specialization

Compiling dedicated static GPU kernels for every observed batch token count triggers multi-minute just-in-time (JIT) stalls and bloats host and device caches, whereas purely symbolic dynamic-shape code forfeits constant-stride and tile-unrolling optimizations on hot decode sizes. Pairing a general symbolic-shape compilation path for arbitrary token counts with targeted static specialization on frequent batch sizes balances server startup time against steady-state throughput. This entry is backed by compiler design analysis from PyTorch v2.14 (`torch.compile`) and vLLM v0.31.0 compilation documentation.

## Motivation

In continuous-batching LLM serving, the total number of flattened active tokens `N` entering the model forward pass changes on almost every iteration: one step runs a 1,937-token prefill chunk alongside 11 decode tokens (`N = 1948`), the next step runs 12 pure decode tokens (`N = 12`), and a burst moments later runs `N = 64` or `N = 513`.

When wrapping a transformer in a graph compiler such as `torch.compile` (TorchDynamo + TorchInductor), naive configuration hits a wall at either extreme. Under purely static compilation, every new token count `N` invalidates shape guards and triggers a fresh graph trace, Inductor autotuning sweep, and C++/Triton binary compile, stalling request traffic for tens of seconds on live misses or stretching cold-worker startup across several minutes if hundreds of sizes are pre-warmed, so short-lived autoscaled replicas spend much of their lifetime compiling rather than serving. Conversely, compiling a single purely symbolic graph (`dynamic=True`) across all `N` eliminates recompilations, but forces generated Triton kernels and GEMM dispatchers to use runtime variable bounds instead of constant-folded loop unrolling and shape-tuned tile configs on the small decode batch sizes (`N = 1, 2, 4, 8, ...`) where the server spends most of its wall-clock steps. Combining one symbolic fallback artifact with explicit static specialization on high-frequency sizes captures both fast startup and hot-path speed.

## Principles and Analysis

Symbolic shape compilation replaces concrete integer dimensions with algebraic symbols (`s0`) bound by range and divisibility guards (such as `s0 >= 2`), allowing one compiled artifact to execute arbitrary batch token counts without re-tracing. However, Python control flow or low-level kernel interfaces can still introduce implicit shape specialization:

- Legitimate algorithmic branches: `if num_tokens == 1:` vs. `num_tokens > 1` genuinely selects different matrix-vector vs. matrix-matrix algorithms and benefits from distinct compiled graphs.
- Accidental concretization: passing a symbolic dimension into `int(x.shape[0])`, Python dictionary keys, or an unguarded Triton `tl.constexpr` parameter silently bakes the exact integer value into trace guards, splintering a supposedly dynamic graph back into unexpected static recompiles.

Crucially, compiler specialization (`torch.compile`) and CUDA Graph capture/replay are distinct runtime layers with independent shape granularity:

- One symbolic Inductor artifact can execute token counts `17`, `29`, and `64` without recompiling a single kernel.
- Replaying a captured CUDA Graph still records fixed concrete launch grids and memory addresses per captured bucket size (padding `29` up to bucket `32`), so eliminating compiler recompilations does not by itself reduce CUDA Graph capture memory or bucket padding.

From an amortization standpoint, if compiling a specialized static variant for a specific token count costs `C` seconds of extra startup or JIT time and shaves `Δt > 0` seconds per forward step compared to the general symbolic artifact, that specialization breaks even only after at least `ceil(C / Δt)` forward steps hit that exact shape bucket during the worker's lifetime.

## Method

The compilation layer keeps model-structural dimensions static, marks variable token dimensions symbolic upfront, and compiles explicit static variants solely for high-frequency serving sizes.

### Design

Fixed architectural constants (hidden size, intermediate FFN width, attention head count, head dimension, and tensor-parallel shard width) remain compile-time constants so inner reduction loops and vector loads always constant-fold cleanly. The varying flattened token dimension (and sequence batch count) is marked symbolic so one general compiled graph covers arbitrary prefill and mixed chunked-prefill shapes without live JIT stalls. On top of that general symbolic artifact, the engine compiles a small explicit list of static token sizes targeting hot decode buckets where constant-shape kernel tuning yields measurable step-time reductions. CUDA Graph capture sizes are configured independently according to launch-overhead vs. HBM workspace trade-offs (detailed in [launch graph buckets](launch-graph-buckets.md)).

In upstream vLLM v0.31.0, model compilation is governed by `CompilationConfig`: the flattened token axis traces symbolically by default while `compile_sizes` explicitly lists concrete token counts that receive dedicated static Inductor compilations.

### Implementation

In PyTorch v2.14, TorchDynamo compiles the first call statically by default and automatically relaxes changed axes to symbolic dimensions on a second shape miss; for predictable serving startup with zero first-traffic JIT stalls, engines annotate known variable axes ahead of the first trace using `torch._dynamo.mark_dynamic(tensor, dim)` (or `maybe_mark_dynamic` when deliberate `s0 == 1` singleton branches should remain allowed to specialize).

At runtime, compiled artifact dispatch composes cleanly with downstream graph replay:

```text
// Startup warmup
mark_dynamic(input_tokens, dim=0)
compile general_symbolic_artifact(s0)
for hot_size in configured_static_compile_sizes:
    compile static_specialized_artifact(N=hot_size)
separately capture CUDA Graph replay buckets over chosen concrete sizes

// Per-step forward execution (actual or bucket-padded token count N)
if N in static_specialized_artifacts and guards_hold(static_specialized_artifacts[N]):
    run_or_replay(static_specialized_artifacts[N])
else:
    verify_symbolic_guards(general_symbolic_artifact, N)
    run_or_replay(general_symbolic_artifact, N)
```

When auditing compilation logs (`TORCH_LOGS="dynamic,recompiles"`), any unexpected guard failure on `s0` points directly to a branch or metadata cast: intentional algorithmic branches (`s0 == 1`) should be kept, whereas accidental `.item()` or Python integer conversions on sequence lengths should be rewritten in symbolic tensor ops so the general path stays single-compile.

## Results and Boundaries

- Measured outcome: As illustrated in PyTorch v2.14's dynamic-shapes reference over four distinct sequence lengths (`10, 20, 30, 40`), default static compilation traces and compiles 4 separate graphs whereas marking the sequence axis dynamic compiles 1 shared symbolic graph, preventing `O(num_distinct_lengths)` JIT explosions across thousands of prefill prompt lengths while vLLM v0.31.0's `compile_sizes` preserves static optimization on selected hot sizes.
- Trade-offs and boundaries: Adding dozens of entries to `compile_sizes` (especially paired with heavyweight max-autotune Triton sweeps) multiplies cold-start latency and host compilation cache size; ephemeral workers, spot instances, or rarely hit tail batch sizes never reach the `ceil(C / Δt)` break-even count. Conversely, keeping `compile_sizes` small does not excuse unbounded CUDA Graph bucket lists, because every captured concrete CUDA Graph still reserves device workspace memory that competes directly with resident KV cache capacity.

## References

- [PyTorch v2.14 Dynamic Shapes user guide](https://github.com/pytorch/pytorch/blob/v2.14.0/docs/source/user_guide/torch_compiler/torch.compiler_dynamic_shapes.md): automatic dynamic promotion, `mark_dynamic` / `maybe_mark_dynamic` APIs, symbolic guard rules, and static-vs-dynamic graph count comparisons.
- [vLLM v0.31.0 `torch.compile` architecture guide](https://docs.vllm.ai/en/v0.31.0/design/torch_compile/): symbolic flattened-token tracing and targeted `compile_sizes` static specialization.
- [PyTorch v2.14 CUDA Graph Trees documentation](https://github.com/pytorch/pytorch/blob/v2.14.0/docs/source/user_guide/torch_compiler/torch.compiler_cudagraph_trees.md): interaction between compiled Inductor graphs and concrete-shape CUDA Graph capture; see also [Reduce Launch Overhead with Workload-Aware Graph Bucketing](launch-graph-buckets.md).

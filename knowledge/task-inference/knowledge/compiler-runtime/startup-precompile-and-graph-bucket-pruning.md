<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Prune Eager Startup Precompilation, Persist FX/JIT Caches, and Trim Screening Graph Buckets

Even after model checkpoint loading drops below one second via GPU IPC weight daemons, default engine boots still spend 60 to 240 seconds running exhaustive kernel precompile loops, cold-rebuilding Inductor and FlashInfer artifacts, and capturing dozens of unused CUDA Graph batch buckets. Persisting all compiler and FX-graph caches across isolated worker directories, disabling eager full-table startup precompiles, running zero-weight `--load-format dummy` structural checks when appropriate, and trimming CUDA Graph capture buckets to active workload concurrencies during intermediate `reference` screening removes 80% to 95% of non-weight startup latency while preserving exact `valid` promotion fidelity.

## Motivation

Teams frequently assume that slow serving-engine startup is entirely disk I/O bound, only to deploy a RAM disk or CUDA IPC weight cache and discover that restarting a 70B or MoE server still takes 95 to 180 seconds before `/health` returns HTTP 200. Profiling the post-weight startup phase in SGLang and vLLM reveals three distinct non-weight bottlenecks:

- Eager full-range kernel precompilation sweeps: SGLang's default DeepGEMM JIT precompiler iterates single-threaded across up to 65,536 `M` token-dimension shapes at startup (~80+ seconds per cold or uncached process boot), even though an actual serving benchmark hits fewer than 15 distinct `M` buckets.
- Missing or colliding compiler caches: leaving `TORCHINDUCTOR_FX_GRAPH_CACHE`, `SGLANG_DG_CACHE_DIR`, `FLASHINFER_WORKSPACE_BASE`, or `VLLM_CACHE_ROOT` unset forces TorchDynamo, Triton, Cutlass/FlashInfer, and DeepGEMM to re-trace and re-run `nvcc`/`ptxas` from `/tmp` on every fresh session; conversely, pointing four concurrent `ninja` C++/CUDA extension builds at one shared mutable `TORCH_EXTENSIONS_DIR` causes file-lock stalls or half-written `.so` import crashes.
- Oversized CUDA Graph and `compile_sizes` bucket ladders: by default, SGLang and vLLM capture 25 to 50 decode batch-size buckets (for example `[1, 2, 4, 8, 16, 24, 32, ..., 256, 512]`), spending 35 to 120 seconds compiling and recording graphs (and reserving extra HBM workspace) for batch sizes `64..512` during a `reference` screening test whose client concurrency never exceeds `16`.

## Principles and Analysis

Post-weight engine initialization cost decomposes into:

```text
T_init = T_import_checks + T_eager_jit_sweep + N_compile * T_inductor + N_buckets * T_graph_capture
```

Each term obeys a different caching and soundness invariant:

1. Lazy on-demand JIT versus eager startup sweeps (`T_eager_jit_sweep`): disabling an exhaustive startup precompile table (such as `SGLANG_JIT_DEEPGEMM_PRECOMPILE=0`) shifts kernel compilation from `O(M_max)` at boot to `O(M_hit)` during untimed warmup. Because the shared disk JIT cache (`SGLANG_DG_CACHE_DIR` / `DG_JIT_CACHE_DIR`) persists compiled binaries across runs, warming the exact target workload shapes once populates the cache permanently and eliminates both boot-time sweeps and timed-window JIT spikes.
2. Persistent disk caches versus concurrent build isolation (`T_inductor`): content-addressed compiler caches (`TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR` with `TORCHINDUCTOR_FX_GRAPH_CACHE=1`, `VLLM_CACHE_ROOT`, `CUDA_CACHE_PATH`) key artifacts by source/IR hash and safely accelerate sequential or read-mostly boots. By contrast, custom `torch.utils.cpp_extension.load` builds write deterministic lockfiles and `.o`/`.so` filenames under `TORCH_EXTENSIONS_DIR`; building new C++/CUDA kernels on CPU before claiming GPUs in a per-candidate build directory (seeded via `cp -al` hardlinks when helpful) keeps GPU utilization high and prevents concurrent `ninja` races.
3. Screening bucket coverage (`N_buckets`) and `--load-format dummy`: a captured CUDA Graph bucket `B` only affects runtime when an active step's padded batch size (accounting for speculative draft token count `1 + num_draft_tokens` and data-parallel routing skew) lands on `B`. During a `status="reference"` screening run at max client concurrency `C`, any bucket strictly above the ceiling padded token count `C * max_tokens_per_seq_step` is dead startup overhead, provided one remembers that trimming high buckets slightly lowers graph-pool HBM consumption and therefore changes free KV-cache headroom if memory capacity is the bottleneck being tested. Similarly, `--load-format dummy` fills parameter slabs with uninitialized/random values in `<0.5 s`, preserving exact tensor shapes, HBM allocation sizes, CUDA Graph capture mechanics, and dense GEMM/attention step latencies, while invalidating numerical outputs, MoE expert-routing skew, and early-EOS length distributions.

## Method

Configure startup pruning and compiler persistence across two explicit profiles in `shared/experiment_runbook.md`: a canonical profile (used for `#0` and every `status="valid"` run) that changes zero runtime semantics, and a fast `reference` screening profile for intermediate candidate filtering.

### 1. Canonical Zero-Semantic-Change Startup Acceleration (Safe for `#0` and `valid` Runs)

Export the full persistent compiler cache suite into `<cache-dir>/workflows/task-inference/` and disable non-functional version/hub probes and exhaustive DeepGEMM precompile sweeps, pairing them with an untimed warmup pass over representative target concurrencies so every hit JIT shape compiles before the timed window opens:

```bash
CACHE_ROOT="${FORERSI_INFERENCE_CACHE:-./cache/workflows/task-inference}"
mkdir -p "$CACHE_ROOT"/{triton,inductor,cuda_nvrtc,flashinfer,sglang,deep_gemm,vllm,torch_ext}

export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/inductor"
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export CUDA_CACHE_PATH="$CACHE_ROOT/cuda_nvrtc"
export FLASHINFER_WORKSPACE_BASE="$CACHE_ROOT/flashinfer"
export SGLANG_CACHE_DIR="$CACHE_ROOT/sglang"
export SGLANG_DG_CACHE_DIR="$CACHE_ROOT/deep_gemm"
export DG_JIT_CACHE_DIR="$CACHE_ROOT/deep_gemm"
export VLLM_CACHE_ROOT="$CACHE_ROOT/vllm"

# Isolate per-worker C++/CUDA extension build directories to prevent concurrent ninja lock contention
export TORCH_EXTENSIONS_DIR="$CACHE_ROOT/torch_ext/worker_${SLOT_ID:-0}"

# Cut ~80s exhaustive 65,536-M startup sweep & redundant network/package probes
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export FLASHINFER_DISABLE_VERSION_CHECK=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

When a candidate introduces a custom C++/CUDA `cpp_extension`, compile it on CPU inside a preflight command (`CUDA_VISIBLE_DEVICES=""` with explicit `TORCH_CUDA_ARCH_LIST="9.0a"` or `"8.0"` matching the target GPU SKU) before claiming GPU units so accelerator leases never wait on `nvcc`.

### 2. Fast `status="reference"` Screening Profile (Trimmed Graph Buckets and Dummy-Weight Dry Runs)

When screening an intermediate candidate at bounded concurrency `C_screen` (for example `C_screen <= 16`, with speculative verify tokens `K = 1` or `K = 1 + draft_tokens`), cap captured graph buckets at `B_max = C_screen` (or `C_screen * K` when buckets key on flattened verify tokens):

- SGLang screening flags:
  ```bash
  --cuda-graph-bs 1 2 4 8 16 --torch-compile-max-bs 16
  ```
- vLLM screening flags:
  ```bash
  --compilation-config '{"cudagraph_capture_sizes": [1, 2, 4, 8, 16], "compile_sizes": [1, 2, 4, 8]}'
  ```
- Structural / HBM-capacity / graph-capture dry runs (`status="reference"` only, under 10 seconds total boot): add `--load-format dummy` on either SGLang or vLLM to verify that a new attention wrapper, custom collective buffer, or piecewise graph configuration captures cleanly without OOM before running real-weight fidelity and throughput checks.

Always restore the canonical bucket flags (and real weights) before recording any `status="valid"` measurement.

## Results and Boundaries

- Measured outcome: Disabling `SGLANG_JIT_DEEPGEMM_PRECOMPILE=0` removes `~80–85 s` from every SGLang FP8 MoE server boot while warm `TORCHINDUCTOR_FX_GRAPH_CACHE=1` / `VLLM_CACHE_ROOT` / `TRITON_CACHE_DIR` caches cut `torch.compile` + Triton startup overhead from `1–5 minutes` down to `5–15 s` cache-load hits. Trimming CUDA Graph capture lists from 35+ buckets down to 5 active screening buckets (`[1, 2, 4, 8, 16]`) further shrinks graph capture from `35–60 s` to `4–8 s`, and `--load-format dummy` verifies graph capturability and static VRAM headroom in `<10 s` with zero disk I/O.
- Trade-offs and boundaries: With `SGLANG_JIT_DEEPGEMM_PRECOMPILE=0`, any brand-new `M` tile shape encountered for the first time triggers a 1–3 second on-demand JIT compile; run a short untimed warmup covering the benchmark's prompt-chunk and decode batch sizes before resetting prefix caches and starting the clock. Never use `--load-format dummy` to measure sparse MoE expert load-balance, speculative acceptance rates, or end-to-end request throughput (random logits produce uniform expert routing and miss EOS tokens), and never compare KV-cache capacity limits from a trimmed-bucket `reference` run directly against `#0` without accounting for the omitted high-bucket graph workspace memory.

## References

- [Balance Compilation Cost with Targeted Shape Specialization](compile-cost-specialization.md) and [Reduce Launch Overhead with Workload-Aware Graph Bucketing](launch-graph-buckets.md).
- [SGLang Server Arguments and Environment Variables (`server_args.py`, `deep_gemm_wrapper`)](https://github.com/sgl-project/sglang).
- [vLLM CompilationConfig (`cudagraph_capture_sizes`, `compile_sizes`, `VLLM_CACHE_ROOT`) and `--load-format dummy` documentation](https://docs.vllm.ai/en/latest/).

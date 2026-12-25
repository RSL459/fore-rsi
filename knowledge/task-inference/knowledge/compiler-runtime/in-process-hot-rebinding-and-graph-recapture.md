<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Hot-Rebind Resident Worker Code and Recapture Static Graphs Without Reloading Weights

Evaluating localized scheduler, model-layer, or operator-kernel edits inside a live multi-rank serving engine traditionally forces killing all worker processes and paying minutes of checkpoint reloading, communicator setup, and graph compilation on every attempt. Classifying edits by their hardware binding radius allows resident workers to update host-read policies in milliseconds, rebind changed Python/Triton/TileLang/C++ callables in place with selective CUDA, HIP, MACA, or Ascend ACL Graph recapture and in-place tensor pool resizing in seconds, and escalate structural or FX-inlined changes cleanly to cached restarts. Companion scripts in the snapshotted `hot-reload-live-server` skill (`<session>/runtime/skills/skills/hot-reload-live-server/scripts/`) provide a zero-dependency AST rebinding engine and ready-to-run all-rank hooks for SGLang and vLLM.

## Motivation

When optimizing a 70B to 685B parameter serving stack across multiple GPUs, an engineer or coding agent routinely tests dozens of localized changes: adjusting a continuous-batching admission rule, fusing a scaling factor into a Triton or CUDA kernel, or rewriting a speculative draft-verification helper. None of these edits alter pretrained model weights or tensor-parallel communicator ranks, yet treating the engine as an opaque OS process turns every 15-line patch into a 1 to 15 minute cold restart.

Attempting to bypass restarts by calling Python's standard `importlib.reload(module)` inside a live worker fails or silently corrupts measurements for six structural reasons:

- Importing engine modules eagerly inside `sitecustomize.py` initializes `torch.cuda` in the parent launcher before `multiprocessing.spawn` or `fork`, crashing multi-GPU worker startup.
- Re-executing top-level module code triggers duplicate operator registration assertions (such as vLLM's `@CustomOp.register` or `@PluggableLayer.register`) and resets module-global state.
- Already-instantiated `nn.Module`, `ModelRunner`, and `Scheduler` objects in GPU memory still hold pointers to the old class objects, so replacing a class in `sys.modules` leaves active instances running old methods.
- Sibling modules that executed `from pkg.mod import helper_fn` at startup retain direct references to the old function object, and outer `@triton.jit` kernels keep cached PTX/cubin binaries with the old inner `@triton.jit` helper inlined.
- Replaying a captured CUDA Graph (or Ascend ACLGraph) launches the exact GPU kernel nodes and fixed raw device memory addresses recorded at capture time, executing Python `forward` code zero times during replay.
- Capturing SGLang Custom AllReduce with its default `enable_register_for_capturing = True` consumes an unfreed slot in a fixed-size IPC rank-data table on every graph recapture, crashing the worker with `Rank data buffer is overflowed` after roughly 20 to 60 swaps.
- Repeatedly mutating a long-lived worker without process-state guards (`torch` precision/determinism flags, current stream, and `model.named_parameters()` storage pointers), atomic rollback, or clean-instance confirmation leaks graph workspace pools, silently corrupts subsequent baselines, or benchmarks dead code branches that never actually ran.

## Principles and Analysis

Safe in-process code evolution separates long-lived device state (model weights, paged KV and recurrent state slabs, NCCL/HCCL process groups) from stateless execution logic by classifying every candidate edit across three hardware binding modes (formalized in RSInfer's dependency model):

1. Live host-read bindings: scheduler thresholds, prefill chunk budgets, request priorities, and sampling flags read dynamically by CPU Python code outside captured device graphs. Mutating the live config or scheduler attribute takes effect on the very next batch step (`<0.1 s`) with zero graph recapture.
2. By-Value graphed code and kernel bindings: operator kernels, attention wrappers, speculative verification methods, and Python branches inside graphed `forward` regions whose execution choices were frozen into a static device graph at capture time. Updating them requires line-number-invariant bytecode comparison (so comment edits or shifted line numbers do not trigger false graph recaptures), rebinding changed callables on live classes/modules, clearing sibling `@triton.jit` `.cache` / `.device_caches`, releasing the stale graph runner, and recapturing affected prefill, decode, and speculative draft graphs. When `torch.compile` (TorchDynamo + TorchInductor) wraps a model subgraph, Dynamo traces Python bytecode into an FX graph once at compile time; mutating a Dynamo-traced Python method and only recapturing CUDA Graphs replays the old FX-compiled artifact unless Dynamo re-traces or the worker restarts against `TORCHINDUCTOR_FX_GRAPH_CACHE=1` and `--load-format ipc_cache`.
3. By-Address static buffer bindings: device tensors whose raw GPU pointers or Python `Tensor` object identities were captured into attention backends and CUDA Graph input/output descriptors at startup (such as SGLang's `ReqToTokenPool` index tables and `GraphSharedOutput` logit buffers). Allocating a brand-new `torch.Tensor` invalidates every bound pointer; raising batch or request capacity live is sound only when underlying storage expands in place via `tensor.resize_()` while zero requests are active (preserving the Python `Tensor` object identity), whereas resizing fixed Mamba/recurrent state slabs or changing TP/DP/EP sharding requires a worker restart.

Wrapping every rebound Python function in a lightweight invocation counter (`call_counts`) provides an immediate zero-cost liveness proof: during eager execution or CUDA Graph recapture, every active graphed or host method executes at least once (`call_counts > 0`). If `call_counts == 0` after graph recapture and a single validation request, the edit either targeted an unexecuted branch or sat inside an FX-inlined subgraph, allowing the harness to reject or escalate the trial in seconds before running full traffic sweeps.

## Method

Use the three modules snapshotted into `<session>/runtime/skills/skills/hot-reload-live-server/scripts/` (`skills/inference/hot-reload-live-server/scripts/`) to attach zero-fork hot-rebind control to SGLang or vLLM:

- `ast_hot_rebind.py`: engine-neutral `HotRebindTransaction`, `ProcessStateGuard`, `capture_parameter_layout`, `compile_incremental_diff`, `code_semantics_equal` bytecode comparison, `@staticmethod` / `@classmethod` preservation, idempotent operator-registry guards, automatic external-plugin cross-module alias sweeping (`SGLANG_EXTERNAL_MODEL_PACKAGE` and modified top-level packages), sibling `@triton.jit` and `@tilelang.jit` cache invalidation, `call_counts` tracking, and LIFO `rollback()`.
- `sglang_hot_hook.py`: lazy `sys.meta_path` post-import hook (`LazySchedulerHookFinder`) wrapping `Scheduler.set_internal_state` across all SGLang TP ranks without importing `torch.cuda` or `torch.npu` before worker spawn, multi-root `diff_python_modules` (stripping `pythonpath/`, `python/`, and `src/` roots across engine + out-of-tree plugins), `ProcessStateGuard` parameter-layout and global-flag drift verification, Custom AllReduce `enable_register_for_capturing = False` protection during graph recapture, speculative multi-graph recapture (`EAGLE`, `MTP`, `DFlash2`, `DSpine2`), in-place `ReqToTokenPool` / `GraphSharedOutput` `.resize_()` expansion, and a CLI client.
- `vllm_hot_extension.py`: `ForeRSIHotWorkerExtension` mixin loaded natively via vLLM's `--worker-extension-cls`, handling idempotent `@CustomOp.register`, `CUDAGraphWrapper` / `ACLGraphWrapper` clearing with global graph-pool refresh, `VLLM_COMPILE` FX-inlining detection, and a CLI client over `VLLM_SERVER_DEV_MODE=1` `POST /collective_rpc`.

### SGLang Workflow (Engine Core and External Plugins)

Generate `sitecustomize.py` once into a hook directory, launch the resident SGLang server with `FORERSI_SGLANG_HOT_HOOK=1`, and apply or roll back candidate checkouts across both engine core and external `SGLANG_EXTERNAL_MODEL_PACKAGE` plugins (`$PLUGIN_DIR/pythonpath/<pkg>/...`) in seconds:

```bash
HOOK_BIN="$SESSION_SKILLS_DIR/hot-reload-live-server/scripts/sglang_hot_hook.py"
python3 "$HOOK_BIN" install-hook --hook-dir "$SHARED_DIR/sglang_hook"

# Launch resident SGLang server once (combine with warm_weights.py for fast crash recovery)
PYTHONPATH="$SHARED_DIR/sglang_hook:$PLUGIN_DIR/pythonpath:$BASE_ENGINE_DIR/python:${PYTHONPATH:-}" \
FORERSI_SGLANG_HOT_HOOK=1 \
  python3 -m sglang.launch_server --model-path "$MODEL_PATH" --tp-size 8 --port 30000 ...

# 1) Live out-of-graph policy refresh (<0.1s; add --recapture-graphs if changing max_running_requests)
python3 "$HOOK_BIN" policy --url http://127.0.0.1:30000 \
  --updates-json '{"chunked_prefill_size": 8192}'

# 2) Hot-rebind modified .py files (pass repeatable --base-dir / --candidate-dir for engine + plugin)
python3 "$HOOK_BIN" apply --url http://127.0.0.1:30000 \
  --base-dir "$BASE_ENGINE_DIR" --candidate-dir "$CAND_ENGINE_DIR" \
  --base-dir "$BASE_PLUGIN_DIR" --candidate-dir "$CAND_PLUGIN_DIR"

# 3) Run 1-request probe and inspect call_counts + state_drift; roll back on regression or dead edits:
python3 "$HOOK_BIN" stats --url http://127.0.0.1:30000
python3 "$HOOK_BIN" rollback --url http://127.0.0.1:30000
```

When candidates include custom C++/CUDA/MACA `PYBIND11_MODULE` extensions, compile the `.so` on CPU into a shared directory on `PYTHONPATH` under a unique module name before calling `apply`; `HotRebindTransaction.apply()` calls `importlib.invalidate_caches()` so worker ranks import the new binary in `<0.05 s` with zero GPU compilation wait. If a candidate tampers with `model.named_parameters()` storage pointers or leaves global `torch` precision/stream flags polluted after `rollback`, `ProcessStateGuard` raises `cold_restart_required: true` so the tainted worker is restarted cleanly instead of corrupting later trials.

### vLLM and vLLM-Ascend Workflow

Launch `vllm serve` with `VLLM_SERVER_DEV_MODE=1` and `--worker-extension-cls` (no edits to vLLM files required):

```bash
EXT_DIR="$SESSION_SKILLS_DIR/hot-reload-live-server/scripts"

PYTHONPATH="$EXT_DIR:$BASE_ENGINE_DIR:${PYTHONPATH:-}" \
VLLM_SERVER_DEV_MODE=1 \
  vllm serve "$MODEL_PATH" \
  --tensor-parallel-size 4 \
  --load-format ipc_cache \
  --worker-extension-cls vllm_hot_extension.ForeRSIHotWorkerExtension \
  --port 8000

# Apply candidate Python/Triton edits across all TP/PP/DP workers via POST /collective_rpc
python3 "$EXT_DIR/vllm_hot_extension.py" apply --url http://127.0.0.1:8000 \
  --base-dir "$BASE_ENGINE_DIR" --candidate-dir "$CANDIDATE_WORKSPACE"

# Roll back immediately on regression or drift
python3 "$EXT_DIR/vllm_hot_extension.py" rollback --url http://127.0.0.1:8000
```

If `vllm_hot_extension.py apply` returns `cold_restart_required: true` because a modified `nn.Module` method was baked into a `torch.compile` Dynamo FX graph (`call_counts == 0` after dummy capture runs), restart the server against `vllm preload` (`--load-format ipc_cache`) and `TORCHINDUCTOR_FX_GRAPH_CACHE=1` instead of benchmarking stale FX code.

## Results and Boundaries

- Measured outcome: Across 1×SM100 (`Qwen3.8-27B`, 55.6 GB) and 4×SM100 (`DeepSeek-V4.1-Flash`, 475.2 GiB MoE) campaigns reported in RSInfer (`arXiv:2612.05815`), separating resident state units from hot-reloaded logic units with selective graph recapture reduces live policy toggles to `1.0–2.3 s` and kernel/model/CUDA-extension updates (with 16 captured CUDA Graphs) to `1.5–5.6 s` versus `67–326 s` warm restarts (`32x–140x` faster), enabling 95 consecutive zero-restart updates in a 6-hour run. In RedRSI-Serve evaluations across SGLang, vLLM, and vLLM-Ascend on 8×H800 and 16×Ascend clusters, `Tier-1` policy refresh averages `0.08 s` update overhead and `Tier-2` AST code/graph hot-swap averages `2.14 s` (`1.54–6.63 s` IQR) versus `143.1 s` uncached cold boots.
- Trade-offs and boundaries: Hot-rebinding cannot update Python methods already traced into `torch.compile` Inductor FX artifacts without re-tracing, cannot delete active class attributes held by live closures, cannot resize hybrid Mamba/unified memory pools in place, and cannot recover a worker whose faulty custom CUDA/Triton kernel triggers a sticky asynchronous device fault (`cudaErrorIllegalAddress`, `cudaErrorAssert`, or NCCL watchdog abort), any device-context fault requires killing the worker process group and respawning against a surviving IPC weight daemon. Match formal `status="valid"` promotion runs to physical compatibility rather than forcing universal cold restarts: a `screen` winner needing zero code edits (`queue_full_directly=true`) runs its canonical `valid` sweep directly via `execution_mode="warm_reuse"` after flushing KV, prefix-cache, and recurrent state; a candidate whose launch flags and static buffer topologies stay unchanged and whose `ProcessStateGuard` check (`state_drift == []` across weight pointers, streams, and precision flags, `dead_symbols == []`, and non-empty recaptured device graphs) plus dual-state (`flush` and `prefill_hit`) KL parity checks pass cleanly runs its canonical `valid` sweep directly via `execution_mode="hot_reload"`; escalate to `execution_mode="cold_start"` cached restart only on `cold_restart_required: true`, multi-swap allocator fragmentation warnings, sticky device faults, or changes to launch topology, communicator groups, non-resizable static pools, or FX-inlined subgraphs.

## References

- Bundled skill scripts: `<session>/runtime/skills/skills/hot-reload-live-server/scripts/{ast_hot_rebind.py,sglang_hot_hook.py,vllm_hot_extension.py}` (`skills/inference/hot-reload-live-server/`).
- [RSInfer: Rethinking Inference Infrastructure When AI Agents Become the Systems Engineers (arXiv:2612.05815)](https://arxiv.org/abs/2612.05815) and [open-agent-infra/RSInfer repository](https://github.com/open-agent-infra/RSInfer).
- [RedRSI-Serve Technical Report and open-source hot-swap runtime (`redai-studio/RedRSI-Serve`)](https://github.com/redai-studio/RedRSI-Serve).
- [SGLang elastic CUDA Graph setup (`cuda_graph_setup.py`) and `forward_hot_reload` plugin (`ProcessStateGuard`, Custom AllReduce copy-in recapture)](https://github.com/sgl-project/sglang) and [vLLM Worker Extension / Dev Mode documentation](https://docs.vllm.ai/en/latest/).

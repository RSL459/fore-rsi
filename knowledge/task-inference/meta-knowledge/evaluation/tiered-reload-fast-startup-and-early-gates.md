<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Accelerate Inference Experiment Turnaround Through Tiered Reloads, Startup Pruning, and Early Gates

Inference optimization campaigns routinely stall not from a shortage of strong architectural ideas, but because cold checkpoint reloads, eager startup precompilation sweeps, oversized CUDA Graph bucket captures, and full-length benchmarks on broken or dead-branch edits consume 75% to 90% of accelerator wall-clock time. Structure `shared/` evaluation infrastructure around a five-tier execution ladder (combining the bundled hot-rebind hooks, GPU IPC / PageCache weight warmers, startup precompile and graph-bucket pruning, a 2-second HTTP two-stage lossless verifier, and anytime-valid sequential early stopping) while matching `mature` (`valid`) promotion execution mode (`warm_reuse`, `hot_reload`, or `cold_start`) to actual physical compatibility.

## Motivation

In a 5-hour serving optimization run on a 35B to 685B model, an unstreamlined harness frequently settles fewer than 20 to 25 exploration nodes. Inspecting `experiment_report.md` timelines and `server.log` startup traces exposes five recurring time sinks:

- Every candidate branch tears down and cold-boots the entire engine from disk, spending 90 to 300 seconds rereading `safetensors` shards across ranks even though model weights never changed.
- Default engine startup runs massive single-threaded precompile sweeps or captures 30 to 50 CUDA Graph batch buckets before serving a single request: for example, SGLang's default DeepGEMM startup precompile iterates across 65,536 `M` token shapes (~80+ seconds per boot), and default graph capture compiles batch sizes up to `256` or `512` even when a screening run peaks at batch `16`.
- Custom C++/CUDA `pybind11` extensions compile synchronously after acquiring GPU leases, leaving leased accelerators idle at 0% utilization during `ninja` / `nvcc` builds.
- Multi-minute traffic benchmarks run to completion on patches that modified an unexecuted Python branch (`0` runtime calls, or Python code inside an already-captured static graph) or introduced subtle low-precision logit corruption that a 2-second deterministic probe would catch immediately.
- Conversely, if teams cut turnaround purely by hot-patching one long-lived process across 50 consecutive trials without clean-boot confirmation or teacher-forced tolerance calibration, allocator fragmentation drifts baselines while naive string-equality checks falsely reject valid low-precision kernels on benign near-tie greedy token flips.

Observable warning signs in session telemetry include `experiment_duration_seconds` exceeding `2x–4x` the timed benchmark window, `Experimenter` queue backlogs behind single-parameter or single-kernel branches, and late discovery that an evaluated edit never executed on the active backend path.

## Principles and Judgment

Route every candidate to the cheapest sound verification tier according to what physically changed, separating fast `status="reference"` screening from clean-provenance `status="valid"` promotion:

| Edit Scope | Fastest Sound Verification Path | Expected Overhead | Bundled Tool / Knowledge Entry |
| --- | --- | --- | --- |
| New C++/CUDA extension or structural memory/graph dry-run | Pre-compile `.so` on CPU (`0 s` GPU wait); optional `--load-format dummy` graph/VRAM check (`reference`) | `0–10 s` | [startup-precompile-and-graph-bucket-pruning.md](../../knowledge/compiler-runtime/startup-precompile-and-graph-bucket-pruning.md) |
| Isolated custom Triton/TileLang/CUDA/AscendC operator or sublayer | Single-device `<5 s` replay over captured Rank-0 strided tensors & live MoE/DSA/speculative routing snapshots (`reference`) | `2–5 s` | `replay-layer-in-seconds/scripts/layer_capture_replay.py` (`replay`) |
| Standalone shape-locked microbenchmark without live captures | Standalone 1-GPU shape-locked CUDA Graph harness (`shared/benchmarks/`, L2 flushed, `reference`) | `5–15 s` | [steady-state-attribution-warm-reuse-and-anti-gaming.md](steady-state-attribution-warm-reuse-and-anti-gaming.md) |
| Out-of-graph scheduler / batching policy | Live worker attribute refresh + optional `tensor.resize_()` pool expansion (`reference`) | `<1 s` update | `hot-reload-live-server/scripts/sglang_hot_hook.py` (`policy`) |
| Localized Python/Triton/TileLang/C++ layer or spec-verify code (non-FX-inlined) | All-rank AST hot-rebind + `ProcessStateGuard` + `call_counts > 0` + selective device graph recapture (`reference`, and direct `valid` when canonical buckets + dual-mode KL pass) | `2–8 s` swap | [in-process-hot-rebinding-and-graph-recapture.md](../../knowledge/compiler-runtime/in-process-hot-rebinding-and-graph-recapture.md) |
| `torch.compile` FX-inlined model layer, non-resizable static pool, or `cold_restart_required` | Cached restart with persistent FX/JIT caches + zero-copy GPU IPC WeightCache daemon (`<1 s` weights) | `15–35 s` boot | `cache-compile-and-warm-load/scripts/warm_weights.py` (`sglang-daemon` / `vllm-daemon`) |
| Parallel topology change (`TP/DP/EP/PP` reshard) | Tear down old IPC daemon; restart from pre-warmed Host-RAM PageCache (`>35 GB/s`) or `fastsafetensors` | `20–50 s` boot | `cache-compile-and-warm-load/scripts/warm_weights.py` (`prewarm-pagecache`) |

## Practice

Scale how much of the five-tier stack you wire during `Experimenter`'s `study_environment` step to the session budget in `pace_telemetry`, documenting the active commands in `shared/experiment_runbook.md` (and syncing helper scripts to the remote host's shared `scripts/` directory when evaluating over SSH):

1. Set up persistent caches and startup-sweep pruning immediately, adding weight residency when the budget will amortize it:
   - Export all persistent compiler/FX caches under `<cache-dir>/workflows/task-inference/` (isolating per-worker `TORCH_EXTENSIONS_DIR` build folders) and set `SGLANG_JIT_DEEPGEMM_PRECOMPILE=0`, `SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1`, `FLASHINFER_DISABLE_VERSION_CHECK=1`, `TORCHINDUCTOR_FX_GRAPH_CACHE=1` as detailed in [startup-precompile-and-graph-bucket-pruning.md](../../knowledge/compiler-runtime/startup-precompile-and-graph-bucket-pruning.md).
   - On longer or unbounded runs (or later waves when cold weight loading becomes the dominant bottleneck), fault checkpoint files into Linux DDR5 PageCache and start the matching GPU IPC weight daemon via `cache-compile-and-warm-load/scripts/warm_weights.py`; on tight or short budgets, skip upfront daemon bring-up so `#0` and early candidates run right away:
     ```bash
     WARM_PY="$SESSION_SKILLS_DIR/cache-compile-and-warm-load/scripts/warm_weights.py"
     python3 "$WARM_PY" prewarm-pagecache --model-path "$MODEL_PATH" --threads 12

     # For SGLang (--weight-cache-mode client) or vLLM (--load-format ipc_cache):
     python3 "$WARM_PY" sglang-daemon start --state-dir "$SHARED_DIR/wc" --model-path "$MODEL_PATH" --tp 4
     # or: python3 "$WARM_PY" vllm-daemon start --state-dir "$SHARED_DIR/wc" --model-path "$MODEL_PATH" --tp 4
     ```

2. Lock `#0` golden numerical fidelity and concurrency noise floor once (`~3 s`):
   - On baseline `#0`'s live server, run `fast-screen-and-kl-verify/scripts/fast_eval_gates.py` `calibrate` to freeze deterministic `input_ids` outputs and self-calibrate single-vs-batched teacher-forced probability drift (`eps_mean_dp`, `eps_p95_dp`):
     ```bash
     GATE_PY="$SESSION_SKILLS_DIR/fast-screen-and-kl-verify/scripts/fast_eval_gates.py"
     python3 "$GATE_PY" calibrate --engine sglang --url http://127.0.0.1:30000 \
       --model-path "$MODEL_PATH" --out "$SHARED_DIR/golden_ref.json"
     ```

3. Screen candidates fast (`0`-GPU build -> hot-swap or trimmed-bucket boot -> 2s fidelity & liveness gate):
   - Compile any custom C++/CUDA/ROCm/MACA/Ascend extension on CPU (`CUDA_VISIBLE_DEVICES=""`) before claiming accelerator units; bounce build/syntax errors immediately via `return_queued_experiment(..., retire=false)`.
   - Apply localized edits via `hot-reload-live-server/scripts/sglang_hot_hook.py` or `vllm_hot_extension.py` (or boot with trimmed screening buckets `--cuda-graph-bs 1 2 4 8 16` / `cudagraph_capture_sizes` against the IPC weight daemon).
   - Run the 2-second lossless gate before starting multi-minute traffic sweeps, using `--mode exact` for scheduler/cache/host edits (strict byte-exact token parity) and `--mode kernel` for low-precision kernel/graph edits (byte-exact fast path + teacher-forced probability alignment fallback):
     ```bash
     python3 "$GATE_PY" verify --engine sglang --url http://127.0.0.1:30000 \
       --golden "$SHARED_DIR/golden_ref.json" --mode kernel
     ```
   - When hot-rebinding, query `stats` right after `verify`: if `dead_symbols` is non-empty (`call_counts == 0`), roll back and bounce the dead-branch edit immediately without running traffic benchmarks.

4. Abort hopeless trajectories early without statistical bias, and confirm winners on a clean boot:
   - Partition long benchmark streams into `H` equal time or request blocks (for example `12` blocks of `25 s` in a `300 s` window, sampling live generation-token counters from `--enable-metrics` `/metrics` or periodic decode-throughput lines in `server.log` whenever the client benchmark tool buffers its JSON report until exit) and feed paired candidate vs `#0` (or strongest-node) block metrics into `fast_eval_gates.py check-stream`:
     ```bash
     python3 "$GATE_PY" check-stream \
       --candidate "191.2,193.0,190.4,192.1,191.6,192.5" \
       --reference "242.5,243.1,241.8,242.9,242.2,242.7" \
       --horizon 12 --min-gain-ratio 1.0 --alpha 0.05
     # Exit code 2 (verdict="ABORT_LOSER") -> stop benchmark early, record reference diagnostics, free GPUs!
     ```
   - When shared-host contention is suspected, verify an untouched stage sentinel (such as 4096-token prefill throughput) or run an interleaved `AB/BA` short check before retiring a close branch.
   - Choose `status="valid"` promotion execution mode across all canonical concurrencies (with full non-truncated request and output-token parity vs `#0`) by physical compatibility: zero-edit `screen` winners (`queue_full_directly=true`) on an already-canonical server flush KV, prefix-cache, and recurrent state (`POST /flush_cache` or `POST /reset_prefix_cache`) and run `valid` directly via `warm_reuse`; topology-compatible candidates with canonical graph buckets, clean `ProcessStateGuard` (`state_drift == []`, `dead_symbols == []`, non-empty recaptured graphs), and clean dual-state (`flush` and `prefill_hit`) KL parity run `valid` directly via `hot_reload`; candidates that trimmed startup graph buckets during screening, hit `cold_restart_required: true` or allocator fragmentation warnings, or altered launch topology, communicator groups, non-resizable static pools, or FX-inlined subgraphs run `valid` via a cached `cold_start` boot (fast via IPC WeightCache + compiler caches).

## Boundaries and Exceptions

Never record measurements taken with `--load-format dummy`, trimmed CUDA Graph bucket lists, early-stopped windows, or an unverified multi-patch hot-swapped worker process as `status="valid"`; all fast approximations belong strictly to `status="reference"` screening, while `status="valid"` requires real weights, canonical launch configuration, full workload completion parity vs `#0`, and clean process provenance. Do not spawn a GPU-resident IPC WeightCache daemon when remaining HBM headroom cannot absorb ~300–600 MiB of per-GPU daemon CUDA context without shrinking the engine's KV pool; rely on `warm_weights.py prewarm-pagecache` instead. If a candidate kernel triggers an asynchronous CUDA/NPU device fault (`cudaErrorIllegalAddress`, `cudaErrorAssert`, or collective timeout), kill the entire worker process group immediately rather than attempting in-process rollback.

## Examples and References

On an 8-GPU FP8 MoE serving task where cold disk reload + full DeepGEMM sweep + 32-bucket CUDA Graph capture takes `143 s` per boot and a two-concurrency benchmark takes `180 s`, cold-restarting per concurrency costs `~10.7 minutes` per candidate (~5 trials/hour). Running `warm_weights.py` (`<1 s` IPC weight attach + PageCache fallback), setting `SGLANG_JIT_DEEPGEMM_PRECOMPILE=0` + `TORCHINDUCTOR_FX_GRAPH_CACHE=1`, screening localized edits via `sglang_hot_hook.py` / `vllm_hot_extension.py` (`2–6 s` graph swap), gating traffic behind `fast_eval_gates.py verify` (`~2 s`) and `check-stream` anytime-valid early stopping (`<25 s` median cost on dead/regressed edits), and running clean single-boot multi-concurrency `valid` confirmation only on survivors multiplies effective exploration throughput by `4x–8x` with zero survivorship or mutation-drift pollution.

- Bundled skill script: `<session>/runtime/skills/skills/fast-screen-and-kl-verify/scripts/fast_eval_gates.py` (`skills/inference/fast-screen-and-kl-verify/`).
- Companion domain entries: [sublayer-capture-replay-and-stage-inventory.md](../../knowledge/measurement-simulation/sublayer-capture-replay-and-stage-inventory.md), [in-process-hot-rebinding-and-graph-recapture.md](../../knowledge/compiler-runtime/in-process-hot-rebinding-and-graph-recapture.md), [startup-precompile-and-graph-bucket-pruning.md](../../knowledge/compiler-runtime/startup-precompile-and-graph-bucket-pruning.md), [recovery-state-reuse.md](../../knowledge/model-loading-storage/recovery-state-reuse.md), and [divergence-prefix-comparison.md](../../knowledge/measurement-simulation/divergence-prefix-comparison.md).
- External references: [RSInfer (arXiv:2612.05815)](https://arxiv.org/abs/2612.05815), [InferRSI confidence-sequence & service-reuse harness (`InferMatrixLab/InferRSI`)](https://github.com/InferMatrixLab/InferRSI), [Waudby-Smith & Ramdas anytime-valid betting confidence sequences (arXiv:2006.04347)](https://arxiv.org/abs/2006.04347), and [RedRSI-Serve (`redai-studio/RedRSI-Serve`)](https://github.com/redai-studio/RedRSI-Serve).

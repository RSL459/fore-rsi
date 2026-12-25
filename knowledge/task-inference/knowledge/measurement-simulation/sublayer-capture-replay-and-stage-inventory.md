<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Attribute Stage Hotspots and Replay Captured Sublayers on a Single Accelerator

Optimizing multi-GPU serving stacks across NVIDIA CUDA, AMD ROCm, MetaX MACA, and Huawei Ascend NPU stalls when teams guess operator bottlenecks from source comments or spin up an 8-device checkpoint for every kernel edit. Combining a stage-split eager profiler parser (`EXTEND` prefill vs `DECODE`) that reconstructs Python call stacks across both Kineto and MACA `python_function` traces with a non-intrusive Rank-0 sublayer tensor and routing capturer lets engineers pinpoint exact source hotspots and iterate on candidate kernels on a single idle accelerator in under 5 seconds. The snapshotted `profile-stage-bottlenecks` (`scripts/stage_trace_inventory.py`) and `replay-layer-in-seconds` (`scripts/layer_capture_replay.py`) skills implement both stages with zero third-party dependencies.

## Motivation

Large Mixture-of-Experts (MoE) and hybrid sparse-attention models (such as `GLM-5.3` with KDA linear attention, DSA sparse indexers, `W8A8` quantization, and `MTP=3` speculative heads across `TP=8`) execute fundamentally different kernel sets during prompt prefill (`EXTEND`) and token generation (`DECODE`). In practice, three measurement blind spots waste hours of accelerator budget:

- Profiling while CUDA Graphs are active collapses an entire 60-layer decode step into a single opaque graph-launch event, hiding individual `mcblas`, `mctlass`, FlashInfer, Triton, TileLang, and `mccl` or `nccl` collective kernels.
- On heterogeneous stacks such as MetaX MACA (`mx-smi`, PyTorch 2.10), vendor Nsight tools (`nsys` and `ncu`) do not exist, and enabling `torch.profiler` `with_stack=True` leaves `args.stack` empty on CPU ops while emitting separate `python_function` span events (`Python id` and `Python parent id`). Naive Kineto scripts report zero source attribution or lump first-use Triton/TileLang `autotune` and JIT compilation spikes into steady-state latency.
- Testing a candidate Triton, TileLang, or C++ fusion inside a full `TP=8` engine requires occupying all 8 GPUs, loading 100 to 500 GiB of weights, and running multi-minute traffic benchmarks, whereas synthetic `torch.randn` microbenchmarks use uniform random MoE routing and contiguous strides that miss real expert load skew and non-contiguous view layouts.

## Principles and Analysis

Fast, causally sound kernel iteration relies on two structural invariants that bridge whole-server profiling and isolated single-GPU kernel development:

1. Cross-platform stage-split stack and Roofline attribution:
    - Running a brief eager server pass (`--cuda-graph-backend-decode disabled --cuda-graph-backend-prefill disabled` or `--disable-cuda-graph`) with SGLang's `profile_by_stage=true` after a shape-matched warmup and `/flush_cache` writes separate `EXTEND` and `DECODE` trace files free of cold-JIT distortion.
    - Linking each GPU `kernel` event to its runtime launch (`correlation`) and enclosing `cpu_op` (`External id` or thread-local time containment), then resolving the innermost active `python_function` span via `bisect` time containment and walking `Python parent id` pointers, recovers exact `file:line:func`, `layer_id`, and `attn` vs `ffn` attribution on both MACA and CUDA traces.
    - Computing the interval union of steady-state GPU kernels (`busy_us`) rather than raw `sum_us` prevents concurrent multi-stream overlap from inflating totals, exposes host dispatch gaps (`wall_span_us - busy_us`), and bounds maximum saveable microseconds per GEMM against `T_floor = max(Q / BW_peak, W / P_peak)`.
2. Non-intrusive Rank-0 sublayer and routing snapshot replay:
    - Within a tensor-parallel worker (`Rank 0`), a single sublayer (`attn`, `kda`, `indexer`, `moe`, `mlp`, or `norm`) consumes local rank-sharded activations, exact non-contiguous view strides, quantization scales, and real-traffic sparse routing indices (`topk_ids` or `indexer_topk`).
    - Capturing `1` to `2` representative prefill and decode invocations via `register_forward_hook` and immediately detaching all hook handles incurs zero steady-state serving overhead while freezing exact physical memory strides (`torch.as_strided`) and live expert skew onto disk.
    - Replaying that `.pt` snapshot on a single GPU (`CUDA_VISIBLE_DEVICES=0` or `MACA_VISIBLE_DEVICES=0`) validates numerical equivalence in `<5 s` using DeepGEMM's sync-free cosine relative error `1 - 2 * (x * y).sum() / (x^2 + y^2).sum()` alongside `max_abs_diff` and L2-flushed device event timings before touching the 8-GPU resident server.

## Method

Pair `<session>/runtime/skills/skills/profile-stage-bottlenecks/scripts/stage_trace_inventory.py` during `#0` baseline profiling with `<session>/runtime/skills/skills/replay-layer-in-seconds/scripts/layer_capture_replay.py` during fast kernel iteration.

### 1. Capture and Parse Stage-Split Eager Traces (`CUDA`, `ROCm`, `MetaX MACA`, and `Ascend NPU`)

Boot a short-lived eager server instance (with persistent `TILELANG_CACHE_DIR`, `TRITON_CACHE_DIR`, and `TORCHINDUCTOR_CACHE_DIR` mounted on host disk), capture `EXTEND` and `DECODE` traces after warmup, and parse steady-state source hotspots with optional chip Roofline ceilings:

```bash
STAGE_BIN="$SESSION_SKILLS_DIR/profile-stage-bottlenecks/scripts/stage_trace_inventory.py"

# 1) Warm up, flush radix cache, and capture 4 EXTEND + DECODE steps
python3 "$STAGE_BIN" capture \
  --url http://127.0.0.1:30000 \
  --out-dir "$CACHE_DIR/traces/base_eager" \
  --profile-id base --num-steps 4 --prompt-words 1024 --max-new-tokens 12

# 2) Reconstruct Kineto or MACA python_function stacks + Roofline saveable bounds
python3 "$STAGE_BIN" parse "$CACHE_DIR/traces/base_eager/"*.trace.json* \
  --out-dir "$CACHE_DIR/traces/base_eager/inventory" \
  --rank 0 \
  --hardware-json '{"name":"MetaX-C500","hbm_gbs":1800,"peak_tops":{"BF16":256,"INT8":512}}'
```

Inspect `stage_summary.json` (`steady_device_busy_us`, `exposed_host_or_bubble_gap_us`, `excluded_first_use_us`) and `op_inventory.csv` (`gpu_us`, `pct_stage_busy`, `roofline_floor_us_avg`, `saveable_us_max`, `code_leaf`) to rank bottleneck operators by real saveable microseconds rather than raw kernel count.

### 2. Record Real-Traffic Sublayer Snapshots and Replay Candidates in `<5 s` on 1 GPU

Install the lazy Rank-0 capture hook once (or call `attach_sublayer_capturer(model, ...)` directly), send one representative request so hooks save strided `.pt` bundles and auto-detach, then benchmark candidate kernels on a single idle GPU:

```bash
CAP_BIN="$SESSION_SKILLS_DIR/replay-layer-in-seconds/scripts/layer_capture_replay.py"

# 1) Generate lazy Rank-0 capture sitecustomize.py (auto-detaches after 1 prefill + 1 decode shot)
python3 "$CAP_BIN" install-hook \
  --hook-dir "$SHARED_DIR/capture_hook" \
  --out-dir "$CACHE_DIR/captures" \
  --module-regex "kda|indexer|moe|rmsnorm" \
  --max-per-bucket 1 --max-total 12

# Launch server once with PYTHONPATH="$SHARED_DIR/capture_hook:$PYTHONPATH" FORERSI_LAYER_CAPTURE=1,
# send 1 representative request, and inspect captured buckets and MoE/DSA routing skew:
python3 "$CAP_BIN" list --out-dir "$CACHE_DIR/captures"

# 2) Replay a candidate kernel on 1 idle GPU (<5 s, no TP=8 server or checkpoint reload needed)
CUDA_VISIBLE_DEVICES=0 MACA_VISIBLE_DEVICES=0 python3 "$CAP_BIN" replay \
  --snapshot "$CACHE_DIR/captures/01_model_layers_0_mlp_decode_n4.pt" \
  --target "$CANDIDATE_WORKSPACE/custom_ops/fused_moe.py:candidate_moe_forward" \
  --rtol-cos 1e-3 --atol 2e-2 \
  --peak-bw-gbs 1800 --peak-tops 512
```

Once a candidate passes single-GPU `replay` parity and beats the baseline latency, hot-swap it into the resident full-topology server via `sglang_hot_hook.py apply` and run `fast_eval_gates.py verify` before full traffic sweeps.

## Results and Boundaries

- Measured outcome: On 300k-event MoE `EXTEND` and `DECODE` traces across MetaX C500/C550 (`torch 2.10+maca`) and NVIDIA GPUs, `bisect`-indexed `python_function` containment resolves full source stacks in `~5–8 s` while separating multi-second Triton/TileLang autotuning from steady-state step cost. Replaying captured Rank-0 sublayer and MoE/DSA routing snapshots on 1 GPU cuts per-edit kernel turnaround from `3–15 minutes` (`TP=8` boot) down to `2–4 seconds` while preserving non-contiguous tensor strides and real expert activation skew.
- Trade-offs and boundaries: Single-GPU sublayer replay isolates rank-local compute and HBM traffic; it does not measure cross-GPU `all_reduce` / `all_to_all` link contention, CUDA Graph whole-step capture compatibility, or continuous-batching scheduler interactions. Always treat `layer_capture_replay.py` timings as fast Stage-1 `status="reference"` kernel screening, verify graph recapture and dual-state KL parity on the resident multi-GPU server, and run full-workload `status="valid"` confirmation via `warm_reuse` / `hot_reload` when `ProcessStateGuard` and canonical graph invariants hold clean (or via cached `cold_start` when `cold_restart_required: true` or structural bindings changed).

## References

- Bundled skill scripts: `<session>/runtime/skills/skills/profile-stage-bottlenecks/scripts/stage_trace_inventory.py` and `<session>/runtime/skills/skills/replay-layer-in-seconds/scripts/layer_capture_replay.py`.
- Sibling fast-iteration entries: [in-process-hot-rebinding-and-graph-recapture.md](../compiler-runtime/in-process-hot-rebinding-and-graph-recapture.md), [roofline-hardware-bounds.md](roofline-hardware-bounds.md), and [tiered-reload-fast-startup-and-early-gates.md](../../meta-knowledge/evaluation/tiered-reload-fast-startup-and-early-gates.md).
- External references: [SGLang `dumper.py`, `dump_comparator.py` (DeepGEMM cosine relative diff), and `state_capturer` (`RoutedExpertsCapturer`, `IndexerTopkCapturer`)](https://github.com/sgl-project/sglang), [InferRSI-Serving MACA/CUDA eager stage profiler (`Truth-Ke/InferRSI-Serving`)](https://github.com/Truth-Ke/InferRSI-Serving), and [RSInfer / RSInfer-Ascend operator Roofline & MoE route-replay (`arXiv:2612.05815`)](https://arxiv.org/abs/2612.05815).

<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Replica Recovery Latency Through Sleep-Wake Offload and State Reuse

Tearing down and cold-starting an entire inference engine process from disk wastes minutes re-initializing CUDA contexts, reparsing `safetensors` shards, and recapturing execution graphs whenever multi-model controllers time-share GPUs or optimization harnesses restart candidate servers. Multi-level engine sleep-wake offloading, persistent zero-copy CUDA inter-process communication (IPC) weight daemons, and host-RAM PageCache pre-warming trade host DRAM or sidecar HBM retention for sub-second to single-digit-second restarts. Upstream vLLM, SGLang, NVIDIA Dynamo GPU Memory Service (GMS), and ServerlessLLM establish the exact state-survival contracts, and `warm_weights.py` in `<session>/runtime/skills/skills/cache-compile-and-warm-load/scripts/warm_weights.py` automates shard verification, IPC daemon lifecycle, and PageCache pre-warming.

## Motivation

In serverless inference, reinforcement-learning rollout switching, and iterative engine optimization, operators frequently refer to "warm standby" as though warmth were a single binary state. In reality, terminating a worker process and booting a fresh Python/CUDA server against uncached or network-mounted checkpoint files pays 60 to 300 seconds of Python import, shard deserialization, weight post-processing, and graph capture before serving a single token.

Conversely, naively leaving unmanaged background daemons or `/dev/shm` copies on a multi-GPU host introduces subtle resource traps: a stale weight-cache daemon left running across a `TP=4 -> TP=2, DP=2` topology change holds half the node's HBM hostage and triggers immediate out-of-memory crashes; copying 400 GiB into `/dev/shm` (`Shmem`) locks non-reclaimable tmpfs pages whereas Linux PageCache remains kernel-reclaimable; and pairing zero-copy IPC weights with unsupported quantization formats or sleep offloading fails unless checked upfront.

## Principles and Analysis

Each state-reuse tier eliminates a specific prefix of cold-start work while imposing its own memory and topology invariants:

- Zero-copy GPU IPC weight daemons (`<1 s` weight attach): a lightweight per-GPU sidecar process loads, shards, and post-quantizes weights once in HBM and exports CUDA IPC (or VMM file-descriptor) handles over local Unix sockets. Restarting engine workers alias those device pointers directly with zero extra tensor HBM and zero PCIe or disk I/O, subject to two physical constraints:
  1. Exact sharding fingerprint match: `(model_path, TP, DP, PP, EP, dtype, quantization, dp_attention)` must match between daemon and client; changing sharding geometry requires tearing down the old daemon before spawning the new topology.
  2. Per-GPU CUDA context overhead: each lightweight daemon process reserves roughly `300–600 MiB` of per-GPU CUDA driver context memory. On memory-saturated deployments (`--mem-fraction-static >= 0.92`), account for that context overhead or fall back to host PageCache pre-warming.
- Level-1 and Level-2 sleep-wake (`1–4 s` PCIe DMA wake, zero process restart): suspending a live engine process by moving `W` bytes of finalized GPU weights to pinned host DRAM and unmapping GPU physical pages (`Level 1`) preserves live CUDA contexts and Python state, waking at `W / B_pcie` (for example `40 GiB` at `35 GiB/s` takes `~1.1 s`) at the cost of `W` bytes of host RAM. `Level 2` discards both GPU weights and KV allocations without host copies, requiring explicit weight reload between `wake_up(tags=["weights"])` and `wake_up(tags=["kv_cache"])`.
- Reclaimable Host-RAM PageCache pre-warming (`>35 GB/s` sequential RAM reads across resharding restarts): faulting raw `*.safetensors` files into the Linux kernel page cache via `POSIX_FADV_WILLNEED` + sequential `16 MiB` reads accelerates *every* subsequent restart (even when `TP/DP/EP` sharding changes) without pinning non-reclaimable `Shmem`, provided `/proc/meminfo` `MemAvailable` exceeds roughly `1.3x` the checkpoint footprint.

Recovering active in-flight user streams across replica migration is completely orthogonal to weight restoration: waking or IPC-attaching weights starts with an empty KV pool, and loading modified RL policy weights mathematically invalidates prior KV blocks.

## Method

Use `<session>/runtime/skills/skills/cache-compile-and-warm-load/scripts/warm_weights.py` (`skills/inference/cache-compile-and-warm-load/scripts/warm_weights.py`) to verify checkpoint shards, pre-warm host PageCache once per node, and manage topology-keyed SGLang or vLLM IPC weight daemons across restarts.

### 1. Host-RAM PageCache Pre-Warming (Universal Fallback Across All Engines and Reshards)

Run once at session start (automatically verifies shards, checks `/proc/meminfo` `MemAvailable`, and skips safely if host RAM is tight):

```bash
WARM_BIN="$SESSION_SKILLS_DIR/cache-compile-and-warm-load/scripts/warm_weights.py"
python3 "$WARM_BIN" prewarm-pagecache --model-path "$MODEL_PATH" --threads 12
```

### 2. SGLang Zero-Copy IPC WeightCache Daemon and Memory Occupation APIs

`warm_weights.py sglang-daemon start` verifies that the checkpoint matches SGLang's zero-copy allowlist (unquantized BF16/FP16 or block-wise FP8 with `weight_block_size`), spawns the exact number of daemon groups (`1` when `--enable-dp-attention` is set, otherwise `dp_size` groups offset by `tp * pp`), waits until all `tp * dp * pp` `.ready` socket markers appear, and automatically tears down and respawns the daemon whenever sharding flags change:

```bash
# Start (or reuse if topology signature already matches)
python3 "$WARM_BIN" sglang-daemon start \
  --state-dir "$SHARED_DIR/wc_state" \
  --python-bin /opt/sglang/bin/python \
  --model-path "$MODEL_PATH" --tp 4 --dp 1 --base-gpu-id 0

# Export the printed SGLANG_WEIGHT_CACHE_* templates and pass --weight-cache-mode client:
export SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE="$SHARED_DIR/wc_state/sgl_wc_<sig>_{device_uuid}.sock"
export SGLANG_WEIGHT_CACHE_READY_TEMPLATE="$SHARED_DIR/wc_state/sgl_wc_<sig>_{device_uuid}.ready"
python3 -m sglang.launch_server --model-path "$MODEL_PATH" --tp-size 4 --weight-cache-mode client ...

# Tear down cleanly before switching to a non-IPC topology or releasing GPUs:
python3 "$WARM_BIN" sglang-daemon stop --state-dir "$SHARED_DIR/wc_state"
```

Note on SGLang speculative decoding: some upstream SGLang revisions reject `--weight-cache-mode client` when `--speculative-algorithm` (`NEXTN` / `EAGLE`) is enabled in `model_path_hook.py` because the small draft head is not served by the main IPC daemon. Either allow client draft-head fallback to host PageCache or stop the IPC daemon and rely on `prewarm-pagecache` when testing speculative draft flags. When time-sharing a live SGLang server with another GPU job without exiting, use `POST /release_memory_occupation` and `POST /resume_memory_occupation`.

### 3. vLLM Preload IPC Cache, Sleep-Wake, and Dynamo GMS

```bash
# Start persistent per-GPU vLLM weight daemon once:
python3 "$WARM_BIN" vllm-daemon start \
  --state-dir "$SHARED_DIR/wc_state" \
  --vllm-bin vllm --model-path "$MODEL_PATH" --tp 4

# Launch or restart candidate servers in seconds with zero-copy IPC weights:
vllm serve "$MODEL_PATH" --tensor-parallel-size 4 --load-format ipc_cache ...

# Stop preload daemon when changing TP/PP or ending the session:
python3 "$WARM_BIN" vllm-daemon stop --state-dir "$SHARED_DIR/wc_state"
```

- vLLM sleep-wake (`VLLM_SERVER_DEV_MODE=1`, mutually exclusive with zero-copy `ipc_cache`): `POST /sleep?level=1` offloads weights to pinned CPU RAM and frees KV pages; `POST /wake_up` restores both in `1–3 s`.
- NVIDIA Dynamo GMS (`weight_artifact.py`) and ServerlessLLM live stream handoff: Dynamo GMS snapshots raw aligned GPU allocations alongside external tensor-view metadata (`names, shapes, strides, dtypes`) on the same physical GPU; when migrating an active user request across replicas without external KV blocks, ServerlessLLM replays `[prompt_tokens + snapshot_generated_tokens]` as a fast parallel prefill followed by a micro-replay of final delta tokens so deterministic decoding continues without resampling.

## Results and Boundaries

- Measured outcome: Upstream SGLang and vLLM IPC weight-cache benchmarks and RedRSI-Serve / ServerlessLLM evaluations show that zero-copy CUDA IPC attachment reduces 100–500 GiB checkpoint reload times from `90–500 s` down to `0.5–1.0 s`, Level-1 PCIe sleep-wake restores replicas in `1–3 s`, and `POSIX_FADV_WILLNEED` PageCache pre-warming sustains `>35 GB/s` RAM ingestion across TP/DP resharding restarts.
- Trade-offs and boundaries: Zero-copy IPC ties crash isolation to the weight daemon (if an out-of-bounds kernel corrupts shared weight pages, even though weights are read-only in normal ops, the daemon must be restarted) and forbids `sleep` weight offloading. Level-1 sleep locks `W` bytes of non-swappable host RAM per sleeping replica; packing multiple sleeping models past physical DRAM triggers Linux swap thrashing slower than cold disk reads.

## References

- Bundled skill script: `<session>/runtime/skills/skills/cache-compile-and-warm-load/scripts/warm_weights.py` (`skills/inference/cache-compile-and-warm-load/`).
- [vLLM Preload / `ipc_cache` and Sleep Mode guides](https://docs.vllm.ai/en/latest/features/sleep_mode/) and [`vllm/model_executor/model_loader/weight_cache/ipc_loader.py`](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/model_executor/model_loader/weight_cache/ipc_loader.py).
- [SGLang Weight Cache Daemon (`sglang/srt/weight_cache/daemon.py`)](https://github.com/sgl-project/sglang).
- [NVIDIA Dynamo GPU Memory Service (GMS) (`weight_artifact.py`)](https://github.com/ai-dynamo/dynamo/blob/7708f041a965e35374af976ab8ad610b95374af/lib/gpu_memory_service/v1/snapshot/weight_artifact.py) and [ServerlessLLM (arXiv:2401.14351v1)](https://arxiv.org/html/2401.14351v1).

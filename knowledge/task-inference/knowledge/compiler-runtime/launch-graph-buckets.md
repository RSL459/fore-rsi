<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Launch Overhead with Workload-Aware Graph Bucketing

During small-batch autoregressive decode, individual GPU kernels often execute in just a few microseconds, leaving wall-clock step latency dominated by Python dispatch and CUDA driver submission gaps unless the step is replayed as a captured CUDA Graph. Tailoring captured batch-size buckets and full-versus-piecewise capture modes to the live token and speculative-verify distribution minimizes both dummy padding arithmetic and captured graph memory overhead. This entry is backed by source and architecture analysis of vLLM v0.31.0's CUDA Graph dispatcher and PyTorch v2.14 CUDA Graph Trees.

## Motivation

Consider decoding a 7B or 70B transformer at small to moderate concurrency (1 to 32 active sequences) on fast H100 or B200 GPUs. With weights cached or streamed at multi-terabyte-per-second HBM bandwidth, an individual RMSNorm, RoPE, or narrow GEMM kernel finishes on the GPU in 2 to 10 microseconds, faster than the Python interpreter and CUDA user-space driver can prepare and enqueue the next kernel (`5–15 µs` per launch across hundreds of kernels per token step). Without graph capture, an Nsight Systems timeline shows a comb of tiny GPU spikes separated by wide empty gaps where GPU Streaming Multiprocessors (SMs) sit completely idle waiting for the host CPU.

CUDA Graph replay collapses hundreds of individual host kernel launches into a single `cudaGraphLaunch` driver call, eliminating those CPU gaps. However, every captured CUDA Graph freezes fixed tensor shapes and launch grid dimensions at capture time, while live continuous-batching engines step through constantly changing token counts, request geometries, multi-token speculative verification widths, and active low-rank adaptation (LoRA) states. Naive bucketing hits two opposing walls: capturing every single integer token count and request-count permutation explodes server startup time and consumes gigabytes of per-graph HBM workspace (stealing memory from the KV cache), whereas using a few coarse power-of-two buckets pads a 33-token batch all the way up to 64 tokens, wasting nearly half of every layer's compute on discarded dummy padding rows.

## Principles and Analysis

Because a captured CUDA Graph replays immutable kernel grid sizes and buffer pointers, mapping an actual step of `b` live tokens onto a captured bucket of size `B >= b` requires padding `B - b` dummy token slots into static input buffers and discarding their outputs afterward. Effective step time is therefore governed by:

```text
T_step(b -> B) = T_gpu_compute(B) + T_graph_launch_and_metadata
```

Maximizing "CUDA Graph hit rate" in isolation is a classic trap:

- Excessively coarse buckets (`B >> b`) achieve a 100% graph hit rate while pushing `T_gpu_compute(B)` across Tensor Core tile boundaries (for example, jumping from 64 rows to 128 rows doubles tile waves in compute-sensitive projections or MoE layers).
- Excessively dense bucket grids inflate graph handle storage, kernel descriptor tables, and unshared workspace tails, displacing KV cache blocks and causing sequence preemption under long-context load.
- Most importantly, optimal bucket spacing follows the distribution of engine-step flattened token counts, not raw client concurrency `C` alone. Under speculative decoding with `K` draft tokens per request, `C = 8` concurrent requests actually execute `8 * (K + 1)` verification tokens per step (for instance `40` tokens at `K = 4`), shifting the hot operating region entirely away from `b = 8`.

## Method

Workload-aware graph dispatch pairs token-count bucket tables with dual `FULL` and `PIECEWISE` capture descriptors matched to attention backend capabilities.

### Design

Upstream vLLM v0.31.0 (`cudagraph_dispatcher.py`) organizes captured graphs around two complementary capture modes keyed by runtime batch descriptors:

- `FULL` graph capture: records the entire model forward pass (including attention kernels) inside one monolithic CUDA Graph for minimal CPU dispatch overhead. Because attention kernels depend on batch structure metadata, `FULL` keys incorporate padded token count alongside request-geometry attributes (such as uniform query-tokens-per-request during speculative decode) and active LoRA state.
- `PIECEWISE` graph capture: partitions the model at dynamic attention or custom-op boundaries (`torch.compile` piecewise subgraphs), capturing all dense linear, norm, rotary, and MoE blocks per padded token bucket while running variable-shape attention eagerly in between. Because dense token-wise blocks depend only on flattened token count `B` (and active LoRA state) rather than how those `B` tokens divide across requests, `PIECEWISE` keys relax request-count uniformity, covering mixed chunked-prefill-plus-decode steps and ragged speculative steps with a single compact 1D bucket table (such as `1, 2, 4, 8, 16, 24, 32, ...`).

Valid capture keys are initialized only after probing the selected attention backend, hybrid Mamba/SSM layer presence, and compiler configuration; operations fundamentally incompatible with stream capture route cleanly to `PIECEWISE` or eager execution rather than adding futile extra buckets.

### Implementation

At startup, the dispatcher builds a `O(1)` lookup table mapping every live token count `b <= max_capture_size` up to its smallest covering bucket `B`, pre-warms shared memory pools, and records registered keys. On each engine step, runtime dispatch proceeds in strict priority order:

```text
if cudagraph_mode == NONE or batch.num_tokens > max_capture_size:
    return execute_eager(batch)

B = bucket_table[batch.num_tokens]
pad_static_input_buffers(batch, target_tokens=B)
desc = BatchDescriptor(num_tokens=B, req_uniformity=batch.uniformity, has_lora=batch.has_lora)

if desc in registered_full_keys:
    update_attention_metadata_in_static_buffers(batch, B)
    return replay_full_cudagraph(desc)

relaxed_desc = desc.relax_for_piecewise()
if relaxed_desc in registered_piecewise_keys:
    return execute_piecewise_cudagraphs_with_eager_attention(relaxed_desc, batch)

return execute_eager(batch)
```

Note that `FULL` graph wrappers bind directly to static attention-metadata tensor addresses (block tables, `cu_seqlens`, slot mappings); callers must update those buffers strictly within the recorded `BatchDescriptor` contract, because changing request-count geometry arbitrarily beneath a `FULL` replay reads stale or out-of-bounds attention metadata.

## Results and Boundaries

- Measured outcome: Replaying `FULL` or `PIECEWISE` CUDA Graphs in vLLM v0.31.0 collapses hundreds of per-layer Python/driver kernel launches per decode step into one `cudaGraphLaunch` (for `FULL`) or `2 * L + 1` subgraph launches alongside eager attention (for `PIECEWISE`), eliminating host launch starvation on microsecond-scale decode steps while denser fine-grained buckets at low token counts (`1..32`) and coarser steps (`+16` or `+32`) at higher token counts cap padding overhead without exhausting HBM.
- Trade-offs and boundaries: Over-provisioning high-token capture buckets (`B = 1024, 2048, ...`) rarely helps because large prefill kernels are already GPU-compute-bound (making a few microseconds of CPU launch latency negligible) while holding large graph memory footprints that shrink available KV cache blocks. In multi-step speculative decoding, two specialized graph architectures avoid combinatorial bucket explosion altogether:
  1. Capturing the complete multi-round `draft -> verify -> accept/commit` superstep inside a single device-resident cycle graph eliminates intermediate `.cpu()` / `cudaEventSynchronize` host round-trips between draft rounds.
  2. Sharing a static single-row/ragged draft workspace across heterogeneous per-request speculative draft widths avoids `O(K^B)` combinatorial `BatchDescriptor` graph-memory blowup when concurrent requests propose different numbers of draft tokens.

## References

- [vLLM v0.31.0 CUDA Graphs architecture guide](https://docs.vllm.ai/en/v0.31.0/design/cuda_graphs/): `FULL` vs. `PIECEWISE` capture modes, memory-pool sharing, and attention-backend compatibility matrix.
- [vLLM `cudagraph_dispatcher.py` at `db9527a`](https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/v1/cudagraph_dispatcher.py): `BatchDescriptor` key lattice, token-bucket padding map, LoRA dispatch rules, and `FULL -> PIECEWISE -> EAGER` fallback order.
- [PyTorch v2.14 CUDA Graph Trees guide](https://github.com/pytorch/pytorch/blob/v2.14.0/docs/source/user_guide/torch_compiler/torch.compiler_cudagraph_trees.md): concrete-shape graph recording and shared memory-pool lifetimes.

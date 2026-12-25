<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Startup Cost Through Sharded Checkpoints and Pipelining

When every tensor-parallel or expert-parallel worker independently reads and slices a monolithic model checkpoint at startup, cluster storage traffic and host CPU conversion work multiply by the parallel world size. Pre-sharding checkpoints into exact rank-local runtime layouts (paired with pipelined storage-to-DRAM-to-GPU transfers) shrinks cold weight loading down to true per-rank byte volume. Analytical startup-pipeline bounds, ServerlessLLM evaluations, and upstream vLLM `ShardedStateLoader` source analysis clarify both the startup savings and topology-binding constraints.

## Motivation

Having model weights already downloaded on a local or shared disk does not mean a multi-GPU replica can start serving immediately. During standard cold startup, an inference engine must still parse multi-file shard manifests, instantiate model layers, read raw weight tensors from disk, fuse or slice matrices across parallel ranks, cast or quantize layouts for target kernels, copy parameters to GPU high-bandwidth memory (HBM), and run kernel warmup and CUDA Graph capture.

With a standard monolithic Hugging Face checkpoint, launching a 4-GPU or 8-GPU tensor-parallel (TP) replica causes every rank process to open the same shared shard files, read full unsharded matrices across the filesystem, discard three-quarters or seven-eighths of the bytes in Python, and run identical QKV/MLP fusion transforms on host CPUs. On shared network mounts or multi-replica node boots, that redundant I/O amplification saturates storage bandwidth and stretches cold starts dramatically.

## Principles and Analysis

For a checkpoint containing `W` bytes read sequentially at storage bandwidth `B_storage`, unpipelined weight loading pays `T_read = W / B_storage` on top of CPU slicing/transformation, host-to-device (H2D) DMA copies, and post-load runtime preparation. Overlapping aligned chunk reads, host staging, and H2D DMA inside a true multi-stage pipeline compresses steady-state per-chunk time from the sum of stage durations down toward `max(T_chunk_read, T_chunk_stage, T_chunk_H2D)`, leaving initial pipeline fill, final drain, and non-weight startup phases (such as JIT compilation and CUDA Graph capture) exposed.

Consider a concrete `TP = 4` deployment loading a `40 GiB` dense checkpoint. When four uncoordinated workers read full unsharded matrices before slicing their local columns or rows, aggregate filesystem read volume can reach `4 * 40 = 160 GiB` alongside `4x` host CPU parsing. Pre-converting the model once into four rank-local runtime shards reduces each worker's read volume to roughly `10 GiB` (`40 GiB` aggregate across all four ranks) and eliminates startup slicing and QKV/gate-up concatenation entirely. Exact byte savings depend on architecture details: replicated layer norms, token embeddings, router gates, Mixture-of-Experts (MoE) expert replication, alignment padding, and quantization metadata stay larger than `W / TP`.

## Method

Move topology-dependent slicing, tensor fusion, and layout preparation offline into a one-time checkpoint build step so recurring replica cold starts execute direct, aligned rank-local copies into pre-allocated model parameters. Pair pre-sharded files with chunked I/O pipelining so storage reads and PCIe DMA overlap cleanly. Keep deployment metadata explicit: because rank-local shard filenames typically encode `(tp_rank, pp_rank)` indices without embedding resharding algebra, the serving orchestrator must bind each pre-sharded artifact strictly to the exact `(model_revision, dtype, tp_size, pp_size)` topology that generated it.

In vLLM, `ShardedStateLoader` (`sharded_state_loader.py`) implements this direct rank-local save-and-load lifecycle in five steps:

1. Instantiate the model once under the target tensor-parallel and pipeline-parallel (`TP/PP`) configuration and enumerate its finalized runtime parameter tensors.
2. Filter out parameter aliases and overlapping tensor subviews before serializing rank-local `safetensors` files so shared underlying storage slabs are never written twice to disk.
3. During replica startup, resolve and open exclusively the shard files matching the worker's own `tp_rank` (and `pp_rank` when pipeline parallelism is active).
4. Stream each pre-sliced tensor directly into its matching pre-allocated model parameter (or valid parameter subview), failing fast if any required parameter key is missing.
5. Run remaining model-specific post-load hooks, KV cache profiling, and CUDA Graph capture before accepting traffic.

Understand what `ShardedStateLoader` intentionally omits: it does not perform arbitrary on-the-fly weight quantization or dynamic `TP` resharding at load time. Those transformations (along with Hugging Face fused-layer name translation and dynamic MoE expert-load-balancing shard filtering) remain owned by `DefaultModelLoader` (`default_loader.py`). Complementary systems target adjacent layers: ServerlessLLM packs rank weights into page-aligned binary chunks with an explicit offset index for direct pinned-DMA pipelining, vLLM's `ModelExpress` loader (`modelexpress_loader.py`) streams pre-initialized tensors across warm GPU peers, and NVIDIA Dynamo's GPU Memory Service (`weight_artifact.py`) snapshots raw GPU memory allocations rather than named `safetensors` dicts.

## Results and Boundaries

- Measured outcome: Source analysis of vLLM's `ShardedStateLoader` and `DefaultModelLoader` together with ServerlessLLM's aligned-chunk startup benchmarks confirms that rank-local pre-sharding eliminates up to `(TP - 1) / TP` of redundant cross-rank file I/O and host CPU tensor-slicing overhead on partitioned linear layers, while chunk pipelining hides H2D copy latency behind sequential disk reads.
- Trade-offs and boundaries: Pre-sharded checkpoints multiply artifact storage across distinct `(TP, PP, dtype)` deployment variants and cannot be reused directly if an autoscaler switches a model from `TP = 2` to `TP = 4` without running an explicit resharding job (renaming files corrupts tensor shapes). Finally, accelerating weight loading reduces only the weight-ingestion slice of process-to-first-token startup; TorchInductor compilation, FlashInfer/Cutlass autotuning, and CUDA Graph capture must be cached independently, and KV cache persistence layers (such as LMCache or Mooncake KV pools) do not bypass model weight installation.

## References

- [vLLM DefaultModelLoader implementation (commit 6849ca69)](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/model_executor/model_loader/default_loader.py)
- [ServerlessLLM: Low-Latency Serverless Inference for Large Language Models (arXiv:2401.14351v1)](https://arxiv.org/html/2401.14351v1)
- [vLLM ShardedStateLoader rank-local checkpoint loader (commit 6849ca69)](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/model_executor/model_loader/sharded_state_loader.py)
- [vLLM ModelExpress peer loader wrapper (commit 6849ca69)](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/model_executor/model_loader/modelexpress_loader.py)
- [NVIDIA Dynamo GPU Memory Service (GMS) weight artifact implementation (commit 7708f041)](https://github.com/ai-dynamo/dynamo/blob/7708f041a965e35374af976ab8ad610b9537e3bc/lib/gpu_memory_service/v1/snapshot/weight_artifact.py)

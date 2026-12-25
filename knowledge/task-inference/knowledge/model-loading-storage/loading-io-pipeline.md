<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Balance Checkpoint Loading Speed and Memory Across Mmap, Pinned Staging, and Parallel I/O

Cold checkpoint loading traverses storage reads, OS page cache or pinned host staging, tensor slicing, and PCIe host-to-device (H2D) transfers, where lazy memory mapping (`mmap`) over network filesystems stalls on thousands of small random page faults while unbounded parallel readers exhaust host DRAM. Matching sequential buffered or direct I/O and completion-ordered pinned ring buffers to filesystem topology and PCIe bandwidth maximizes weight-loading speed within predictable host memory limits. Upstream vLLM loader source analysis and ServerlessLLM benchmark evaluations establish the throughput-versus-memory trade-offs across each I/O path.

## Motivation

Loading a 70B to 405B parameter checkpoint is often the single longest phase of replica cold start. By default, Python `safetensors` loaders open checkpoint files with `mmap`, letting model layers slice weight tensors lazily on demand without copying the entire file upfront. While `mmap` feels instantaneous on a warm local Linux page cache, touching scattered tensor offsets on a cold network filesystem (such as NFS, Lustre, or FUSE object-store mounts) triggers serialized 4 KB–128 KB demand-page faults that leave multi-gigabyte-per-second storage and PCIe links mostly idle.

Attempting to fix slow `mmap` reads simply by spawning eight eager multi-threaded shard readers per GPU rank swings into the opposite failure: all eight processes materialize full shard dictionaries in pageable RAM simultaneously, triggering Linux out-of-memory kills or starving co-located workloads without even accelerating a shared storage mount. Similarly, allocating pinned (`cudaMallocHost`) buffers unlocks asynchronous DMA copies to the GPU, yet pinning tens of gigabytes permanently steals non-reclaimable physical RAM from key-value (KV) cache offloading and RDMA registration pools.

## Principles and Analysis

Each checkpoint I/O mechanism changes a distinct stage of the storage-to-DRAM-to-HBM pipeline:

- Lazy `mmap` reading maps virtual address ranges to file offsets and faults pages in only as parameter installers touch them. Even when pages already sit in warm OS RAM, `mmap` is never a direct storage-to-GPU transfer, the CPU or CUDA runtime must still stage data from pageable cache into DMA-capable buffers before copying across PCIe into GPU high-bandwidth memory (HBM).
- Eager buffered reading streams an entire shard sequentially from storage before yielding individual tensors, replacing random network page faults with large sequential reads at the cost of holding the whole CPU shard dictionary in resident memory. Spawning `k` reader threads increases queue depth (`iodepth`) against high-latency object or parallel storage, yet cannot exceed a shared disk or NIC's aggregate bandwidth ceiling while multiplying peak host RAM by `k`.
- Bounded pinned-buffer pipelining recycles a fixed ring of `number_of_buffers` pinned chunks of `buffer_size` bytes: a reader thread fills a free pinned buffer from disk, enqueues an asynchronous `cudaMemcpyAsync` H2D transfer with a CUDA completion event, and returns the buffer to the free ring strictly after that event completes. To keep a pipeline running at throughput `B` (`bytes/s`) across stage latency `t` without bubble starvation, in-flight capacity `number_of_buffers * buffer_size` needs roughly `B * t` bytes (a Little's Law sizing guide rather than a fixed universal constant).

GPUDirect Storage (GDS) eliminates host-DRAM bounce copies only when the storage filesystem, NVIDIA `cuFile` kernel driver, PCIe topology, and loader library (such as `fastsafetensors`) all support direct DMA; otherwise, GDS loaders automatically fall back to host-staged buffered reads.

## Method

Architect weight loading as a bounded producer-consumer pipeline tuned to the deployment's storage tier and host RAM budget. Keep OS page-cache prefetching distinct from pinned DMA staging: sequential file prefetching warms reclaimable Linux page cache ahead of lazy `mmap` iteration on high-latency network mounts, whereas small pinned ring buffers feed asynchronous PCIe DMA without locking entire checkpoints in non-pageable RAM. Whenever a custom streaming reader recycles internal staging buffers across iterations, yielded CPU views must either finish their H2D copy before buffer release or hand out independent owned copies so downstream weight post-processing never reads overwritten bytes.

In vLLM (`weight_utils.py`, `default_loader.py`, and `runai_streamer_loader.py`), alternative reader strategies follow explicit ownership and compatibility rules:

1. Lazy versus eager `safetensors` iteration: lazy mode opens memory-mapped slices on demand, whereas eager mode reads full shard tensors into CPU memory upfront to enforce sequential file access.
2. Network-aware page-cache prefetch: before iterating tensors, vLLM's automatic prefetch check detects recognized network filesystem types and verifies sufficient free host RAM before issuing sequential page-cache read-ahead.
3. Multithreaded shard iteration: `DefaultModelLoader` provides a concurrent multi-shard iterator to overlap file reads, and explicitly rejects combining that multithreaded iterator with non-default `safetensors` loading strategies to prevent unmanaged memory multiplication.
4. External streaming and GDS paths: vLLM's Run:ai streamer loader (`runai_streamer_loader.py`) delegates bounded concurrent file or S3 byte streaming (`concurrency` and memory-limit controls) to its C++ engine; `InstantTensor` yields owned tensor copies so parameters remain safe when loader buffers recycle; and `fastsafetensors` selects either true GDS direct DMA or host-buffered fallback depending on `cuFile` availability.

When implementing a custom pinned-pool loader (following ServerlessLLM's pipeline design), pop an idle buffer from the bounded pool, issue sequential aligned `pread` / `O_DIRECT` chunks into it, launch `cudaMemcpyAsync` onto a dedicated load stream, record a `cudaEvent_t`, and recycle the slot only after `cudaEventQuery` / `cudaStreamWaitEvent` confirms device arrival.

## Results and Boundaries

- Measured outcome: Upstream vLLM loader analysis and ServerlessLLM storage-pipeline evaluations demonstrate that replacing cold-network lazy `mmap` page faults with sequential prefetching, bounded parallel streamers, or completion-ordered pinned ring buffers raises effective checkpoint ingestion from tens of megabytes per second to multi-gigabyte-per-second storage and PCIe ceilings while capping per-node pinned RAM to a few hundred megabytes.
- Trade-offs and boundaries: Storage threads and pinned DMA buffers solve orthogonal bottlenecks, adding disk reader threads does not eliminate pageable-to-pinned CPU copy overhead on `mmap` tensors, and adding pinned buffers cannot speed up an already saturated network mount. Finally, heavy on-CPU weight transformations (such as Python-loop slicing or runtime quantization casting) can shift startup back to a host-CPU bottleneck even after storage and H2D I/O are fully pipelined.

## References

- [vLLM weight loading and filesystem prefetch utilities (commit 6849ca69)](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/model_executor/model_loader/weight_utils.py)
- [vLLM DefaultModelLoader shard iteration implementation (commit 6849ca69)](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/model_executor/model_loader/default_loader.py)
- [vLLM Run:ai model streamer loader integration (commit 6849ca69)](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/model_executor/model_loader/runai_streamer_loader.py)
- [ServerlessLLM: Low-Latency Serverless Inference for Large Language Models (arXiv:2401.14351v1)](https://arxiv.org/html/2401.14351v1)

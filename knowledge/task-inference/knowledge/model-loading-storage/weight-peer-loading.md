<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Replica Weight-Loading Cost Through Peer Broadcast and Shared-Store Reuse

Booting new inference replicas simultaneously against a shared network filesystem or object store saturates storage links for tens of seconds even when identical already-transformed weights sit live in neighboring GPUs' high-bandwidth memory (HBM). Streaming finalized runtime tensors peer-to-peer over RDMA or NVLink via the NVIDIA Inference Transfer Library (NIXL) (backed by ordered fallback to local caches and shared stores) offloads scale-out fan-out onto high-speed cluster interconnects. Analytical transfer bounds and upstream source analysis of NVIDIA ModelExpress, vLLM, Mooncake, and Dynamo GPU Memory Service (GMS) define the latency gains and layout-verification contracts.

## Motivation

During an elastic scale-up burst, ten newly scheduled replicas of a 70B or 405B model often launch at the exact same second and pull the same multi-hundred-gigabyte checkpoint from a central NFS mount or S3 bucket. Shared storage ingress quickly collapses into a per-replica trickle, stretching cold-start times right when user queues need relief, despite the fact that dozens of active GPU workers in the same rack already hold those exact model parameters initialized in HBM.

At the same time, "loading weights from a warm source" covers three fundamentally different mechanisms that often get conflated: pulling raw checkpoint files from a shared DRAM/SSD cache, streaming already-sliced runtime tensors directly from a live GPU peer, and restoring raw GPU memory-allocator byte snapshots. Simply copying bytes from a reachable peer IP without verifying checkpoint revision, rank sharding geometry, quantization layout, and source memory lifetime either silently corrupts model outputs or crashes active inference on the donor replica.

## Principles and Analysis

Compare what startup work each warm source actually removes:

- A shared or node-local file cache skips slow remote object-store downloads, yet every booting rank must still parse `safetensors` headers, slice shards, run weight fusion or quantization transforms, and DMA tensors across PCIe.
- A live runtime-tensor peer (such as ModelExpress over NIXL) transfers already-sliced, already-transformed device parameters directly from donor HBM to target HBM, bypassing both storage reads and CPU weight conversion whenever tensor names, shapes, data types, tensor/pipeline-parallel (`TP/PP`) coordinates, and kernel layouts match identically.
- A raw GPU memory allocation artifact (such as Dynamo GMS) copies aligned raw allocator slabs without named tensor structure, requiring external view-reconstruction metadata to bind PyTorch parameters. None of these weight-transfer paths restores active request key-value (KV) caches or captured CUDA Graphs.

Consider an illustrative single-rank startup requiring `10 GiB` of finalized runtime weights. Streaming directly from a rack peer over an effective `40 GiB/s` RDMA or NVLink path yields a `250 ms` raw payload floor, compared with a `2.0 s` floor from a `5 GiB/s` network file share, before counting coordinator discovery, NIXL memory registration, donor synchronization, post-copy finalization, and graph warmup. Keep fan-out contention in mind: if four booting targets pull simultaneously from a single live donor GPU, they split that donor's outbound NIC/NVLink bandwidth four ways (`~1.0 s` floor) and contend directly with the donor's live decode HBM and network traffic unless fan-out concurrency is throttled or organized into a broadcast tree.

## Method

Decouple lightweight control-plane peer discovery from high-bandwidth data-plane transfers: a metadata coordinator matches booting workers against healthy, layout-compatible donor peers (or warm file caches), while actual tensor payloads travel directly peer-to-peer over NIXL without funneling gigabytes through the coordinator. Enforce strict donor memory pinning while reads are in flight and atomic target cleanup on partial failures so fallback attempts never see half-written parameters.

Verify full runtime identity before accepting a donor peer: model checkpoint revision, complete tensor manifest (names, shapes, strides, dtypes), parallel rank coordinates (`tp_rank`, `pp_rank`, `ep_rank`), kernel packing format, and live donor incarnation ID must all match.

In NVIDIA ModelExpress (`ARCHITECTURE.md` and `modelexpress/engines/vllm/loader.py`, integrated natively into vLLM via `modelexpress_loader.py`), replica weight loading executes a deterministic, eligibility-ordered fallback chain:

1. Query the ModelExpress coordinator for a live, layout-compatible donor peer, fetch its verified tensor manifest, allocate and register target GPU parameter buffers, and pull tensors directly across NIXL RDMA/NVLink.
2. Hold donor memory leases valid until NIXL hardware completion confirms every tensor arrived, then run engine-specific post-load parameter binding.
3. If no compatible live peer is available (or if a handled transport error aborts transfer) cleanly reset any partial target state so mixed bytes never survive, then fall through eligible strategies in strict order: ModelExpress server cache, `InstantTensor`, `ModelStreamer`, GPUDirect Storage (GDS), and finally engine-native disk loading.
4. On clusters without a shared POSIX filesystem mount, file-cache streaming reconstructs a coherent local file snapshot before invoking file-based fallback loaders.

Distinguish adjacent upstream components accurately: Mooncake's weight-management subsystem (`weight-management.md`) implements publication/revision metadata, distributed leases, and high-availability coordinator recovery rather than a drop-in end-to-end vLLM weight loader, while NVIDIA Dynamo's GMS (`weight_artifact.py`) restores raw aligned device allocations rather than named, self-describing tensor manifests.

## Results and Boundaries

- Measured outcome: Upstream architectural analysis across ModelExpress, vLLM, Mooncake, and Dynamo GMS alongside analytical bandwidth floors (`250 ms` at `40 GiB/s` peer fabric versus multi-second shared-storage bottlenecks per `10 GiB` shard) demonstrates that peer-to-peer runtime-tensor broadcast eliminates both shared-storage congestion collapses during fleet scale-out and redundant per-replica CPU `safetensors` conversion work.
- Trade-offs and boundaries: Unthrottled peer pulls from an actively serving donor replica can degrade that donor's inter-token decode latency and P/D KV-transfer tail, requiring donor concurrency caps or tree fan-out. Furthermore, fast peer payload transfer does not skip post-load CUDA Graph capture or kernel warmup, and falling back cleanly to native file loading preserves availability while reverting startup latency back to storage-bound cold-boot speeds, monitoring must track which tier actually satisfied each boot rather than only logging overall load success.

## References

- [NVIDIA ModelExpress peer weight-distribution architecture (commit db0cbce9)](https://github.com/ai-dynamo/modelexpress/blob/db0cbce97184d9135d35c7290711f3053b220b6a/docs/ARCHITECTURE.md)
- [ModelExpress vLLM strategy-chain loader implementation (commit db0cbce9)](https://github.com/ai-dynamo/modelexpress/blob/db0cbce97184d9135d35c7290711f3053b220b6a/modelexpress_client/python/modelexpress/engines/vllm/loader.py)
- [vLLM native ModelExpress loader wrapper (commit 6849ca69)](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/model_executor/model_loader/modelexpress_loader.py)
- [Mooncake reshard weight-management metadata and lease design (commit 342c8aee)](https://github.com/kvcache-ai/Mooncake/blob/342c8aeece6b4eefb76c6b8b31ccfac8dde07aa3/docs/source/design/mooncake-reshard/weight-management.md)
- [NVIDIA Dynamo GPU Memory Service (GMS) weight artifact implementation (commit 7708f041)](https://github.com/ai-dynamo/dynamo/blob/7708f041a965e35374af976ab8ad610b9537e3bc/lib/gpu_memory_service/v1/snapshot/weight_artifact.py)

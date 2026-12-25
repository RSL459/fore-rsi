<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Multimodal TTFT Through Adaptive Encoder Microbatching

In live vision-language serving, visual encoding sits directly on the critical path before language prefill, creating a sharp conflict between GPU utilization and first-token responsiveness under bursty request arrivals. Separating vision encoder execution from the language model and dispatching image microbatches with arrival-rate and age bounds raises encoder throughput without stalling early arrivals behind unfilled fixed batches. This entry is backed by published system benchmarks from EAServe and source analysis of vLLM's disaggregated encoder and cache-management subsystem.

## Motivation

Suppose an online assistant serves a vision-language model (VLM) such as LLaVA-v1.6-34B, where user prompts arrive irregularly with one or several high-resolution photographs attached. Before the language decoder can emit its first response token, measured as time to first token (TTFT), each raw image must pass through CPU preprocessing, run through a vision transformer (ViT) encoder to produce thousands of visual embeddings, and arrive in the prefill worker's GPU memory. Even when the underlying ViT attention kernel is well optimized, end-to-end TTFT frequently spikes under uneven traffic because queueing, batch formation, and embedding transport dominate wall-clock delay.

Naive encoder scheduling hits a wall at both extremes. If the server dispatches every preprocessed image to the ViT immediately as a batch of one, repeated small kernel launches underutilize GPU streaming multiprocessors (SMs) and create a backlog as arrival rates climb. Conversely, if the server waits to accumulate a large fixed batch (such as 16 images) before launching the encoder, periods of light or bursty traffic leave the oldest request sitting idle in the queue while its TTFT budget burns away. Disaggregating the encoder onto its own execution loop and pairing it with adaptive, deadline-bounded microbatching resolves this dilemma by forming full batches during bursts while flushing partial batches promptly when traffic slows or a waiting request approaches its age ceiling.

## Principles and Analysis

Adaptive microbatching triggers an encoder launch as soon as any one of three conditions holds:

1. Capacity reached: the ready queue holds enough preprocessed items to fill the target encoder microbatch size, maximizing kernel occupancy and amortizing launch overhead during traffic bursts.
2. Arrival-gap timeout: an exponentially smoothed estimate of recent inter-arrival times indicates that waiting for the next image would likely cost more idle delay than launching the current partial batch immediately.
3. Oldest-item age limit: the earliest queued image reaches a hard waiting deadline, bounding worst-case queueing delay regardless of arrival statistics.

Adjusting dispatch timing leaves model weights, image resolution, and numerical outputs untouched. However, separating encoder execution from language prefill exposes cross-worker embedding transfer volume as a first-class system cost. If an encoded image produces `V` visual tokens projected to decoder hidden width `d` at `b` bytes per element, the raw payload size is `V * d * b`. For a high-resolution input yielding `V = 4096` visual tokens at width `d = 3584` in 2-byte BF16/FP16 (`b = 2`), a single image embedding occupies 28 MiB before transport framing. Reusing cached encoder outputs eliminates ViT compute, yet if those embeddings reside on a remote encoder node, moving 28 MiB per image over the network still consumes substantial bandwidth unless pipelined with ongoing encoding.

## Method

The serving pipeline decouples CPU image preprocessing, GPU vision encoding, asynchronous embedding transport, and language prefill so each stage advances without blocking on unrelated requests.

### Design

Only items whose CPU decoding and tensor normalization have already finished enter the encoder dispatch queue, preventing slow host image decompression from holding up ready GPU microbatches. Every queued tensor carries its parent request identifier and multimodal slot index so a single request containing multiple images (or images split across consecutive microbatches) reassembles cleanly in original prompt order before prefill runs. Once an encoder microbatch completes, the worker publishes completion descriptors and starts asynchronous device-to-device or remote RDMA/TCP transfers immediately, allowing the ViT to begin the next microbatch while prior embeddings are still in flight.

Inside the prefill engine's encoder cache manager, active request reference counts are tracked separately from physical memory eviction. Finishing a prefill step decrements the reference count and marks the embedding slot reclaimable rather than freeing memory eagerly, enabling zero-copy hits if a follow-up turn references the same image before space is needed. If a new turn re-acquires an item during the same scheduling pass, pending eviction notifications are suppressed; on request cancellation, references drop immediately, though backing buffers remain pinned until any in-flight DMA or network transfer retires safely.

### Implementation

The core dispatch, transfer, and prefill handoff loop follows this structure:

```text
on preprocessed item ready:
    enqueue(request_id, item_position, image_tensor, arrival_time)
update smoothed arrival_rate from recent arrival timestamps

if queue_full(queue, encoder_capacity) or idle_gap_exceeded(arrival_rate) or oldest_age(queue) >= age_limit:
    batch = pop_compatible_ready_items(queue, encoder_capacity)
    embeddings = run_vision_encoder(batch.tensors)
    descriptors = publish_embeddings(embeddings, batch.request_ids, batch.positions)
    start_async_transfer(descriptors, prefill_worker_targets)

for request in waiting_prefill_requests:
    if all_transfers_complete(request):
        bind_embeddings_in_prompt_order(request)
        schedule_language_prefill(request)
```

Standard released VLM checkpoints and image processors run unmodified. EAServe's paper describes CUDA stream management, NIXL transfer primitives, and `libsmctrl` SM partitioning without linking a public repository. Upstream vLLM implements disaggregated vision/audio encoding via pluggable connectors (`ExampleConnector` for shared-storage testing and `ECMooncakeConnector` for TCP or RDMA transport) paired with `EncoderCacheManager` in `vllm/v1/core/encoder_cache_manager.py`; its documented audio disaggregation currently covers standalone audio inputs rather than interleaved video-plus-audio tracks.

## Results and Boundaries

- Measured outcome: In EAServe's controlled LLaVA ablation adding batch-8 encoder microbatching to Dynamo, request throughput increases from 0.75 to 1.09 requests/s and mean TTFT drops from 367.4 ms to 112.1 ms, while mean time per output token (TPOT) rises from 179 ms to 411 ms when downstream prefill and decode share resources without isolation. Across EAServe's full eight-GPU testbed (8x NVIDIA RTX 6000 Ada 48GB serving LLaVA-v1.6-34B under 1–5 requests/s Poisson arrivals), moderate-SLO goodput reaches 1.93 requests/s compared to 1.11 requests/s on vLLM and 0.95 requests/s on Dynamo.
- Trade-offs and boundaries: EAServe's full-system goodput gain reflects joint worker allocation, partial prefill offloading, and hardware SM partitioning alongside adaptive microbatching rather than microbatch timing alone. Accelerating encoder dispatch shifts pressure downstream: bursty deliveries of large multi-thousand-token visual batches can still saturate interconnect links, exhaust prefill embedding buffers, or contend with active decode iterations (inflating TPOT) unless prefill admission and transfer memory are bounded concurrently.

## References

- [EAServe, arXiv:2609.31551v1](https://arxiv.org/html/2609.31551v1) (September 2026): adaptive encoder microbatching triggers, transfer overlap, and LLaVA-v1.6-34B benchmark evaluations (no public author repository linked in v1).
- [vLLM disaggregated encoder documentation](https://docs.vllm.ai/en/latest/features/disagg_encoder/): connector architecture (`ExampleConnector`, `ECMooncakeConnector`), deployment topology, and modality scope.
- [vLLM `EncoderCacheManager` at `6849ca6`](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/vllm/v1/core/encoder_cache_manager.py): reference-counted embedding lifecycle and lazy eviction management.

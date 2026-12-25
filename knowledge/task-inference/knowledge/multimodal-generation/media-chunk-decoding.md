<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce First-Media Latency Through Chunked Decoding and Delivery

In interactive voice and video generation, clients cannot play raw discrete audio codes or diffusion latent tensors, so waiting for an entire utterance or clip to finish generating before running waveform vocoders or video VAEs introduces multi-second startup pauses. Pipelining generation, bounded-lookahead chunk decoding, and container framing across asynchronous stages lowers time to first playable media while preventing playback stutters. This entry is backed by architecture analysis of the Qwen2.5-Omni technical report and upstream vLLM-Omni multi-stage serving implementations.

## Motivation

When streaming plain text from a language model, emitting each newly decoded token over HTTP immediately gives the user readable words. Multimodal speech and video output behave very differently: an autoregressive speech generator emits compressed discrete acoustic codec tokens, and a video diffusion generator produces compressed spatiotemporal latent blocks. Neither representation can be rendered by a browser or media player until a neural waveform decoder (vocoder) or variational autoencoder (VAE) converts it into pulse-code audio samples or compressed video frames.

A naive serving pipeline finishes generating the complete sequence of codec tokens or video latents first, runs one monolithic vocoder or VAE decode pass over the full sequence, muxes the media file, and only then transmits bytes to the client. For a ten-second spoken answer or generated video clip, the user stares at a silent or blank screen for seconds even if the first second of underlying acoustic codes was ready within a few hundred milliseconds. Conversely, naively decoding single codec frames in isolation causes audible clicks, phase discontinuities, or temporal flicker because neural vocoders and 3D VAEs rely on neighboring historical and future context blocks to synthesize smooth transitions. Chunked media pipelines solve this by slicing generation into fixed-duration chunks, waiting only for the exact model-mandated lookahead window, overlapping chunk `k` waveform/pixel decoding with chunk `k + 1` token/latent generation, and enforcing queue backpressure toward slow network clients.

## Principles and Analysis

Pipelined media streaming decomposes latency and continuity into two physical constraints:

1. Startup floor from receptive-field lookahead: the earliest playable chunk cannot enter the waveform or pixel decoder until the generator has emitted the chunk itself plus any required future lookahead blocks. For example, in Qwen2.5-Omni's Thinker-Talker speech architecture, Thinker produces text and hidden-state conditioning, Talker autoregressively emits discrete audio codec blocks, and the `Code2Wav` stage converts codec blocks into waveform audio using a flow-matching diffusion transformer (DiT) followed by a modified BigVGAN vocoder. Because Qwen2.5-Omni's sliding-window DiT receptive field spans 2 historical blocks, 1 current block, and 1 future lookahead block, first-audio latency is fundamentally lower-bounded by generating the first two codec blocks plus one `Code2Wav` pass (note that receptive-field sizes are model-version-specific and must not be assumed identical between Qwen2.5-Omni and Qwen3-Omni).
2. Continuous-playback real-time condition: once playback begins, if each decoded chunk delivers `D` seconds of playable audio or video and arrives at the client every `A` seconds, uninterrupted playback requires mean inter-arrival time `A <= D`. Operating with headroom `A < D` lets the client's jitter buffer recover from transient latency spikes, whereas any single tail-latency stall exceeding the accumulated client buffer causes an audible dropout or frozen video frame even when average generation speed exceeds real time.

## Method

An asynchronous multi-stage orchestrator links the conditioning model, token or latent generator, neural media decoder, and network transport under a single request lifecycle.

### Design

Every stage tags tensors and messages with a shared request ID and monotonically increasing chunk sequence index, carrying forward only the sliding historical context window required by the vocoder or causal VAE. Bounded producer-consumer queues sit between stages so a slow or congested client socket applies backpressure upstream rather than accumulating gigabytes of uncompressed PCM audio or RGB video frames in host RAM. Aborting or disconnecting a client cancels all downstream and upstream stages for that request and frees shared device buffers only after in-flight CUDA kernels complete.

Upstream vLLM-Omni separates multimodal speech pipelines from streaming diffusion-video endpoints. Speech models such as Qwen3-Omni execute across a three-stage `Thinker -> Talker -> Code2Wav` asynchronous DAG, whereas streaming diffusion video uses a dedicated WebSocket endpoint (`WS /v1/realtime/video`) that pairs each `video.chunk_metadata` JSON control message immediately with a binary ISO-BMFF fragmented-MP4 (`m4s`) media frame for generated video output.

### Implementation

The end-to-end per-request streaming loop coordinates generation, lookahead buffering, decoding, and transport as follows:

```text
initialize stage workers and sliding history state for request_id
while generator has remaining output and request_id is active:
    emit next codec block or video latent chunk with sequence_index
    buffer until model-mandated lookahead window is satisfied
    media_chunk = decode_with_history(current_chunk, lookahead, retained_history)
    payload = package_pcm_or_fragmented_m4s(media_chunk, sequence_index)
    if video_websocket:
        await send_json(video.chunk_metadata)
        await send_binary(payload)
    else:
        await send_audio_chunk(payload)
    update retained_history window; release consumed intermediate tensors
on client_disconnect or error:
    propagate abort across stages; drain in-flight kernels before freeing buffers
```

Chunked decoding requires no model retraining and uses standard released text, codec, vocoder, and VAE checkpoints, unlike [few-step causal distillation](few-step-distillation.md), which alters diffusion student weights. However, the underlying model architecture and pipeline implementation must genuinely support causal or windowed incremental decoding; flipping a transport streaming flag cannot stream an architecture whose bidirectional attention or monolithic 3D VAE requires the complete sequence upfront. In addition, vocoder and VAE stages often carry distinct FP32/BF16 numerical precision requirements and custom CUDA kernel dependencies separate from the BF16/FP16 transformer backbone.

## Results and Boundaries

- Measured outcome: Overlapping stage execution eliminates full-sequence generation wait from time-to-first-media, reducing startup delay from `N_chunks * (T_gen + T_decode)` in a serial monolithic pipeline to `T_conditioning + T_first_chunk_plus_lookahead + T_decode_1 + T_frame_delivery` while hiding subsequent `T_decode` passes behind parallel `T_gen` work.
- Trade-offs and boundaries: Shrinking chunk duration `D` lowers initial buffering delay but multiplies kernel launches, overlapping halo/context recomputation, and `m4s` or audio packetization overhead, eventually degrading aggregate GPU throughput and hurting the `A <= D` real-time margin. Pure transport chunking with the model's full intended history and lookahead preserves output quality, whereas artificially truncating lookahead or history windows to shave milliseconds introduces boundary clicks in speech or flicker and identity drift in video. Under bursty multi-tenant load, meeting average real-time throughput still permits playback underruns whenever p99 inter-chunk tail latency exceeds client buffer depth.

## References

- [Qwen2.5-Omni Technical Report, arXiv:2503.20215v1](https://arxiv.org/html/2503.20215v1): Thinker-Talker decomposition, sliding-window DiT plus BigVGAN `Code2Wav` vocoder, and 2-past / 1-current / 1-future block lookahead design (covering generated speech output alongside multimodal text/audio/video comprehension inputs).
- [vLLM-Omni architecture overview at `37f094a`](https://github.com/vllm-project/vllm-omni/blob/37f094a388ba1c79f83c129fda39797c1ebfc2a4/docs/design/architecture_overview.md) and [streaming video output API at `37f094a`](https://github.com/vllm-project/vllm-omni/blob/37f094a388ba1c79f83c129fda39797c1ebfc2a4/docs/serving/streaming_video_output_api.md): multi-stage `Thinker -> Talker -> Code2Wav` execution and `WS /v1/realtime/video` `video.chunk_metadata` + `m4s` delivery contract on `main` following release `v0.30.0`.

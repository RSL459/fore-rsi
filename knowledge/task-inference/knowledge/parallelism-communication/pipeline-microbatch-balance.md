<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Balance Pipeline Latency and Throughput Through Microbatching

Pipeline parallelism splits transformer layers across multiple servers so engines avoid slow cross-node tensor-parallel synchronization on every layer, yet each individual request must still pass through every stage in sequence before producing its next token. Sizing concurrent in-flight microbatches and balancing uneven stage compute costs keeps multi-node GPUs busy under load without inflating low-traffic generation latency. This analysis draws on queueing-pipeline geometry and upstream vLLM and DeepEP source documentation.

## Motivation

Suppose a multi-hundred-billion-parameter model exceeds the memory of a single eight-GPU server. Extending tensor parallelism (TP) across two or four servers splits every weight matrix across nodes, forcing two cross-node collective barriers per transformer layer over slower inter-node network links. Pipeline parallelism (PP) avoids those repeated barriers by keeping fast TP inside each server and assigning consecutive blocks of layers to separate servers, passing only layer activations across node boundaries once per stage boundary.

However, cutting inter-node communication volume does not automatically speed up single-user generation. Because autoregressive decoding cannot start token `t + 1` of a sequence until the final pipeline stage samples token `t`, a lone request leaves `P - 1` out of `P` servers idle at any moment, hurting GPU utilization while paying full multi-stage traversal time per output token (TPOT). Pushing too many microbatches into the pipeline fixes idle bubbles at high concurrency, but adds per-stage queueing delays and unequal stalls whenever the first or last stage pays extra token-embedding or language-model (LM) head projection costs.

## Principles and Analysis

Independent client requests (or non-dependent prompt chunks) can occupy distinct pipeline stages concurrently. Consider an idealized forward-only inference pipeline with `P` stages of equal duration `t` processing `M` independent microbatches back to back, ignoring inter-stage transfer time, scheduling overhead, and stage imbalance:

```text
total_window = (M + P - 1) * t
aggregate_utilization = M / (M + P - 1)
```

Notice that this forward-only occupancy expression describes inference wave fill and drain rather than a training one-forward-one-backward (1F1B) schedule, and it does not prescribe vLLM's continuous-batching scheduler internals. With `P = 4` stages and `M = 1` microbatch, execution takes `4 * t` slots and leaves three-quarters of cluster compute idle (`25%` utilization). With `M = 8` independent microbatches, all eight finish in `11 * t` slots (`8 / 11 ≈ 73%` aggregate utilization). Under continuous request arrivals, keeping at least `P` balanced microbatches in flight eliminates fill/drain bubbles, though admitting excess in-flight microbatches beyond `P` lengthens queueing wait before each sequence's next decode step.

## Method

### Design

A multi-node deployment confines high-frequency TP reductions within intra-node NVLink islands and chains consecutive layer slices into PP stages across nodes. Each stage stores only its assigned layer weights and local attention key-value (KV) cache blocks. Point-to-point handoffs between adjacent stages must carry the model's complete inter-layer state (often both hidden activations and separate residual streams) rather than assuming a single tensor interface.

Stage boundaries should equalize wall-clock stage execution time rather than dividing layer counts evenly. Stage `0` runs input embeddings, the final stage runs large vocabulary logits projections (LM head) and token sampling, and intermediate stages can vary with context-dependent attention or mixture-of-experts (MoE) routing skew. Engines should configure uneven layer counts per stage using supported partition flags rather than ad-hoc module surgery, while keeping multiple tokens of the same autoregressive sequence serialized across steps so KV cache updates and sampling remain causally consistent.

### Implementation

A forward-only serving pipeline coordinates five runtime invariants:

1. Stage `0` admits a ready microbatch of independent sequences (or prefill chunks) and executes its local embedding and transformer layers.
2. Each stage transmits the exact intermediate activation and residual tuple to the next stage, which waits on transport completion before launching its local layers.
3. Microbatch metadata (request IDs, sequence positions, and paged KV block tables) travels consistently alongside every stage handoff.
4. The final stage computes vocabulary logits and samples the next token, returning sampled token IDs and scheduler state to stage `0` before that request becomes eligible for its next decode iteration.
5. Inter-stage send/receive buffers are recycled only after both sender transmission and downstream consumer reads complete, and request cancellation propagates across all stages currently holding in-flight microbatches for that request.

vLLM supports standalone PP, hybrid TP+PP topologies, and explicit uneven layer-split configurations (`docs/serving/parallelism_scaling.md`). At the low-level transport layer, DeepEP provides an experimental `PPBuffer` primitive for cross-node activation handoffs, which requires an RDMA-only process group, contiguous CUDA tensors, 32-byte pointer and payload-size alignment, and preallocated maximum byte and in-flight slot capacities; it acts purely as a transport buffer and does not manage engine microbatch scheduling.

## Results and Boundaries

- Structural outcomes: Pipeline parallelism scales model weight and KV capacity across multi-node clusters while replacing two per-layer cross-node TP collectives with a single point-to-point activation transfer per stage boundary. When concurrent traffic supplies at least `P` balanced microbatches, stage utilization stays high across nodes.
- Trade-offs and boundaries: At concurrency `1`, a single decode stream still traverses all `P` stages serially before sampling its next token, so replacing cross-node TP with PP can actually increase low-load TPOT if single-stage local compute is slower than a wider TP split. Increasing in-flight microbatch depth raises throughput up to compute saturation at the expense of activation-buffer memory and per-request queueing latency, while deeper pipelines amplify fill/drain bubbles during burst edges and widen cross-stage failure/abort blast radii.

## References

- [vLLM parallelism and scaling deployment guide, commit 6849ca69](https://github.com/vllm-project/vllm/blob/6849ca696ac9fbecec29a8a8c47f6ee18aea1ee9/docs/serving/parallelism_scaling.md): hybrid TP+PP topology design, microbatch occupancy, and uneven layer splits.
- [DeepEP main README, commit 93eb6eb2](https://github.com/deepseek-ai/DeepEP/tree/93eb6eb238127e96c6d7a4a625a6dad158348509): experimental `PPBuffer` RDMA alignment and slot-allocation requirements.
- Related entry: [tensor-parallel collective selection](tp-collective-selection.md).

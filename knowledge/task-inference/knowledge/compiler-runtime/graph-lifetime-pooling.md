<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reuse Graph Memory Through Lifetime-Aware Pooling

Capturing separate CUDA Graphs across dozens of batch-size buckets and piecewise execution branches can silently lock away gigabytes of private GPU workspace memory, shrinking the key-value (KV) cache pool and limiting request concurrency. Sharing a single graph memory pool governed by explicit tensor-liveness checkpoints reclaims inactive temporary buffers across graph recordings without clobbering live outputs needed by subsequent steps or branches. This entry is grounded in runtime design analysis of PyTorch v2.14 CUDA Graph Trees and vLLM v0.31.0's CUDA Graph wrapper architecture.

## Motivation

CUDA Graph capture eliminates per-kernel CPU launch overhead during LLM decode, but production inference engines rarely capture just one monolithic graph. Instead, an engine captures 30 to 60 distinct batch-size buckets (such as `1, 2, 4, 8, ..., 512` tokens) and (under piecewise compilation, dynamic control flow, or multi-adapter routing) records multiple graph segments per forward step (`piece_1 -> eager_attention -> piece_2`).

During capture, every intermediate activation tensor and temporary GEMM/reduction workspace inside a graph must bind to a fixed virtual GPU memory address baked permanently into the recorded kernel launch descriptors. If each captured bucket and subgraph uses its own isolated CUDA memory pool, temporary workspace allocations multiply across every single bucket, easily consuming several gigabytes of high-bandwidth memory (HBM) that could otherwise hold thousands of active KV cache tokens. Conversely, if two graph segments blindly share one raw memory pool without tracking which output tensors are still live outside the graph, recording or replaying a new branch can allocate workspace right on top of a predecessor segment's output tensor, silently overwriting live hidden states before the next segment reads them. Lifetime-aware graph pooling solves both halves of the problem: sharing physical memory across mutually exclusive captures while protecting live tensor addresses across chained segments and branches.

## Principles and Analysis

CUDA Graph memory management follows two fundamental hardware/driver rules that differ sharply from eager PyTorch execution:

1. Pointer immutability during replay: replaying a captured graph reads and writes the exact static GPU virtual addresses recorded during capture. Changing an input tensor's value in place at that recorded address works immediately, whereas passing a freshly allocated eager tensor at a different pointer requires either copying its bytes into the recorded static input buffer or recording a new graph variant bound to the new address.
2. Allocator bypass during replay: `cudaGraphLaunch` submits all recorded kernels directly to the stream without invoking PyTorch's `CUDACachingAllocator` malloc/free hooks, meaning the host caching allocator receives no automatic per-kernel refcount updates during a replay.

To see why naive pool sharing corrupts branching or piecewise graphs, consider two execution paths sharing a common prefix and suffix: `A -> B -> D` and `A -> C -> D`. Suppose path `A -> B -> D` was captured first, and on a later step the engine replays `A` and then branches for the first time into `C` (which must now be warm-run and captured). At the boundary after replaying `A`, `A`'s output tensor `out_A` is live in the shared graph pool, yet because `A` executed via `cudaGraphLaunch`, the host caching allocator would treat `out_A`'s pool blocks as free unless explicit checkpoint accounting restores `out_A`'s live status before `C` allocates its workspaces! Furthermore, if `B` and `C` place their respective outputs `out_B` and `out_C` at different pool addresses, the downstream segment `D` requires two distinct graph recordings (one bound to `&out_B` and one bound to `&out_C`) unless outputs align or copy into a canonical input slot.

## Method

Lifetime-aware graph pooling tracks allocation checkpoints and live output references across a tree of chained graph recordings while keeping long-lived model state under explicit engine ownership.

### Design

PyTorch CUDA Graph Trees organize chained and branching recordings inside one shared graph-aware memory pool (`MemPool`). At the exit of every recorded graph node in the tree, the runtime snapshots the exact allocator block state and records weak/liveness handles for all output tensors escaping that node. Whenever execution follows an already recorded child edge `(A -> B)`, the runtime checks that expected input pointers match and live predecessor outputs have not been violated before replaying `B` directly. Whenever execution diverges onto a new unrecorded branch `(A -> C)` (or arrives with a changed shape bucket) the runtime restores the allocator's exact post-`A` liveness checkpoint first so `C`'s newly captured workspace allocations strictly avoid every address still occupied by live tensors from `A`.

Inputs entering a captured region fall into three distinct address-stability classes:

- Persistent model parameters, registered buffers, and static engine workspaces: already sit at fixed device addresses across the worker's lifetime and are read (or mutated in place, after static-address verification) directly with zero staging copies.
- Outputs produced immediately by the preceding node in the CUDA Graph Tree: already reside at known fixed pool addresses tracked by the tree checkpoint, chaining zero-copy into the successor node.
- Arbitrary dynamically allocated eager tensors: occupy shifting addresses across steps and must be copied into static graph input staging buffers prior to replay (note that CUDA Graph Trees automatically skip graph capture for functions that mutate fresh non-static eager inputs in place, because mutating the internal staging copy would fail to update the caller's original eager tensor).

### Implementation

Per-region dispatch and lifetime-checkpoint management execute as follows:

```text
for compiled_region in step_execution_sequence:
    key = (region_id, padded_shape_bucket, execution_branch, static_input_addresses)
    if graph_tree.has_compatible_recording(key, current_live_tensors):
        copy_non_static_eager_inputs_to_staging_slots(compiled_region)
        cudaGraphLaunch(graph_tree.get_recording(key))
    else:
        restore_pool_allocator_checkpoint(predecessor_node, live_outputs)
        warmup_and_capture_into_shared_pool(compiled_region, key)
        snapshot_exit_allocator_state_and_output_handles(key)

    track_escaped_output_liveness_until_consumers_release_or_step_ends()
```

Cross-step output lifetimes require explicit boundary discipline: calling `torch.compiler.cudagraph_mark_step_begin()` tells the tree runtime that transient outputs from the previous token step are no longer live, allowing the next step's replay to reuse their pool addresses safely (PyTorch v2.14 also offers opt-in output cloning when callers intentionally retain graph outputs across multiple iterations). Critically, long-lived inference states (paged KV caches, Mamba/linear-attention recurrent state caches, and speculative draft buffers) are pre-allocated and owned permanently by the serving engine (as in vLLM v0.31.0's `CUDAGraphWrapper`) outside transient graph-output reclamation so they are never clobbered or expensively cloned on every token.

## Results and Boundaries

- Measured outcome: Sharing a single lifetime-tracked graph memory pool across batch-size buckets and piecewise graph segments collapses peak CUDA Graph workspace consumption from the sum across all buckets (`Σ_b Workspace_b`) down toward the high-water mark of the largest captured bucket (`max_b Workspace_b`), freeing gigabytes of HBM directly back into the engine's paged KV cache pool while preventing cross-branch workspace overwrites.
- Trade-offs and boundaries: Liveness bookkeeping, pointer-equality validation, and staging copies for non-static eager inputs add small microsecond-level host dispatch work per graph boundary. Deeply combinatorial runtime branching (where downstream segments see dozens of distinct upstream output pointer addresses across shapes and conditional branches) still multiplies recorded graph nodes in the tree and fragments pool high-water marks. Finally, never rely on per-step output cloning to protect multi-megabyte recurrent or KV state tensors: copying persistent state every decode step destroys memory-bandwidth efficiency, so recurrent and KV buffers must remain static engine-owned in-place allocations (see [launch graph buckets](launch-graph-buckets.md) and [attention state](../index.md)).

## References

- [PyTorch v2.14 CUDA Graph Trees documentation](https://github.com/pytorch/pytorch/blob/v2.14.0/docs/source/user_guide/torch_compiler/torch.compiler_cudagraph_trees.md): shared pool allocator checkpoints, `A -> B / C` branching liveness invariants, input mutation rules, `cudagraph_mark_step_begin`, and output-cloning options.
- [vLLM v0.31.0 CUDA Graphs design guide](https://docs.vllm.ai/en/v0.31.0/design/cuda_graphs/): shared memory pool reuse across `FULL` and `PIECEWISE` graph wrappers and engine-owned static state buffers.
- [Reduce Launch Overhead with Workload-Aware Graph Bucketing](launch-graph-buckets.md) and [inference knowledge base index](../index.md): batch-bucket selection trade-offs and persistent attention/recurrent state management.

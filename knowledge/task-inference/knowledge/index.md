<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Knowledge Index

## Attention and Recurrent State

- [Reuse Hybrid Prefixes with Aligned State Checkpoints](attention-state/hybrid-prefix-checkpoints.md): Align recurrent and conv state snapshots with paged KV block boundaries and copy-on-write cloning so hybrid models reuse shared multi-turn prefixes safely.
- [Reduce Indexer Cost with Query-Dependent Head Routing](attention-state/indexer-head-routing.md): Route sparse-attention index queries across selected heads via pooled key summaries to cut long-context indexer dot-product cost without retraining.
- [Parallelize KDA Prefill with Chunked Recurrence](attention-state/kda-prefill-chunking.md): Convert sequential channel-gated KDA recurrence into Tensor-Core intra-chunk matrix products with boundary state handoff during long-prompt prefill.
- [Match MLA Decode Kernels to Quantized Cache Layouts](attention-state/mla-layout-matching.md): Align latent KV row packing, scale granularity, RoPE placement, and log-sum-exp split reduction with the exact FlashMLA kernel version and target GPU architecture.
- [Hide Attention Softmax Cost Through Asynchronous Pipelines](attention-state/softmax-pipeline-overlap.md): Overlap exponential evaluation, online row normalization, and output rescaling with Tensor Core GEMM tiles via asynchronous attention pipelines on long-context prefill.
- [Reduce Recurrent State Writes with Replay Buffers](attention-state/state-write-replay.md): Replace per-token full recurrent state writes and speculative rollback snapshots with periodic checkpoints and compact input replay buffers.

## MoE Execution

- [Balance Batch Load Through Expert Replica Assignment](moe-execution/batch-replica-assignment.md): Redistribute per-step MoE token evaluations across resident expert replicas using lightweight online assignment without migrating weights or changing router outputs.
- [Balance Expert Hotspots with Windowed Replication and Migration](moe-execution/expert-window-rebalancing.md): Track sliding-window expert activation skew to replicate hot experts and schedule non-competing weight migrations across EP ranks.
- [Reduce MoE Materialization Through Gather-Fused Grouped GEMM](moe-execution/moe-gather-fusion.md): Fuse routed token gathering and gated activation into grouped MoE GEMM kernels to eliminate permuted-input and pre-activation HBM round-trips.
- [Balance MoE Traffic and Error Through Quantized Layouts](moe-execution/moe-quantized-layouts.md): Co-select packed FP8/FP4 weight orientation, block scale granularity, and router-weighted reduction order with the executing MoE kernel backend.
- [Match Small-Batch MoE to Megakernel Work Partitions](moe-execution/small-batch-megakernels.md): Eliminate dispatch-GEMM-combine launch boundaries in low-batch MoE decode via persistent megakernels keyed on live routed token counts rather than buffer capacity.

## Speculative Decoding

- [Balance Speculative Work Through Adaptive Verification Budgets](speculative-decoding/adaptive-verify-budget.md): Size per-request speculative verification lengths from cumulative prefix-survival estimates and profiled target step-cost curves to maximize net committed tokens per second.
- [Reduce Correction Cost with Fused Rejection Sampling](speculative-decoding/correction-fused-sampling.md): Fuse speculative rejection checks, residual probability normalization, and bonus/correction token sampling to avoid repeated full-vocabulary HBM passes.
- [Improve Draft Coherence Through Joint Candidate Selection](speculative-decoding/draft-joint-selection.md): Score cross-position token compatibility across parallel draft candidates so jointly coherent prefixes survive target verification longer.
- [Improve Draft Rollouts Through Self-Conditioned Training](speculative-decoding/draft-rollout-training.md): Train multi-step speculative drafters on self-conditioned rollout features and enforce exact chat-template and BOS parity to prevent serving acceptance collapse.
- [Remove Serial Draft Forwards with Parallel Blocks](speculative-decoding/parallel-block-drafting.md): Replace K sequential autoregressive draft steps with a single parallel block-prediction forward to remove serial auxiliary launch overhead.
- [Avoid Neural Drafting by Reusing Suffix Continuations](speculative-decoding/suffix-reuse-drafting.md): Propose speculative draft spans from prompt and history suffix indexes to accelerate repetitive code and agentic workloads without auxiliary model memory or GPU draft forwards.
- [Allocate Verification Nodes by Draft Path Confidence](speculative-decoding/tree-confidence-budget.md): Prune and expand speculative draft trees using cumulative path confidence so target verification concentrates node budget on survivable continuations.
- [Capture Multi-Step Speculative Cycles on Device by Reusing Single-Row Draft Graphs Across Ragged Batches](speculative-decoding/device-cycle-graphs-and-ragged-draft-reuse.md): Eliminate per-step host syncs with full-cycle device graphs and in-register confidence gating while staging continuing rows into a single-row buffer to reuse `B=1` draft subgraphs across ragged batches.
- [Prune Draft Output Vocabularies In-Place While Keeping Target Verification Heads Decoupled from Top-K](speculative-decoding/draft-vocab-pruning-and-l2-verify-boundaries.md): Cut multi-step draft output-head HBM reads by 60%-74% via zero-copy BPE prefix views with device fallback while keeping full-vocabulary target verification GEMMs decoupled from L2-resident Top-K filtering.

## Quantization

- [Reduce Quantization Error with Activation-Aware Block Scales](quantization/error-aware-block-scales.md): Optimize offline block quantization scales against calibration input second-moment matrices (local Hessians) while preserving standard runtime NVFP4 kernel execution.
- [Match Low-Bit Formats to Executable Kernel Layouts](quantization/low-bit-kernel-layouts.md): Select weight-only versus native W4A4/W4A8/FP8 formats together with packed operand strides, scale group layouts, and hardware MMA kernel support.
- [Balance Mixed-Precision Quality, Memory, and Kernel Cost](quantization/mixed-precision-allocation.md): Assign higher bit-widths selectively to sensitivity-critical layers under a target memory budget while accounting for heterogeneous kernel and graph-capture boundaries.
- [Reduce Quantization Outliers Through Coordinate Rotation](quantization/outlier-rotation.md): Spread extreme activation and weight outliers via orthogonal rotations, folding transforms offline where linear algebra allows and benchmarking online Hadamard cost at small decode batches.
- [Recover Quantized Quality Through Rounding and Scale Learning](quantization/quality-rounding-scales.md): Optimize discrete weight rounding signs and block scales against layer-output reconstruction loss offline to recover low-bit accuracy on standard inference kernels.

## Multimodal and Generative Models

- [Reduce Diffusion Compute Through Feature and Solver-Target Reuse](multimodal-generation/diffusion-feature-cache.md): Skip redundant diffusion transformer evaluations across smooth denoising intervals via adaptive residual caching and Taylor feature forecasting within verified quality bounds.
- [Reduce Multimodal TTFT Through Adaptive Encoder Microbatching](multimodal-generation/encoder-ttft-microbatching.md): Dispatch vision-encoder requests in deadline-bounded adaptive microbatches and decouple encoder staging from language decode to lower multimodal TTFT.
- [Distill Few-Step Generation Through Consistency and Distribution Matching](multimodal-generation/few-step-distillation.md): Combine trajectory consistency distillation and self-forcing rollout alignment to cut diffusion step counts while accounting for context passes and VAE decode floors.
- [Reduce First-Media Latency Through Chunked Decoding and Delivery](multimodal-generation/media-chunk-decoding.md): Pipeline codec/VAE decoding and network delivery over causal latent chunks with bounded lookahead to minimize time-to-first-media without playback underruns.
- [Reduce Multimodal Padding and Waiting Through Compatible Batching](multimodal-generation/multimodal-shape-batching.md): Pack variable-resolution multimodal tokens and group shape-compatible requests with age-bounded fairness to avoid padding waste and head-of-line stalls.
- [Reduce Visual Prefill Through Encoder and KV Reuse](multimodal-generation/visual-prefill-reuse.md): Cache ViT encoder outputs independently from position-dependent decoder KV and apply selective visual-token KV recomputation on repeated-image multi-turn workloads.

## Multi-Model and Adapter Serving

- [Meet Adapter Deadlines Through Rank- and Slack-Aware Scheduling](multi-model-adapters/adapter-deadline-scheduling.md): Isolate disparate LoRA ranks across replicas and schedule base-plus-adapter execution by request deadline slack to protect multi-tenant TTFT and ITL targets.
- [Reduce Adapter Thrashing Through Residency-Aware Request Dispatch](multi-model-adapters/adapter-residency-dispatch.md): Gate background adapter admission against GPU residency slots so cold PCIe weight fetches do not evict warm adapters or stall latency-sensitive streams.
- [Accelerate LoRA Inference with Compact Tiles and Split-K](multi-model-adapters/lora-tiles-split-k.md): Eliminate empty packed-projection thread blocks via compact LoRA expand grids and enable shape-gated split-K parallelism for small-batch shrink reductions.
- [Share GPU Capacity Through Multi-Model Memory Ballooning](multi-model-adapters/model-memory-ballooning.md): Reclaim idle physical KV pages dynamically across colocated models via virtual-memory ballooning rather than partitioning GPU memory statically.

## Kernel Design and Fusion

- [Lock Kernel Tile Constants, Hybrid Layer Fusions, and CUDA Graph Buckets to the Target Model and Chip](kernel-design/shape-locked-fusion-hybrid-layers-and-cuda-graphs.md): Bind exact model dimensions as compile-time constants, fuse norm, RoPE, greedy argmax, hybrid recurrent, and dual-regime MoE kernels, and capture exact decode batch buckets in CUDA graphs.
- [Reuse GEMM Setup Through Persistent Tile Scheduling](kernel-design/gemm-persistent-tiles.md): Schedule persistent per-SM worker blocks over dynamic tile queues to amortize GEMM prologue setup, improve L2 weight locality, and reduce wave quantization tails.
- [Reduce Intermediate Traffic Through Layout-Aware Operator Fusion](kernel-design/intermediate-traffic-fusion.md): Fuse sequential norm, activation, quantization, and layout-conversion operators along compatible SRAM/register layouts to eliminate intermediate HBM round-trips.
- [Reduce Sampling Work Through Fused Radix Selection](kernel-design/sampling-radix-selection.md): Replace full-vocabulary logit sorting and intermediate probability writes with fused radix top-k/top-p candidate selection kernels.
- [Overlap Load, Compute, and Store Through Warp Specialization](kernel-design/warp-pipeline-overlap.md): Partition thread-block warps into dedicated TMA/memory producer and MMA/epilogue consumer roles connected by multi-stage shared-memory ring buffers.

## Compilation and Graph Runtime

- [Hot-Rebind Resident Worker Code and Recapture Static Graphs Without Reloading Weights](compiler-runtime/in-process-hot-rebinding-and-graph-recapture.md): Classify edits across live host-read, graphed by-value, and static-buffer by-address bindings to hot-swap Python/Triton/C++ callables, resize request pools in place, verify invocation counts, and selectively recapture CUDA or ACL graphs without reloading resident weights.
- [Prune Eager Startup Precompilation, Persist FX/JIT Caches, and Trim Screening Graph Buckets](compiler-runtime/startup-precompile-and-graph-bucket-pruning.md): Eliminate exhaustive startup kernel precompile sweeps, isolate concurrent extension builds over persistent FX/Inductor/Triton caches, and restrict screening CUDA Graph buckets or use dummy weights for sub-15s non-weight startup.
- [Balance Compilation Cost with Targeted Shape Specialization](compiler-runtime/compile-cost-specialization.md): Specialize compiled kernels selectively on high-frequency decode token counts while keeping dynamic symbolic compilation for variable-length prefill.
- [Balance Custom Kernel Control and Compiler-Visible Fusion](compiler-runtime/custom-op-fusion.md): Register custom native kernels with exact fake-tensor shapes, mutability schemas, and compiler pattern passes so opaque boundaries do not break surrounding fusions or graph capture.
- [Reuse Graph Memory Through Lifetime-Aware Pooling](compiler-runtime/graph-lifetime-pooling.md): Share CUDA Graph workspace memory pools across batch buckets with explicit output-tensor lifetime tracking to maximize remaining VRAM for KV caches.
- [Reduce Launch Overhead with Workload-Aware Graph Bucketing](compiler-runtime/launch-graph-buckets.md): Align CUDA Graph batch-size buckets with actual decode concurrency and speculative token multiples to eliminate host launch gaps without excessive padding or VRAM waste.

## Parallelism and Collective Communication

- [Match Tensor Parallelism, Custom Collectives, NUMA Pinning, and Async Streaming to Cluster Topology](parallelism-communication/topology-aware-collectives-and-host-streaming.md): Eliminate unnecessary tensor parallelism when weights and KV fit, adapt custom P2P reductions to NVLink versus PCIe root topology, pin worker NUMA affinity, and keep detokenization and SSE streaming off the GPU critical loop.
- [Scale Long-Context Attention Through Query and KV Sharding](parallelism-communication/context-query-kv-sharding.md): Use causal-balanced query sharding for long-prompt prefill and distributed KV sharding with log-sum-exp output merging for memory-bound long-context decode.
- [Balance Expert and Network Load Through Topology-Aware Replica Placement](parallelism-communication/expert-topology-placement.md): Co-optimize MoE expert replica placement across rank compute load and physical NVLink-versus-RDMA link bandwidth rather than balancing token histograms alone.
- [Hide MoE Communication Through Microbatch and Block-Level Overlap](parallelism-communication/moe-dispatch-overlap.md): Overlap expert-parallel MoE dispatch and combine latency using dual-microbatch ping-pong scheduling or block-level producer-consumer completion signaling.
- [Balance Pipeline Latency and Throughput Through Microbatching](parallelism-communication/pipeline-microbatch-balance.md): Balance pipeline-parallel stage partitions and in-flight microbatch counts to fill cross-node pipeline bubbles at high concurrency while bounding per-token queuing latency.
- [Reduce TP Synchronization Through Shape-Aware Collective Selection](parallelism-communication/tp-collective-selection.md): Dispatch tensor-parallel reductions by payload size between graph-registered custom P2P kernels for small decode steps and high-bandwidth NCCL collectives for large prefill batches.

## Heterogeneous Hardware Execution

- [Reduce Launch Overhead with Backend-Aware Graphs and Streams](heterogeneous-hardware/backend-graph-replay.md): Respect vendor-specific graph-capture constraints, stream-event joins, and static buffer lifetimes across CUDA, ROCm HIP, and MetaX MACA runtimes.
- [Improve CDNA GEMM Efficiency with Shape-Aware Tiles and Layouts](heterogeneous-hardware/cdna-gemm-tiling.md): Tune MFMA tile dimensions, preshuffled operand layouts, and LDS staging on AMD CDNA architectures by actual decode and per-expert token counts rather than reusing CUDA tile defaults.
- [Reduce Collective Delays Through Backend-Specific Algorithms and Compute Overlap](heterogeneous-hardware/collective-compute-overlap.md): Co-tune collective protocol selection and communication SM/CU channel usage across NCCL, RCCL, and MCCL so compute-communication overlap does not throttle concurrent GEMMs.
- [Balance Capacity and Latency Through CPU/GPU Placement](heterogeneous-hardware/cpu-gpu-offload.md): Partition offloaded layers or expert shards by device compute and PCIe link bandwidth with asynchronous prefetching, distinguishing capacity expansion from latency optimization.
- [Reduce MetaX INT8 Traffic Through Compatible Stage Fusion](heterogeneous-hardware/metax-int8-fusion.md): Fuse RMSNorm and dynamic per-token INT8 quantization into layouts compatible with MetaX mctlass and modular MoE kernels while preserving shard-wide reductions.

## Engine Token and Batch Scheduling

- [Align Prefix Caching, Dynamic Prefill Chunking, and Concurrency-Gated Speculation with the Workload](engine-scheduling/workload-locked-kv-prefill-chunking-and-speculation.md): Match radix page granularity and static VRAM pools to multi-turn traces, adapt prefill chunking by live decode concurrency, preserve CPU-GPU overlap, and gate speculative draft depth by batch size.
- [Expand Effective KV Capacity with Host-Pinned Embeddings, DMA Tiered Prefetch, and Recurrent-First State Restores](engine-scheduling/hybrid-tiered-cache-and-uva-embedding-offload.md): Reclaim HBM for KV pages by pinning untied input embeddings in NUMA-local host DRAM via UVA and pipeline recurrent-first host cache restores over hardware DMA copy engines without hugepage compaction stalls.
- [Limit Decode Stalls Through Token-Budgeted Prefill Chunks](engine-scheduling/decode-prefill-budget.md): Size per-iteration chunked-prefill token budgets from active decode ITL slack so long prompts do not stall streaming generation or fragment compute.
- [Avoid KV Thrashing Through Memory-Aware Batch Selection](engine-scheduling/kv-pressure-admission.md): Gate engine batch admission with KV watermark headroom and output-growth estimates to prevent mid-generation preemption and recomputation thrashing.
- [Reduce MoE Weight Traffic Through Layered Prefill](engine-scheduling/moe-layered-prefill.md): Batch prefill tokens across layer groups in sparse MoE models so small ITL-bounded chunks do not repeatedly reload full expert weights from HBM.
- [Improve SLO Attainment Through Slack-Aware Batch Sizing and Decode Cadence](engine-scheduling/slo-decode-cadence.md): Modulate per-request decode cadence and prefill admission by remaining TTFT and TPOT slack to maximize joint SLO goodput under mixed-priority load.
- [Balance Token Service with Weighted Counters and Locality-Aware Deficits](engine-scheduling/token-fairness-counters.md): Account for heterogeneous prompt and decode cost using weighted token-service counters and bounded locality deficits rather than raw request counts.

## KV Cache Storage and Reuse

- [Reuse Non-Prefix Document KV Through Selective Recomputation](kv-cache/document-kv-recompute.md): Reuse order-independent document KV chunks by selectively recomputing high-attention-drift tokens when retrieved passages appear at non-prefix positions.
- [Choose KV Quantization or Storage Codecs for Compression](kv-cache/kv-compression-formats.md): Distinguish HBM-resident quantized KV layouts that cut decode bandwidth from transport/storage codecs that reduce offload bytes before expanding back in GPU memory.
- [Reduce KV Reads Through Query-Aware Page Selection](kv-cache/kv-query-page-selection.md): Retain full long-context KV history while scoring compact per-page metadata bounds at each query step to skip irrelevant HBM page reads without irreversible eviction.
- [Hide KV Loading Latency Through Tiered Prefetch](kv-cache/kv-tiered-prefetch.md): Overlap layerwise KV restores from host DRAM, NVMe, or remote pools with ongoing computation and bypass slow tiers when recomputation is faster.
- [Reduce KV Transfer Overhead Through Coalesced Layouts and Pre-Registered Connectors](kv-cache/kv-transfer-layouts.md): Pre-register transfer buffers, coalesce contiguous KV page/layer layouts, and enforce completion fences to eliminate descriptor and copy bottlenecks in remote KV connectors.

## Request Routing and Admission Control

- [Improve Goodput Through Predicted Deadline-Feasibility Admission](routing-admission/deadline-aware-admission.md): Gate overload arrivals against predicted TTFT and TPOT feasibility so infeasible work does not consume GPU capacity needed by SLO-achievable requests.
- [Reduce Queueing Delay with Predictive Routing and Dispatch Reservations](routing-admission/latency-predictive-routing.md): Route arrivals by predicted incremental prefill/decode latency and record immediate router-side in-flight reservations to prevent herd pileups between telemetry updates.
- [Avoid Tenant Starvation with Per-Flow Fair Queues and Bounded Dispatch](routing-admission/tenant-fair-dispatch.md): Isolate multi-tenant bursts with per-flow token-weighted fair queues, bounded age promotion, and cancellation-aware reservation release.
- [Reduce First-Token Latency by Balancing Prefix Reuse Against Queueing](routing-admission/ttft-cache-queue-balance.md): Balance prefix-cache hit savings against live replica queue delay so cache-affinity routing minimizes actual user-visible TTFT rather than raw hit rate.

## Disaggregated Serving Pipelines

- [Reduce Serving Cost Through Profiled Heterogeneous Stage Placement](disaggregated-serving/cost-aware-stage-placement.md): Match disaggregated prefill, decode-attention, and MoE-expert stages to compute- versus bandwidth-optimal GPU SKUs using profiled transfer and stage-cost models.
- [Increase Expert Batch Utilization Through Attention-FFN Disaggregation](disaggregated-serving/expert-batching-afd.md): Decouple KV-heavy attention workers from consolidated MoE expert workers over fast fabrics to expand resident KV capacity and amortize expert weight loads.
- [Diagnose KV Handoff Stalls Through Fan-In Transfer Profiling](disaggregated-serving/kv-transfer-profiling.md): Profile many-to-one KV handoff queues, buffer staging, and decode-readiness waits to pinpoint exposed P/D transfer stalls beyond pairwise NIC bandwidth.
- [Prevent Pipeline Backlogs Through Joint Stage-Capacity Allocation](disaggregated-serving/pipeline-capacity-balance.md): Size encoder, prefill, transport, and decode capacities jointly with bounded intermediate buffers so upstream stages do not build unconsumable KV backlogs.
- [Reduce Prefill/Decode Interference Through Conditional Stage Separation](disaggregated-serving/prefill-decode-separation.md): Separate prefill and decode conditionally based on uncached prompt length and decode load, accounting for total P+D GPU footprint and KV transfer cost.

## Autoscaling and Replica Placement

- [Reduce Request Latency Through Topology-Aware Cache Placement](autoscaling-placement/cache-local-placement.md): Align replica placement and tiered prefix-cache locality with physical NVLink, NUMA, and RDMA bandwidth so state restoration never exceeds recomputation cost.
- [Preserve Active Generations Through Draining and State Handoff](autoscaling-placement/generation-drain-handoff.md): Coordinate router withdrawal, admission closure, and bounded in-flight request draining before reclaiming scaled-down inference replicas.
- [Size SLO Capacity Through Calibrated Service Curves](autoscaling-placement/slo-capacity-curves.md): Provision replica counts from latency-qualified TTFT/ITL service curves calibrated across prompt lengths and cache-hit rates rather than peak saturation throughput.
- [Anticipate Capacity Demand Through Startup-Aware Token Forecasting](autoscaling-placement/startup-aware-scaling.md): Forecast token demand across full replica startup lead times and credit pending boot capacity to prevent cold-start SLO spikes and scaling oscillation.
- [Size Replicas Through Uncached-Token and KV Pressure](autoscaling-placement/token-pressure-scaling.md): Scale replicas using per-instance uncached prefill token backlog and worst-rank KV memory pressure rather than request counts or cluster-averaged utilization.

## Model Loading and Checkpoint Storage

- [Balance Checkpoint Loading Speed and Memory Across Mmap, Pinned Staging, and Parallel I/O](model-loading-storage/loading-io-pipeline.md): Pipeline sequential shard reads into bounded pinned host ring buffers with async H2D copies instead of triggering random `mmap` page faults over network storage.
- [Reduce Replica Recovery Latency Through Sleep-Wake Offload and State Reuse](model-loading-storage/recovery-state-reuse.md): Use zero-copy GPU IPC weight-cache daemons, multi-level sleep/wake offload, and host-RAM PageCache pre-warming to cut serving engine restarts from minutes to seconds.
- [Reduce Startup Cost Through Sharded Checkpoints and Pipelining](model-loading-storage/startup-sharded-checkpoints.md): Pre-partition checkpoints into target TP/EP rank shards and pipeline storage reads with tensor materialization to eliminate redundant multi-rank loading work.
- [Reduce Replica Weight-Loading Cost Through Peer Broadcast and Shared-Store Reuse](model-loading-storage/weight-peer-loading.md): Stream verified rank-compatible weight tensors from warm peer GPUs or shared memory stores over NVLink/RDMA to bypass shared-filesystem fan-out bottlenecks.

## Host Execution and Streaming Paths

- [Reduce Device Idle Gaps Through Host/Device Execution Overlap](host-streaming/host-device-overlap.md): Pipeline next-step CPU batch preparation and prior-step output processing concurrently with GPU execution while offloading synchronous tokenization from async HTTP loops.
- [Reduce Rank Stalls Through NUMA-Aware Host Placement](host-streaming/rank-numa-placement.md): Bind each rank's CPU cores and first-touch pinned buffers to its GPU-local NUMA socket and verify cgroup CPU quotas to eliminate host-induced collective arrival skew.
- [Bound Stream Resource Use Through Backpressure and Cancellation](host-streaming/stream-backpressure-cancellation.md): Propagate HTTP/SSE client disconnects into immediate engine request aborts and bound per-stream queues so slow or dropped clients do not leak KV and decode capacity.
- [Reduce Stream-Rendering Work Through Incremental Text Decoding](host-streaming/text-incremental-decoding.md): Use stateful `O(1)` incremental detokenization with bounded UTF-8 byte and stop-string buffering instead of re-decoding full output prefixes every step.

## Measurement, Profiling, and Simulation

- [Attribute Stage Hotspots and Replay Captured Sublayers on a Single Accelerator](measurement-simulation/sublayer-capture-replay-and-stage-inventory.md): Reconstruct stage-split `EXTEND` and `DECODE` source hotspots and Roofline saveable bounds across CUDA and MetaX MACA traces, and capture real-traffic Rank-0 sublayer tensors and MoE/DSA routing snapshots for `<5 s` single-GPU replay.
- [Bound Operator and Memory-Traffic Headroom with Roofline Analysis](measurement-simulation/roofline-hardware-bounds.md): Compare operator FLOPs, compulsory vs materialized HBM bytes, and launch floors against chip peak compute and bandwidth to separate implementation waste from hardware saturation across `C=1` and `C=N`.
- [Diagnose Generation Divergence Through Fixed-Prefix and Task Comparisons](measurement-simulation/divergence-prefix-comparison.md): Separate teacher-forced fixed-prefix full-vocabulary KL and top-logit margin checks from paired task accuracy to distinguish benign tie flips from numerical kernel defects.
- [Diagnose Latency Bottlenecks Through Causal Trace-Path Reconstruction](measurement-simulation/latency-critical-paths.md): Reconstruct exposed critical-path dependencies across async host launches, overlapped GPU streams, and last-arriving collective ranks instead of summing raw operator durations.
- [Diagnose Hidden Queueing Through Arrival-Relative Latency Measurement](measurement-simulation/queueing-arrival-clocks.md): Timestamp request latency from intended open-loop arrival times rather than client send times so client-side throttling never hides overload queuing.
- [Diagnose Simulation Mismatch Through Batch and Arrival Replay](measurement-simulation/simulation-replay-calibration.md): Calibrate inference simulators by separating fixed-batch operator residual checks from dynamic arrival-replay scheduler and KV state comparisons.
- [Diagnose SLO Failures Through Request-Level Compliance Attribution](measurement-simulation/slo-request-attribution.md): Measure joint per-request TTFT and chunk-interval ITL compliance against total attempted arrivals so partial violations, errors, and chunk coalescing never inflate goodput.

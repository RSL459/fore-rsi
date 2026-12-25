<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Navigate Authoritative Inference Engines, Model Hubs, Kernel Libraries, and Real Traces

Inference performance spans model architectures, custom GPU kernels, compiler graph runtimes, collective transports, request schedulers, and load generators. Make full use of authoritative upstream repositories, public model hubs, vendor tuning guides, profiler documentation, and real workload traces rather than guessing backend capabilities or staying locked inside `#0`'s initial snapshot.

## Motivation

Modern LLM and multimodal inference stacks evolve rapidly across dozens of specialized open-source projects and hardware SDKs. When optimizing a target `(Model x Chip x Cluster State)`, an Explorer or Experimenter that only inspects a single wrapper script misses battle-tested kernels in FlashInfer, FlashMLA, DeepEP, CUTLASS, or AITER, overlooks subtle backend constraints on ROCm or MetaX MACA, or misinterprets client-side benchmark metrics between AIPerf and GuideLLM. Conversely, searching the web with vague keywords wastes turns sifting through outdated blog posts while exact answers sit in pinned engine PRs, vendor tuning manuals, and reproducible conference artifacts.

Observable symptoms include branches hand-writing slow Triton reductions when a shape-matched FlashInfer or custom P2P collective already exists in the environment, profiling multi-GPU runs with flags that break CUDA Graphs instead of using Nsight Systems or Perfetto SQL trace queries, or evaluating prefix caching on uniform random token workloads that destroy real multi-turn locality.

## Principles and Judgment

Select upstream reference sources according to the physical layer responsible for the current bottleneck:

1. Model, artifact, and operator bottlenecks (attention, MLA, linear or recurrent state, MoE, quantization, speculative decoding, and sampling) are best answered by reading the target model's `config.json` alongside public model hubs (whenever task rules allow adopting stronger published artifacts), specialized kernel repositories (FlashAttention, FlashInfer, Flash Linear Attention, DeepEP, CUTLASS/CuTe, Triton, TileLang, AITER, and mcoplib), and vendor architecture guides (Hopper, Blackwell, CDNA, and MACA).
2. Single-instance scheduling, CUDA Graph, and KV-pool bottlenecks live inside engine cores (vLLM, SGLang, TensorRT-LLM, LMDeploy, `llama.cpp`, and MLC LLM) and PyTorch Inductor/CUDA Graph capture internals.
3. Multi-replica routing, tiered KV offloading, and P/D or attention-FFN disaggregation live in distributed serving and transport projects (Dynamo, `llm-d`, AIBrix, LMCache, Mooncake, NIXL, 3FS, FastAFD, UCX, UCCL, and NCCL/RCCL).
4. Attribution and workload fidelity depend on matching native profilers (Nsight Systems, Nsight Compute, PyTorch Profiler, `rocprofv3`, `mcTracer`, and Perfetto) with realistic arrival/context traces (Azure, BurstGPT, LMSYS-Chat-1M, Mooncake FAST25, RULER, and LongBench) and standardized evaluators (AIPerf, GuideLLM, MLPerf, and InferenceX).

Always check commit hashes, GPU architecture targets (`SM80` vs `SM90` vs `SM100`/`SM120`, `CDNA3/4`, `MACA`), and precision requirements (`BF16`, `FP8`, `NVFP4`, `MXFP4`, `INT8`) before assuming an upstream optimization or checkpoint transfers to the current host.

## Practice

1. Engines, model definitions, and cross-platform runtimes:
   - [vLLM](https://github.com/vllm-project/vllm) ([docs](https://docs.vllm.ai/), [forum](https://discuss.vllm.ai/)), [SGLang](https://github.com/sgl-project/sglang) ([docs](https://docs.sglang.io/), [cookbook](https://cookbook.sglang.io/)), and [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) ([perf guide](https://nvidia.github.io/TensorRT-LLM/developer-guide/perf-overview.html)) for continuous batching, chunked prefill, Radix/paged KV, CUDA Graphs, and speculative decoding.
   - [Hugging Face](https://huggingface.co/) / [ModelScope](https://modelscope.cn/) model collections, [Transformers](https://github.com/huggingface/transformers), and model-card `config.json` files for exact architecture/tokenizer semantics and stronger published community artifacts when allowed by task rules.
   - [vLLM-metax](https://github.com/MetaX-MACA/vLLM-metax), [vLLM-ascend](https://github.com/vllm-project/vllm-ascend), [llama.cpp](https://github.com/ggml-org/llama.cpp), [LMDeploy](https://github.com/InternLM/lmdeploy), and [MLC LLM](https://github.com/mlc-ai/mlc-llm) for non-CUDA backends, CPU/GPU offload, and compiler-driven deployment.
2. Kernels, quantization, compilers, and hardware guides:
   - [FlashInfer](https://github.com/flashinfer-ai/flashinfer), [FlashAttention](https://github.com/Dao-AILab/flash-attention), [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention), [DeepSeek Open Infra](https://github.com/deepseek-ai/open-infra-index) (`FlashMLA`, `DeepGEMM`, `DeepEP`), [CUTLASS/CuTe](https://github.com/NVIDIA/cutlass), [Triton](https://github.com/triton-lang/triton), and [TileLang](https://github.com/tile-ai/tilelang).
   - [llm-compressor](https://github.com/vllm-project/llm-compressor) and [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) for FP8/NVFP4/INT4/AWQ/GPTQ calibration and kernel-compatible export.
   - Vendor references: NVIDIA [CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html), [Hopper](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html), and [Blackwell](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) tuning guides; AMD [CDNA architecture](https://rocm.docs.amd.com/en/latest/reference/gpu-arch/index.html), [rocm-libraries](https://github.com/ROCm/rocm-libraries), and [AITER](https://github.com/ROCm/aiter); MetaX [developer docs](https://developer.metax-tech.com/doc), [mcoplib](https://github.com/MetaX-MACA/mcoplib), and [mcTriton](https://github.com/MetaX-MACA/mcTriton).
3. Distributed serving, KV transfer, and collectives:
   - [Dynamo](https://github.com/ai-dynamo/dynamo), [llm-d](https://github.com/llm-d/llm-d), [AIBrix](https://github.com/vllm-project/aibrix), [vLLM Production Stack](https://github.com/vllm-project/production-stack), and [Ray Serve LLM](https://docs.ray.io/en/latest/serve/llm/architecture/index.html).
   - [LMCache](https://github.com/LMCache/LMCache), [Mooncake](https://github.com/kvcache-ai/Mooncake), [NIXL](https://github.com/ai-dynamo/nixl), [3FS](https://github.com/deepseek-ai/3FS), [FastAFD](https://github.com/hao-ai-lab/FastAFD), and [Vidur](https://github.com/microsoft/vidur).
   - [NCCL](https://github.com/NVIDIA/nccl), [NVSHMEM](https://docs.nvidia.com/nvshmem/index.html), [RCCL / rocm-systems](https://github.com/ROCm/rocm-systems), [UCX](https://github.com/openucx/ucx), and [UCCL](https://github.com/uccl-project/uccl).
4. Profilers, real traces, and benchmark evaluators:
   - Profilers: [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html), [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/), [PyTorch Profiler](https://docs.pytorch.org/tutorials/beginner/profiler.html), [rocprofv3](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3.html), [Perfetto SQL](https://perfetto.dev/docs/analysis/perfetto-sql-getting-started), and [NERSC Roofline](https://docs.nersc.gov/tools/performance/roofline/).
   - Workloads & evaluators: [AIPerf](https://github.com/ai-dynamo/aiperf), [GuideLLM](https://github.com/vllm-project/guidellm), [MLPerf Inference](https://github.com/mlcommons/inference), [InferenceX](https://github.com/SemiAnalysisAI/InferenceX), [SPEED-Bench](https://huggingface.co/datasets/nvidia/SPEED-Bench), [Azure LLM Inference Trace](https://github.com/Azure/AzurePublicDataset), [BurstGPT](https://github.com/hpmll/BurstGPT), [LMSYS-Chat-1M](https://huggingface.co/datasets/lmsys/lmsys-chat-1m), [Mooncake FAST25](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release), [RULER](https://github.com/NVIDIA/RULER), and [LongBench](https://github.com/THUDM/LongBench).

## Boundaries and Exceptions

When running inside a task with a pinned local engine checkout or offline cluster network, inspect the already-installed package versions (`pip list`, `git rev-parse HEAD`) and the snapshotted `task-inference` knowledge index (`knowledge/index.md`) first before fetching external repositories. Never upgrade global shared environment packages in place during an experiment if doing so mutates baseline `#0` reproducibility; test candidate library builds inside isolated worktrees or `PYTHONPATH` overlays.

## Examples and References

When optimizing an AMD MI300X or MetaX deployment where default Triton GEMM tiles underperform, checking `AITER` / `hipBLASLt` on ROCm or `vLLM-metax` (`MctlassScaledMMLinearKernel` and `mcTriton`) immediately identifies supported native operator entry points and layout contracts. Similarly, cross-checking [InferenceX](https://github.com/SemiAnalysisAI/InferenceX) configurations and SGLang/vLLM issue trackers (`vllm#10318`, `vllm#21278`, `sglang#3471`) reveals exact batch-bucket, collective, and speculative-schedule settings that separate real multi-concurrency gains from benchmark artifacts.

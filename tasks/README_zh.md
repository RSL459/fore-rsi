# 示例任务

[English](README.md) | 简体中文

本目录提供可直接通过 `--task` 运行的任务文件，你也可以复制后按自己的硬件环境和代码仓库修改。其中推理优化任务针对特定模型、特定芯片和特定并发负载深度定制推理代码，在任务文件中明确锁定目标模型与精度、实验硬件范围及评测工况。

## 运行示例

在终端进入 ForeRSI 根目录，指定会话名、工作流与任务文件即可启动：

```bash
forersi --session sglang-throughput \
  --workflow inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/task-workflows/inference-optimization/sglang-throughput_zh.md
```

`--harness`（可选 `pi`、`codex`、`claude` 或 `agy`，默认 `pi`）和 `--model`（默认使用所选后端配置的模型）可按需调整或省略。ForeRSI 会自动准备对应的 Agent CLI、检查登录状态，打开工作区后把任务文件交给 Coordinator 启动团队。若需改成你所在集群的 GPU 数量、权重路径或时间预算，可在启动前修改任务文件副本，或在启动后直接在 Coordinator 窗格里交代。

为自己的项目编写任务文件的方法与模板见用户指南中的[编写任务说明](../docs/guide_zh.md#编写任务说明)。

## 任务工作流：推理优化

| 任务 | 目标与硬件范围 | 团队配置与预算 |
| --- | --- | --- |
| [SGLang 吞吐优化（TP2）](task-workflows/inference-optimization/sglang-throughput_zh.md) | 优化 SGLang 上 BF16 `Qwen/Qwen3.5-35B-A3B` 在并发 1 与 16 下的输出吞吐和 TPOT；单实例最多 2 张 NVIDIA A100，全队并行实验最多 4 张 A100，使用 `foretoken perf` 与 `foretoken eval` 评测 | 4 Explorer、弹性 Checker 池、最多 4 Experimenter、1 Watchdog · 24 小时 |
| [SGLang 单卡 A100 推理优化（AgentX）](task-workflows/inference-optimization/sglang-single-a100_zh.md) | 基于 SGLang `v0.5.23` 优化单张 NVIDIA A100 80GB（`TP=1`）上 BF16 `Qwen/Qwen3.5-35B-A3B`（256K 上下文）的 AgentX 多轮会话流式推理性能；共享集群最多同时动态选用 4 张空闲 A100，评测并发 1 与 16 | 4 Explorer、弹性 Checker 池、最多 4 Experimenter、1 Watchdog（`agy` · `gemini-4-neon` `high`）· 8 小时 |

## RSI 工作流：工作流监督与改进

| 任务 | 目标与验证方式 | 团队配置 |
| --- | --- | --- |
| [监督与改进 Inference 推理工作流](rsi-workflows/rsi-inference_zh.md) | 使用 `--workflow rsi-default` 将 `src/forersi/task_workflows/inference` 登记为初始 `#0`，由 `Supervisor` 结合内层原始运行记录统一完成流程重构、旧代码自动备份、`<3s` 本地预检与任务会话切换实测，再经独立 `Checker` 终审定稿，产出可直接传给 `--workflow <dir>` 复用的工作流目录 | 1 Supervisor（`high`）、1 跨厂商 Checker（`high`） |

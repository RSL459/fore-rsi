<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# 知识包目录

[English](README.md) | 简体中文

ForeRSI 在顶层 `knowledge/` 与 Git 忽略的 `local/knowledge/` 下存放可复用的只读知识包。传入 `--knowledge` 会把所选知识包快照至 `<session>/runtime/knowledge/`。单场会话运行期间产出的新条目则写入可写目录 `<output-dir>/<session>/knowledge_base/`，只读输入包与单场会话产出分开存放。任何包含 `knowledge/index.md` 或 `meta-knowledge/index.md` 的目录都会识别为一个叶子知识包，支持按任意深度的多级分类子目录组织。

## 公共与私有知识包查找优先级

解析 `--knowledge`、`BaseWorkflow.knowledge_bases` 或 `Coordinator` `submit_task` 动态挂载请求时，ForeRSI 按以下五级顺序查找：

1. 显式传入的文件系统目录路径（例如 `./my-kb` 或 `/abs/path/to/my-kb`）
2. 项目或仓库下的私有目录 `local/knowledge/`（已由 Git 忽略，同名优先覆盖公共与内置知识包）
3. 项目或仓库下的公共目录 `knowledge/`
4. 用户全局私有目录 `~/.config/forersi/knowledge/`（Windows 为 `%APPDATA%\forersi\knowledge`）
5. ForeRSI 随包发行的内置目录 `knowledge/`（打包安装至 `share/forersi/knowledge/`）

## 知识包内部结构

每个叶子知识包均采用经 `validate_knowledge_tree` 校验的双分支五段式 Markdown 结构：

```text
local/knowledge/
└── hardware/
    └── sm90-serving/
        ├── knowledge/
        │   ├── index.md
        │   └── kernels/
        │       └── wgmma-register-bounds.md
        └── meta-knowledge/
            ├── index.md
            └── evaluation/
                └── steady-state-trace-gates.md
```

领域知识 `knowledge/` 条目按 `Motivation`、`Principles and Analysis`、`Method`、`Results and Boundaries`、`References`（或对应中文五段标题）组织；方法论 `meta-knowledge/` 条目按 `Motivation`、`Principles and Judgment`、`Practice`、`Boundaries and Exceptions`、`Examples and References`（或对应中文五段标题）组织。

## 命令行、工作流声明与按探索席位分流挂载

你可以通过命令行重复传入 `--knowledge`、在 `BaseWorkflow` 子类上声明 `knowledge_bases = ("my-kb", "task-default")`，或者由 Coordinator 在解析任务时通过 `submit_task(extra_knowledge_bases=[...])` 动态增挂，并在角色分配 `AgentAllocation.knowledge_bases` 中按探索席位分流挂载专属知识包：

```bash
forersi --session sglang-opt \
  --workflow task-inference \
  --task tasks/inference/sglang-throughput_zh.md \
  --knowledge sm90-serving
```

```bash
forersi --session custom-run \
  --workflow task-default \
  --knowledge hardware \
  --knowledge ./project-kb
```

活跃会话会将已挂载的知识包物理快照至 `<session>/runtime/knowledge/<slug>/` 并写入 `manifest.json`，`--reference` 接力会话自动继承前序快照，使后台守护、`forersi resume`、`--ssh` 远端镜像、跨机迁移目录、离线 `Work progress` 查看器与 `report.md` 均保持自包含零断链。角色席位的 `knowledge_bases` 留空时默认挂载当前会话全部知识包；显式指定子集时，该席位在首轮简报与各执行步骤只看到分配给它的内置知识索引加本场共享可写的 `<session>/knowledge_base/`（独立盲审 `Checker` 不挂载可选知识包）。

## 随包内置知识包

ForeRSI 在 `knowledge/` 下随包内置四套知识包，由对应内置工作流默认挂载，也可通过 `sidecar-knowledge` 的 `--source` / `source_knowledge` 直接作为基线引用：

| 知识包名 | 默认挂载工作流 | 核心内容 |
| --- | --- | --- |
| `task-default` | `task-default`、`task-inference` | 外部一手源码与文献检索、秒级能力探针设计、假设优选、评测保真度与会话知识提炼方法 |
| `task-inference` | `task-inference` | 大模型与多模态推理 Roofline 边界、注意力/MoE/量化算子、多卡常驻热替换与图重捕获、KV 与前缀调度、投机解码及多机集合通信 |
| `rsi-default` | `rsi-default` | 原始运行轨迹根因诊断、增量候选工作流目录与热切换契约、在线切流与重开边界及交付物打磨 |
| `forersi-maintain` | `forersi-maintain` | 基础设施层问题归口、单一归属深模块重构与洁净室打包端到端核验 |

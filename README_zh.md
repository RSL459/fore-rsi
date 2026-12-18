<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/forersi-dark.png">
    <img src="docs/assets/forersi-light.png" alt="ForeRSI" width="420">
  </picture>
</h1>

<p align="center"><strong>最好的 AI 使用者，是 AI 自己。</strong><br>面向多 Agent 团队的递归自我改进（RSI）框架</p>

<p align="center"><a href="README.md">English</a> | 简体中文 · <a href="https://shiweijiezero.github.io/fore-rsi/">项目主页</a> · <a href="https://shiweijiezero.github.io/fore-rsi/docs/zh/">在线文档</a> · <a href="https://github.com/shiweijiezero/fore-rsi/discussions">社区讨论</a> · <a href="#社区与参与贡献">微信交流群</a></p>

ForeRSI 将多个 Agent 组织成分工明确的协作团队，针对需要多轮探索和实验验证的复杂任务，在三个层次上持续改进：

- 任务层：团队按工作流分工协作，并行尝试不同方案、修改代码并运行真实实验，凭实验数据决定取舍。独立审查角色与 Watchdog 全程把关纠偏，用户也可随时介入沟通，逐步积累行之有效的方案与领域经验。
- 工作流层：团队遵循的工作流本身也是代码与经验。针对任务运行中暴露的共性短板，可在工作流层设计候选工作流并放到真实任务上实验检验；确认效果更好、推进更快或成本更低后，保存为可直接复用的工作流目录。
- 基础设施层：当工作流中验证有效的机制具备通用价值，或上层迭代需要底层提供新能力时，开发者与 Agent 共同扩展核心模块、整理实验逻辑，经人工确认后合入主干。

<p align="center">
  <img src="docs/assets/forersi-demo_zh.svg" alt="ForeRSI 终端工作区演示：任务启动、探索图、Agent 团队协作与知识库积累" width="840">
</p>

## 快速开始

### 安装

推荐使用 [uv](https://docs.astral.sh/uv/) 安装。它会自动配置独立的 Python 3.13 环境，并将 `forersi`（以及别名 `fore-rsi`、`frsi`）加入 `PATH`：

```bash
uv tool install --python 3.13 forersi
```

<details>
<summary>使用 pip 安装</summary>

在 Python 3.13 及以上环境中执行：

```bash
pip install forersi
```

</details>

<details>
<summary>从源码可编辑安装</summary>

源码构建会一并编译内置终端，需预先安装 [Rustup](https://rustup.rs/) 与系统 C/C++ 编译工具。

进入 ForeRSI 仓库目录执行：

```bash
uv tool install --python 3.13 -e .
```

安装后修改 `src/` 下的 Python 代码会直接生效，无需手动激活虚拟环境。

如果使用 `pip`，请先创建虚拟环境。在 macOS 上，请将虚拟环境放在 `Desktop` 等受系统保护的目录之外，以免后台终端服务无法启动：

```bash
python3.13 -m venv "$HOME/.venvs/forersi"
source "$HOME/.venvs/forersi/bin/activate"
pip install -e .
```

运行 `forersi` 时保持该虚拟环境处于激活状态。

</details>

<details>
<summary>更新或卸载</summary>

更新或卸载前请先[停止正在运行的会话](#停止恢复或删除会话)。卸载程序不会删除已保存的会话数据。

使用 uv 安装发布版时：

```bash
# 更新
uv tool upgrade forersi

# 卸载
uv tool uninstall forersi
```

使用 pip 安装发布版时：

```bash
# 更新
pip install --upgrade forersi

# 卸载
pip uninstall forersi
```

源码可编辑安装如果修改了依赖、Rust 终端源码或构建配置，请在仓库根目录重新安装：

```bash
uv tool install --python 3.13 --reinstall -e .
```

使用 `pip` 可编辑安装时，在原虚拟环境中重新执行 `pip install -e .` 即可。

</details>

<details>
<summary>配置 HTTP 代理</summary>

如果网络环境需要通过代理下载 Agent CLI 或访问模型接口，请在安装或启动会话前设置环境变量（将 `http://127.0.0.1:7890` 换成实际代理地址）：

```bash
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export NO_PROXY=localhost,127.0.0.1,::1
```

</details>

### 启动任务

在终端进入目标项目目录，指定会话名、工作流、后端、模型和 Markdown 任务文件即可启动。例如在 ForeRSI 根目录使用内置 `task-inference` 工作流运行 [SGLang 吞吐优化任务](tasks/inference/sglang-throughput_zh.md)：

```bash
forersi --session sglang-throughput \
  --workflow task-inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/inference/sglang-throughput_zh.md
```

以上参数均可按需调整，省略时使用默认值：

- `--workflow`：要运行的工作流，可选 `task-default`、`task-inference`、`rsi-default`、`forersi-maintain`、`sidecar-checker`、`sidecar-watchdog`、`sidecar-knowledge` 或自定义工作流路径，默认为 `task-default`。
- `--harness`：Agent CLI 后端，默认为 `pi`，可选 `codex`、`claude` 或 `agy`。
- `--model`（及可选 `--effort`）：入口 Coordinator 使用的模型与推理强度，默认沿用所选后端的配置。

启动新会话前，如果本机尚未安装所选后端 CLI，ForeRSI 会自动完成安装、检查凭据并在终端内引导登录，随后启动团队。

若需在无 GPU 的本地环境运行完整的表格数据建模任务，可使用 [Kaggle 房价回归预测](tasks/kaggle/house-prices-cpu_zh.md)（`forersi --session kaggle-house-prices --task tasks/kaggle/house-prices-cpu_zh.md`）。如果不传 `--task`，也可以直接在对话中交代任务：

```bash
forersi --session my-task
```

这会打开入口对话窗格，你可以直接输入优化目标、约束条件与评测命令。任务模板、多后端混搭以及运行中调整团队的方法见[用户指南](docs/guide_zh.md)。

### 后台运行与查看进展

想让任务留在后台继续运行并退回当前 Shell 时，点击侧边栏左下角的 `后台运行`，或先按 `Ctrl+B` 松开再按 `q`。在运行中的会话里连按两次 `Ctrl+C`（已结束的会话按一次 `Ctrl+C`）会停止整个会话，已记录的数据会完整保留。

在 Shell 中查看会话列表或重新打开界面：

```bash
forersi list
forersi --session sglang-throughput
```

当会话已存在时，`forersi --session sglang-throughput` 会打开终端内的工作进展页，同时在 `outputs/sglang-throughput/report.md` 持续更新汇总报告。

### 停止、恢复或删除会话

你可以随时暂停会话并保留断点、报告和日志，稍后继续运行，或在不再需要时彻底清理：

```bash
# 停止工作流与终端服务，保留断点与会话数据
forersi stop --session sglang-throughput

# 从保存的断点恢复会话继续运行
forersi resume --session sglang-throughput

# 停止会话并删除产物目录与关联的 Agent 对话记录（保留跨会话共享缓存）
forersi delete --session sglang-throughput
```

## 工作原理

<p align="center">
  <img src="docs/assets/improvement-loop_zh.png" alt="任务层中团队按工作流并行探索、实现改动并运行实验，由 Watchdog 持续巡检纠偏；工作流层设计候选工作流并在真实任务上验证后保存复用；基础设施层由开发者与 Agent 扩展核心模块并经人工确认合入。" width="720">
</p>

无论执行具体任务还是改进工作流，ForeRSI 都用三个标准衡量进展：

- 效果：实验精度和目标指标取得真实提升。
- 效率：更快走完从提出想法、实验验证到合并方案的全过程。
- 成本：用合理的模型调用与实验算力换取有效突破。

### 任务层：解决具体问题

围绕给定目标，团队按三步循环推进：

1. 探索方案：结合问题背景、初始基线与已有经验，在约束范围内提出可检验的改进思路。
2. 实现改动：在独立工作区完成代码修改，明确需要测试的指标与工况。
3. 实验验证：运行评测并确认环境清理干净，对比基线记录有效结论，决定下一步方向。

内置通用工作流由五类角色协同完成：

| 角色 | 职责 |
| --- | --- |
| Coordinator | 解析任务目标与约束，统筹资源预算与团队规模，响应用户指令 |
| Explorer | 分析问题与已有证据，提出并实现候选方案，根据实验数据总结结论 |
| Checker | 对照任务约束与实验证据，独立审查候选方案、代码改动、测试规则与结束条件 |
| Experimenter | 管理实验资源，执行评测并确认清理干净，提交结构化的实验结果 |
| Watchdog | 巡查原始对话轨迹、任务约束与评测一致性，向队友发送纠偏提醒，在隔离暂存区修复当前会话的共享脚本与探索池状态（经独立盲审 Checker 确认后生效），并作为会话内唯一知识维护者整理知识库 |

### 工作流层：监督与改进工作流

工作流层（`--workflow rsi-default`）与任务层共用同一套运行时，由三类角色配合从零构建新工作流，或在真实任务中持续改进现有工作流：

| 角色 | 职责 |
| --- | --- |
| Coordinator | 明确工作流设计目标、验证任务与资源预算，响应用户指令 |
| Supervisor | 查阅任务原始运行记录，在独立工作区编写和重构候选工作流，并在真实任务会话中切换验证改进效果 |
| Checker | 在候选工作流晋级或会话结项前，独立审查完整工作流代码与内层任务实验结果 |

验证通过的工作流既可切换到运行中的任务会话，也可通过 `forersi --workflow <dir>` 直接独立运行。

### 基础设施层：演进核心框架

当工作流迭代总结出跨任务通用的能力时，开发者与 Agent 会回到基础设施层演进 ForeRSI 本身：

- 扩展核心模块：在多 Agent 调度、后端接入、工作区隔离和知识存储中补齐公共能力，避免各工作流重复造轮子。
- 收敛实现并人工确认：清理试验性临时代码，整理为简洁易维护的核心实现，经人工确认后合入主干。

## 内置与自定义工作流

| `--workflow` | 适用场景 |
| --- | --- |
| `task-default` | 通用任务工作流（`Coordinator`、`Explorer`、`Experimenter`，自动挂载伴随 `Checker` 与 `Watchdog` 子工作流），适用于软件工程、算法研发与开放式课题探索 |
| `task-inference` | 推理优化任务工作流，围绕目标模型、芯片与真实并发负载协同优化权重/草稿模型、算子、调度、显存管理与通信，交付定制推理代码 |
| `rsi-default` | 三角色工作流演进工作流（`Coordinator`、`Supervisor`、`Checker`），监督真实任务运行并迭代产出可复用的工作流目录 |
| `forersi-maintain` | 三角色仓库维护工作流（`Coordinator`、`Maintainer`、`Checker`，配套 `.agents/skills/forersi-maintain/SKILL.md` 与 `scripts/verify_local.py`），在隔离 Git worktree 中将迭代成果重构合并回 ForeRSI 仓库，或执行完整模块盲审 PR 审查 |
| `sidecar-checker`、`sidecar-watchdog`、`sidecar-knowledge` | 伴随式验证盲审、轨迹巡检与知识编纂工作流，既可在任务会话内自动挂载运行，也可配合 `--reference` 独立运行 |
| `<dir>` 或 `<file.py>` | 加载本地工作流目录、Python 文件或 `module:ClassName` 目标，编写方式见[工作流架构与自定义扩展](docs/workflows_zh.md) |

## 文档导航

可浏览[文档索引](docs/README_zh.md)或直接阅读对应指南：

| 文档 | 内容说明 |
| --- | --- |
| [用户指南](docs/guide_zh.md) | 编写任务文件、配置 `pi` / `codex` / `claude` / `agy` 后端、运行中调控团队、查看工作进展与 `report.md` |
| [CLI 参考](docs/cli_zh.md) | 命令语法、`list` 状态说明、启动与日志参数、退出码及目录结构 |
| [工作流架构与自定义扩展](docs/workflows_zh.md) | 内置工作流机制、自定义工作流编写、角色与 MCP 工具接口 |
| [示例任务](tasks/README_zh.md) | 可直接通过 `--task` 运行的 Kaggle 房价预测、SGLang 推理优化与工作流演进示例 |
| [贡献指南](CONTRIBUTING_zh.md) | 源码开发配置、代码检查、发行包构建与 Pull Request 规范 |

## 社区与参与贡献

- 社区讨论：使用答疑、工作流设计交流与实验成果分享欢迎前往 [GitHub Discussions](https://github.com/shiweijiezero/fore-rsi/discussions)。
- 微信交流群：扫描下方二维码加入 ForeRSI 开源社区交流群（当前群码有效期至 2026 年 12 月 25 日；如已过期，请在 [GitHub Discussions](https://github.com/shiweijiezero/fore-rsi/discussions) 留言获取最新入群方式）。
- 问题反馈与案例提交：提交 Bug、功能或工作流提案，或分享可复现实验案例，请使用 [GitHub Issues 模板](https://github.com/shiweijiezero/fore-rsi/issues/new/choose)。
- 更新记录：各版本变更见 [CHANGELOG.md](CHANGELOG.md)。
- 参与贡献与规范：本地构建前置条件、验证步骤与提交规范见 [CONTRIBUTING_zh.md](CONTRIBUTING_zh.md)，并请遵守[行为准则](CODE_OF_CONDUCT.md)与[安全策略](SECURITY.md)。感谢所有[贡献者](https://github.com/shiweijiezero/fore-rsi/graphs/contributors)。

<p align="center">
  <img src="docs/assets/wechat-group.png" alt="ForeRSI 开源社区微信交流群二维码" width="220">
</p>

## 学术引用

```bibtex
@software{forersi2026,
  title   = {ForeRSI: Recursive Self-Improvement for Agent Teams},
  author  = {Weijie Shi and Yehong Xu and Xiaochuan Tian and Qiang Xu and
             Haolun Ma and Jiarun Liu and Jiayao Gong and Ting Zhu and
             Senyu Yang and Xinlei Pu and Kehao Miao and Junle Chen and
             Jounghoon Kim and Jia Zhu and Jiajie Xu and Yaguang Wu and
             Xiaofang Zhou},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/shiweijiezero/fore-rsi}
}
```

## 许可证

[Apache License 2.0](LICENSE)。

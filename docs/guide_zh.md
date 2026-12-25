<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# 用户指南

[English](guide.md) | 简体中文

本指南按实际上手顺序说明如何选对工作流、编写可复现的任务书、挂载自定义或私有技能与知识包、配置四个 CLI 后端、管理后台会话与弹性并发，以及阅读 `Work progress` 与 `report.md`。

- 初次安装与示例试跑：见[快速开始](../README_zh.md#快速开始)
- 命令语法、参数默认值、退出码与目录结构：见 [CLI 参考](cli_zh.md)
- 内置工作流导航与 Python 工作流开发教程：见[自定义工作流](workflows_zh.md)

## 选择工作流

按优化目标以及是否需要外层在线演进工作流，在以下三个主力工作流之间选择：

| `--workflow` | 什么时候选它 | 启动后的行为 |
| --- | --- | --- |
| `task-default` | 软件工程、算法竞赛、表格建模与通用科研课题的单层直跑 | 直接运行探索、实验、独立 `Checker` 盲审与 `Watchdog` 巡检循环，全部预算直接投入解题 |
| `task-inference` | 针对固定模型、加速卡芯片与负载的大模型或深度学习推理优化单层直跑 | 先建立分阶段热点与 Roofline 画像（`shared/target_profile.md` 与 `shared/experiment_runbook.md`），持久化编译缓存至 `<cache-dir>/workflows/task-inference/`，并自动挂载内置 `skills/inference/` 五项加速技能 |
| `rsi-default`（省略时默认） | 数小时以上的无人值守长跑且流程规则可能成为瓶颈，或基于 `--reference` 历史会话演进独立 `--workflow` 目录 | 启动并监督内层 `task-default` 或 `task-inference` 会话（共享同一总预算），在流程规则反复拖慢进展时在线修改工作流提示词与钩子 |

此外，仓库自维护使用 `forersi-maintain`，离线独立盲审、会话体检修复与知识整理可单独调用 `sidecar-checker`、`sidecar-watchdog` 与 `sidecar-knowledge`。

希望把全部 Token 预算直接用于推理集群攻坚时，单层启动 `task-inference`：

```bash
forersi --session vllm-opt \
  --workflow task-inference \
  --task tasks/inference/sglang-throughput_zh.md
```

命令会创建 `outputs/vllm-opt/`，先摸底目标模型与加速卡拓扑，再展开多分支并行优化。

基于已跑完的历史会话复盘流程瓶颈，演进出可独立复用的工作流目录：

```bash
forersi --session refine-task-flow \
  --workflow rsi-default \
  --reference vllm-opt \
  --task tasks/rsi-default/rsi-inference_zh.md
```

ForeRSI 会在真实内层任务运行中验证改版效果，并将通过盲审的工作流包保存在 `outputs/refine-task-flow/workspaces/`。

## 编写任务说明

省略 `--task` 可直接在 Coordinator 对话窗输入需求。写三五句目标说明搭配默认 `$80` 单场预算就能直接开跑，Coordinator 会自动在 `shared/operator_intent.md` 补全正向预期、早期 `screen` 快筛节点与公平边界。

对于持续数小时的可复现长跑任务，在 Markdown 任务书中写清下面四件事并通过 `--task my-task.md` 传入：

1. 目标与公平边界：写清基线参考值、达标线与冲刺目标，同时注明不可妥协的硬约束及其保护目的（例如保持 BF16 精度、上下文长度、留出集标签只读或生成质量一致）。
2. 评测命令与指标优先级：给出把结果写进 `$ARTIFACTS_DIR` 的完整评测命令，区分 10 到 30 秒的快速筛查与全量晋级评测，并写明多并发或多指标并存时以哪项指标作为主判据。
3. 硬件配额与远端机器连接方式：写明本机 CPU 或显卡限制，或说明本机 ForeRSI 如何驱动远端集群。常见实用范式是在本机开发机运行 `forersi`，由 Agent 通过 `rsync` 将候选代码同步到远端 GPU 机器，再经免密 `ssh` 在远端常驻容器内执行评测（写清 SSH 主机别名、常驻容器名、预挂载的只读权重与持久编译缓存路径，以及可用卡号与端口）。
4. 团队并发与预算上限：给出各角色并发数与模型（通常设 2 到 4 名 `Explorer`、每条独立评测队列 1 名 `Experimenter`、1 名跨模型家族 `Checker` 与 1 名 `Watchdog`）；多条探索分支共用单条实验队列时开启 `--elastic-slots`；把代表最终达标的指标写进停止条件，把时长、Token 与美元限额（默认 `$80`）写进预算，后续追加预算不会改变优化目标。

本地 CPU 建模任务书示例：

```markdown
# 降低表格数据五折交叉验证 RMSE

## 优化目标
基于 data/train.csv 开展特征工程与梯度提升树调优，降低五折交叉验证 RMSE。
五折 RMSE <= 0.120 为合格达标线，继续向 <= 0.112 冲刺。

## 约束与预算
- 仅使用 CPU，最多 8 线程，单次评测耗时控制在 120 秒以内
- 保持 data/test.csv 只读且不读取测试标签，防止留出集信息泄漏
- 停止条件：保留折交叉验证 RMSE <= 0.112
- 全局预算：活跃运行时长上限 2 小时，总 API 预估花费上限 $80
- 分后端上限：claude 累计费用达到 $40 后自动切向 codex 继续跑

## 团队分工
- Explorer：1 名 claude (claude-opus-4-6, medium)，1 名 codex (gpt-5.3-codex, medium)
- Experimenter：1 名，codex (gpt-5.3-codex, medium)
- Checker：1 名，pi (deepseek-chat, medium)
- Watchdog：1 名，codex (gpt-5.4-mini, low)

## 评测命令
评测结果写入节点对应的 ARTIFACTS_DIR 目录：

python eval.py --output-dir "$ARTIFACTS_DIR"
```

<details>
<summary>远端常驻容器推理任务书模板（本机运行 ForeRSI + 免密 SSH 与 rsync）</summary>

```markdown
# 优化远端 GPU 节点 SGLang TP2 吞吐与首字后延迟

## 优化目标
在 262144 上下文长度下提升 BF16 Qwen3.5-35B-A3B 在 SGLang 上的 c=16 输出吞吐（tok/s），
并降低 c=1 平均 TPOT（ms/token）。优先晋级在不退化 c=1 TPOT 与 GSM8K 准确率前提下
提升 c=16 输出吞吐的改动。

## 远端集群与公平边界
- 本机运行 ForeRSI，经免密 SSH 连接远端主机 `gpu-box` 的常驻容器 `sglang-dev`
- 每次评测前用 `rsync -az --delete` 将候选代码同步至远端
  `/workspace/candidates/$EXPLORATION_ID/`，再进入 `sglang-dev` 执行
- 可用硬件：0,1 号卡与 30000 端口（单条实验队列）；只读权重位于
  `/models/Qwen3.5-35B-A3B`，持久编译缓存位于 `/cache/forersi-jit`
- 保持 BF16 权重精度、262144 上下文窗口及采样输出一致性
- 停止条件：c=16 输出吞吐 >= 2200 tok/s 且 GSM8K 准确率不退化
- 资源预算：活跃运行时长上限 12 小时，API 预估花费上限 $120

## 团队分工
- Explorer（共 4 槽位，开启弹性并发槽位）：
    - 1 名通用槽位 codex (gpt-5.4, high)：挂载会话全部技能
    - 1 名第一性原理槽位 claude (claude-opus-4-6, high)：仅挂载
      `profile-stage-bottlenecks` 与 `replay-layer-in-seconds`
    - 2 名专项槽位 codex (gpt-5.4, high)：分别聚焦 `kernel-and-attention`
      与 `scheduler-and-ipc`，挂载对应子系统技能
- Experimenter：1 名 codex (gpt-5.4-mini, medium)，仅挂载
  `cache-compile-and-warm-load`、`hot-reload-live-server` 与 `cluster-eval`
- Checker：1 名 claude (claude-opus-4-6, high)
- Watchdog：1 名 codex (gpt-5.4-mini, low)

## 评测命令
同步候选目录后，在 `sglang-dev` 内执行 15 秒快筛或完整 c=1/c=16 压测，
并将 JSON 结果拷回本机 `"$ARTIFACTS_DIR"`：

./scripts/run_remote_eval.sh --host gpu-box --output-dir "$ARTIFACTS_DIR"
```

</details>

正式开跑前，可对任务书与准备挂载的技能跑一次半秒级零 Token 静态校验或交互式只读走查：

```bash
forersi check --workflow task-inference --task my-task.md --skill ./my-skills --static-only
forersi check --workflow task-inference --task my-task.md --skill ./my-skills
```

## 挂载自定义与私有技能

启动时在命令行传入 `--skill`，ForeRSI 会将对应叶子技能目录完整快照到 `<session>/runtime/skills/`，同时保留本机各 CLI 后端原有的全局默认技能。你也可以在任务书的团队分工中点名分配 `local/skills/` 或 `skills/` 下的可发现技能由 Coordinator 自动快照，通过 `--reference` 接力的新会话与托管内层会话也会自动继承已有快照。自定义 Python 工作流可通过 `BaseWorkflow.skills` 预挂载技能，`task-inference` 就是用这种方式自动带上内置推理加速技能的。

ForeRSI 按以下优先级查找 `--skill` 目标（`SKILL.md` 头部写法与内置五项推理加速技能说明见[可选技能目录](../skills/README_zh.md)）：

| 存放位置 | Git 跟踪策略 | 典型用途 |
| --- | --- | --- |
| 显式路径（`./my-skill` 或 `/abs/path/to/skills`） | 由调用方管理 | 直接挂载本地技能目录，或传入父级目录自动展开其下全部含 `SKILL.md` 的叶子技能 |
| `local/skills/` | 已由 `.gitignore` 忽略 | 在项目工作区内放置含内部集群地址、SSH 脚本与私有硬件剖析经验的技能，避免误提交 |
| `~/.config/forersi/skills/`（Windows 为 `%APPDATA%\forersi\skills`） | 仓库外部 | 在同一台机器的多个项目间复用个人或团队私有技能 |
| `skills/` | 随仓库或安装包发行 | 项目公共技能及 ForeRSI 随包发行的 `skills/inference/` 推理加速技能 |

启动时可按技能名（自动检索 `local/skills/` 或 `~/.config/forersi/skills/`）或本地目录路径同时挂载多项技能，也可在 `forersi resume` 恢复时向已有会话增量追加新技能：

```bash
forersi --session serving-opt \
  --workflow task-inference \
  --task my-task.md \
  --skill cluster-ops \
  --skill ./team-kernel-playbooks \
  --elastic-slots \
  --detach
```

```bash
forersi resume --session serving-opt --skill ./new-trace-skill --detach
```

### 按角色与 Explorer 分组差异化挂载技能

技能快照进 `<session>/runtime/skills/` 后，Coordinator 会根据 `my-task.md` 团队分工小节的说明为各槽位分配技能子集（独立盲审 `Checker` 与 `forersi check` 只读走查始终不挂载任务技能）：

- 未指定过滤清单的槽位默认全挂：角色或某组 `Explorer` 未限定技能范围时，默认挂载当前会话快照中的全部技能。
- 指定技能清单的槽位按列表精挂：为某组 `Explorer` 或 `Experimenter` 点名列出技能短名后，该槽位只挂载列出的技能。当会话同时挂载了私有调优预设和中性剖析执行工具时，若希望保留一路不受预设思路束缚的第一性原理 `Explorer`，应为该组显式指定只挂中性剖析与回放工具，不要留空技能列表（留空会挂载全部会话技能，显式只列中性工具才能排除私有预设）。

在 `my-task.md` 的团队分工小节直接写明各分组的职责焦点与技能范围即可：

```markdown
## 团队分工
- Explorer（共 4 槽位）：
    - 1 名全量工具槽位：挂载全部会话技能
    - 1 名第一性原理槽位：仅挂载 `profile-stage-bottlenecks` 与
      `replay-layer-in-seconds`（不挂私有预设技能）
    - 1 名 `attention-kernels` 专项槽位：挂载 `replay-layer-in-seconds`
      与 `priv-kernel-diag`
    - 1 名 `scheduler-batching` 专项槽位：挂载 `profile-stage-bottlenecks`
      与 `priv-sched-trace`
- Experimenter（1 槽位）：仅挂载 `cache-compile-and-warm-load`、
  `hot-reload-live-server` 与 `priv-cluster-runner`
- Checker（1 槽位，跨家族模型）与 Watchdog（1 槽位）
```

## 挂载自定义与私有知识包

启动时在命令行传入 `--knowledge`，ForeRSI 会将对应只读知识包物理快照至 `<session>/runtime/knowledge/`，与单场会话运行期可写产出的 `<output-dir>/<session>/knowledge_base/` 清晰分开。Coordinator 在解析任务书时也会自动发现 `local/knowledge/` 与 `knowledge/` 下尚未挂载的可选知识包按需快照，`--reference` 接力会话则自动继承前序快照。内置工作流通过 `BaseWorkflow.knowledge_bases` 默认挂载配套知识包（`task-default` 挂载 `task-default`，`task-inference` 挂载 `task-inference` 与 `task-default`）。

ForeRSI 按以下五级顺序查找 `--knowledge` 目标（双分支 `knowledge/index.md` 与 `meta-knowledge/index.md` 五段式结构说明见[知识包目录](../knowledge/README_zh.md)）：

| 存放位置 | Git 跟踪策略 | 典型用途 |
| --- | --- | --- |
| 显式路径（`./my-kb` 或 `/abs/path/to/kbs`） | 由调用方管理 | 直接挂载本地知识包目录，或传入父级分类目录自动展开其下全部叶子知识包 |
| `local/knowledge/` | 已由 `.gitignore` 忽略 | 在项目工作区内放置内部芯片参数、私有架构总结与调优经验，避免误提交（同名优先覆盖公共与内置包） |
| 项目 `knowledge/` | 由调用方管理 | 在自有项目仓库内共享团队公共知识包 |
| `~/.config/forersi/knowledge/`（Windows 为 `%APPDATA%\forersi\knowledge`） | 仓库外部 | 在同一台机器的多个项目间复用个人或团队私有知识包 |
| 随包内置 `knowledge/` | 随仓库或安装包发行 | ForeRSI 内置的 `task-default`、`task-inference`、`rsi-default` 与 `forersi-maintain` 四套知识包 |

启动时可按包名或目录路径同时挂载多个知识包，也可在 `forersi resume` 恢复时向已有会话增量追加：

```bash
forersi --session serving-opt \
  --workflow task-inference \
  --task my-task.md \
  --knowledge sm90-serving \
  --knowledge ./project-kb \
  --detach
```

```bash
forersi resume --session serving-opt --knowledge ./new-comm-kb --detach
```

### 按角色与 Explorer 分组差异化挂载知识包

与技能分流对称，Coordinator 支持将已快照的知识包按探索席位差异化分配（独立盲审 `Checker` 与 `forersi check` 只读走查始终不挂载可选知识包）：

- 未限定范围的席位默认全挂：角色或某组 `Explorer` 未指定知识包列表时，可读取当前会话挂载的全部知识包索引与 `<session>/knowledge_base/`。
- 指定知识包列表的席位聚焦对应子集：为某组 `Explorer` 点名列出知识包名称后，该席位在首轮简报与各执行步骤只看到所分配知识包的索引加本场可写的 `<session>/knowledge_base/`，避免其他大型无关知识包分散注意力，并在上下文达到水位轮换至 `-2`、`-3` 继任席位时完整继承绑定。

在 `my-task.md` 的团队分工小节与技能一并写明即可：

```markdown
## 团队分工
- Explorer（共 3 槽位）：
    - 1 名第一性原理槽位：仅挂载 `task-default` 知识包
    - 1 名算子专项槽位：挂载 `task-inference` 与 `sm90-serving` 知识包
    - 1 名全局综合槽位：挂载会话全部知识包
```

## 配置 Agent 后端

ForeRSI 原生调度 Pi、OpenAI Codex、Claude Code 与 Google Antigravity 四个 CLI 后端。未在任务中按角色单独指定时，全队默认使用 `--harness` 选定的后端。

### 首次登录与无头环境凭据

在前景终端启动 `forersi` 时，尚未登录的后端会在终端内引导完成认证。在远程服务器或 `--detach` 后台模式下运行前，可提前准备好环境变量或配置目录：

| 后端参数 | 前景交互登录方式 | 无头环境常用凭据变量 | 配置目录覆盖变量 |
| --- | --- | --- | --- |
| `pi` | 内置供应商选择界面（支持 Google AI Ultra、ChatGPT Codex 等订阅 OAuth 与各家 API Key） | `PI_API_KEYS`（`provider:key` 多密钥池），或单供应商 `OPENAI_API_KEY`、`ANTHROPIC_API_KEY`、`DEEPSEEK_API_KEY`、`OPENROUTER_API_KEY`、`MOONSHOT_API_KEY`、`GEMINI_API_KEY`、`GOOGLE_API_KEY`、`XAI_API_KEY`、`MISTRAL_API_KEY`、`GROQ_API_KEY` | `PI_CODING_AGENT_DIR` |
| `codex` | 浏览器登录、设备码或 API Key | `OPENAI_API_KEY`、`OPENAI_API_KEYS` 或先执行 `codex login --with-api-key` | `CODEX_HOME` |
| `claude` | Claude 订阅账号或 Console OAuth | `ANTHROPIC_API_KEY`、`ANTHROPIC_API_KEYS` 或 `CLAUDE_CODE_OAUTH_TOKEN` | `CLAUDE_CONFIG_DIR` |
| `agy` | Antigravity 登录（`agy login`）或 Gemini Key | `GEMINI_API_KEY`、`GEMINI_API_KEYS`，或设 `AGY_ADC_AUTH=true` 使用 `gcloud` ADC | 面板多账号隔离目录（文件令牌） |

在 `pi` 后端下，若订阅计划与按量 API 同时提供同名模型，建议写成 `google-ai-ultra/gemini-4-carbon` 或 `openai-codex/gpt-5.4` 这类带供应商前缀的标识。启动前核验凭据时会直接定位到对应订阅通道，避免多供应商同名模型产生歧义。

以 Codex 作为入口默认后端启动混合团队任务，各角色混用 Claude 或 Pi 的明细写在任务文件或首条消息里：

```bash
forersi --session mixed-team \
  --harness codex \
  --task path/to/task.md
```

若本机 `claude` 命令封装在自定义脚本里且不在系统 PATH 中，启动前先导出可执行文件路径：

```bash
export FORERSI_CLAUDE_EXECUTABLE="$HOME/.local/bin/claude-work"
forersi --session work --harness claude
```

### 上下文自动压缩与自定义计费单价

团队成员默认在上下文达到 512,000 Token 时开始自动压缩早期对话（物理窗口不足 512K 的模型则在接近自身物理上限处触发压缩）。你可以在任务文件中说明，或在运行中向 Coordinator 发送消息调整自动压缩的 Token 阈值。

如果会话使用了自建网关模型或内置价目表未收录的模型，并启用了美元费用预算，可在 `~/.config/forersi/pricing.toml` 补充每百万 Token 的美元单价：

```toml
[models."deepseek/deepseek-reasoner"]
input = 0.55
cache_read = 0.07
output = 2.19
```

<details>
<summary>四后端上下文窗口、压缩环境变量与联网默认项对照</summary>

| 后端 | 默认窗口与压缩行为 | 常用覆盖项与联网说明 |
| --- | --- | --- |
| `codex` | 未在 `config.toml` 指定窗口时启用模型目录完整容量，并将 `model_auto_compact_token_limit` 设为任务压缩阈值（不超过模型有效窗口上限） | 可在 `config.toml` 中设置 `model_context_window` 或 `model_auto_compact_token_limit`；未显式关闭搜索且策略允许时默认开启 `web_search = "live"`，沙箱内执行联网命令可设 `sandbox_workspace_write.network_access = true` |
| `claude` | 凭据支持 1M 上下文时自动为 Opus 4.6 与 Sonnet 4.6 / 4.5 开启 `[1m]` 窗口，并按任务压缩阈值换算 `--autocompact`（200K 模型在接近自身容量上限处压缩） | 设 `CLAUDE_CODE_DISABLE_1M_CONTEXT=1` 关闭 1M；用 `CLAUDE_CODE_AUTO_COMPACT_WINDOW`、`CLAUDE_CODE_MAX_CONTEXT_TOKENS` 或 `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE` 覆盖上限与压缩比例；默认允许只读网页检索并遵循本机权限规则 |
| `pi` | 将会话模型窗口设为 `min(物理容量, 目标阈值 + reserveTokens)`，使 Pi 原生 `contextWindow - reserveTokens` 在任务目标 Token 数处触发压缩（小窗口模型在接近自身物理上限处压缩） | 在 `$PI_CODING_AGENT_DIR/models.json` 中配置 `modelOverrides.<id>.contextWindow` 或在 `settings.json` 中调整 `compaction.reserveTokens` 可自定义阈值 |
| `agy` | 成员运行时配置写入会话 `runtime/harnesses/agy/`，将自动压缩阈值设为任务目标 Token 数（小窗口模型按物理容量封顶） | 导出 `AGY_CLI_AUTO_COMPACT_OVERRIDE` 可显式覆盖自动压缩 Token 阈值 |

</details>

## 监控额度、暂停恢复与跨机迁移

ForeRSI 将单场会话的账单消耗与账号剩余额度分开记录，支持随时暂停、额度耗尽后轮换账号续跑、后台托管以及整目录跨机搬迁。

### 多账号管理与查看账号额度

在本地运行中或可恢复的会话里，切到 `Work progress` 按 `b` 或 `a` 可打开账号与预算面板（已结束的根会话与 `--ssh` 远程镜像不查本机账号余量）：

- 目录隔离多账号：在 Antigravity、Codex、Claude Code 与 Pi 下点击新增账号按钮，会在独立配置目录中调用原生 CLI 登录，不覆盖宿主机默认凭据。其中 Antigravity 采用文件存储 CLI 令牌，与桌面端 `Antigravity.app` 的系统钥匙串相互独立，同时继续共享本机 SSH 配置、全局技能与历史会话记录，方便你在桌面客户端保持常用账号在线的同时让 ForeRSI 独立绑定或轮换其他账号。新账号在登录完成后生效，运行中的成员在回合边界自动切换并保留原有对话历史。
- 额度与 API 余额：面板展示 Codex、Claude Code 与 Antigravity 的滚动窗口剩余比例与重置时刻；当 Pi 启用标准 DeepSeek、OpenRouter 或 Moonshot 密钥时，同步展示可用余额。
- 本地缓存刷新：查询结果在本地缓存 5 分钟，关闭面板后不会在后台轮询；需要最新读数时点击面板内的刷新按钮。

四个后端行右侧均提供 `[API Key]` 入口，用于按当前会话配置按量付费密钥池（以 `0600` 权限保存在 `<session>/runtime/harnesses/<agy|codex|claude|pi>/api_keys.json`）：

- 显式人工授权：OAuth 订阅额度耗尽时，ForeRSI 不会自动滑落到付费 API 密钥池。只有当你在当前会话显式填入并启用密钥（或在命令行传入 `GEMINI_API_KEYS`、`OPENAI_API_KEYS`、`ANTHROPIC_API_KEYS`、`PI_API_KEYS`）时才会走按量密钥；点击 `[用 OAuth 订阅]` 或 `[用本机账号]` 可在下一轮直接切回订阅或本地账号。
- 按成员槽位固定分流：填入多把以逗号或空格分隔的密钥时（`pi` 后端可写成 `deepseek:sk-...` 这类带供应商前缀的形式），每个成员槽位跨轮次固定绑定同一把密钥，既保留各成员的提示词缓存，又成倍放大单把密钥的每分钟请求与消费速率上限。
- 1-Token 真实生成验活与限流隔离：保存密钥或启动预检时，系统会并发向每把密钥发送 1 个 Token 的最小生成请求，替代免配额的模型列表检查。遇到 `401`（密钥无效）或 `403`（未开启计费或无权限）会按序号与尾号掩码提示具体原因并拦截保存；若多把密钥中有部分触发 `429` 月度消费封顶而其余密钥正常，系统会自动将触顶密钥记入 `disabled_keys` 隔离并启用剩余可用密钥分流，防止探索槽位分到失效密钥。

### 后台启动、重连面板与开启弹性槽位

使用 `--detach` 在后台无人值守启动长任务；当多条 `Explorer` 分支共用单台实验机或单个远端容器排队评测时，一并加上 `--elastic-slots`：

```bash
forersi --session nightly-run \
  --workflow task-inference \
  --task path/to/task.md \
  --skill ./my-skills \
  --elastic-slots \
  --detach
```

命令会打印会话名与产物路径并立即返回 Shell。随时查看状态或重新连回实时 TUI 面板（注意没有 `forersi attach` 子命令；`forersi --session` 在会话运行中时直接接入实时面板，已暂停或结束时打开 `Work progress` 待命视图）：

```bash
forersi list
forersi --session nightly-run
```

连接面板后，先按 `Ctrl+B` 松开再按 `q`（或点击左下角 `[后台运行]` 按钮）即可关闭当前查看窗口并保持后台继续运行。在运行中的会话内连按两次 `Ctrl+C` 会安全停止所有成员并保存断点（等同于在 Shell 执行 `forersi stop --session nightly-run`）；浏览已暂停、待命或已结束的视图时按一次 `Ctrl+C` 即可退出。

未开启 `--elastic-slots` 时，排队等待 `Experimenter` 跑评测的 `Explorer` 分支会一直占住原有槽位。在启动或 `forersi resume` 时加上 `--elastic-slots`（或在聊天窗通知 Coordinator 开启），角色在前序分支被动等待下游评测或审查期间可按需扩展至最高 2 倍并发槽位，避免单条硬件实验队列卡住新方向编码。

### 暂停、追加预算与断点恢复

连接交互工作区时，左侧栏底部提供状态指示与快捷控制，顶部提示栏也会在触发预算上限、额度限流或登录过期时给出单步恢复按钮：

| 界面按钮或开关 | 作用 |
| --- | --- |
| `[|| 暂停]` / `[▶ 恢复运行]` | 暂停新回合调度并保存断点，同时保留健康运行中的后台实验租约，恢复后直接无缝续接 |
| `[■ 终止]` | 停止所有成员与后台在跑实验进程，结束会话并整理最终报告 |
| `[后台运行]`（英文 `detach`） | 仅关闭当前终端查看窗口，让工作流留在后台继续运行 |
| `[+2h 并恢复]`、`[+$80 并恢复]`、`[+500M 并恢复]` | 遇到时长、美元或 Token 预算上限暂停时，一键追加额度并立即续跑 |
| `[去登录 / 换号]` | 登录态失效或单账号限流时，直接打开账号面板完成登录或切换备选账号 |
| `[○ 自动续跑]` | 开启后在服务商返回的确定性额度重置时刻到期后自动恢复，与命令行 `--auto-resume-on-quota-reset` 对应 |

点击 `[|| 暂停]` 或因触达预算、API 额度上限进入暂停时，系统只停止发起新的模型回合，不会触发 `cleanup_command` 强杀正在健康运行的后台压测；恢复运行后，`Experimenter` 会直接检查原进程与已落盘的 `artifacts/` 结果，避免多卡长实验因暂停或换号作废。显式执行 `forersi stop`、`forersi delete`、连按两次 `Ctrl+C` 或点击 `[■ 终止]` 时，则会立即终止本地与远端实验进程以释放加速卡。

当会话因触达活跃时长、美元（默认 `$80`）或 Token 预算上限而暂停时，运行 `forersi --session nightly-run` 打开面板点击顶部提示栏的一键追加恢复按钮（或按 `b` 在账号与预算面板输入新上限并恢复）；也可以运行 `forersi resume --session nightly-run` 后在聊天窗让 Coordinator 上调预算（命令行的 `--budget` 参数仅用于 `forersi check` 预检）。

当 Antigravity、Codex、Claude Code 或 Pi 的已保存账号触发额度上限或短期 OAuth 授权到期时，ForeRSI 会优先切换到同一后端仍有余量的备选账号，全部备选账号不可用后再递补同角色的后备模型；若当前没有可用的后备账号或后备模型，整场会话会保留各成员原有的名称、对话历史与在途实验租约原地暂停，换号或额度重置后恢复运行时直接在原成员槽位上接着往下跑。自动续跑默认关闭；开启 `--auto-resume-on-quota-reset` 或面板开关后，若宿主进程遭遇意外强杀也会从最新断点自动拉起，但不会误重启你手动暂停或用 `forersi stop` 停下的会话。

在本机桌面从不支持 Kitty 内联 PNG 图表的终端启动交互会话时，若系统装有 Ghostty、Kitty 或 WezTerm（Windows 下为 WezTerm），ForeRSI 会自动切到该图形终端以支持顺滑鼠标操作与内联图表；希望留在当前终端时，启动前设置 `FORERSI_HOST_TERMINAL=current`。

### 延续历史会话与跨机迁移

你既可以用 `--reference` 让新会话站在历史探索成果上继续推进，也可以直接把整个会话目录拷到另一台机器续跑。

基于既有会话开启新一轮优化：

```bash
forersi --session sglang-round2 \
  --reference sglang-round1 outputs/other-run \
  --task tasks/inference/sglang-throughput_zh.md
```

传入 `--reference` 后，原会话目录始终以只读方式挂载，不会被新团队改动：

- 任务工作流接力：在任务约束与评测标准一致时，新团队可以直接沿用历史会话中已验证的最优节点作为新基线 `#0`，也可以把多条有价值的候选分支作为只读快照导入，在其上拉出干净的新子分支继续深挖，同时跨多个参考会话吸收 `shared/` 手册与 `knowledge_base/` 经验。
- 工作流演进与独立复核：`rsi-default` 与各 `sidecar-*` 子工作流会直接读取参考会话的探索图、代码差异与原始日志，用于定位流程瓶颈、盲审节点或提炼知识库。

需要把会话搬到算力更强的机器时，直接复制整个 `<output-dir>/<session>/` 目录并在新机器上按路径恢复：

```bash
forersi resume --session /data/runs/sglang-round1
```

如果目录内的评测脚本仍写着旧机器的数据集或权重路径，在 Coordinator 对话窗发一句话提示更新为新机器路径即可继续。

## 在运行中调控团队

会话启动后无需等整轮跑完，随时切到 Coordinator 对话窗用日常语言下达指令即可调整方向或资源：

- 调整探索方向：通知 Coordinator 停掉低收益分支、补充新的技术线索（空闲的 Explorer 会按序接手），或开关弹性并发槽位。
- 热更新预算与团队规模：在 `Work progress` 按 `b` 打开账号与预算面板，可在不中断在跑成员的前提下修改时长、Token 与美元上限、各后端分项限额、角色并发数与模型，也可直接在聊天窗让 Coordinator 修改。
- 异常巡检与按需子工作流：内置 Watchdog 在运行平稳时保持零 Token 休眠，仅在捕获物理进度异常时唤醒，核对代码差异与退出码、向健康槽位同步新事实、秒级打断跑偏回合并用干净交接书重开，以及修正无效测量记录；节点突破经验则在晋升时由 Checker 一并核验入库。你也可以随时用 `sidecar-watchdog` 搭配 `--reference` 在外部对任意会话做体检，或单独运行 `sidecar-knowledge` 整理知识库。

<details>
<summary>手动执行外部集群实验与解除资源清理受阻状态</summary>

如果评测必须在隔离集群上由人工手动运行，可在当前在跑实验结束后让 Coordinator 将 Experimenter 配额设为 0。候选节点进入排队待测状态后，打开 `<output-dir>/<session>/explorations/<id>-<name>/record.md` 查看其代码目录与评测要求。跑完评测并确认测试进程退出后，在同目录写入结构化数据 `experiment_report.json`（可选补充不超过 1 MiB 的实验说明 `experiment_report.md`），随后在聊天窗通知 Coordinator 录入结果。

`experiment_report.json` 中每条测量记录的 `status` 取值含义如下：

| `status` 取值 | 适用场景 |
| --- | --- |
| `"valid"` | 与 `#0` 基线同等工作量且零报错完成的正式评测 |
| `"reference"` | 缩小样本或单算子级别的快速筛查数据 |
| `"failed"` | 评测崩溃、超时或请求被截断（此时 `value` 填 `null`） |
| 空数组 `[]` | 仅做定性编译或功能核验、无数值指标时将 `measurements` 设为空数组 |

若某次实验中断时上报了 `resources_released: false`，系统会保留硬件占用标记并将节点标为待确认资源清理，防止后续实验撞上残留进程。登录机器确认进程、显卡与端口均已释放后，在聊天窗告知 Coordinator 已清理完毕即可放行排队实验，已有合格数据无需重跑。

包含启动复用模式、加载与有效压测耗时、磁盘剖析文件路径及实际执行命令的 `experiment_report.json` 示例：

```json
{
  "exploration_id": "1",
  "experiment_summary": "C16 吞吐较 #0 提升 +14.2%",
  "resources_released": true,
  "execution_mode": "hot_reload",
  "startup_load_seconds": 3.2,
  "active_eval_seconds": 28.5,
  "profile_paths": ["artifacts/iter-1/trace_summary.json"],
  "experiment_commands": ["python shared/run_bench.py --concurrency 16"],
  "measurements": [
    {
      "condition": "random, concurrency 16",
      "metric": "output throughput",
      "unit": "tok/s",
      "direction": "higher",
      "status": "valid",
      "value": 1485.4,
      "evidence": "artifacts/iter-1/summary.json#output_throughput",
      "parents": [
        {
          "exploration_id": "0",
          "value": 1300.6,
          "evidence": "../0-baseline/artifacts/summary.json#output_throughput"
        }
      ]
    }
  ]
}
```

</details>

## 查看 Work progress 与 report.md

连接任意运行中或已保存的会话，既可在终端交互式 `Work progress` 界面浏览全局进展，也可直接打开磁盘上的 Markdown 汇总报告。

### Work progress 界面与快捷键

左侧边栏列出所有角色对话窗格、运行状态按钮、账号与预算入口，以及内嵌或关联的子会话列表；右上角状态徽标同步展示累计花费、活跃运行时长及已配置的费用、Token 或时间预算上限。左侧边栏与 `Work progress` 的 Agent 团队拓扑卡片会明确区分 `运行中`（当前正在执行大模型回合）、`等待中`（零 Token 挂起等待后台在途实验、排队评测、独立 `Checker` 盲审或运行中的内层子会话唤醒）与 `休眠`（名下无任何在途等待工作的真正空闲态）。探索图节点卡片按 `#0` 声明的统一工况顺序，把最多三项指标排成对齐的几列，每行先给出相对最强已测父节点（或 `#0`）的净涨跌幅，并且只靠颜色表达含义，未采纳节点也一样：全量 `"valid"` 评测上升为绿色、下降为玫红、持平为青色，`"reference"` 快筛数值保持琥珀色，下降时涨跌幅转为玫红。当这一行比较的父节点不是 `#0` 时，最右侧还会按同一套配色对齐列出相对 `#0` 的累计变化（例如 `+1.03% #47  +20.8% #0`），卡片变窄时这一列最先收起。节点方案页的预期目标与实验数据页使用同一种对齐表格，依次对比各父节点（最强的排在最前）和 `#0`；多个工况时工况名单独占一行标题，各工况下的数值列上下严格对齐，再长的工况名也不会把数值挤成省略号。点击侧栏任意条目即可切换窗格：点击休眠或后台成员可从第 1 轮起按单行说话人前缀折叠浏览完整对话与工具记录，选中运行中的子会话或 `--ssh` 远端会话的 Coordinator 时则会按需直连其原生交互终端。

在 `Work progress` 焦点下可直接使用的快捷键：

| 按键 | 作用 |
| --- | --- |
| `1` / `2` / `3` | 在顶部切换探索图、Agent 团队与进展曲线（支持 Kitty 图形协议的终端常驻显示曲线页） |
| `-`、`0`、`+` 或 `=` | 缩小、还原 100% 比例或放大上方图谱（也可点击分隔横线上的缩放按钮） |
| `h` / `l` 或 `[` / `]` | 左右平移探索图；按大写 `H` / `L` 以大步长快速平移 |
| `o` / `c` / `m` / `k` | 在下方详情区切换概览、成本与用量、消息空间与任务知识库（选中节点卡片时额外展示方案、实验或巡查报告页） |
| `b` 或 `a` | 打开账号与预算管理面板 |
| `r` 或 `R` | 从断点恢复已暂停或意外中断的会话；当运行中且空闲的 Coordinator 达到多次压缩换新水位时，按 `R` 可在确认后原位无损换新对话窗口 |
| `Esc` 或 `Backspace` | 从子会话视图返回上一级父会话 |
| `Ctrl+B` 松开再按 `q` | 退回当前 Shell 并保持运行中的团队继续在后台工作 |

在进展曲线页中，默认的活跃时间视图会在得分曲线（宽屏下右上角对齐展示最优值、较基线涨幅、参考线与有效点数摘要栏）正下方对齐展示各角色成员的活动泳道（同一席位一条泳道，轮换后的 `watchdog-1-2` 接在 `watchdog-1` 泳道上继续画），直观呈现每位成员负责的节点区间、实验评测占用窗口、已配置但未运行的角色、Watchdog 定期巡查与干预节点、离线暂停恢复边界，以及双层演进会话中的外层监督与内层任务联动轨迹。你也可以将横轴切换为评测步数、美元花费、模型调用次数、Token 总量或实验算力耗时，点击右上角高清图按钮即可用系统看图工具打开高清 PNG 图表。若当前终端不支持内联图形（如 macOS 自带 Terminal.app 或 iTerm2），点击概览页实验对比表里的任意指标名即可直接打开对应 PNG 图表。实验对比表始终把 `#0` 放在第一位：节点少、能在面板宽度内放下时节点作列；节点多到横排放不下时改为 `#0、#1、#2…` 竖排成行、每个指标一列，调整终端大小后自动重排。

### 实时 report.md 与进展图表

每当节点测出新数据或分支结项时，ForeRSI 都会自动更新 `<output-dir>/<session>/report.md` 与 `report_assets/` 目录：

- 任务概览与核心指标进展：汇总当前优化目标、最新巡查报告链接，以及各评测工况相对基线 `#0` 的最优成绩。
- 效率与成本明细：按角色、模型与探索节点统计活跃运行时长、实验算力耗时、热加载与常驻热复用相对冷启动的命中次数、启动加载与有效压测耗时占比、跨分支去重后的 Token 消耗、调用次数和预估美元花费。
- 探索节点、知识库与实验对比：列出基线、活跃、领先、已晋升及近期尝试的关键节点（完整未裁剪历史保存在 `explorations/lineage.sqlite3`），连同已入库的知识条目、按工况分组的测量对比表，以及待确认资源清理提示。
- 里程碑与搜索轨迹图：同时生成动态 SVG 与高清 PNG 图表，对比采纳主干里程碑与全量搜索轨迹，在按活跃时间展开的曲线下方同步绘出各成员工作区间与花费泳道，并在折叠块内附带按活跃时间和按评测步数排列的双横轴视图。

<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI 用户指南

[English](guide.md) | 简体中文

本指南介绍如何选择任务工作流与 RSI 工作流、编写任务说明、配置各 Agent 后端、在运行中调控团队，以及查看工作进展页（`Work progress`）与汇总报告 `report.md`。安装与首次启动见[快速开始](../README_zh.md#快速开始)；完整命令语法、退出码与目录结构见 [CLI 参考](cli_zh.md)。

## 选择工作流：任务工作流与 RSI 工作流

启动会话前，通过 `--workflow` 选择匹配目标的工作流类别（完整机制见[工作流架构与自定义扩展](workflows_zh.md)）：

- 任务工作流（求解具体业务或研究课题）：由 `Coordinator`、`Explorer`、`Experimenter` 及伴随 `Checker`、`Watchdog` 子工作流协同在目标代码库上并行探索与实验验证。通用课题使用默认的 `--workflow task-default`，大模型推理定制使用 `--workflow task-inference`，也可传入 `--workflow <dir>` 加载自定义或演进产出的任务工作流目录。
- RSI 工作流（构建与演进任务工作流本身）：使用 `--workflow rsi-default`，由 `Coordinator`、`Supervisor`、`Checker` 将某个任务工作流目录作为起始 `#0` 代码库，复盘真实运行轨迹、消除流程瓶颈，并在真实任务会话上验收产出可复用的新工作流目录。
- 仓库维护工作流（整理重构仓库与四遍 PR 审查）：使用 `--workflow forersi-maintain`（与 `.agents/skills/forersi-maintain/SKILL.md` 一一对应；在 `fore-rsi` 仓库内使用 Antigravity、Codex、Claude Code、Pi 开发维护时首轮默认启用该规范），在隔离 Git worktree 中通过全套本地门禁与四遍完整模块盲审。
- 伴随子工作流（独立审查、巡检与知识编纂）：`sidecar-checker` 与 `sidecar-watchdog` 在任务工作流内自动挂载，也可配合 `--reference <session>` 独立运行；`--workflow sidecar-knowledge` 用于离线编纂或合流正式 `knowledge_base/`。

## 编写任务说明

你可以在启动后直接在 Coordinator 对话窗格里口述任务，也可以用 `--task FILE` 传入 Markdown 任务文件。把优化目标、固定约束和可复现的评测命令写清楚，团队就能直接建立初始基线 `#0` 并开展可对比的迭代。

| 要素 | 建议写明的内容 |
| --- | --- |
| 目标与指标 | 目标系统或模型、量化指标、优化方向（越高越好或越低越好）及评测工况 |
| 固定约束 | 所有方案必须遵守的前提，例如模型权重、数值精度、接口兼容性或部署资源上限 |
| 实验资源 | 可用硬件或集群容量、可并发分配的设备槽位，以及实验结束后的清理核验要求 |
| 评测方式 | 基线 `#0` 与完整验收使用的参考命令、数据集、随机种子、预热方式及质量检查项，以及可选的快速验证手段（Experimenter 会在开局搭建宿主机共享环境、持久化缓存与快速初筛/探针脚本，并在后续轮次遇到更深层瓶颈或评测耗时上升时持续演进 `shared/` 评测工具） |
| 团队与预算 | 各角色并发配额（`Explorer`、`Checker`、`Experimenter`，以及默认每 30 分钟巡检一次的 `Watchdog`）、可选后端（`harness`）、模型、推理强度、单成员并发子代理上限（`max_subagents`，默认 `5`）、时间/Token/美元预算及全任务停止条件 |

### 最小任务模板

将下面内容保存为 `task.md`，按你的项目修改命令与资源范围，再执行 `forersi --session my-task --task task.md` 即可启动：

````markdown
# 优化服务吞吐与请求延迟

## 目标与约束

- 目标对象：当前仓库中的服务端实现，保持现有接口返回格式与单元测试全部通过。
- 优化指标：在请求并发 16 下提高吞吐量（req/s，越高越好），降低 P95 延迟（ms，越低越好）。
- 固定约束：不修改外部协议格式，不关闭请求参数校验。
- 时间预算：总计 4 小时。

## Agent 团队

2 个 Explorer、1 个 Checker、1 个 Experimenter 与 1 个 Watchdog。

## 实验资源

- 在本机使用 18000-18010 端口范围运行压测，同一时间只运行一个候选服务实例。
- 每次实验结束前停止候选服务进程，并确认端口已释放。

## 基线与评测命令

为每个候选方案准备独立的 Git worktree，先测量未修改基线 `#0` 再评估改动：

```bash
pytest -q
python benchmarks/run_load.py --concurrency 16 --requests 200 --seed 0
```
````

大模型推理优化的完整示例见[示例任务](../tasks/README_zh.md)。

## 选择 Agent 后端

新建会话时通过 `--harness` 选择默认 Agent CLI（供入口 Coordinator 以及未单独指定后端的角色使用），并可指定入口模型和推理强度：

```bash
forersi --session my-task --harness claude --model sonnet --effort high
```

同一个会话里，不同角色甚至同一角色的不同并发槽位都可以混搭不同后端（`pi`、`codex`、`claude`、`agy`）。启动前，ForeRSI 会检查所需 CLI 是否已安装；缺失时自动调用官方用户级安装器，并在当前终端引导登录。团队在任务中用到其他后端时，系统也会在采纳任务前自动准备对应 CLI 并校验凭据。进入运行后，ForeRSI 会统一关闭各后端的交互式提问弹窗和计划审批拦截，避免无人值守流程卡住。

| `--harness` | 原生 CLI | 支持的登录与认证方式 | 说明 |
| --- | --- | --- | --- |
| `pi`（默认） | Pi (`pi`) | 通过 `pi auth login` 登录订阅账号或配置 API Key | 读取 `PI_CODING_AGENT_DIR` 或 `~/.pi/agent`，不改动个人默认配置 |
| `codex` | OpenAI Codex (`codex`) | ChatGPT 浏览器登录、设备码登录、OpenAI API Key 或自定义 `model_provider` | 复用已有 Codex 配置；项目 hook 变更时按原生提示确认 |
| `claude` | Claude Code (`claude`) | Claude 订阅（`--claudeai`）、Anthropic Console（`--console`）或云厂商配置 | 可通过 `FORERSI_CLAUDE_EXECUTABLE` 指定自定义启动脚本 |
| `agy` | Google Antigravity (`agy`) | Google / Gemini Enterprise 登录、`GEMINI_API_KEY` 或 ADC（`AGY_ADC_AUTH=true`） | 兼容 `antigravity` 别名；首次目录信任确认直接在 Coordinator 窗格内完成 |

### 各后端说明

- Pi（`--harness pi`）：未检测到可用凭据，或 `--model` 对应的提供商尚未登录时，启动前会自动打开 Pi 提供商列表并运行 `pi auth login`。
- Codex（`--harness codex`）：沿用本机已有 Codex 配置与 hook 授权记录；遇到新增或改动的项目 hook 时在原生界面确认即可。若自定义 `model_provider` 依赖某个环境变量（`env_key`）但当前未设置，启动前会直接提示缺失的变量名。
- Claude Code（`--harness claude`）：默认调用 `claude`；如需改用转发参数的封装脚本，将 `FORERSI_CLAUDE_EXECUTABLE` 设为命令名或绝对路径。工作流消息直接注入会话，不占用底部输入框。若在某个 Claude Code 窗格按 `Esc` 手动打断了当前回合，向该窗格发一条消息即可恢复自动派工。
- Antigravity（`--harness agy`）：默认复用已登录的 Google 或 Gemini Enterprise 账号，未登录时执行 `agy acp --login`；也可设置 `GEMINI_API_KEY`，或开启 `AGY_ADC_AUTH=true` 使用 [Google Cloud 应用默认凭据](https://antigravity.google/docs/install/#application-default-credentials-adc)（未配置时会引导执行 `gcloud auth application-default login`）。后台未聚焦回合以无头模式运行，点击切换到成员窗格时按需切回原生 `agy` 交互界面。

### 上下文窗口与自动压缩

ForeRSI 默认按 500K token 为各成员配置上下文窗口（可通过 `agent_team.context_window_tokens` 修改），并在用量达到有效窗口 80%（`agent_team.auto_compact_percent`）时自动把早期历史压缩为摘要：

- Pi：自动识别各模型的上下文上限，在默认 500K 目标内设置窗口并按 80% 阈值压缩，不改写个人配置文件；若你在 `models.json` 里显式指定了窗口大小，以显式配置为准。
- Codex：从 `model_catalog_json`、`models_cache.json` 或内置模型规格读取最大可用窗口（默认上限 500K），并在用户未手动覆盖时开启 80% 自动压缩。
- Claude Code：目标窗口超过 200K 且账号支持时自动选用 `[1m]` 变体，按目标窗口与模型上限的较小值开启 `--autocompact`；非 Claude 网关模型会自动注入 `CLAUDE_CODE_MAX_CONTEXT_TOKENS` 与 `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=80`。
- Antigravity：使用模型原生最大窗口，并在未设置时注入 `AGY_CLI_AUTO_COMPACT_OVERRIDE`（默认 500K 预算对应 400K token 触发压缩）。

## 运行中调控任务

任务运行期间，随时可在侧栏切到 Coordinator 窗格，用自然语言下达调整指令。每次修订生效都会写入新的 `runtime/task/revision_<N>.json`，历史版本完整保留。

### 修改目标与约束

优化指标、可改范围或评测规则需要调整时，直接告诉 Coordinator。新要求会实时传达给正在工作的成员；已在跑的实验不会被强行打断重跑，只有当资源授权收窄波及在途作业时，Experimenter 才会停掉受影响的任务并汇报清理结果。

### 调整团队规模、混搭模型与设置巡检周期

你可以随时让 Coordinator 增减各角色并发数、为不同角色或不同槽位指定后端、模型、推理强度和子代理上限（`max_subagents`，默认 `5`，设为 `0` 即禁用），或修改 Watchdog 巡检周期。例如：

> 配置 3 个 Explorer 用 claude 的 opus（每个最多 3 个子代理）、3 个 Explorer 用 codex 的 gpt-5.4（均为 high），2 个 Checker（1 个 claude opus、1 个 codex gpt-5.4），2 个 Experimenter 用 pi 共用 4 张 GPU，并启用 1 个 Watchdog 每小时巡检一次。

Coordinator 会根据任务复杂度、本机可用后端与跨厂商交叉审查需要排定各角色配置（排在首位的 `Explorer` 模型负责建立 `#0` 与 `target_profile.md`）。运行过程中，Watchdog 也会结合各模型的实际产出效率动态建议或调整配额。四个后端的后台回合均以无头模式运行，点击侧栏窗格时再原地切为交互界面。在 `max_subagents` 限额内，每个成员既可按子任务轻重使用自带子代理，也可调用带 `timeout_seconds` 超时保护的 `delegate_subagent` 跨后端委派独立子任务。

修改了 Experimenter 数量或实验资源池时，系统会先暂停派发新实验，等正在运行的评测收尾后更新资源池与团队规模，再继续执行排队实验。

### 暂停派发新实验

如果想让正在跑的测试自然结束，但暂时不再启动新实验，可以告诉 Coordinator：

> 把 Experimenter 配额设为 0，先不要启动新实验。

在途实验跑完后会正常释放设备，新候选留在队列里等待，把配额改回正整数即可恢复执行。

### 追加指定探索方向

探索池默认自主选择下一步方向。如果你想专门验证某个想法，直接告诉 Coordinator：

> 新增一条独立分支，测试开启 CUDA Graph 并把 chunked prefill 设为 4096 的效果。

Coordinator 会把这条方向排进待探索队列，由下一名空闲的 Explorer 接手，不影响现有并发配额。

### 设置时间、Token、金额预算与停止条件

你可以单独或组合设置时长、累计 Token、估算美元金额与指标停止条件，任一上限先达到即平稳收尾停机：

- 时间预算（`time_budget`）：例如 "总时间预算设为 6 小时"。从首个任务版本生效开始累计活跃运行时长，会话暂停期间不计时。
- Token 预算（`token_budget`）：例如 "总模型用量上限设为 5000 万 Token"。按全队去重后的累计输入加输出 Token 封顶，适合包月订阅、内网自建端点或未配置单价的模型。
- 金额预算（`cost_budget`）：例如 "模型总开销控制在 $50 以内"。按未缓存输入、缓存读写、输出和长上下文阶梯价实时累计美元成本；启用该项时所有在岗模型都需有单价配置（内置或写在 `pricing.toml` 中），否则 `submit_task` 会提示补充单价或改用 `token_budget`。
- 动态调整与续跑：中途修订任务不会清零已消耗额度。运行中可随时调高、调低（需高于已消耗值）或取消预算；因预算到点停机后，执行 `forersi resume` 并在 Coordinator 中调高上限即可从原断点继续跑。
- 指标停止条件（`stop_conditions`）：例如 "当某个方案通过 GSM8K 质量检查且 C16 输出吞吐较基线 #0 提升 15% 时结束任务"。须经 Checker 核实实验证据后才会触发全队收尾。

### 查看订阅余量

按 `b` 打开「账号、模型与预算」，也可以在「成本与用量」页点击「账号与预算」。预算面板会显示额度池、周期、剩余额度、重置时间（如有），以及读数来源和本地时间。多个角色共用同一额度池时，每个周期只显示一次。

本地会话启动时通过 Codex 应用服务器的 `account/rateLimits/read` 和 Antigravity 的 `agy usage --json` 查询已登录账号。Antigravity 可分别返回 Gemini 和 Claude/GPT 的额度。Claude Code 2.1.273 及以上版本在订阅支持时通过内置的 `/usage` 读取结构化报告。多个窗口共用结果，最长缓存五分钟。点击「刷新状态」可立即重新查询并重读会话记录。切换已保存的账号后，原账号的查询结果会清除。查看 SSH 镜像时不会查询本机账号。

“共享额度池”一行会列出共用同一份订阅额度的两个入口。Codex 和 Pi/openai-codex 按工作区和用户匹配，Claude Code 和 Pi/anthropic 按组织和账号匹配。Claude Code 已登录时，Pi 还可能查询 Anthropic 的 OAuth 账号资料以核对身份。本地额度缓存只保留身份标识的哈希值。用量范围和周期相同的额度只显示最新一次读数，并标明查询来源。身份信息不足、重置时间冲突或只有会话记录时，仍分开显示。共享标记不影响任务预算和调度。

Pi 会分别查询当前配置中的服务商。各服务商独立刷新。能否读取以下数据，取决于登录方式、权限和服务商返回的字段。

| Pi 服务商 | 可显示的数据 |
|---|---|
| Radius、Vercel AI Gateway | 组织可用余额 |
| OpenRouter | 密钥剩余额度，或在权限允许时读取账户积分余额 |
| DeepSeek、Moonshot AI、小米 MiMo | 按接口返回币种或区域结算币种显示账户余额 |
| Kimi Code、OpenCode Go、Z.AI、MiniMax、小米 Token Plan | 分周期或模型显示剩余百分比，或显示套餐剩余点数 |
| OpenAI Codex、Anthropic、Google AI Ultra | Pi 的 OAuth 登录有效且接口支持时显示套餐余量 |
| GitHub Copilot | 配置 Copilot 的 GitHub 令牌后显示有限额项目的剩余百分比，暂不支持企业域名 |

ForeRSI 读取 `PI_CODING_AGENT_DIR` 或 `~/.pi/agent` 下的 `auth.json` 和服务商专用密钥环境变量。需要执行命令才能获取的密钥、`models.json` 中覆盖的服务商和已过期的 OAuth 令牌会跳过主动查询。Moonshot 国内站与国际站共用 `MOONSHOT_API_KEY` 时，请在 Pi 中选定默认服务商（`moonshotai-cn` 或 `moonshotai`），只会向选定区域发起查询。接口变化或权限不足时，当前账号额度显示为未知。

标有「会话记录于」的 Codex 或 Pi 读数可能属于之前登录的账号。Pi 还会从正常请求的响应头读取 OpenAI 兼容格式和 Anthropic 格式的请求数、Token 速率余量，自定义服务商也可使用。这些计数最长保留一分钟。Pi 账号的主动查询和结果仅限本地查看界面。会话监控只接收本会话记录中的 Pi 读数。账户余额、订阅余量和速率限制分开显示，不改变任务预算、角色并发数或自动恢复行为。

### 暂停、终止与异常自动恢复

运行期间可随时在对话或终端中停下任务，遇到网络抖动或模型额度耗尽时系统也会自动保护现场：

- 口头暂停或结项：告诉 Coordinator "先暂停工作流"，系统会停下执行并保留全部在途分支与断点；告诉 Coordinator "结束整个任务"，系统会归档未完分支并生成最终 `report.md`。
- 网络重连、额度递补与无人值守自动恢复：遇到瞬时断网、流断开或短时限流（`429`）时，Agent 会按指数退避自动重连本地原对话，不丢上下文。如果同一角色配置了多款模型（或配置了 `quota: 0` 的后备模型），某款模型额度用尽（`402` 或订阅限额）时会自动把槽位递补给其余可用模型，原地接手在途分支与实验；当必选角色的全部模型均耗尽额度时，系统会暂停计时、保存全部断点并平稳进入 `stopped` 状态，可随时执行 `forersi resume --model <新模型>` 继续，或开启 `--auto-resume-on-quota-reset`（亦可在 `账号与预算` 弹窗或 `constraints.auto_resume_on_quota_reset` 中随时开关）在跨小时或跨天滚动额度重置后自动从断点恢复运行，并对宿主机意外进程强杀（`SIGKILL` / OOM）执行自动拉起恢复。

### 跨机器继续运行或参考历史会话新开一轮实验

把 `<output-dir>/<session>/` 会话文件夹直接复制到另一台电脑后，把文件夹名或文件夹路径传给 `forersi --session ...` 或 `forersi resume --session ...` 即可打开或继续运行，无需额外的 `export` 或 `import` 命令。如果上一轮会话跑了很多分支、想基于已有成果干干净净新开一轮，可用 `--reference` 传入一个或多个历史会话名或历史会话目录路径：

```bash
forersi --session sglang-round2 \
  --workflow task-inference \
  --reference sglang-round1 sglang-exp-alt \
  --task tasks/inference/sglang-throughput_zh.md
```

ForeRSI 会把历史会话的 `report.md`、`explorations/`、`workspaces/`、`knowledge_base/` 和 `shared/` 以只读方式挂载给新团队，绝不修改原会话。开局时，首名 `Explorer` 与 `Checker` 会核对历史会话与当前任务的约束和评测规则是否一致：一致时直接将历史会话中最强的有效节点立为新会话的 `mature` `#0`（即使原代码目录已回收，也会从 `workspace.patch` 自动还原提交，免去重测 `#0`），同时按需迁入互补前沿节点、共享画像与知识库条目；若约束或评测方式已变，则重新建立 `#0`，保留历史资料供团队只读参考和移植代码。

### 监督、改进并复用工作流目录

内置的 `--workflow rsi-default` 由 `Coordinator`、`Supervisor`、`Checker` 三个角色组成，既能从零编写首版工作流，也能结合正在运行或 `--reference` 传入的任务会话持续改进已有工作流：

```bash
# 启动 RSI 工作流会话，监督并改进推理工作流
forersi --session rsi-inference \
  --workflow rsi-default \
  --reference sglang-round1 \
  --task tasks/rsi-default/rsi-inference_zh.md

# 将验证成熟的候选工作流目录直接用于新任务
forersi --session sglang-next \
  --workflow outputs/rsi-inference/workspaces/3-streamlined-inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/inference/sglang-throughput_zh.md
```

- 统一架构演进与独立终审：`Supervisor` 保持连续上下文，统一负责查阅内层原始对话与实验产物、在 `workspaces/<id>-<name>/` 中直接编写与验证候选工作流，并通过原生命令和运行时控制文件启动和切换内层任务会话；`Checker` 按需在全新上下文中唤醒，在候选工作流晋级 `mature`（`promote_candidate`）或会话结束（`finish`）前独立核验完整源码与内层实验结果。
- 目录直载与平滑切换：任何包含 `workflow.py`（及可选 `agents/`、`subflows/`、`prompts/`、`knowledge_base/`）的目录都能直接传给 `--workflow <dir>` 运行，无需额外包装清单。候选工作流可写入 `runtime/.workflow-switch` 在线热切换（旧工作流自动备份至 `runtime/workflow_archive/`，在途节点按原快照收尾，报错自动回退），也可通过 `forersi resume --detach --workflow <dir>` 重载完整工作流类，或基于 `--reference` 最强节点新开干净会话。

### 由外部人工执行实验

如果实验必须在受控环境中由人工手动运行，可让 Coordinator 在团队配置里去掉 `Experimenter` 角色（若当前有在跑实验，等其结束后再切换）。

候选方案通过审核进入 `queued_for_experiment` 后，节点目录下的 `record.md` 会写明代码路径、实验要求以及报告写入位置（`<output-dir>/<session>/explorations/<id>-<name>/experiment_report.json`）：

1. 按要求完成测试，停掉服务并确认硬件资源已释放。
2. 将实验说明写入同目录的 `experiment_report.md`，将结构化指标写入 `experiment_report.json`（`resources_released` 填 `true`）：

```json
{
  "exploration_id": "1",
  "experiment_summary": "C16 吞吐较 #0 提升 +14.2%",
  "resources_released": true,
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

3. 在对话中告知 Coordinator（例如 "探索项 #1 的实验报告已写好，请转交结果"），校验通过后结果会发回对应的 Explorer 继续分析。完整跑完 `#0` 同等工作量且零报错的正式工况填 `"status": "valid"`，完整跑完的局部快筛或微基准工况填 `"status": "reference"`（定性检查填 `"measurements": []`），崩溃、提前中止或被超时截断的正式工况填 `"status": "failed"` 且 `"value": null`。

## 查看进展与实验结果

### 终端工作区与工作进展页

点击侧栏顶部的 `工作进展`，或在 Shell 中执行 `forersi --session NAME` 即可打开会话界面（查看远程服务器会话时可在本机执行 `forersi --ssh user@host --session NAME` 增量拉取数据并在本地渲染）；执行 `forersi resume --session NAME` 则直接从断点恢复运行。

侧栏把会话中的所有窗格按角色池分组管理（任务工作流分为 `全局`、`探索池`、`实验池`，并在 `子工作流` 下挂载 `sidecar-checker` 与 `sidecar-watchdog` 伴随子工作流；RSI 工作流分为 `全局`、`监督池`、`审查池`，并在下方挂载可展开切换的下辖 `任务会话` 树）。后台和待命窗格直接只读呈现保存的会话记录（支持鼠标拖选复制），仅在按需进入交互时唤醒 CLI。左侧栏底部上方显示当前状态（`● 运行中`、`⏸ 已暂停`、`■ 已停止`、`✓ 已完成`、`✕ 运行失败`）以及 `⏸ 暂停`、`▶ 恢复运行`、`■ 终止` 按钮；底栏可一键切换 `EN/中文`，或点击 `后台运行`（快捷键 `Ctrl+B` 后按 `q`）退回 Shell。

`工作进展` 页面分为上下两栏：

- 顶栏视图切换、状态过滤与成本摘要：顶部切换 `探索图` 与 `Agent 团队`（在支持 Kitty 图形协议的终端中自动增加 `进展曲线`），下方左侧显示活跃配额（如 `3/4`）、受阻提示及可点击过滤显隐的状态圆点（`● 探索中`、`● 实验中`、`○ 未采纳`）；右侧常驻成本与 Token 徽标（如 `$1.52 · 567K Token (55% 缓存)`，设了预算时一并显示上限），点击可直达 `成本与用量`。
- 上半区视图（`探索图`、`Agent 团队` 与按终端能力启用的 `进展曲线`）：
  - `探索图` 从左到右展示基线 `#0` 与各代派生节点（右上角标注作者与模型），用虚线桥（`┄ #ID ┄`）、多父汇流线（`├►`）和选中高亮呈现继承与合并关系，下方按图宽折行排列 `巡查报告` 链；在 RSI 工作流会话中，每个节点卡片还会直接标明关联的下辖任务会话。分隔栏上的 `−` / `+` 支持 50%–150% 缩放，画布支持触控板/滚轮二维滚动与鼠标拖拽平移。
  - `Agent 团队` 展示各角色池成员的运行步骤、关联 `#ID` 节点与在跑子代理数（`子代理 K/M`），在 `#0` 建立前的初始化阶段默认打开。
  - `进展曲线` 仅在支持 Kitty 图形协议的终端中显示，以全宽单图形式内嵌高清 PNG，支持在 `里程碑演进` 与 `探索轨迹` 间切换，并提供 `时间`、`步次`、`费用`、`轮次`、`Token`、`算力` 六种横轴；不支持内嵌 PNG 的终端不显示该栏，可直接在下半区 `概览` 的实验对比表选择 `里程碑图` 或 `轨迹图` 后点击任意指标列头打开对应高清 PNG 文件。
  - 支持点击或方向键选卡片，点击分隔栏箭头收起下半区，拖动分隔栏调整上下高度。
- 下半区详情标签：
  - 左侧固定四个会话级标签：`概览`（可折叠的优化目标、下辖子工作流列表、带 `里程碑图` / `轨迹图` 切换与可点击指标列头的按工况实验对比表，以及探索进展与未采纳分组）、`成本与用量`（总开销、缓存命中率、预算进度，以及均可折叠的 `按角色查看`、`按模型查看`、`按节点查看`、`按成员查看` 表格）、`消息空间`（可按作用域分组折叠并逐条展开 `<session>/shared/` 下的共享文档与脚本）和 `任务知识库`（可按领域知识、元知识与类别分组折叠并展开 `<session>/knowledge_base/` 下的条目）。
  - 选中节点后右侧出现 `节点方案` 与 `实验数据`（顶部列出负责成员、父节点、耗时与单节点成本，下方提供可折叠的 `子工作流` 列表以点击原地下钻查看该节点调用的子工作流并按 `Esc` 返回，同时方案结论、方案说明、推进记录、测量指标、父节点对照、实验记录、实验需求和执行命令均支持折叠）；选中巡查卡片则打开支持按小节折叠的 `巡查报告`。在下半区任意文字（含可点击标题与表格行）上按住鼠标拖动选区即可自动复制到系统剪贴板，不会误触折叠或跳转。

### 处理受阻项与清理确认

节点出现 `受阻`（`Blocked`）标记时，说明需要人工核实或由 Coordinator 处理：

- 实验清理未确认：若实验中断时未能确认资源释放（`resources_released: false`），系统会保留占用标记，防止后续实验撞上残留进程。请登录机器确认相关进程已退出、GPU 与端口已释放，再告知 Coordinator 确认放行，原有实验数据可直接复用而无需重测。
- 共享资源槽位不足：若待测实验因未确认清理的旧实验占住槽位，或任务配置的 `experiment_resources.units` 少于多卡评测需求而无法启动，请先确认清理或让 Coordinator 更新 `experiment_resources`。

### 阅读 report.md 与趋势图

工作流运行期间会在 `<output-dir>/<session>/report.md` 实时生成汇总报告，并在 `<output-dir>/<session>/report_assets/` 输出趋势图表：

- 全局摘要与成本拆解：包含任务目标、结束原因、最新巡查报告链接、并排对比初始基线 `#0` 与当前最好节点的 `核心指标进展` 表、活跃运行时长与实验设备耗时、去重 Token 与美元成本（按角色、模型、节点拆分）、各节点耗时总表（直链 `progress.md` 与 `record.md`），以及 `<session>/knowledge_base/` 知识条目索引。
- 相对 `#0` 的实验对比：`实验对比` 按评测工况（`condition`）分组制表，把测量值与相对 `#0` 的涨跌百分比合在同一格（如 `1250 (+25%)`）。涨跌仅在相同工况、指标、单位与方向下对比 `valid` 实验值与 `#0` 基线；正数始终代表改善（`↑` 越高越好，`↓` 越低越好），局部快筛（`reference`）保留在各节点自己的记录文件中。
- 里程碑图与搜索历史图：每个指标小节附带按突破顺序绘制的采纳里程碑图（标注关键跃升分数与方法简写）和按活跃运行时间绘制的搜索轨迹图（若任务声明了外部参考基准 `reference_benchmarks`，还会一并绘制水平对比参考线），展开折叠区还可切换时间轴与步数轴视图。

### 模型定价与自定义单价

ForeRSI 自动汇总 `pi`、`codex`、`claude`、`agy` 四个后端的主对话与子代理记录，按内置公开单价（含长上下文阶梯价）与本地 Pi 模型目录估算等价 API 美元成本。使用无公开单价的内部模型或自建网关时，系统仍会精确统计各类 Token 数并标出未定价模型名。

如需为内部模型或折扣网关配置每百万 Token 美元单价，可在 `~/.config/forersi/pricing.toml`（设置了 `$XDG_CONFIG_HOME` 时位于 `$XDG_CONFIG_HOME/forersi/pricing.toml`，Windows 下位于 `%APPDATA%\forersi\pricing.toml`）中填写：

```toml
[models."internal-coder-70b"]
input = 2.0
output = 10.0
cache_read = 0.2
cache_write = 0.0
```

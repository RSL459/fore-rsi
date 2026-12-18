<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# 工作流架构与自定义扩展

[English](workflows.md) | 简体中文

ForeRSI 将团队编排逻辑与底层 Agent CLI、会话存储解耦。所有工作流都在同一套调度、探索图与知识库引擎上运行，在 `src/forersi/workflows/` 下按职责正交划分为四类并由各工作流类自声明 `workflow_name`：

日常任务编写与会话操作见[用户指南](guide_zh.md)，命令行参数与子命令说明见 [CLI 参考](cli_zh.md)。

## 四类工作流：任务工作流、RSI 工作流、仓库维护工作流与伴随子工作流

| 类别 | 优化或审查对象 | 代表工作流 | 角色配置 | 最终交付物 |
| --- | --- | --- | --- | --- |
| 任务工作流（`workflows/task/`） | 具体业务代码库、算法或研究课题 | `--workflow task-default` / `--workflow task-inference` / `--workflow <dir>` | `Coordinator` / `Explorer` / `Experimenter`（自动挂载伴随 `Checker` 与 `Watchdog` 子工作流） | 经实验验证的代码方案、汇总报告 `report.md` 与领域 `knowledge_base/` |
| RSI 工作流（`workflows/rsi/`） | 任务工作流本身（`workflow.py`、角色提示词、校验钩子与知识库） | `--workflow rsi-default`（及 `rsi-<domain>`） | `Coordinator` / `Supervisor` / `Checker` | 经真实任务会话验收的可复用工作流目录（可直接用 `--workflow <dir>` 加载或热切换） |
| 仓库维护工作流（`workflows/maintain/`） | ForeRSI 仓库代码的整理合并、重构与盲审 PR 审查 | `--workflow forersi-maintain`（配套 `.agents/skills/forersi-maintain/SKILL.md` 与 `scripts/verify_local.py`） | `Coordinator` / `Maintainer` / `Checker` | 独立 Git worktree 中通过 `scripts/verify_local.py` 本地验证与双遍盲审的仓库改动或审查报告（仅在用户明确授权时推送或提交 PR） |
| 伴随子工作流（`workflows/sidecar/`） | 会话内的独立验证盲审、轨迹巡检纠偏或知识编纂 | `--workflow sidecar-checker` / `--workflow sidecar-watchdog` / `--workflow sidecar-knowledge` | `Coordinator` + 独立盲审 `Checker`（`sidecar-checker`），或 `Coordinator` + 主责角色（`Auditor` / `Curator`）+ 独立盲审 `Checker` | 节点晋级审查结论、巡查报告与干预操作、或校验通过的 `knowledge_base/` 目录 |

四类工作流模块化组合：任务工作流在求解具体课题时，将验证盲审与轨迹巡检委托给单一归属的伴随子工作流（挂载在 `<session>/subworkflows/sidecar-checker/` 与 `<session>/subworkflows/sidecar-watchdog/` 下，也可通过 `--workflow sidecar-* --reference <session>` 独立运行）；当多次运行暴露出共性流程瓶颈时，启动 RSI 工作流将该任务工作流作为 `#0` 诊断演进，产出收敛更快的新工作流目录（与第一层 Watchdog 互补并存，由第二层独占 `.workflow-switch`）；当需要把迭代成果整理合并回 ForeRSI 仓库或按严格工程规范审查 PR 时，使用 `forersi-maintain` 在独立 Git worktree 中配合 `scripts/verify_local.py` 与零污染盲审完成改动。

## 运行时架构概览

每个 ForeRSI 会话由三个解耦的层次协同驱动，编写工作流时只需聚焦 Python 编排逻辑：

| 层次 | 核心类型与模块 | 职责边界 |
| --- | --- | --- |
| 工作流编排层 | `BaseWorkflow` / `TaskPoolWorkflow` / `BaseCoordinatorAgent` / `SharedCache` / `WorkflowRunner` / `Workgroups` / `AgentScheduler` / `BaseAgent` | 管理角色注册、后端/模型并发配额、工作组生命周期、待命恢复、分级消息投递、步骤级 MCP 工具校验与跨会话共享缓存。 |
| 原生 Agent 运行时 | `AgentRuntime` 各后端适配器（`pi` / `codex` / `claude` / `agy`） / `ToolMcpHost` / `collect_session_usage` | 检查 CLI 登录凭据，分配前台入口窗格与后台无头回合及成员专属 MCP 端点，保持连续自动压缩对话，并跨后端统计 Token 与成本。 |
| 会话存储与视图 | `Task` / `ExplorationPool` / `ExperimentReport` / `WatchdogReports` / `KnowledgeBase` / `SharedDocs` / `Work progress` | 在 `<output-dir>/<session>/` 持久化探索图、单节点记录、按 `global` / `workgroup` / `member` 分级可见的共享与消息空间 `shared/`、知识库 `knowledge_base/`、进展曲线与实时 `report.md`。 |

### 生命周期归属

`WorkflowRunner` 负责管理 `BaseWorkflow` 外层的会话生命周期：

1. 校验会话目录（`<output-dir>/<session>/`）并绑定共享缓存（`--cache-dir`），写入记录宿主 PID 与 `WorkflowState.RUNNING` 状态的 `runtime/workflow.json`。
2. 启动 `workflow.tool_mcp_host.serve()`，在 `127.0.0.1` 随机端口开启本地 HTTP 服务，为每个活跃 Agent 提供独立的 MCP 工具端点。
3. 执行 `await workflow.run(workspace_id)`：在 `self.subflow_tasks` 任务组中运行 `run_workflow(workspace_id)`，退出前调用 `close_workflow()` 并统一关闭所有工作组成员。
4. 将最终 `WorkflowState`（`completed`、`stopped` 或 `failed`）写回 `runtime/workflow.json`。

工作流内部由 `AgentScheduler` 按角色配额（`AgentAllocation`，含默认 `5` 的子代理并发上限 `max_subagents`）分配成员名称与模型槽位；某款模型额度耗尽时，会自动将槽位递补给同角色其余可用模型（含 `quota: 0` 的后备模型）。每个 `BaseAgent` 默认挂载 `list_team_members`、分级可见消息工具 `send_team_message`（`global` 全局、`workgroup` 同组、`member` 定向，独立终审 `Checker` 自动隔离防污染）与跨后端子代理工具 `delegate_subagent`，后台未聚焦回合以无头模式运行，Token 与美元成本由 `collect_session_usage` 统一归集到成员、角色与节点。

## 任务工作流：内置 `task-default` 与 `task-inference`

### 通用任务工作流（`task-default`）

`TaskDefaultWorkflow`（`--workflow task-default`，位于 `forersi/workflows/task/default/`）直接调度 `Coordinator`、`Explorer` 与 `Experimenter`，并按需挂载 `sidecar-checker` 与 `sidecar-watchdog` 伴随子工作流完成验证与巡检。

#### 角色职责与工作组

| 角色 | 所属位置 | 核心职责 | 专属 MCP 工具 |
| --- | --- | --- | --- |
| `Coordinator` | `global` 入口工作组 | 解析 `--task` 或用户对话生成 `TaskRevision`，调控配额、预算与启停状态，下发指定探索方向。 | `submit_task`、`resume_workflow`、`stop_workflow`、`request_exploration_direction`、`relay_experiment_result`、`confirm_experiment_cleanup` |
| `Explorer` | `explorers` 探索池 | 建立或从 `--reference` 继承 `#0` 基线；全程保持连续自动压缩对话跨节点积累认知，每个分支在独立 worktree 实现单一核心方案，实验异步返回后优先在原作者热会话分析结项，将指标突破或基座里程碑提请晋级 `mature`。 | `announce_exploration_focus`、`submit_exploration_item`、`submit_reference_adoption`、`report_no_viable_direction`、`switch_primary_parent`、`submit_exploration_update`、`submit_next_action` |
| `Experimenter` | `experimenters` 实验池 | 开局现场调通资源锁、共享热环境、渐进快筛与运行手册，并在后续轮次随前沿瓶颈变化持续迭代 `shared/` 快筛、微探针与评测基建；在连续对话中对排队分支做独立实验前预期评估与排序（含算力满载时的后台预筛），淘汰重复或低上限方案、退回启动报错分支、自主认领高预期实验、提前止损落后运行，并提交结构化测量报告。 | `assess_queued_experiment`、`claim_experiment`、`return_queued_experiment`、`set_experiment_resources`、`set_experiment_capacity`、`track_experiment`、`list_experiments`、`confirm_experiment_cleanup`、`submit_experiment_report` |
| `Checker`（`sidecar-checker`） | `<session>/subworkflows/sidecar-checker/` | 对 `--reference` 迁入、`#0` 基线、写前反问及候选 `#1+` 晋级均执行一步全新上下文跨模型家族独立盲审（候选 `publish=True` 与 `finish` 单独审查，并直接配发隔离校验工作区执行对抗与对等验证）。 | `submit_publication_check`、`submit_reference_check`、`submit_socratic_challenge` |
| `Watchdog`（`sidecar-watchdog`） | `<session>/subworkflows/sidecar-watchdog/` | 作为会话内消息提醒、纠偏与唯一知识维护者，在连续 `Auditor` 对话中按实质进展与异常信号零空转唤醒并运行 2 至 3 步状态机（一手证据与全局状态检查 `WatchdogInspectionAudit` -> 非紧急故障下发现问题时深挖协同角色与早期节点 `WatchdogDeepIssueExcavation` -> 行动提交 `WatchdogAuditDecision`）；日常 `observe` 直接发布巡查报告、队友消息提醒与 `requested_directions`；修改 `shared/` 或 `<session>/knowledge_base/` 时只在隔离暂存区（`staging/review-<N>/`）写入，连同探索池状态干预（`invalidate_measurements`、`demote_mature_nodes`、队列取消、配额调配）一并交给独立盲审 `Checker` 核验后带冲突检测提交。不修改 `.workflow-switch`（归第二层 `rsi-default` 独占）也不直接改写候选 `workspaces/`。 | `submit_watchdog_inspection`、`submit_watchdog_deep_issue_excavation`、`submit_watchdog_audit`、`submit_intervention_check` |

#### 执行流程

```mermaid
flowchart TD
    Start["Coordinator 发布 TaskRevision (submit_task)"] --> Seed["首名 Explorer 迁入 --reference 前沿或编写 target_profile.md 并登记 #0"]
    Seed -->|"无需上机实验"| BasePub{"Checker 终审 #0"}
    Seed -->|"需跑基线评测"| BaseExp["#0 优先进入 experimenters 实验池"]
    BaseExp --> BaseConclude["Explorer 分析 #0 实验数据"]
    BaseConclude -->|"修正配置重试"| Seed
    BaseConclude --> BasePub
    BasePub -->|"退回修改"| Seed
    BasePub -->|"通过"| OpenPool["放开 explorers 探索池并发 (explorer-1..K)"]
    OpenPool --> NextTask{"是否有待结项的已完成实验？"}
    NextTask -->|"有"| Conclude["原作者 Explorer 在连续热会话中分析结果"]
    NextTask -->|"无"| Propose["Explorer 单轮选向、登记候选 (#ID)、完成改动并提交"]
    Propose -->|"异步排队送测"| ExpQueue["Experimenter 选单认领资源执行评测（默认 --elastic-slots=False 等待结果）"]
    Propose -->|"无需实验"| Conclude
    Propose -.->|"回退 / 返工"| Implement["独立工作区补改、本地快检并提交实验需求"]
    Implement -->|"异步排队送测"| ExpQueue
    ExpQueue -->|"启动预检失败直退 (retire=false)"| Implement
    ExpQueue --> ExpReport["Experimenter 写入报告并释放设备"]
    ExpReport --> ReadyQueue["加入待结项队列并刷新 report.md 与 frontier_brief.md"]
    ReadyQueue --> NextTask
    Implement -->|"无需实验"| Conclude
    Conclude -->|"节点内继续深挖 (retry / advance)"| Implement
    Conclude -->|"未达标自行退役 (publish=false)"| NextTask
    Conclude -->|"publish=true 或申请 finish"| PubCheck{"Checker 池终审发布与结项"}
    PubCheck -->|"退回补证"| Conclude
    PubCheck -->|"通过"| Publish["晋升保留 mature 工作区，或归档补丁回收退役目录"]
    Publish --> NextTask
    Start --> Watchdog["sidecar-watchdog 按增量与异常唤醒：促合流、查异常分数、整编知识库"]
```

内置任务工作流分四个协同环节运转：

1. 任务发布与在线修订：`Coordinator` 发布首版 `TaskRevision` 后，探索、实验、巡检与报告子流程并发启动。后续目标变更会实时通知在岗成员；仅调整配额或预算时写入收件箱，不打断在跑实验。
2. 基线建立、连续会话与异步探索：首名 `Explorer` 从 `--reference` 迁入前沿节点，或登记 `#0` 优先送测并编写 `shared/target_profile.md`，同时放开 `explorers` 并发配额。每名 `Explorer` 全程保持一条连续自动压缩对话，在独立目录验证单一核心假设，实验返回后优先回到原作者连续热会话结项，申请晋级 `mature` 时交由并发 `Checker` 池终审。默认开启额度保护（`--elastic-slots=False`），提交 `experiment_spec` 后等待对应实验完成再开新分支；显式开启 `--elastic-slots` 后会立即腾出槽位推进新方向。
3. 评测基建持续演进、自主选单与前段止损：首名 `Experimenter` 开局先现场调通资源锁、热复用与渐进快筛流程，后续轮次遇到新瓶颈或评测变慢时继续升级 `shared/` 快筛脚本与微探针，并在连续对话中对照待测队列自主选单认领实验。重复方案直接退回归档，启动报错直接弹回原作者热对话修复，运行中明显落后的分支提前终止并释放设备。
   退回实验被拒后，原负责人仍可重试。实验池会恢复对排队中和运行中实验的完成监听，并找回中断实验中通过校验的报告。复查超时不会打断当前轮次。连续两次停滞后，空闲同伴可在轮次间接管实验及其独占资源。资源在 `Experimenter` 确认释放前保持占用。清理待确认满十分钟会触发 `Watchdog` 复查，清理仍会继续。
4. 实时报告与异常巡检：状态变更自动刷新 `report.md`、`frontier_brief.md` 与进展曲线。`Watchdog` 按异常信号与阶段进展唤醒，直读原始对话、`operator_intent.md`、`lineage.sqlite3` 与实验产物，发送队友提醒与 `requested_directions`，在隔离暂存区修复 `shared/` 评测脚本与 `<session>/knowledge_base/` 知识条目，并通过 `invalidate_measurements` 作废截断测量、通过 `demote_mature_nodes` 撤回问题 `mature` 节点以及调配配额，全部状态与文件改动经独立盲审 `Checker` 通过后冲突安全生效。

### 推理优化任务工作流（`task-inference`）

`TaskInferenceWorkflow`（`--workflow task-inference`，位于 `forersi/workflows/task/inference/`）继承自 `TaskDefaultWorkflow`，围绕目标模型、目标芯片与并发负载深度定制推理代码：

```bash
forersi --session sglang-throughput \
  --workflow task-inference \
  --model gpt-5.4 \
  --task tasks/inference/sglang-throughput_zh.md
```

它在通用任务工作流之上增加了三项推理专用能力：

- 目标模型与硬件画像：开局自动整理层尺寸、显存开销与算力上限（`shared/target_profile.md`），并在机器上测量硬件拓扑、NUMA 亲和性与热启动耗时（`shared/experiment_runbook.md`）。
- 18 类推理领域知识库：在 `forersi/workflows/task/inference/knowledge_base/` 内置涵盖注意力、MoE、投机解码、量化、算子融合、CUDA Graph、集合通信与 KV 调度等分类知识，供成员按需检索并持续补充实验结论。
- 全栈探索、分级快筛与工作量对等校验：持久化共享编译缓存与热权重，在质量底线内开放更优量化/混合精度权重、更优投机 Drafter 及内核与执行图协同演进；先用秒级微基准或短窗快筛（`reference`）核验单点收益，再以完整完成请求与词元工作量对等检验多并发正式评测（`valid`）并合流至统一主干。

## 伴随子工作流（`sidecar-checker`、`sidecar-watchdog`、`sidecar-knowledge`）

位于 `forersi/workflows/sidecar/` 下的三款伴随工作流均可内嵌挂载或配合 `--reference` 独立启动：

- `SidecarCheckerWorkflow`（`--workflow sidecar-checker`，位于 `forersi/workflows/sidecar/checker/`）：由任务工作流在 `<session>/subworkflows/sidecar-checker/` 按需挂载（也可配合 `--reference` 独立运行），为候选节点直接配发隔离校验工作区并执行一步跨模型家族独立盲审，避免串联两次冷启动开销。
- `SidecarWatchdogWorkflow`（`--workflow sidecar-watchdog`，位于 `forersi/workflows/sidecar/watchdog/`）：由任务工作流在 `<session>/subworkflows/sidecar-watchdog/` 挂载（也可配合 `--reference` 独立运行），通过 2 至 3 步 `Auditor` 状态机在隔离暂存区修改 `shared/` 与会话内唯一写入的 `knowledge_base/`，结合直接投递的 `observe` 队友提醒与经独立盲审 `Checker` 核证的 `intervene` 冲突安全提交（`.workflow-switch` 由第二层 `rsi-default` 独占）。
- `SidecarKnowledgeWorkflow`（`--workflow sidecar-knowledge`，位于 `forersi/workflows/sidecar/knowledge/`）：由 `Coordinator`、`Curator`、`Checker` 三角色协同，离线整理外部社区前沿方案，或将历史会话与工作流中的实战经验去重转正到正式 `knowledge_base/` 目录：

```bash
forersi --session inference-kb \
  --workflow sidecar-knowledge \
  --reference sglang-round1
```

  - 基线盘点与分批隔离编纂：`#0` 快照指定的已有正式工作流知识库（如 `task-inference`、`task-default` 或显式目录）或初始化干净空索引，后续 `#1..#K` 节点在隔离工作区按专题执行新增、合并升级与冗余精简。
  - 一手源码核证与多父盲审：`Curator` 直查上游源码、论文与 `--reference` 实验记录，写清现有社区方案的假设妥协与突破空间；`Checker` 在全新上下文中对照单父或多父基线核对变更并校验目录规范，通过后同步至 `<session>/knowledge_base/` 及任务授权的目标目录。

## RSI 工作流：内置 `rsi-default` 与工作流目录演进

`RsiDefaultWorkflow`（`--workflow rsi-default`，位于 `forersi/workflows/rsi/default/`）把某个任务工作流目录当作待优化的 `#0` 代码库，由 `Coordinator`、`Supervisor`、`Checker` 三类角色构建、监督并演进工作流本身：

```bash
# 复盘已有任务会话轨迹，演进 task-inference 工作流
forersi --session rsi-inference \
  --workflow rsi-default \
  --reference sglang-round1 \
  --task tasks/rsi-default/rsi-inference_zh.md

# 直接加载演进产出的 mature 工作流目录运行新任务
forersi --session sglang-next \
  --workflow outputs/rsi-inference/workspaces/3-streamlined-inference \
  --model gpt-5.4 \
  --task tasks/inference/sglang-throughput_zh.md
```

- 零空闲 Token 监听与直读原始证据：首轮由 `Supervisor` 快照目标工作流（或从零创建目录）登记为 `#0`。间隔期内，`SessionMonitor` 只盯守显式托管的内层会话，在里程碑、已验收的 Watchdog 干预（`interventions.json`，忽略常规 `observe` 脉冲）或故障时零空闲 Token 唤醒 `Supervisor`，直接提供主会话及伴随子工作流原始对话、`lineage.sqlite3`、原始 `artifacts/`、`shared/` 脚本与源码路径。
- 精简架构演进、遇问题深挖与两遍独立盲审：`Supervisor` 按 2 至 5 步状态机运作（合并的一手证据与动态诊断 `EvidenceAndDynamicsReview` -> 发现问题时开启深挖 `DeepIssueExcavation` 排查协同角色与早期节点，并允许在深读后撤回修改计划 -> 确需改工作流时进入方案设计 `WorkflowDesignPlan`（仅结构性改动触发改前跨家族反问）-> 改动与本地校验 `WorkflowChangeExecution`（通过与工作流无关的 `forersi.workflow_runtimes.hygiene.check_workflow_hygiene` 检验）-> 结项提交 `SupervisionTurnDecision`（合并改后完整模块清理检查，并支持 `promote_candidate` 时一次 `finalize_session=true` 结项））。申请晋级 `mature` 或结项时，唤醒全新盲审 `Checker` 执行两遍核查（`WorkflowCodeAndCraftAudit` 查代码、模板与卫生 -> `WorkflowCheckDecision` 查内层原始轨迹、工作量对等与推进速度并直接给出终审结论）。
- 独占 `.workflow-switch` 与独立目录复用：第二层 `Supervisor` 独占 `<inner>/runtime/.workflow-switch`（旧版自动备份，异常毫秒级回退），与第一层 Watchdog 并存无锁冲突，并在晋级或结项时写出 `<session>/shared/upstream_graduation.md` 供第三层承接。每个晋级 `mature` 的工作流目录均可通过 `forersi --workflow <dir>` 独立稳定运行。

## 仓库维护工作流：内置 `forersi-maintain`

`ForersiMaintainWorkflow`（`--workflow forersi-maintain`，位于 `forersi/workflows/maintain/default/`，与跨工具独立技能 `.agents/skills/forersi-maintain/SKILL.md` 及本地校验脚本 `scripts/verify_local.py` 一体联动）由 `Coordinator`、`Maintainer`、`Checker` 三角色协同承担第三层四项核心工作：主动排查 `outputs/<session>` 运行轨迹与仓库深层问题（`audit` 与 `evolve`）、打磨内置工作流与提示词结构、将可复用知识与诊断工具整理固化到经 `validate_knowledge_tree` 校验的正式 `knowledge_base/` 与归属模块、全栈完善运行时/TUI/终端/双语文档代码，以及执行完整模块 PR 盲审（`review_pr`）：

```bash
forersi --session consolidate-runtime \
  --workflow forersi-maintain \
  --reference rsi-inference
```

- 自适应三阶段 worktree 维护与历史决策溯源：`Maintainer` 按三阶段推进（历史与设计阶段 `ScopeAndDesignPlan`，核对 `git log -S/-L`、`docs/architecture-decisions_zh.md`、三条路线对比与须保留防线 -> 结构性改动触发简短跨家族改前反问 -> 实现与验证阶段 `WorktreeExecutionAndAudit`，在独立 `workspaces/<id>-<slug>/` 完成改动、清理完整模块死代码并运行 `scripts/verify_local.py` -> 结项决策 `MaintenanceTurnDecision`，晋级或退役候选并自动追加 `shared/decision_ledger.md`）。
- 零污染两遍独立盲审与显式 PR 授权边界：`Checker` 在全新上下文中启动（`evolve` 模式不注入作者自辩摘要与 `record.md`，直接从原始用户需求、工作树源码 diff、决策台账与 git 历史出发），依次完成独立行为复原与对抗性边界探测（`BlindTechnicalReview`），以及核对卫生检查、工作树洁净度、真实本地验证命令与零阻塞缺陷终审（`MaintenanceCheckDecision`）。远端 `git push` 与 `gh pr` 变更默认拦截（`allow_remote_pr_actions=false`），仅在用户明确指示时执行。
- 交互式 Skill 与维护工作流同标准运行：在 Antigravity、Codex、Claude Code 或 Pi 中直接维护 `fore-rsi` 仓库时，首轮默认加载 `.agents/skills/forersi-maintain/SKILL.md`，与 `--workflow forersi-maintain` 遵循同一套四步流程与 `scripts/verify_local.py` 本地校验，小改快修、结构改动必过改前反问、本地全量验证与零污染盲审。

## 编写自定义工作流

自定义工作流直接复用同一套调度器、终端窗格管理与 MCP 工具运行时，所需公开类型均可从顶层包 `forersi` 导入。

### 完整示例：迭代式代码审查工作流

在项目目录下新建 `review_workflow.py`。下面的工作流启动入口角色 `Author` 与审查角色 `Reviewer`，循环审查修改直至通过或达到 `--max-attempts` 上限：

```python
import asyncio
from pathlib import Path
from typing import Literal
from forersi import (
    AgentConfig,
    BaseAgent,
    BaseWorkflow,
    ExpectedToolCalls,
    Workgroup,
    WorkflowConfig,
    WorkflowState,
    register_agent_tool,
)


async def submit_draft(summary: str, *, author: "AuthorAgent") -> dict[str, object]:
    """Submit a summary of the current workspace changes for review."""
    if author.active_step_calls is not None:
        author.require_tool_submission("submit_draft")
    author.latest_summary = summary
    author.draft_ready.set()
    return {"submitted": True}


async def submit_verdict(
    approved: bool, summary: str, *, reviewer: "ReviewerAgent"
) -> dict[str, object]:
    """Record whether the reviewed changes are approved and summarize findings."""
    reviewer.require_tool_submission("submit_verdict")
    reviewer.verdict = (approved, summary)
    return {"approved": approved}


class AuthorAgent(BaseAgent):
    role_name = "Author"

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: "ReviewWorkflow",
    ) -> None:
        self.draft_ready = asyncio.Event()
        self.latest_summary = ""
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            tools=[register_agent_tool(submit_draft, author=self)],
        )
        self.system_prompt = "You are the Author. Implement the request or review feedback, then call submit_draft with a concise summary."

    async def revise(self, prompt: str) -> bool:
        self.draft_ready.clear()
        return await self.request_submission(
            prompt, ExpectedToolCalls(step="draft", tools=frozenset({"submit_draft"}))
        )


class ReviewerAgent(BaseAgent):
    role_name = "Reviewer"

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: "ReviewWorkflow",
    ) -> None:
        self.verdict: tuple[bool, str] | None = None
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            tools=[register_agent_tool(submit_verdict, reviewer=self)],
        )
        self.system_prompt = "You are the Reviewer. Inspect the workspace diff and tests, then call submit_verdict with your decision."

    async def review(self, summary: str) -> tuple[bool, str] | None:
        self.verdict = None
        prompt = f"Review the current workspace changes.\n\nAuthor summary:\n{summary}"
        ok = await self.request_submission(
            prompt, ExpectedToolCalls(step="review", tools=frozenset({"submit_verdict"}))
        )
        return self.verdict if ok else None


class ReviewWorkflow(BaseWorkflow):
    workflow_name = "code-review"
    agent_roles = {AuthorAgent.role_name: AuthorAgent, ReviewerAgent.role_name: ReviewerAgent}

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.review_log = session_directory / "latest_review.md"
        self.checkpoint_file = self.workflow_runtime_directory / "checkpoint.json"

    async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
        author = await self.start_entry_agent(AuthorAgent, workspace_id)
        review_group = await self.workgroups.create(
            workspace_id=workspace_id, agents=(ReviewerAgent,)
        )
        reviewer = review_group.member(ReviewerAgent)
        if self.config.task is not None:
            if not await author.revise(
                f"Implement the task in {self.config.task} and call submit_draft."
            ):
                return WorkflowState.STOPPED
        else:
            await author.draft_ready.wait()

        for _ in range(self.config.max_attempts):
            verdict = await reviewer.review(author.latest_summary)
            if verdict is None:
                return WorkflowState.STOPPED
            approved, summary = verdict
            self.review_log.write_text(summary + "\n", encoding="utf-8")
            if approved:
                return None
            if not await author.revise(
                f"Address this review feedback and call submit_draft:\n\n{summary}"
            ):
                return WorkflowState.STOPPED
        return WorkflowState.STOPPED
```

### 实现要点

#### 1. 定义异步 MCP 角色工具

角色工具是返回 `dict[str, object]` 的 `async def` 函数，MCP 服务会根据函数签名与 docstring 自动生成输入 Schema：

- 只把推进工作流步骤状态、跨工作组唤醒和写入共享状态库的操作注册为 MCP 工具；命令行启动、复制目录、读写文件与本地检查脚本直接交给 Agent 自带的 Bash、Python 与文件工具执行。
- 暴露给模型的参数写成带类型注解的普通参数（如 `approved: bool`、`summary: str`），内部依赖写成仅限关键字参数（如 `*, reviewer: "ReviewerAgent"`），再用 `register_agent_tool(submit_verdict, reviewer=self)` 绑定隐藏。
- 受控步骤工具在入口调用 `agent.require_tool_submission("submit_verdict")` 拦截非当前步骤误调或重复提交；需要让模型当轮修正重提时，从 `mcp.server.mcpserver.exceptions` 抛出 `ToolError`。
- 入口 Agent 的工具如果既允许在自由聊天中调用、又允许在受控步骤中调用（如未传 `--task` 时的 `submit_draft`），先判断 `if author.active_step_calls is not None:` 再调用 `require_tool_submission`。

#### 2. 继承 `BaseAgent` 定义角色

每个角色继承 `BaseAgent` 并设置类属性 `role_name`：

- 构造函数签名保持 `(self, agent_name: str, workgroup: Workgroup, agent_config: AgentConfig, *, workflow: MyWorkflow)`，将绑定好的 `tools` 传给 `super().__init__(...)`（`BaseAgent` 会自动挂载 `list_team_members`、`send_team_message` 与 `delegate_subagent`）。
- 在 `__init__` 中设置 `self.system_prompt`，调度器创建实例后会立即传入该提示词启动终端窗格。
- 单次强类型提交步骤可在子类上声明 `step_models = (VerdictDecision,)`（继承 `BaseModel` 并指定 `tool_name`），一行调用 `decision = await self.ask(prompt, VerdictDecision, validate=...)` 直接获取校验后的返回值；单轮需多次调用工具或多工具二选一时，使用 `await self.request_submission(prompt, ExpectedToolCalls(...))`（多工具任选其一设 `require_all=False`，补交重试通过 `retry_prompt` 传入简短提示）。

#### 3. 继承 `BaseWorkflow` 编排流程

每个工作流继承 `BaseWorkflow`：

- 设置非空 `workflow_name` 并在 `agent_roles = {Role.role_name: Role, ...}` 中登记全部角色；运行期动态调配配额可用 `async with self.agent_scheduler.role_quota_update(allocations):`。
- 按职责存放文件：面向用户的报告与交付物写在 `self.session_directory`（`<output-dir>/<session>/`），内部断点写在 `self.workflow_runtime_directory`（`<session>/runtime/workflow/`），跨会话复用的仓库、编译产物与环境放在 `self.shared_cache`。`forersi delete --session <name>` 只清理 `self.session_directory`，保留 `self.shared_cache`。
- 需要读取实时 Token 与美元开销时调用 `self.collect_usage()`，需要立即写入 `runtime/usage.json` 时调用 `self.flush_usage()`。
- 用 `await self.start_entry_agent(AuthorAgent, workspace_id)` 启动主入口 Agent，用 `await self.workgroups.create(...)` 创建其余工作组，通过磁盘文件而非跨组复制长聊天记录来共享上下文。
- `run_workflow` 正常结束返回 `None`（记为 `WorkflowState.COMPLETED`），提前停止返回 `WorkflowState.STOPPED`。

## 运行与分发自定义工作流

### 本地文件或目录直接运行

向 `--workflow` 传入工作流目录、`<path/to/file.py>[:ClassName]` 或 `module:ClassName` 即可直接启动：

```bash
forersi --session review-1 --workflow review_workflow:ReviewWorkflow
```

ForeRSI 会自动把当前目录与 Git 仓库根目录加入 `sys.path`，校验工作流类合法并检查后端凭据后打开终端工作区。

### 打包为 Python 插件分发

若希望在任意目录通过简短名称调用，可在 `pyproject.toml` 中注册 `forersi.workflows` 入口点：

```toml
[project.entry-points."forersi.workflows"]
code-review = "my_package.review_workflow:ReviewWorkflow"
```

安装到 `forersi` 所在环境后（如 `uv tool install --python 3.13 --with ./my-package forersi`），即可直接按名称运行：

```bash
forersi --session review-1 --workflow code-review
```

## 复用内置存储与 TaskDefaultWorkflow

- 继承扩展 `TaskDefaultWorkflow`：可保留任务探索循环及伴随 `sidecar-checker`、`sidecar-watchdog` 子工作流，按需替换 `agent_roles`、重写 `effective_team_roles`、`extra_role_tools`、`effective_watchdog_interval_seconds`、通过 `prompts_dirs`（支持 `{% extends "task-default/<role>/<step>.j2" %}` 按块覆盖）与 `knowledge_base_dirs` 叠加领域提示词和知识库，或重写 `validate_direction_submission`、`validate_exploration_submission`、`validate_experiment_report`、`validate_conclusion_submission` 等校验钩子。
- 通过 `BaseWorkflow.run_subworkflow` 组合调用其他工作流：任意工作流均可调用 `await self.run_subworkflow(workflow, task=..., node_id=...)`（传入 `"sidecar-knowledge"` 等内置工作流名、工作流目录路径或 `BaseWorkflow` 子类），在 `<session>/subworkflows/<name>/` 下后台静默执行子工作流。子工作流直接共享父会话的 `ToolMcpHost` 与 `SharedCache`，Token 与费用自动汇总进父会话及关联 `node_id`，并在对应节点的 `节点方案 -> 子工作流` 区域直接展示，支持一键原地下钻查看。
- 在自定义 `BaseWorkflow` 中接入 `Work progress` 与 `report.md`：直接复用 `ExplorationPool`、`Task`、`ExperimentReport`、`WatchdogReports`、`KnowledgeBase` 与 `write_task_report`。`Work progress` 直接只读解析会话目录下的 SQLite 与 JSON 存储（并支持通过 `BaseWorkflow.team_graph_metadata()` 声明自定义工作组队列与连线），无需修改 UI 代码即可展示探索图、团队协作图、指标对比、巡查报告与知识库。

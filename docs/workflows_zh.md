# 工作流架构与自定义扩展

[English](workflows.md) | 简体中文

ForeRSI 将团队编排逻辑与底层 Agent CLI、会话存储解耦。工作流只负责定义团队角色、工作组分工、推进步骤的 MCP 工具以及结束条件。你可以直接使用内置的 `default` 或 `inference` 任务工作流（`forersi/task_workflows/`），使用平行的 `rsi-default` 工作流（`forersi/rsi_workflows/default/`）创建、监督与改进工作流，通过 `--workflow <dir>` 加载任意工作流目录，或基于 `forersi` 公开 SDK 用 Python 编写新工作流。

日常任务编写与会话操作见[用户指南](guide_zh.md)，命令行参数与子命令说明见 [CLI 参考](cli_zh.md)。

## 架构概览

每个 ForeRSI 会话由三个独立的层次协同驱动，编写工作流时只需关心 Python 编排逻辑，无需处理各 CLI 的进程控制或底层存储细节：

| 层次 | 核心类型与模块 | 职责边界 |
| --- | --- | --- |
| 工作流编排层 | `BaseWorkflow`、`SharedCache`、`WorkflowRunner`、`Workgroups`、`Workgroup`、`AgentScheduler`、`BaseAgent`、`ExpectedToolCalls`、`register_agent_tool` | 管理角色注册、按槽位配置的后端/模型/推理强度并发上限、工作组生命周期、成员消息投递、步骤级 MCP 工具校验、跨会话共享缓存及工作流运行状态。 |
| 原生 Agent 运行时 | `AgentRuntime` 各后端适配器（`pi`、`codex`、`claude`、`agy`）、`ToolMcpHost`、`collect_session_usage`、`TokenUsage`、`ModelPricing` | 安装并检查 CLI 登录凭据，在内置终端（`forersi-terminal`）分配独立窗格，挂载单成员专属的本地 MCP 端点，投递消息、检测回合结束、按阈值重置过长对话，并跨后端去重统计 Token 用量与美元成本。 |
| 会话存储与视图 | `Task`、`ExplorationPool`、`ExperimentReport`、`WatchdogReports`、`KnowledgeBase`、`SharedDocs`、`write_task_report`、`Work progress` 界面 | 在 `<output-dir>/<session>/` 持久化运行记录、任务版本历史、SQLite 探索图、单节点记录、共享空间 `shared/`、会话知识库 `knowledge_base/`、实时 `report.md` 与趋势图，并在 `<cache-dir>/` 共享仓库、编译缓存与运行环境。 |

### 生命周期归属

`WorkflowRunner` 负责管理 `BaseWorkflow` 外层的会话生命周期：

1. 校验会话目录（`<output-dir>/<session>/`）并绑定共享缓存（`--cache-dir`），写入记录宿主 PID 与 `WorkflowState.RUNNING` 状态的 `runtime/workflow.json`。
2. 启动 `workflow.tool_mcp_host.serve()`，在 `127.0.0.1` 随机端口开启本地 HTTP 服务，为每个活跃 Agent 提供独立的 MCP 工具端点。
3. 执行 `await workflow.run(workspace_id)`：在 `self.subflow_tasks` 任务组中运行 `run_workflow(workspace_id)`，退出前调用 `close_workflow()` 并统一关闭所有工作组成员。
4. 将最终 `WorkflowState`（`completed`、`stopped` 或 `failed`）写回 `runtime/workflow.json`。

工作流内部由 `AgentScheduler` 按角色配额（`AgentAllocation`，含默认 `5` 的子代理并发上限 `max_subagents`）分配成员名称与模型槽位；某款模型额度耗尽时，会自动将槽位递补给同角色其余可用模型（含 `quota: 0` 的后备模型）。每个 `BaseAgent` 默认挂载 `list_team_members` 与跨后端子代理工具 `delegate_subagent`，后台未聚焦回合以无头模式运行，Token 与美元成本由 `collect_session_usage` 统一归集到成员、角色与节点。

## 内置 Default 工作流

`DefaultWorkflow`（`workflow_name = "default"`）由五类角色组成通用的探索与实验闭环。

### 角色职责与工作组

| 角色 | 所属工作组 | 核心职责 | 专属 MCP 工具 |
| --- | --- | --- | --- |
| `Coordinator` | `global`（入口 Agent，应用 CLI `--model` 与 `--effort`） | 解析 `--task` 文件或用户对话生成结构化 `TaskSubmission`，更新角色配额与预算，暂停、停止或恢复工作流，下发指定探索方向，并转交外部实验报告或清理确认。 | `submit_task`、`resume_workflow`、`stop_workflow`、`request_exploration_direction`、`relay_experiment_result`、`confirm_experiment_cleanup` |
| `Explorer` | `explorers` 探索池（`explorer-1..K`；首名成员先负责 `#0`） | 兼容时直接从 `--reference` 迁入 `#0`、前沿节点与 `shared/` 文档，冷启动时编写 `shared/target_profile.md` 并建立 `#0`；每个新节点开启干净对话，送测期间按 `node-<id>` 暂存并在实验返回后恢复原对话继续分析深挖；自行结项淘汰未达标分支（`publish=false`），将实测胜出方案提审晋级 `mature`。 | `submit_exploration_item`、`submit_reference_adoption`、`report_no_viable_direction`、`submit_exploration_update`、`submit_next_action`、`record_knowledge_entry` |
| `Checker` | `checkers` 弹性审查池 | 按配额按需拉起（多模型时优先交叉选用不同厂商模型），仅在 `--reference` 迁入、申请晋级 `mature`（`publish=true`）或申请结项时唤醒，按最多 4 项一批核查完整改动源码、实际评测命令与原始 `artifacts/`，审完即重置对话。 | `submit_publication_check`、`submit_reference_check` |
| `Experimenter` | `experimenters` 实验池 | 首次启动时准备宿主机共享环境与缓存并编写 `shared/experiment_runbook.md`；空闲开启新一波实验时重置对话，结合完整待测队列、指标进展与热实例状态用 `claim_experiment` 自主选单认领实验，用 `return_queued_experiment` 退回重复方案或把启动失败分支弹回原作者热对话修复（`retire=false`）；执行中监控前段轨迹提前止损，确认清理后提交实验报告。 | `claim_experiment`、`return_queued_experiment`、`set_experiment_resources`、`set_experiment_capacity`、`track_experiment`、`list_experiments`、`confirm_experiment_cleanup`、`submit_experiment_report`、`record_knowledge_entry` |
| `Watchdog` | `watchdogs` 巡检池 | 仅在产生实质进展、出现测量或崩溃异常、设备利用率偏低或到达自定周期时以全新对话唤醒；直接运行诊断命令与外部检索核实情况（不改动在途候选代码），向队友发送纠偏提醒，清理无效排队实验，追加合流或探索方向，动态调整角色配额与资源槽位，发布巡检报告并整理 `<session>/knowledge_base/`。 | `submit_watchdog_report`、`record_knowledge_entry`、`remove_knowledge_entry`、`inspect_session_trajectories` |

### 执行流程

```mermaid
flowchart TD
    Start["Coordinator 发布 TaskRevision (submit_task)"] --> Seed["首名 Explorer 迁入 --reference 前沿或编写 target_profile.md 并登记 #0"]
    Seed -->|"无需上机实测"| BasePub{"Checker 终审 #0"}
    Seed -->|"需跑基线评测"| BaseExp["#0 优先进入 experimenters 实验池"]
    BaseExp --> BaseConclude["Explorer 分析 #0 实测数据"]
    BaseConclude -->|"修正配置重试"| Seed
    BaseConclude --> BasePub
    BasePub -->|"退回修改"| Seed
    BasePub -->|"通过"| OpenPool["放开 explorers 探索池并发 (explorer-1..K)"]
    OpenPool --> NextTask{"是否有待结项的已完成实验？"}
    NextTask -->|"有"| Conclude["原作者 Explorer 恢复节点热对话分析结果"]
    NextTask -->|"无"| Propose["新对话 Explorer 阅读 frontier_brief.md 并注册候选 (#ID)"]
    Propose --> Implement["在独立工作区实现改动、本地预检并提交实验需求"]
    Implement -->|"暂存节点对话并送测"| ExpQueue["释放 Explorer；Experimenter 选单租卡跑评测"]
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
    Start --> Watchdog["watchdogs 巡检池按增量与异常唤醒：促合流、查失真、整编知识库"]
```

内置工作流分四个协同环节运转：

1. 任务发布与在线修订：`CoordinatorAgent` 发布首个 `TaskRevision`（`runtime/task/revision_1.json`）后，探索、实验、巡检与报告子流程同时启动。后续若修改了目标或约束，系统实时通知在岗成员；若仅调整并发配额、设备池或预算，则写入成员收件箱供下一轮读取，不打断在跑实验。
2. 基线建立、并行探索与对话暂存：开局先由首名 `Explorer` 迁入兼容的 `--reference` 最强节点作为 `#0`，或编写 `shared/target_profile.md` 并测量 `#0`（`#0` 定稿前至多开启 2 名探路 `Explorer`，定稿后放开全部配额）。每个新节点以干净对话启动，读取 `explorations/frontier_brief.md`、`shared/` 与 `knowledge_base/*/index.md` 后在 `workspaces/<id>-<name>` 实现单一核心机制；提交 `experiment_spec` 后暂存该节点的对话（`stash_conversation("node-<id>")`）并立即腾出槽位，待实验完成后恢复原对话结项。未达标分支（`publish=false`）由 `Explorer` 自行结项并归档 `workspace.patch`（仍保持任一单项最好成绩的分支保留代码目录）；申请晋级 `mature`（`publish=true`）与任务结项由 `Checker` 终审。
3. 选单认领实验、启动前直退与前段止损：`Explorer` 只描述实验需求，具体命令拼装、耗时预估、热环境复用与卡位隔离统一由 `Experimenter` 负责。`Experimenter` 对照完整待测队列、指标上限与热实例自主选单：重复或父节点已证伪的方案直接退回退役（`retire=true`）；编译或启动报错尚未跑出指标的直接退回原作者热对话修复（`retire=false`）；正常运行的实验在前段若已崩溃或明显落后于当前最好水平，立即提前终止并反馈原因。
4. 实时报告与按异常唤醒的巡检：存储更新时自动刷新 `report.md`、`explorations/frontier_brief.md` 与趋势图。`Watchdog` 在 `#0` 和首批节点结项后做首次现场核查，之后按测量异常、连续崩溃、低设备利用率或自定间隔唤醒，直接查阅完整改动代码与对话记录、执行诊断命令、通过 `invalidate_measurements` 将截断失真或错跑二进制的测量记录立即作废为 `failed`（`value=None`）、调度合并方向并精简知识库。

## 内置 Inference 推理工作流

`InferenceWorkflow`（`workflow_name = "inference"`，`--workflow inference`）继承自 `DefaultWorkflow`，针对特定模型、特定芯片和特定并发负载深度定制推理代码：

```bash
forersi --session sglang-throughput \
  --workflow inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/task-workflows/inference-optimization/sglang-throughput_zh.md
```

它在 `DefaultWorkflow` 的五角色闭环之上叠加了推理专用提示词、共享画像规范与领域知识库：

- 模型、芯片与负载画像：未从 `--reference` 直接继承时，首名 `Explorer` 解析模型 `config.json` 与引擎核心路径生成 `shared/target_profile.md`（各层张量尺寸、显存分布、框架动态开销与算力带宽上限），首名 `Experimenter` 实测硬件型号、`nvidia-smi topo -m` 互连拓扑、NUMA 亲和性与启动耗时生成 `shared/experiment_runbook.md`；团队在运行中沉淀的性能拆解（`shared/profiles/`）与微基准脚本（`shared/benchmarks/`）均可在 `Work progress` 的「消息空间」直接查阅。
- 内置推理知识库（`forersi/task_workflows/inference/knowledge_base/`）：内置涵盖注意力与循环状态、MoE、投机解码、量化、算子融合、CUDA Graph、集合通信、调度、KV 缓存与剖析仿真等 18 个分类的领域知识与推理方法经验，成员按需检索 `index.md` 并通过 `record_knowledge_entry` 持续补充实测结论。
- 分级快筛与热服务复用：`Experimenter` 持久化复用 `HF_HOME`、`TRITON_CACHE_DIR`、`TORCHINDUCTOR_CACHE_DIR` 与 `FLASHINFER_WORKSPACE_BASE`；算子改动先跑几秒到几十秒的独立脚本验证数值精度与加速比（记为 `reference`），完整评测在同一热服务实例上通过 `/flush_cache` 连续测完多档并发，严格核对零报错与输出长度一致性，并持续把互补的 `mature` 分支合并为一套可交付代码。

## 内置 `rsi-default` 工作流与目录加载

`DefaultRsiWorkflow`（`workflow_name = "rsi-default"`，位于 `forersi/rsi_workflows/default/`）在同一套运行时底座上提供第二层工作流构建、实时监督与持续改进闭环，按 `agents/{coordinator,supervisor,checker}/` 与 `subflows/` 组织为三角色分工：

```bash
# 监督任务会话并持续改进 inference 工作流
forersi --session rsi-inference \
  --workflow rsi-default \
  --reference sglang-round1 \
  --task tasks/rsi-workflows/rsi-inference_zh.md

# 直接加载产出的 mature 候选工作流目录运行新任务
forersi --session sglang-next \
  --workflow outputs/rsi-inference/workspaces/3-streamlined-inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/task-workflows/inference-optimization/sglang-throughput_zh.md
```

- 零空闲 Token 监听与一手对话诊断：已有起始工作流时由 `Supervisor` 调用 `register_baseline_workflow` 快照登记 `#0` 并写入 `shared/workflow_profile.md`；无起始工作流时直接在 `workspaces/` 下编写首版并通过 `save_workflow_candidate(parent_exploration_ids=[], ...)` 登记 `#0`。轮次间隔内，`InnerSessionMonitor` 在本地监听内层落盘事件而不消耗模型 Token，对测量异常（`measurement_anomaly_detected`）、钩子报错、热挂载回退和内层退出零延迟即时唤醒，对常规节点结算、未固化的单工况胜出与巡查报告按节流间隔合并唤醒，并注入各角色 `agent_conversations` 对话路径与运行统计，供 `Supervisor` 直接核查内层原始 `transcript.jsonl`、评测产物与完整源码。
- 统一连续架构演进、`<3s` 预检与独立 `Checker` 终审：`Supervisor` 在跨轮诊断与工作流迭代中保持同一连续热会话（仅在接近上下文窗口阈值时轮转），直接查阅内层对话、评测脚本、完整模块与上游调用链，在 `workspaces/<id>-<name>/` 中完成模块化重构后调用 `save_workflow_candidate`，自动执行 `<3s` `preflight_workflow_directory`（`ruff` 未定义符号与语法检查、`ty` 属性与调用签名检查、知识库校验、Jinja2 `{% extends %}` 块名与 `StrictUndefined` 渲染、常驻提示词字数变化、热挂载及历史节点 `validate_*` 回放）并快照备份 `explorations/<id>-<name>/archive/rev-<k>/` 与 `workspace.patch`。证伪草稿由 `Supervisor` 直接淘汰（`action='retire_candidate'`）；申请晋级 `mature`（`action='promote_candidate'`）或结束会话（`action='finish'`）时则按需唤醒独立 `Checker`（优先选用不同厂商模型并在每次终审前重置会话），核验完整候选文件、对称路径、零静态 AST 扫描堆砌以及内层无截断幸存者偏差的真实突破后方可定稿。
- 不干预内层业务的生命周期操控与平滑切换：`Supervisor` 仅在会话与工作流边界操控内层运行——直接用 `forersi run --detach` 启动内层会话，向 `<inner>/runtime/.workflow-switch` 写入目录路径完成热切换（旧工作流自动备份至 `runtime/workflow_archive/`，在途分支按原快照收尾，报错自动回退），通过 `forersi stop` + `forersi resume --detach --workflow <dir>` 重载完整工作流类，或在内层探索池已被失真标尺污染时停旧开新（仅通过 `--reference` 继承经核实的干净节点）——不在场外替内层做业务微操，确保每个 `mature` 工作流目录通过 `forersi --workflow <dir>` 独立运行时表现完全一致。`Work progress` 会在每个工作流节点上直接展示其关联的下辖任务会话。

## 编写自定义工作流

自定义工作流直接复用同一套调度器、终端窗格管理与 MCP 工具底座，所需公开类型均可从顶层包 `forersi` 导入。

### 完整示例：迭代式代码审查工作流

在项目目录下新建 `review_workflow.py`。下面的工作流启动入口角色 `Author` 与审查角色 `Reviewer`，循环审查修改直至通过或达到 `--max-attempts` 上限：

```python
import asyncio
from pathlib import Path
from typing import Literal
from forersi import (
    AgentConfig, BaseAgent, BaseWorkflow, ExpectedToolCalls,
    Workgroup, WorkflowConfig, WorkflowState, register_agent_tool,
)


async def submit_draft(summary: str, *, author: "AuthorAgent") -> dict[str, object]:
    """Submit a summary of the current workspace changes for review."""
    if author.active_step_calls is not None:
        author.require_tool_submission("submit_draft")
    author.latest_summary = summary
    author.draft_ready.set()
    return {"submitted": True}


async def submit_verdict(approved: bool, summary: str, *, reviewer: "ReviewerAgent") -> dict[str, object]:
    """Record whether the reviewed changes are approved and summarize findings."""
    reviewer.require_tool_submission("submit_verdict")
    reviewer.verdict = (approved, summary)
    return {"approved": approved}


class AuthorAgent(BaseAgent):
    role_name = "Author"

    def __init__(self, agent_name: str, workgroup: Workgroup, agent_config: AgentConfig, *, workflow: "ReviewWorkflow") -> None:
        self.draft_ready = asyncio.Event()
        self.latest_summary = ""
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=[register_agent_tool(submit_draft, author=self)])
        self.system_prompt = "You are the Author. Implement the request or review feedback, then call submit_draft with a concise summary."

    async def revise(self, prompt: str) -> bool:
        self.draft_ready.clear()
        return await self.request_submission(prompt, ExpectedToolCalls(step="draft", tools=frozenset({"submit_draft"})))


class ReviewerAgent(BaseAgent):
    role_name = "Reviewer"

    def __init__(self, agent_name: str, workgroup: Workgroup, agent_config: AgentConfig, *, workflow: "ReviewWorkflow") -> None:
        self.verdict: tuple[bool, str] | None = None
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=[register_agent_tool(submit_verdict, reviewer=self)])
        self.system_prompt = "You are the Reviewer. Inspect the workspace diff and tests, then call submit_verdict with your decision."

    async def review(self, summary: str) -> tuple[bool, str] | None:
        self.verdict = None
        prompt = f"Review the current workspace changes.\n\nAuthor summary:\n{summary}"
        ok = await self.request_submission(prompt, ExpectedToolCalls(step="review", tools=frozenset({"submit_verdict"})))
        return self.verdict if ok else None


class ReviewWorkflow(BaseWorkflow):
    workflow_name = "code-review"
    agent_roles = {AuthorAgent.role_name: AuthorAgent, ReviewerAgent.role_name: ReviewerAgent}

    def __init__(self, config: WorkflowConfig, session_directory: Path, *, cache_directory: Path | None = None) -> None:
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.review_log = session_directory / "latest_review.md"
        self.checkpoint_file = self.workflow_runtime_directory / "checkpoint.json"

    async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
        author = await self.start_entry_agent(AuthorAgent, workspace_id)
        review_group = await self.workgroups.create(workspace_id=workspace_id, agents=(ReviewerAgent,))
        reviewer = review_group.member(ReviewerAgent)
        if self.config.task is not None:
            if not await author.revise(f"Implement the task in {self.config.task} and call submit_draft."):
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
            if not await author.revise(f"Address this review feedback and call submit_draft:\n\n{summary}"):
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

- 构造函数签名保持 `(self, agent_name: str, workgroup: Workgroup, agent_config: AgentConfig, *, workflow: MyWorkflow)`，将绑定好的 `tools` 传给 `super().__init__(...)`。
- 在 `__init__` 中设置 `self.system_prompt`，调度器创建实例后会立即传入该提示词启动终端窗格。
- 用 `await self.request_submission(prompt, ExpectedToolCalls(step="review", tools=frozenset({"submit_verdict"})))` 发起受控回合。多工具任选其一即可完成时设 `require_all=False`；补交重试不希望重跑耗时操作时通过 `retry_prompt` 传入简短补交提示。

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

## 复用内置存储与 DefaultWorkflow

- 继承扩展 `DefaultWorkflow`：可保留五角色闭环，按需替换 `agent_roles`、重写 `effective_team_roles`、`extra_role_tools`、`role_conversation_reset_tokens`、`effective_watchdog_interval_seconds`、通过 `prompts_dirs`（支持 `{% extends "default/<role>/<step>.j2" %}` 按块覆盖）与 `knowledge_base_dirs` 叠加领域提示词和知识库，或重写 `validate_direction_submission`、`validate_exploration_submission`、`validate_experiment_report`、`validate_conclusion_submission` 等校验钩子。
- 在自定义 `BaseWorkflow` 中接入 `Work progress` 与 `report.md`：直接复用 `ExplorationPool`、`Task`、`ExperimentReport`、`WatchdogReports`、`KnowledgeBase` 与 `write_task_report`。`Work progress` 直接只读解析会话目录下的 SQLite 与 JSON 存储（并支持通过 `BaseWorkflow.team_graph_metadata()` 声明自定义工作组队列与连线），无需修改 UI 代码即可展示探索图、团队协作图、指标对比、巡查报告与知识库。

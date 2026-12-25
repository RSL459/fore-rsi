<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# 自定义工作流

[English](workflows.md) | 简体中文

ForeRSI 的工作流就是普通的 Python 类。你可以直接在命令行运行内置工作流，也可以继承 `BaseWorkflow` 编写自己的多角色协作循环。

日常会话操作见[用户指南](guide_zh.md)与 [CLI 参考](cli_zh.md)。

## 内置工作流导航

命令行省略 `--workflow` 时默认启动 `rsi-default`，自动托管内层任务会话并在遇到共性流程瓶颈时在线演进工作流。需要单层直接运行任务时，显式传入 `--workflow task-default` 或 `--workflow task-inference`。

每个内置工作流都在它自己的 `workflow.py` 同目录下维护一份 `README.md`，说明角色分工、目录约定与扩展点：

| 所属层 | `--workflow` 参数 | 作用 | 说明文档 |
| --- | --- | --- | --- |
| 工作流层 | `rsi-default` | 默认入口工作流，托管并诊断真实任务运行记录，在线演进与热切换工作流 | [rsi/default/README.md](../src/forersi/workflows/rsi/default/README.md) |
| 任务层 | `task-default` | 单层直接运行的多分支探索、实验评测与独立盲审晋级 | [task/default/README.md](../src/forersi/workflows/task/default/README.md) |
| 任务层 | `task-inference` | 单层直接运行的显卡瓶颈分析与大模型推理服务优化 | [task/inference/README.md](../src/forersi/workflows/task/inference/README.md) |
| 基础设施层 | `forersi-maintain` | 在独立 Git 工作树中演进 ForeRSI 运行时、终端与文档 | [maintain/default/README.md](../src/forersi/workflows/maintain/default/README.md) |
| 通用子工作流 | `sidecar-checker` | 在全新会话中盲审基线、历史导入与候选晋级 | [sidecar/checker/README.md](../src/forersi/workflows/sidecar/checker/README.md) |
| 通用子工作流 | `sidecar-watchdog` | 按物理异常脉冲与自主调节的唤醒阈值巡检，纠偏或秒级重置偏航槽位 | [sidecar/watchdog/README.md](../src/forersi/workflows/sidecar/watchdog/README.md) |
| 通用子工作流 | `sidecar-knowledge` | 将外部论文、源码和历史经验整理进 `knowledge_base/` | [sidecar/knowledge/README.md](../src/forersi/workflows/sidecar/knowledge/README.md) |

## 工作流怎么跑起来

一个工作流通过三个核心部件调度底层的原生 Agent CLI：

```text
BaseWorkflow（异步 Python 主循环）
  |-- agent.ask(prompt, DraftSubmission) --> Workgroup 中的 BaseAgent（自带终端与文件工具）
  |<-- 校验通过的 Pydantic 对象 ------------ 调用 submit_draft MCP 工具结束本轮
```

- `BaseWorkflow`：在异步 Python 中控制全局节奏，决定何时启动角色、下一轮发什么指令、何时结束会话。
- `Workgroup`：把一组角色实例编入同一工作组，统一管理终端窗格、`shared/messages/` 消息板记录与点对点 `scope="member"` 收件箱投递、成员身份与收件箱持久化以及成组回收（代码副本隔离则由独立目录或 `ExplorationPool` 检出路径负责）。
- `step_models`：绑定在 `BaseAgent` 上的 Pydantic 数据模型。每轮执行时，ForeRSI 自动把目标模型暴露为本地回环 MCP 工具，校验提交字段并把类型化结果返回给 `await agent.ask(...)`。

## 编写并运行第一个工作流

将下面的代码保存为 `review_workflow.py`。它启动一个 `Author` 负责写代码、一个 `Reviewer` 负责检查改动，循环推进直到审查通过：

```python
from typing import ClassVar, Literal
from pydantic import BaseModel
from forersi import AgentConfig, BaseAgent, BaseWorkflow, Workgroup, WorkflowState


class DraftSubmission(BaseModel):
    tool_name: ClassVar[str] = "submit_draft"
    summary: str


class VerdictDecision(BaseModel):
    tool_name: ClassVar[str] = "submit_verdict"
    approved: bool
    summary: str


class AuthorAgent(BaseAgent):
    role_name = "Author"
    step_models = (DraftSubmission,)

    def __init__(
        self,
        name: str,
        workgroup: Workgroup,
        config: AgentConfig,
        *,
        workflow: "ReviewWorkflow",
    ) -> None:
        super().__init__(name, workgroup, config, workflow=workflow)
        self.system_prompt = (
            "Implement the request or review feedback, then call submit_draft."
        )


class ReviewerAgent(BaseAgent):
    role_name = "Reviewer"
    activity_kind = "reviewing"
    step_models = (VerdictDecision,)

    def __init__(
        self,
        name: str,
        workgroup: Workgroup,
        config: AgentConfig,
        *,
        workflow: "ReviewWorkflow",
    ) -> None:
        super().__init__(name, workgroup, config, workflow=workflow)
        self.system_prompt = (
            "Inspect the workspace diff and tests, then call submit_verdict."
        )


class ReviewWorkflow(BaseWorkflow):
    workflow_name = "code-review"
    agent_roles = {
        AuthorAgent.role_name: AuthorAgent,
        ReviewerAgent.role_name: ReviewerAgent,
    }

    async def run_workflow(
        self, workspace_id: str
    ) -> Literal[WorkflowState.STOPPED] | None:
        author = await self.start_entry_agent(AuthorAgent, workspace_id)
        review_group = await self.workgroups.create(
            workspace_id=workspace_id, agents=(ReviewerAgent,)
        )
        reviewer = review_group.member(ReviewerAgent)
        task_text = self.config.task or "the user request"
        prompt = f"Implement {task_text} and call submit_draft."
        review_log = self.session_directory / "latest_review.md"

        for _ in range(self.config.max_attempts):
            draft = await author.ask(prompt, DraftSubmission, allow_incomplete=True)
            if draft is None:
                return WorkflowState.STOPPED
            verdict = await reviewer.ask(
                f"Review the workspace changes.\n\nAuthor summary:\n{draft.summary}",
                VerdictDecision,
                allow_incomplete=True,
            )
            if verdict is None:
                return WorkflowState.STOPPED
            review_log.write_text(verdict.summary + "\n", encoding="utf-8")
            if verdict.approved:
                return None
            prompt = (
                "Address this review feedback and call submit_draft:\n\n"
                f"{verdict.summary}"
            )
        return WorkflowState.STOPPED
```

在同目录下把 `模块名:类名`（或文件路径）传给 `--workflow` 即可启动：

```bash
forersi --session review-1 --workflow review_workflow:ReviewWorkflow --task task.md
```

启动后终端会打开工作区并聚焦 Author 窗格；Author 提交初稿后，Reviewer 在后台接手检查。Reviewer 批准后，`run_workflow` 返回 `None`，会话结束并标为已完成。若返回 `WorkflowState.STOPPED`，会话会保存断点，之后可用 `forersi resume` 接着跑。

定义 `BaseAgent` 子类时还可以声明 `activity_kind`（默认为 `"working"`），让进展图表按职责自动排列和着色成员活动泳道，无需硬编码角色名称：

| `activity_kind` | 常见职责 |
| --- | --- |
| `coordinating` | 任务解析、团队编排与收尾汇总 |
| `supervising` | 外层工作流诊断与在线热替换演进 |
| `working` | 编码实现、方案探索与起草（默认） |
| `measuring` | 实验执行与基准评测窗口 |
| `reviewing` | 独立盲审与晋升核验 |
| `oversight` | 异常唤醒巡检与熔断纠偏 |

## 添加自定义 MCP 工具

各个角色自带原生的命令行和文件读写工具，改代码、跑测试直接用原生工具即可。只有当角色需要在回合中提交结构化数据或修改工作流状态时，才需要注册 MCP 工具。

`step_models` 适合每轮末尾提交一次的场景；如果希望角色在同一轮里按需多次调用某个工具，用 `register_agent_tool` 绑定异步函数：

```python
from forersi import register_agent_tool
from mcp.server.mcpserver.exceptions import ToolError


async def record_note(note: str, *, author: AuthorAgent) -> dict[str, object]:
    if not note.strip():
        raise ToolError("Provide a non-empty note.")
    author.notes.append(note.strip())
    return {"recorded": True, "count": len(author.notes)}


# 在 AuthorAgent.__init__ 中传入 tools：
self.notes: list[str] = []
super().__init__(
    name,
    workgroup,
    config,
    workflow=workflow,
    tools=[register_agent_tool(record_note, author=self)],
)
```

传入 `register_agent_tool` 的关键字参数（如 `author=self`）留在 Python 进程内，模型看到的工具参数只有 `note: str`。参数不符合要求时抛出 `ToolError`，模型会在同一轮内看到原因并修正重试；处理函数内抛出的常规参数校验、查找与文件读写异常也会自动保留异常类型和提示文本转为工具错误返回。

## 文件写到哪里

`BaseWorkflow` 提供三个清理周期不同的目录：

- `self.session_directory`：面向用户的报告和最终产物，位于 `<output-dir>/<session>/`。
- `self.workflow_runtime_directory`：工作流内部断点文件，位于 `<session>/runtime/workflow/`。
- `self.shared_cache`：跨会话复用的仓库镜像（`SharedCache.repos_dir`）、论文全文缓存（`SharedCache.literature_dir`）、权重与编译缓存。运行 `forersi delete` 只删除会话目录与隔离工作目录，保留 `self.shared_cache`。

默认情况下，各角色终端在 ForeRSI 状态目录下的独立 `self.agent_working_directory` 中启动，避免外层仓库的 `AGENTS.md` 或 `CLAUDE.md` 混入任务上下文；宿主启动目录仍保留在 `self.working_directory` 中用于相对路径解析与代码副本检出。只有当工作流本身就是为了直接维护启动目录所在仓库并继承其规则时（例如 `forersi-maintain`），才在 `BaseWorkflow` 子类上声明 `binds_launch_repository_cwd = True`。

跨工作组传递长篇评测结果或代码改动时，把内容写进磁盘文件并在下一轮提示词里传文件路径，不要把整段聊天记录塞进另一个角色的上下文。一个工作单元稳定结清后，调用 `await author.rotate_conversation_if_needed()` 在压缩累积前平滑轮换会话。

## 基于 `TaskDefaultWorkflow` 定制领域工作流

如果任务符合“多路并行探索 + 实验评测 + 盲审晋级”的模式，直接继承 `TaskDefaultWorkflow` 就能复用整套工作池。子类直接利用宿主原生搜索与命令行权限配合 `SharedCache` 拉取一手文献与仓库源码，并自带写入 `shared/research_corpus.md` 与 `shared/reference_landmarks.json` 的 `complete_primary_study` 流程、同主多单异步共租与秒级 `experiment_report.json` 交单、基于 `shared/` 的能力探针约定和节点反思机制，只需几行代码即可叠加领域提示词模板、内置知识库和提交校验：

```python
from pathlib import Path
from typing import ClassVar
from forersi import TaskDefaultWorkflow, WorkflowValidationError
from forersi.workflow_runtimes import ExperimentReport, ExplorationItem

PACKAGE_DIR = Path(__file__).resolve().parent


class KernelTaskWorkflow(TaskDefaultWorkflow):
    workflow_name = "task-kernel"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (
        PACKAGE_DIR / "prompts",
        *TaskDefaultWorkflow.prompts_dirs,
    )
    knowledge_bases: ClassVar[tuple[str | Path, ...]] = (
        *TaskDefaultWorkflow.knowledge_bases,
    )
    knowledge_base_dirs: ClassVar[tuple[Path, ...]] = (
        PACKAGE_DIR / "knowledge_base",
        *TaskDefaultWorkflow.knowledge_base_dirs,
    )
    skills: ClassVar[tuple[str | Path, ...]] = ()

    def extra_prompt_context(self) -> dict[str, object]:
        return {
            **super().extra_prompt_context(),
            "kernel_cache_dir": str(self.shared_cache.root),
        }

    def validate_experiment_report(
        self,
        item: ExplorationItem,
        report: ExperimentReport,
    ) -> None:
        super().validate_experiment_report(item, report)
        if any(m.status == "valid" for m in report.measurements) and not report.summary:
            raise WorkflowValidationError("请补充简明的实验结果摘要。")
```

放在 `PACKAGE_DIR / "prompts"` 下的模板可以通过 `{% extends "task-default/explorer/exploration.j2" %}` 按需覆盖指定模板块。内置现场简报会在首屏并列展示前沿 `mature` 节点相对 `#0` 的累计净增删行数、最大修改模块体量变化、各活跃槽位的实时增删行数、当前生效的搜索树合流与卡点重学动态策略（`TaskConstraints` 中的 `max_inflight_syntheses`、`min_non_merge_nodes_between_syntheses` 与 `impasse_restudy_streak`，支持 `Coordinator` 与 `Watchdog` 按赛程态势在线调节），以及事前 `expected_value` 与实验测量值的直接对账。通过 `adopted_conditions=[]` 晋升的 `mature` 垫脚石节点（涵盖正确性与评测保真度 `fix bug` 修复、可复用诊断与评测基建、行为等价减法解耦，以及高上限新求解范式的首版干净骨架）会在 `explorations/frontier_brief.md` 中单独标注供后代继承，同时不会覆盖各正式工况的最高分领跑锚点；多组评测硬件并发时，`Experimenter` 优先把多组并行度吃满，再将富余候选共租到各自已持有的单元流水线上。每个探索节点还会记录方法家族、外部一手引用，以及通过 `reusable_contributions` 留下的可复用资产（无论节点最终晋升或退役，也无需局限于专门的基础设施节点，涵盖 C/CUDA/Rust 重写、不同数学或算法写法、解耦模块、数据管线与诊断脚本路径），并在 `explorations/frontier_brief.md` 的全量历史中直接展示。基类的四个阶段提交钩子默认已校验父节点锚点、评测资源释放状态、`"valid"` 测量对应的非空 `artifacts/` 目录以及采纳工况的有效测量支撑。在子类中覆盖提交钩子时，先调用 `super()` 再对不合规提交抛出 `WorkflowValidationError`，即可让智能体在同一轮内修正重试；未捕获的运行期异常（包括 `json.JSONDecodeError` 等意外 `ValueError` 解析报错）则会在 1 ms 内把在线热切换的工作流回滚到上一版已验证快照。

如果某个 `BaseWorkflow` 子类需要默认携带可选技能或只读知识包，可在类属性 `skills` 与 `knowledge_bases` 中声明短名或相对目录（同时保留 `knowledge_base_dirs` 供包内 `knowledge_base/` 覆盖目录使用），也可在单次运行时通过 `--skill` 与 `--knowledge` 传入。放在 `knowledge/` 与 `local/knowledge/` 下的知识包是跨会话复用的只读输入；ForeRSI 会将已挂载的知识包快照至 `<session>/runtime/knowledge/`，与单场会话运行期自己写入的 `<session>/knowledge_base/` 产出目录分开存放。ForeRSI 按显式路径、项目私有 `local/skills/` 与 `local/knowledge/`、项目公共目录、用户配置目录及随包内置目录的五级顺序解析目标，一并快照技能至 `<session>/runtime/skills/`，并在 `--reference` 接力会话（以及托管内层会话的技能和额外非 `rsi-default` 知识包）中自动继承已有快照。编排团队时，Coordinator 可通过 `submit_task` 动态增挂可发现知识包，并按角色与分组点名分配 `skills` 和 `knowledge_bases` 子集，把评测、常驻环境复用或热加载以及性能诊断技能挂载给管理评测资源单元的 `Experimenter`，同时让专项探索分组只聚焦对应的技能与知识包索引（在 `-2`、`-3` 席位轮换时自动继承）。现场简报首屏会并列展示各角色已挂载的技能与知识包、`shared/` 下的诊断产物文件以及全场环境热复用与冷重启次数，方便主理人和巡检角色核对产物是否落盘；独立盲审 `Checker` 与 `forersi check` 只读走查始终不挂载任务技能与可选知识包。当进程内挂载巡检或盲审子工作流时，`send_team_message` 原生支持向子工作流成员收发消息，挂载态子工作流也会自动继承父工作流通过 `extra_role_tools` 提供的只读检查工具。

如果任务需要在盲审通过之后再更新全局最佳产物，可以在 `<session>/shared/on_mature_promoted.py` 放置发布脚本，或在 `TaskDefaultWorkflow` 子类中覆盖 `async def on_mature_promoted(self, item: ExplorationItem) -> Path | None`。节点通过 `Checker` 盲审并在 `lineage.sqlite3` 中提交为 `mature` 后，默认实现会以会话目录为工作目录执行 `python <session>/shared/on_mature_promoted.py --session-dir <session_dir> --exploration-id <id> --workspace <workspace>`（同时传入环境变量 `FRSI_SESSION_DIR`、`FRSI_EXPLORATION_ID`、`FRSI_WORKSPACE` 与 `FRSI_ADOPTED_CONDITIONS`），并将标准输出与错误写入 `<session>/runtime/hooks/on_mature_promoted-<id>.log`。常规中途晋级会在后台串行执行该脚本，不阻塞 `Explorer` 槽位继续探索；带 `finish` 结项的最终晋级则会在会话写入结束状态前同步等待脚本跑完。当探索池中已经存在采纳了评测工况的 `mature` 领跑节点时，仅作为基础铺垫晋级的纯垫脚石节点（`adopted_conditions=[]`）会跳过该全局交付导出，避免覆盖当前最高分领跑者的交付产物；无标量工况的开放任务则每次晋级都会照常触发。脚本返回非零退出码时不会回滚 `mature` 状态，而是记录日志并通知 `Watchdog` 与 `Experimenter`。更多可覆盖方法可直接查看 `src/forersi/workflows/task/default/workflow.py` 中的 `TaskDefaultWorkflow` 类定义。

## 调用子工作流

任何工作流都可以通过 `self.run_subworkflow(...)` 在 `<session>/subworkflows/<name>/` 下调用内置子工作流或其他工作流：

```python
result = await self.run_subworkflow(
    "sidecar-knowledge",
    task="将本场验证通过的算子优化经验整理入知识库。",
    node_id="3",
)
```

子工作流的 Token 用量与费用会自动汇总到父会话，并挂在 `Work progress` 的 `#3` 节点详情下方便查看。

## 预检工作流契约

正式启动长时会话前，先用 `forersi check` 核验工作流包、任务文件与 `--reference` 历史会话。第 1 层在一秒左右完成零 Token 静态核验，检查包结构规范、`StateGraph` 可达性与活性、配套监督组件（`Checker` 与 `Watchdog`）、FastMCP 工具与参数一致性、Python 调用点到 Jinja2 变量绑定、多轮提示词体积增长、检查点标志读写闭合、并发槽位容量函数，以及 `async def` 路径上的同步阻塞调用；传入 `--reference` 时还会校验 `shared/*.py` 语法，并把探索数据库拷贝进临时沙盒只读检查，对原参考目录不产生任何字节或时间戳改动。第 2 层将工作流 Python 与 Jinja2 源码、继承父包、被调运行时模块、完整展开的提示词截面、`prompt_growth.md` 与 `--reference` 上下文文件连同 `INDEX.md` 导航索引一并挂载进 `0o400` 只读沙盒（校验 `rsi-default` 时自动联动底层任务工作流），由只读审查模型通过 `read`、`grep`、`find`、`ls` 直接核对真实实现代码。

在交互终端运行 `forersi check` 会立即打开可视化页面，方便一边翻看状态图、静态检查表、MCP 工具签名、`INDEX.md` 与各阶段展开后的提示词全文，一边等待后台预检出报告：

```bash
forersi check --workflow ./my_workflow --task task.md
```

在 CI 脚本中加上 `--static-only` 可执行零开销静态校验，在自动化流水线中加上 `--detach` 则直接输出带 Token 与美元估算的纯文本报告。需要限制第 2 层开销时，可用 `--timeout` 按秒设置总超时上限，在 `pi` 后端下用 `--budget` 设定美元花费上限，或在确认条件性风险可接受后通过 `--allow-risk` 放行：

```bash
forersi check --workflow ./my_workflow --static-only
forersi check --workflow ./my_workflow --task task.md --detach --timeout 600 --budget 0.50
forersi check --workflow ./my_workflow --task task.md --detach --allow-risk
```

第 2 层报告开头是三支柱裁决表，对 `Pillar 1`、`Pillar 2`、`Pillar 3` 分别给出 `READY`、`RISK` 或 `BLOCKED`，并对每一条 `RISK` 与 `BLOCKED` 结论自动校验只读挂载树中的真实 `path.py:line` 行号引用。三项支柱全部为 `READY` 时以退出码 `0` 结束；若默认执行链路成立但在多槽、单卡或长历史条件下存在吞吐气泡、冷启动串行或扎堆压力，对应支柱会标为 `RISK` 并默认返回退出码 `3`（显式传入 `--allow-risk` 时返回 `0`）；只要任一支柱为 `BLOCKED`、源码行号引用失实或缺少完整三支柱裁决表，命令就会在报告首尾打印 `Workflow pre-flight check BLOCKED` 并以退出码 `1` 结束。每份完整报告都会保存在 ForeRSI 状态目录（`$XDG_STATE_HOME/forersi`、`~/.local/state/forersi` 或 `%LOCALAPPDATA%\forersi`）下的 `check-reports/`，对 `--output-dir` 与 `--reference` 保持零改动。

## 打包成插件复用

想在多个项目里用简短名字调用自定义工作流，可以在插件包的 `pyproject.toml` 中声明 `forersi.workflows` 入口点：

```toml
[project.entry-points."forersi.workflows"]
code-review = "my_package.review_workflow:ReviewWorkflow"
```

将插件装入 `forersi` 所在环境后即可按短名启动：

```bash
uv tool install --python 3.13 --with ./my-package forersi
forersi --session review-1 --workflow code-review
```

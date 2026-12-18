<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# 参与贡献

[English](CONTRIBUTING.md) | 简体中文

欢迎为 ForeRSI 贡献代码、工作流、文档或问题反馈。本文说明本地开发环境配置、目录职责、代码检查、发行包构建与 Pull Request 规范。

## 配置开发环境

从源码构建 ForeRSI 会编译 `terminal/` 下的内置 Rust 终端，并与 Python 包一起安装。请先安装 [uv](https://docs.astral.sh/uv/)、[Rustup](https://rustup.rs/) 和系统 C/C++ 编译工具链，然后在仓库根目录执行可编辑安装：

```bash
uv tool install --python 3.13 -e .
```

安装完成后，修改 `src/forersi/` 下的 Python 代码会直接体现在 `forersi` 命令中，无需激活虚拟环境。修改了 `pyproject.toml`、`setup.py` 或 `terminal/` 下的 Rust 代码后，请重新执行 `uv tool install --python 3.13 --reinstall -e .`。使用虚拟环境配合 `pip install -e .` 的方式见 [README_zh.md](README_zh.md#安装)。

## 目录与模块职责

| 路径 | 职责说明 |
| --- | --- |
| `src/forersi/__init__.py` | 按需延迟加载的公开 SDK 导出符号（`BaseWorkflow`、`TaskPoolWorkflow`、`LeadCheckerPoolWorkflow`、`LeadCheckerCheckpoint`、`BaseCoordinatorAgent`、`SharedCache`、`BaseAgent`、`TaskDefaultWorkflow`、`TaskInferenceWorkflow`、`RsiDefaultWorkflow`、`ForersiMaintainWorkflow`、`SidecarCheckerWorkflow`、`SidecarWatchdogWorkflow`、`SidecarKnowledgeWorkflow`、`SubworkflowBinding`、`SubworkflowResult`、`SessionMonitor`、`SessionSnapshot`、`KnowledgeTreeDiff`、`KnowledgeBase`、`Workgroup`、`Workgroups`、`AgentScheduler`、`ExpectedToolCalls`、`register_agent_tool` 及配置与状态类型）。 |
| `src/forersi/cli/`、`main.py` | 命令行参数解析、合法性校验与顶层命令分发。 |
| `src/forersi/sessions/` | 独立工作流宿主启动、待命与恢复编排（`host.py`）、会话文件锁、基于 SQLite 的会话路径绑定管理（`manager.py`：`list`、`stop`、`delete`），以及 `--ssh` 远程增量流同步与本地镜像管理（`remote_responder.py`、`remote_mirror.py`、`remote_ssh.py`）。 |
| `src/forersi/workflow_runtimes/` | 与具体工作流无关的核心运行时和工作流加载器（`loader.py`：支持 AST 自动发现自声明 `workflow_name` 的内置工作流、`forersi.workflows` 入口点、含 `workflow.py` 的目录、`<file.py>[:ClassName]` 与 `module:ClassName`），包含 `BaseWorkflow`、`TaskPoolWorkflow`、`LeadCheckerPoolWorkflow`、`BaseCoordinatorAgent`、`SharedCache`、`SessionMonitor`、`KnowledgeTreeDiff`、`WorkflowRunner`、`BaseAgent`、`Workgroups`、`AgentScheduler`、`Task`、`ExplorationPool`、`ExperimentReport`、`WatchdogReports` 与 `KnowledgeBase`。 |
| `src/forersi/workflows/` | 按四类正交职责组织的内置工作流：`task/`（`TaskDefaultWorkflow`，`--workflow task-default`；`TaskInferenceWorkflow`，`--workflow task-inference`）、`rsi/`（`RsiDefaultWorkflow`，`--workflow rsi-default`）、`maintain/`（`ForersiMaintainWorkflow`，`--workflow forersi-maintain`，配套 `.agents/skills/forersi-maintain/SKILL.md`）与 `sidecar/`（`SidecarCheckerWorkflow`，`--workflow sidecar-checker`；`SidecarWatchdogWorkflow`，`--workflow sidecar-watchdog`；`SidecarKnowledgeWorkflow`，`--workflow sidecar-knowledge`）。详见 [docs/workflows_zh.md](docs/workflows_zh.md)。 |
| `src/forersi/agent_runtimes/` | 原生 Agent CLI 适配层（`pi`、`codex`、`claude_code`、`antigravity`）、安装与登录检查、跨后端用量统计与模型定价（`usage.py`、`usage_store.py`、`pricing.py` 及各适配器的 `<adapter>/usage.py`），以及本地回环 MCP 工具宿主（[tool_mcp.py](src/forersi/agent_runtimes/tool_mcp.py)、`tool_stdio.py`）。 |
| `src/forersi/reporting/` | 实时 `report.md` 与 `explorations/frontier_brief.md` 生成、基线对比汇总表与趋势图绘制。 |
| `src/forersi/ui/tui/` | 终端工作区编排，以及基于 Textual 的 `Work progress` 界面（探索图、团队拓扑、概览、成本、消息空间与知识库）。 |
| `src/forersi/utils/` | 跨工作流命名空间的分层 Jinja2 提示词模板渲染（`prompt_renderer.py`）、原子安全文件写入（`paths.py`）与跨平台进程生命周期工具（`process.py`）。 |
| `terminal/` | 内置 Rust 终端复用器与工作区服务端（`terminal/vendor/` 存放上游第三方 crate 与补丁）。 |
| `docs/`、`tasks/` | 用户与开发者文档（`guide`、`cli`、`workflows`、`code-style`、`code-review`、`ci-cd`）与示例任务。 |

## 代码与文档规范

详细的模块布局、核心逻辑前置、docstring、ASCII 流程图与文档要求见 [docs/code-style_zh.md](docs/code-style_zh.md)：

- 结构与注释：`src/forersi/` 根下只保留顶层入口，子系统按领域归入子包。文件和类内部把核心类、主入口与编排方法放在最上方，辅助实现放在后面；为公开函数和阶段级辅助函数编写清晰的英文 docstring，并在多阶段工作流、子流程与生命周期函数中附上 ASCII 流程图（`-->`、`+--`、`+->`）。
- 诊断日志与标准流：Python 诊断日志统一使用 `from loguru import logger`，由 [src/forersi/logging.py](src/forersi/logging.py) 在进程入口初始化，独立进程各自写独立日志文件。正式命令结果写入 `stdout`，用法错误写入 `stderr`，Agent 对话记录与实验产物由会话存储模块管理。
- 版本号：[pyproject.toml](pyproject.toml) 是包版本号的唯一来源。CLI 通过 `importlib.metadata` 读取已安装版本，[setup.py](setup.py) 在编译时将 `FORERSI_VERSION` 注入 Cargo。
- 中英文文档同步：改动涉及用户可见行为、CLI 参数、工作流 SDK 或开发流程时，同步更新成对的中英文文档（`README*.md`、`CONTRIBUTING*.md`、`docs/*.md`、`tasks/*.md`）。使用标题、段落、列表、代码块和表格排版，不使用粗体。中文文档直接写通顺自然的原生中文短句，不逐句硬译英文句式，同时保持命令、参数、公开 API 名称与文件路径一致。
- 仓库卫生：切勿提交密钥、登录凭据、私有服务器地址、个人绝对路径或本地运行目录（`outputs/`、`cache/`、`build/`、`dist/`）。

## 本地检查与验证

安装并启用 `pre-commit`，提交 Pull Request 前对全部受管文件运行检查：

```bash
uv tool install pre-commit
pre-commit install
pre-commit run --all-files
```

钩子会检查 YAML/JSON/TOML 格式、私钥残留、合并冲突、GitHub Actions 工作流（`actionlint`）、Python 语法、`ruff check`、覆盖 macOS、Linux、Windows 三平台的 `ty check` 静态类型检查与 `python scripts/verify_local.py --hygiene-only` 仓库卫生校验，并对 `terminal/Cargo.toml` 执行 `cargo fmt --check` 以及三平台目标的 `cargo clippy --tests -D warnings`，在单台开发机上即可拦住跨平台类型与条件编译问题。

随后可直接运行本地一键验证脚本（与 CI 一致：执行 `pre-commit --all-files`、构建 wheel 包、`twine check --strict`、在仓库外隔离环境跑通 `scripts/verify_e2e.py`，并自动清理临时构建目录）：

```bash
uv run --no-sync python scripts/verify_local.py
```

请在 Pull Request 描述中如实填写执行过的命令与结果。命令行参考见 [docs/cli_zh.md](docs/cli_zh.md)，端到端验证与 CI/CD 说明见 [docs/ci-cd_zh.md](docs/ci-cd_zh.md)。

## 构建发行包

在仓库根目录构建源码包（`.tar.gz`）和当前平台 wheel 包（`.whl`）：

```bash
uv build
```

产物输出到 `dist/`。平台 wheel 内含编译好的 `forersi-terminal` 可执行文件及运行资源；源码包包含完整编译所需的 Python 与 Rust 源码。正式发版前，请在仓库外的干净环境中安装 wheel 并验证会话启动与退出的完整流程。

## 提交 Pull Request

日常开发直接基于 `main` 分支进行。除维护者特别说明外，所有功能、修复、重构和文档 Pull Request 都以 `main` 为目标分支。

外部贡献者请从个人 fork 提交 Pull Request。拥有主仓库写权限的维护者可为每个 Pull Request 建立一个短期分支，不要额外创建中转或刷检查用的临时分支，合并或关闭后及时删除源分支。

描述格式请使用 [中文 PR 模板](.github/PULL_REQUEST_TEMPLATE_zh.md) 或 [英文 PR 模板](.github/PULL_REQUEST_TEMPLATE.md)，保留 `TLDR`、`目的` 和 `验证` 并删去无关章节。每个 Pull Request 只做一件事，把改动动机与实现做法分开写清楚。若改动涉及公开 SDK 接口、CLI 参数、会话存储结构、角色生命周期或常驻 CI 任务，请先开 Issue 或标题为 `[Proposal] RFC: <简短标题>` 的提案与维护者先沟通一致。

尚未准备好接受完整评审时，请先设为草稿状态。提交者需对所提交的全部代码负责（包括 AI 辅助生成的代码）：在提交或评审 Pull Request 前，请按 [docs/code-review_zh.md](docs/code-review_zh.md) 执行第一性原理自我审查与四轮深度审查，逐行核对改动内容、确认许可证合规，并在验证一栏只写实际跑过的命令、环境与结果，不贴大段原始日志。

## 分支与提交信息

分支名简明表达改动用途，例如：

```text
feat/standby-native-cli-wakeups
fix/scheduler-inbox-failover
docs/contributing-guide
refactor/workflow-tool-bindings
```

Pull Request 标题与 Git 提交信息统一使用英文方括号标签格式，可叠加一个或多个方括号标签（`[Tag] [Module]... Summary`，不使用圆括号 `type(scope):` 前缀）：

```text
[Feat] [Workflows] [TUI] Add step-by-step forersi-maintain pipeline and quota modal
[Feat] [Workflows] Preserve metric-leading frontier checkouts
[Fix] [Terminal] Enable scrollback and scrollbar drag on dormant panes
[Docs] Add pull request templates and contributor guidelines
```

可根据涉及范围自由叠加一个或多个方括号标签，涵盖改动类型（`[Feat]`、`[Fix]`、`[Docs]`、`[Refactor]`、`[Perf]`、`[CI]`、`[Chore]`）与各主要模块（`[Workflows]`、`[Runtime]`、`[TUI]`、`[Terminal]`、`[CLI]`、`[Reporting]`）。标题应具体说明改了什么，避免 `update`、`fix issues` 等含糊写法。

## 社区交流、行为准则与安全

- 讨论与问题反馈：使用答疑、工作流思路交流与案例分享请前往 [GitHub Discussions](https://github.com/shiweijiezero/fore-rsi/discussions)；提交 Bug、新功能或工作流提案及可复现实验报告请通过 [GitHub Issues 模板](https://github.com/shiweijiezero/fore-rsi/issues/new/choose)。
- 行为准则：参与 ForeRSI 社区互动请遵守 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)。
- 安全漏洞披露：发现安全漏洞请按 [SECURITY.md](SECURITY.md) 的指引私下报告，切勿直接提交公开 Issue。

## 许可证

提交至 ForeRSI 的贡献按 [Apache License 2.0](LICENSE) 发布。提交前请确认你有权公开所包含的全部代码、文档与相关材料。

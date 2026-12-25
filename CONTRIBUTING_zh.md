<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# 参与贡献

[English](CONTRIBUTING.md) | 简体中文

欢迎为 ForeRSI 贡献代码、工作流、文档或问题反馈。

## 本地环境配置

从源码构建 ForeRSI 时会一并编译 `terminal/` 下的内置 Rust 终端。安装好 [uv](https://docs.astral.sh/uv/)、[Rustup](https://rustup.rs/) 与系统 C/C++ 编译工具链后，在仓库根目录执行可编辑安装：

```bash
uv tool install --python 3.13 -e .
```

安装后修改 `src/forersi/` 下的 Python 文件会直接在 `forersi` 命令中生效，不需要激活虚拟环境。修改打包配置（`pyproject.toml` 或 `setup.py`）或 `terminal/` 下的 Rust 源码后，重新运行重装命令以编译终端二进制：

```bash
uv tool install --python 3.13 --reinstall -e .
```

标准安装包或虚拟环境 `pip install -e .` 方式见 [README_zh.md](README_zh.md#安装)。

## 仓库目录职责

| 路径 | 职责说明 |
| --- | --- |
| `src/forersi/__init__.py`、`py.typed` | 按需延迟加载的公开 SDK 导出（`BaseWorkflow`、`BaseAgent` 及顶层工作流与配置类）与 PEP 561 类型声明标记。 |
| `src/forersi/cli/`、`main.py` | 命令行参数解析、入口边界校验（`cli/validation.py`，退出码 `2`）与命令分发。 |
| `src/forersi/sessions/` | 独立工作流宿主启动、待命与恢复流程（`host.py`）、会话锁、SQLite 绑定（`manager.py`）与 `--ssh` 远程镜像。 |
| `src/forersi/workflow_runtimes/` | 与具体工作流解耦的核心运行时：工作流发现（`loader.py`）、五级 `skills` 与 `knowledge_bases` 解析及会话快照、角色配额调度、工作组、子工作流、零空闲 Token 监听与 `ExplorationPool` 存储。 |
| `src/forersi/workflows/` | 跨层原则 `principles/`，以及任务层、工作流层、基础设施层与通用子工作流包（各包同目录维护 `README.md` 与 `prompts/`）。自定义工作流见 [docs/workflows_zh.md](docs/workflows_zh.md)。 |
| `knowledge_bases/`、`skills/` | 随包发行的只读知识包（`task-default`、`task-inference`、`rsi-default`、`forersi-maintain`）与可选 Agent Skill，并与 Git 忽略的私有目录 `local/knowledge_bases/` 和 `local/skills/` 对称配合。 |
| `src/forersi/agent_runtimes/` | 原生 Agent CLI 适配层、登录检查、用量统计与本地回环 MCP 通信（`tool_mcp.py`）。 |
| `src/forersi/reporting/` | 实时 `report.md` 与 `explorations/frontier_brief.md` 生成、对比表与 Matplotlib 进展曲线。 |
| `src/forersi/ui/tui/`、`src/forersi/ui/web/` | 终端工作区管理、只读的 Textual `Work progress` 进展查看界面及同级只读 Web 前端包。 |
| `src/forersi/utils/` | 分层 Jinja2 提示词渲染（`prompt_renderer.py`）、原子文件写入与跨平台进程工具。 |
| `terminal/` | 内置 Rust 终端复用器与工作区服务端（`terminal/vendor/` 存放上游 crate，不放业务逻辑）。 |
| `tests/` | 隔离沙盒真实端到端生命周期验证套件（`pytest`，零 Mock、零孤立内部函数单测）。 |
| `docs/`、`tasks/` | 成对维护的中英文用户手册、开发规范与可运行示例任务。 |

## 代码与文档约定

修改 Python、Rust 或 `.j2` 工作流模板前先阅读 [docs/code-style_zh.md](docs/code-style_zh.md)；修改中文文档参照 [docs/doc-style_zh.md](docs/doc-style_zh.md)（同步英文页面时核对 [docs/doc-style.md](docs/doc-style.md)）。

日常改动需遵守以下通用约定：

- 每个模块把核心状态类与主入口函数放在最上方，辅助函数放在下方；多阶段流程附上英文 docstring 与简明 ASCII 流程图。
- Python 诊断日志统一使用经 `src/forersi/logging.py` 配置的 `from loguru import logger`。命令正常结果写 `stdout`，参数错误写 `stderr`。
- 包版本号只维护在 `pyproject.toml` 一处。CLI 通过 `importlib.metadata` 读取已安装版本，`setup.py` 在构建时把 `FORERSI_VERSION` 传给 Cargo。
- 修改用户可见行为、CLI 参数、公开 SDK 或开发流程时，成对更新 `*.md` 与 `*_zh.md`。
- 不提交密钥、登录凭据、私有主机地址、个人绝对路径，以及 `outputs/`、`cache/`、`dist/` 等本地运行与构建目录。

## 本地验证

安装并启用 `pre-commit` 用于日常提交前快速检查：

```bash
uv tool install pre-commit
pre-commit install
```

发起或更新 Pull Request 前，运行全量本地验证脚本：

```bash
uv run --no-sync python scripts/verify_local.py
```

`verify_local.py` 先运行 `pre-commit --all-files`（涵盖 Ruff、三平台类型检查、仓库卫生，以及在 `terminal/` 或打包配置有改动时执行三平台 Rust clippy，传 `--full-terminal` 可强制运行）。随后构建 wheel 包并执行 `twine check --strict`，在仓库外隔离目录跑通 `pytest tests/`（也可通过 `--remote` 分流到远端服务器并行验证），最后清理临时构建目录。日常功能开发与重构不往 `tests/` 新增孤立单元测试或手搓假数据 Mock；开发期直接在真实会话数据或真实进程上运行一次性诊断探针并在提交前删净，提交前通过 `verify_local.py` 跑绿真实 wheel 端到端主链路，并完整通读修改模块及上下游调用链完成因果逻辑核验。详细流水线说明见 [docs/ci-cd_zh.md](docs/ci-cd_zh.md)。

## 构建发行包

在仓库根目录构建源码包（`.tar.gz`）和当前平台 wheel 包（`.whl`），输出到 `dist/`：

```bash
uv build
```

平台 wheel 内含编译好的 `forersi-terminal` 可执行文件，源码包包含从头编译所需的全部 Python 与 Rust 源码。手动检查完产物后删掉 `dist/` 与 `build/`，保持工作树干净。

## 提交 Pull Request

日常开发直接向 `main` 分支提单。外部贡献者从个人 fork 发起 Pull Request；维护者每个 Pull Request 使用一个短期分支，合并后及时删除。

每个 Pull Request 只聚焦一件事。如果要调整公开 SDK 接口、CLI 参数、会话存储结构、角色生命周期或常驻 CI 任务，先开 Issue 或 `[Proposal] RFC: <简短标题>` 对齐方案再动工。

填写 [中文 PR 模板](.github/PULL_REQUEST_TEMPLATE_zh.md) 或 [英文 PR 模板](.github/PULL_REQUEST_TEMPLATE.md)，保留 `TLDR`、`目的` 与 `验证` 并删掉无关小节。Pull Request 创建或更新后，GitHub Actions 会按 [.github/labeler.yml](.github/labeler.yml) 中的改动路径规则自动同步模块标签。请求评审前按 [docs/code-review_zh.md](docs/code-review_zh.md) 完成自查，验证栏只填写真实执行过的命令与结果。

## 分支名与提交标题

分支名用简短英文标明改动用途：

```text
feat/standby-native-cli-wakeups
fix/scheduler-inbox-failover
docs/contributing-guide
refactor/workflow-tool-bindings
```

Pull Request 标题与 Git 提交信息统一用英文方括号标签（`[Type] [Module]... Summary`），不用 `type(scope):` 前缀，不加 AI 署名尾注：

```text
[Feat] [Workflows] [TUI] Add step-by-step forersi-maintain pipeline and quota modal
[Feat] [Workflows] Preserve metric-leading frontier checkouts
[Fix] [Terminal] Enable scrollback and scrollbar drag on dormant panes
[Docs] Add pull request templates and contributor guidelines

改动类型：[Feat] [Fix] [Docs] [Refactor] [Perf] [CI] [Chore]
涉及模块：[Workflows] [Runtimes] [Harnesses] [UI] [Terminal] [Reporting] [Knowledge] [CLI]
```

## 社区与安全

- 实时交流可加入 [Discord](https://discord.gg/kqXHuqgfhU)，问答与工作流讨论前往 [GitHub Discussions](https://github.com/shiweijiezero/fore-rsi/discussions)，反馈 Bug 或功能提案使用 [GitHub Issues](https://github.com/shiweijiezero/fore-rsi/issues/new/choose)。
- 参与社区互动需遵守 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)。
- 发现安全漏洞时按 [SECURITY.md](SECURITY.md) 指引私下联系维护者，不要发公开 Issue。

## 许可证

提交至 ForeRSI 的贡献按 [Apache License 2.0](LICENSE) 发布。提交前需确认你有权公开所含的全部代码、文档与测试文件。

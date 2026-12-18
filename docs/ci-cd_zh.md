<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# 测试、CI 与 CD

[English](ci-cd.md) | 简体中文

ForeRSI 的自动化验证、持续集成（CI）与持续交付（CD）保持简洁直接：先构建真实发行包，在不写 Mock、不调用付费大模型接口的前提下跑通一条完整的本地会话流程，再发布经过隔离环境验证的多平台安装包。

## 核心原则

- 用一条完整流程覆盖核心边界：把安装包校验、`forersi-terminal` 工作区启停、本地回环 MCP（`ToolMcpHost` + `tool_stdio.py`）、`ExplorationPool` 存储、`report.md` 报告生成和 `Work progress` 界面渲染放在同一条端到端链路里一次验通；不写针对属性读取、字段透传或参数映射的细碎小单测。
- 真实进程与存储，零 Mock，零外部费用：测试直接运行在真实 SQLite 数据库、本地套接字、终端进程与构建产物上，不使用 Mock 或 `monkeypatch`，也不在自动化测试和 CI 中调用付费大模型 API。
- 面向打包产物验证：可编辑安装（`-e .`）直接读取源码目录，容易漏掉 `package-data` 或 `MANIFEST.in` 缺失文件。CI 与 CD 统一先构建 `.whl`（及 `.tar.gz`），再装进仓库外的独立环境执行验证。

## 端到端验证脚本

全仓自动化验证集中在 [scripts/verify_e2e.py](../scripts/verify_e2e.py)：

```bash
uv run --no-sync python scripts/verify_e2e.py
```

脚本在导入 `forersi` 前会自动切入短路径临时沙盒，隔离 `HOME`、`XDG_*`、`APPDATA`、`LOCALAPPDATA`，并将 `PATH` 收窄到当前被测 Python 环境、`git` 和系统基础目录，既不干扰本机已有会话，也不依赖开发机额外安装的全局工具。随后依次验证四个阶段：

1. CLI 与包元数据：检查 `forersi --version`（含别名 `fore-rsi`、`frsi`）、管道输出下的 `--help` UTF-8 编码、非法参数组合退出码（`2`）、自声明内置工作流（`TaskDefaultWorkflow`、`TaskInferenceWorkflow`、`RsiDefaultWorkflow`、`ForersiMaintainWorkflow`、`SidecarCheckerWorkflow`、`SidecarWatchdogWorkflow`、`SidecarKnowledgeWorkflow`）自动发现与加载，以及全部 `AGENT_ENTRY_POINTS` 适配类导入。
2. 终端工作区启动：通过 `TuiRunner` 启动后台 `forersi-terminal` 服务，写入 `sessions.sqlite3` 路径绑定并挂载 `Work progress` 窗格。
3. 工作流执行、MCP 调用、存储与界面渲染：通过 `WorkflowRunner` 运行确定性工作流，在 `ToolMcpHost` 注册工具并由随包分发的 `libexec/forersi/tool_stdio.py` 发起真实 MCP 调用；验证缺失证据文件时报错回退且不污染 `ExplorationPool`，再写入有效 `ExperimentReport` 与 `WatchdogReports`，生成 `report.md` 和 PNG 趋势图，最后无头启动 `WorkProgressApp` 核对探索图与详情渲染。
4. 停止与彻底清理：依次运行 `forersi list`、`forersi stop` 与 `forersi delete`，确认后台终端进程、会话目录、共享仓库缓存中的失效 `git worktree` 记录及 `sessions.sqlite3` 条目全部清理干净，同时保留 `--cache-dir` 下的共享缓存。

## 持续集成（`ci.yaml`）

[.github/workflows/ci.yaml](../.github/workflows/ci.yaml) 只设一个运行在 `ubuntu-latest` 上的 `verify` 任务，使用只读权限（`contents: read`），不托管任何外部密钥：

```text
pull_request / push (main)
  |
  --> pre-commit（YAML/JSON/TOML、actionlint、Python 语法、ruff、三平台 ty 类型检查、scripts/verify_local.py --hygiene-only 仓库卫生检查；改动涉及 terminal/ 或 docs/assets/ 时加跑 Linux、macOS、Windows 三平台 rustfmt/clippy）
  --> [仅修改 Markdown 文档、tasks/*.md 或 site/ 时自动跳过构建]
        uv build --wheel --> twine check --strict
          --> 仓库外独立环境执行 `uv run --isolated --no-project --with dist/*.whl python -P scripts/verify_e2e.py`
```

同一分支或 PR 有新提交推入时会自动取消旧流水线（`cancel-in-progress: true`）。Zig 工具链与 Cargo 编译缓存在同一台执行机内直接复用到后续 wheel 构建步骤，避免拆成多个重复拉环境的子任务。

## 持续交付（`release.yaml`）

[setup.py](../setup.py) 通过 `Binding.Exec` 将 `forersi-terminal` 编译为独立可执行文件，生成不绑定特定 Python 小版本 ABI 的平台包（`py3-none-<platform>`）。因此每次发版只需构建 5 个平台 wheel 和 1 个源码包（`sdist`），无需按 Python 版本重复交叉编译。

[.github/workflows/release.yaml](../.github/workflows/release.yaml) 同时支持手动触发 `workflow_dispatch` 发版演练与推送 `v*` 标签正式发版：

```text
在 `main` 上推送 `vX.Y.Z` 标签（或手动运行 `workflow_dispatch` 演练）
  |
  +-- sdist          --> 核对 `vX.Y.Z` 与 `pyproject.toml` 一致且提交位于 `main` --> `uv build --sdist` --> 隔离环境从源码编译并运行 `verify_e2e.py`
  +-- linux-wheels   --> 构建 `manylinux_2_28`（`x86_64`、`aarch64`）并执行 `auditwheel repair` --> 隔离环境运行 `verify_e2e.py`
  +-- native-wheels  --> 构建 `macos-15` (arm64)、`macos-15-intel` (x86_64)、`windows-latest` (x86_64) --> 隔离环境运行 `verify_e2e.py`
  |
  --> publish（仅推送 `refs/tags/v*` 时执行，`cancel-in-progress: false`，环境 `pypi`）
        汇总全部 5 个平台 wheel 与 1 个 sdist --> 生成 `SHA256SUMS` --> PyPI OIDC 免密钥发布并创建 GitHub Release
```

| 目标平台 | 构建产物 | 适用环境 |
| --- | --- | --- |
| Linux x86_64 | `py3-none-manylinux_2_28_x86_64.whl` | x86_64 Linux 工作站与常见 GPU 服务器（`glibc >= 2.28`） |
| Linux ARM64 | `py3-none-manylinux_2_28_aarch64.whl` | ARM64 Linux 服务器及 GH200 / Grace Hopper 节点 |
| macOS Apple Silicon | `py3-none-macosx_11_0_arm64.whl` | Apple Silicon Mac |
| macOS Intel | `py3-none-macosx_10_15_x86_64.whl` | Intel Mac |
| Windows x86_64 | `py3-none-win_amd64.whl` | Windows 10/11 x64（静态链接 CRT 的 `forersi-terminal.exe`） |
| 源码归档包 | `forersi-<version>.tar.gz` | 配合 `uv` / `pip` 与 Rustup 从源码构建 |

## 发版步骤

1. 提交面向 `main` 的 Pull Request，更新 `pyproject.toml` 中的 `version`（及 `uv.lock`），先通过 `workflow_dispatch` 演练全部 6 个构建目标并通过检查，再合入 `main`。
2. 基于已合入 `main` 的提交打标签并推送：

```bash
git fetch origin main
git tag -a vX.Y.Z origin/main -m "Release forersi vX.Y.Z"
git push origin vX.Y.Z
```

`release.yaml` 会自动核对标签版本与 `pyproject.toml` 一致且属于 `main` 历史，跑完全平台构建与端到端验证后自动发布到 PyPI 并创建 GitHub Release。

## 项目主页与文档站发布（`pages.yaml`）

[.github/workflows/pages.yaml](../.github/workflows/pages.yaml) 调用 [scripts/build_site.py](../scripts/build_site.py)（`uv run --isolated --no-project --with markdown python scripts/build_site.py --out _site`），将静态主页 [site/](../site/) 与全仓中英文 Markdown 文档及示例任务统一编译至 `_site/`，并在 `main` 分支合入相关改动或手动触发 `workflow_dispatch` 时自动发布至 GitHub Pages。

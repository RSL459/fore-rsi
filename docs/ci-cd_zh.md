<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# 测试、CI 与 CD

[English](ci-cd.md) | 简体中文

ForeRSI 直接针对用户实际安装的发行包做自动化测试：每次 CI 与发版都会先构建出真实的 wheel 或源码包，在不写 Mock、不调用付费大模型接口的前提下跑通完整会话生命周期，全部通过隔离环境验收后再发布。

## 测试原则

- 只维护简单实用的真实端到端主链路，不新增孤立单测：在连贯的真实会话流程里一次验通安装包导入、`forersi-terminal` 启停、回环 MCP 调用、SQLite 与 Git 谱系存储、`.workflow-switch` 故障回滚、报表渲染与进展界面；日常开发不往 `tests/` 新增针对内部函数或局部类的单元测试，深层分支正确性依靠开发期真数据一次性探针（验完即清）与完整模块调用链逻辑核查。
- 真实进程，零 Mock，零接口费用：测试直接跑在真实的 SQLite 数据库、本地套接字与终端服务进程上，不打假桩，也不在测试或 CI 中请求外部付费大模型接口。
- 在仓库外验证构建产物：可编辑安装（`-e .`）直接读取源码目录，容易漏掉未写进 `package-data` 的资源文件；CI 统一先构建 `.whl`，再装进仓库外独立目录运行测试。

## Pytest 契约测试套件（`tests/`）

在本地运行完整测试套件：

```bash
uv run pytest tests/
```

每项测试都在短路径临时系统沙盒（`tests/conftest.py`）中执行，独立隔离用户主目录与 XDG 状态目录，不会影响本机在跑会话或个人配置：

1. CLI、存储与运行时契约：检查 `forersi --version` 与命令别名、非法参数退出码 `2`、内置工作流发现、本地回环 MCP 调用、运行中途带外抢占插话与去毒踢人重开、`InFlightPulseMonitor` 增量异常唤醒、`ExplorationPool` SQLite 与 Git 快照谱系、目录迁移自动重定位，以及 `--ssh` 增量同步。
2. 工作流状态图、在线切流与报告渲染：验证声明式多分支小步 `StateGraph` 转移守卫、按形势动态扩缩槽位、零散文物理账单与全局态势快照、四段式 `Turn1Briefing` 交接书合成、`--reference` 前沿节点继承、实时 `.workflow-switch` 挂载与亚毫秒级故障自动回滚、`report.md` 与进展图表生成，以及 `WorkProgressApp` 离屏渲染。
3. 内置终端进程生命周期：验证 `forersi-terminal` 服务端启动、套接字移除后的自动干净退出与子进程树回收。

## 持续集成（`ci.yaml`）

[.github/workflows/ci.yaml](../.github/workflows/ci.yaml) 在 `ubuntu-latest` 上运行单个 `verify` 任务，只申请只读权限（`contents: read`），不挂载外部密钥：

```text
pull_request / push (main)
  |
  --> pre-commit（YAML/JSON/TOML、actionlint、ruff、三平台 ty 检查、仓库卫生检查；
                  改动涉及 terminal/ 或 docs/assets/ 时加跑三平台 rustfmt 与 clippy）
  --> [仅修改 Markdown 文档、非随包 tasks/*.md 或 site/ 时自动跳过构建]
        uv build --wheel --> twine check --strict
          --> 隔离环境 `uv run --isolated --no-project --with dist/*.whl`
              运行 `pytest tests/`
```

同一分支推入新提交时会自动取消旧运行（`cancel-in-progress: true`），Zig 与 Cargo 编译缓存在同一台 Linux 执行机上跨轮复用。

## Pull Request 自动标签与发版分类

[.github/workflows/labeler.yaml](../.github/workflows/labeler.yaml) 在 `pull_request_target` 事件上运行 `actions/labeler@v5`（开启 `sync-labels: true`），让来自外部 Fork 的 Pull Request 也能在创建或更新时自动同步模块标签。该任务仅申请 `contents: read` 与 `pull-requests: write` 权限，直接通过 GitHub API 读取 `main` 分支上的 [.github/labeler.yml](../.github/labeler.yml) 路径规则，全程不检出不可信的分支代码。

推送版本标签发版时，[.github/release.yml](../.github/release.yml) 按同一套模块标签自动分栏生成 GitHub Release 说明，并过滤带有 `duplicate` 标签的条目。

## 持续交付（`release.yaml`）

[setup.py](../setup.py) 将 `forersi-terminal` 编译为独立可执行文件，输出不绑定特定 Python 小版本 ABI 的平台包（`py3-none-<platform>`）。每次发版只需构建 5 个原生平台 wheel 和 1 个源码包（`sdist`）。

[.github/workflows/release.yaml](../.github/workflows/release.yaml) 支持手动触发 `workflow_dispatch` 演练与推送 `v*` 标签正式发版：

```text
在 `main` 上推送 `vX.Y.Z` 标签（或手动运行 `workflow_dispatch` 演练）
  |
  +-- sdist          --> 核对标签与 `pyproject.toml` 一致 --> `uv build --sdist`
                         --> 隔离环境源码编译并运行 `pytest tests/`
  +-- linux-wheels   --> 构建 `manylinux_2_28`（`x86_64`、`aarch64`）与 `auditwheel`
                         --> 隔离环境运行 `pytest tests/`
  +-- native-wheels  --> 构建 `macos-15`（arm64/x86_64）、`windows-latest`（x86_64）
                         --> 隔离环境运行 `pytest tests/`
  |
  --> publish（仅推送 `refs/tags/v*` 时执行，`cancel-in-progress: false`）
        核对 5 个 wheel 与 1 个 sdist --> `SHA256SUMS` --> PyPI OIDC + GitHub Release
```

| 目标平台 | 构建产物 | 适用环境 |
| --- | --- | --- |
| Linux x86_64 | `py3-none-manylinux_2_28_x86_64.whl` | x86_64 Linux 工作站与 GPU 服务器（`glibc >= 2.28`） |
| Linux ARM64 | `py3-none-manylinux_2_28_aarch64.whl` | ARM64 Linux 主机及 GH200 / Grace Hopper 节点 |
| macOS Apple Silicon | `py3-none-macosx_11_0_arm64.whl` | Apple Silicon Mac |
| macOS Intel | `py3-none-macosx_10_15_x86_64.whl` | Intel Mac |
| Windows x86_64 | `py3-none-win_amd64.whl` | Windows 10/11 x64（静态链接 CRT 的 `forersi-terminal.exe`） |
| 源码归档包 | `forersi-<version>.tar.gz` | 配合 `uv` 或 `pip` 与 Rustup 从源码编译 |

## 发布新版本

1. 向 `main` 提交 Pull Request 更新 `pyproject.toml` 中的版本号（依赖变动时同步更新 `uv.lock`）。合入前可按需手动触发发版流程演练全部 6 个平台产物。
2. 基于已合入 `main` 的提交打标签并推送（将 `vX.Y.Z` 替换为实际版本号）：

```text
git fetch origin main
git tag -a vX.Y.Z origin/main -m "Release forersi vX.Y.Z"
git push origin vX.Y.Z
```

`release.yaml` 会校验标签号与 `pyproject.toml` 一致且属于 `main` 历史，在隔离沙盒验通全部 6 份构建产物后，通过 OIDC 免密钥发布到 PyPI 并同步创建 GitHub Release。

## 官网与文档站（`pages.yaml`）

[.github/workflows/pages.yaml](../.github/workflows/pages.yaml) 运行 [scripts/build_site.py](../scripts/build_site.py)，将静态主页 [site/](../site/) 与配对的中英文 Markdown 文档和示例任务渲染到 `_site/docs/`，在 `main` 推入相关更新或手动触发构建时自动部署到 GitHub Pages。

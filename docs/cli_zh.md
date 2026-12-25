<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# CLI 参考

[English](cli.md) | 简体中文

本文列出 `forersi`（命令行别名 fore-rsi、frsi）的命令语法、子命令、参数默认值、环境变量、退出码与磁盘目录结构。

- 任务编写、后端登录、额度管理与 `Work progress` 操作：见[用户指南](guide_zh.md)
- 内置工作流导航与 Python 工作流扩展接口：见[自定义工作流](workflows_zh.md)

## 命令语法

```text
forersi [OPTIONS] [{run,resume,check,list,stop,delete}]
forersi --version
forersi --help
```

省略子命令时，`forersi` 会根据目标会话状态自动分流：会话尚不存在时直接创建并启动；会话正在运行时重新接入实时 TUI 面板（没有 `forersi attach` 子命令）；会话已保存在磁盘但当前未运行时，以只读待命视角打开 `Work progress`。如果想跳过待命画面立即从断点接着跑，显式使用 `resume` 子命令。

## 会话子命令

| 子命令 | 支持 `--ssh` | 行为 |
| --- | --- | --- |
| 无子命令 | 是 | 目标不存在时新建并启动（仅限本地）；运行中时直接接入；已保存但未运行时打开待命浏览视图 |
| `run` | 否 | 要求目标为新会话名或空目录并立即启动运行 |
| `resume` | 是 | 从最新断点继续已保存的会话，若已在运行则直接接入界面；支持搭配 `--detach` 后台恢复 |
| `check` | 否 | 不创建会话目录，核验工作流包结构、状态图、MCP 工具签名与完整渲染提示词（校验 `rsi-default` 时自动联动底层任务工作流） |
| `list` | 是 | 列出本地或远端已知会话及运行状态（不接受 `--session`） |
| `stop` | 是 | 安全停止工作流宿主进程，清理在跑后台实验进程并保存断点（需指定 `--session`） |
| `delete` | 否 | 停止相关宿主与实验进程，删除会话目录与关联对话日志，保留 `--cache-dir` 共享缓存（需指定 `--session`） |

在后台新建并启动会话：

```bash
forersi run --session sglang-opt --task tasks/inference/sglang-throughput_zh.md --detach
```

终端输出：

```text
Started detached session 'sglang-opt' (/path/to/outputs/sglang-opt).
```

列出本地会话：

```bash
forersi list
```

输出四列状态表：

```text
SESSION       WORKFLOW       WORKFLOW_STATE  TERMINAL_SERVER
sglang-opt    rsi-default    running         running
```

`forersi list` 与 `forersi list --ssh` 各状态列取值说明：

| 列名 | 取值与含义 |
| --- | --- |
| `WORKFLOW_STATE` | `running`、`completed`、`stopped`、`failed`、`interrupted`（记录为运行中但宿主进程已退出）、`incompatible`（存档损坏或格式不兼容）、`unknown`、`—` |
| `TERMINAL_SERVER` | `running`、`stopped`、`unavailable`（本地终端服务不可达）、`—` |
| `REMOTE_STATUS`（仅 `--ssh`） | `running`、`standby`（远端仅开启待命查看视图）、`stopped`、`—` |

通过 `--ssh` 远程查看、后台恢复、前景接入或停止远端会话：

```bash
forersi list --ssh gpu-box
forersi resume --ssh gpu-box --session sglang-opt --detach
forersi --ssh gpu-box --session sglang-opt
forersi stop --ssh gpu-box --session sglang-opt
```

`--ssh` 面向已存在的远端会话工作，要求 `--session` 为单个合法会话名，不接受新建会话参数或模型覆盖参数。搭配 `--detach` 时仅限 `resume` 子命令。前景接入远端会话时不会全量拉取远端代码工作树，只按需将增量状态同步到本地 `<user_state_dir>/remote_sessions/` 渲染界面。

在交互工作区内点击左下角后台运行按钮，或先按 `Ctrl+B` 松开再按 `q`，可关闭当前终端视图并保持后台会话继续运行。运行中的会话需连按两次 `Ctrl+C` 才会安全停止；浏览已暂停、待命或已结束的会话时按一次 `Ctrl+C` 即可退出。

## 通用与会话参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `-h`、`--help` | — | 打印帮助说明并以退出码 `0` 结束 |
| `--version` | — | 打印当前安装的 `forersi` 版本号并以退出码 `0` 结束 |
| `--session NAME` / `DIR` | `default` | 会话名称（1 到 64 个 ASCII 字母、数字、`.`、`_` 或 `-`，不可为 `help`）或本地会话目录路径 |
| `--ssh HOST` | 无 | 远程 SSH 主机（`[user@]host` 或 SSH 配置别名），通过增量同步在本地终端渲染界面 |
| `--output-dir PATH` | `./outputs` | 存放 `<output-dir>/<session>/` 的父目录；相对路径按所在 Git 仓库根目录解析，非 Git 目录按当前目录解析 |
| `--cache-dir PATH` | `./cache` | 本地启动或恢复时跨分支、跨会话复用的仓库、虚拟环境与编译缓存目录（相对路径解析规则同上） |
| `--detach` | `False` | 新建会话或 `resume` 已有会话时转入后台运行；在 `forersi check` 中跳过交互界面直接向标准输出打印报告 |
| `--static-only` | `False` | 仅在 `forersi check` 中有效：执行零 Token 跨语言静态契约核验后立即退出 |
| `--allow-risk` | `False` | 仅在 `forersi check` 中有效：当第 2 层无 `BLOCKED` 阻断但存在 `RISK` 条件性风险时，按退出码 `0` 放行而非默认退出码 `3` |
| `--timeout SECONDS` | 无 | 仅在 `forersi check` 中有效：第 2 层只读源码挂载走查的总挂钟秒数上限，省略时沿用内置超时 |
| `--budget USD` | 无 | 仅在 `forersi check` 搭配 `pi` 后端时有效：预估花费超出 `USD` 美元上限即停止第 2 层预检（任务会话的时长、美元与 Token 预算在 `--task` 任务书或面板 `b` / `a` 账号与预算中设置） |

## 工作流与 Agent 参数

下表中的生效时机列标明了每个参数可用于新建启动、`resume` 恢复覆盖还是 `check` 预检。命令行的布尔开关用于当次开启对应功能；会话运行起来后，可在 `Work progress` 的账号与预算面板开关自动续跑，或在聊天窗通知 Coordinator 开关弹性并发槽位。

| 参数 | 默认值 | 生效时机 | 说明 |
| --- | --- | --- | --- |
| `--workflow TARGET` | `rsi-default` | 启动 / 恢复 / 预检 | 内置工作流名、已安装插件名、本地目录、Python 脚本路径或 `module:ClassName` |
| `--task PATH` / `NAME` | 无 | 启动 / 预检 | Markdown 任务文件路径或内置示例任务名（`house-prices-cpu`、`house-prices-cpu_zh`） |
| `--reference SESSION [...]` | 无 | 启动 / 预检 | 以只读方式挂载一个或多个历史会话名或目录，支持空格、逗号或重复传参（详见[用户指南](guide_zh.md#延续历史会话与跨机迁移)） |
| `--skill TARGET [...]` | 无 | 启动 / 恢复 / 预检 | 按短名、分类相对路径或本地目录路径挂载一个或多个可选 Agent Skill（检索 `local/skills/`、`<user_config_dir>/skills/` 与 `skills/`；仅在 `--task` 任务书里提名字不会加载技能）；支持传入父级分类目录展开全部叶子技能，自动快照至 `<session>/runtime/skills/`（`resume` 时增量追加），保留本机 CLI 默认技能，且不挂载至独立盲审 `Checker` 与 `check` 只读走查 |
| `--knowledge TARGET [...]` | 无 | 启动 / 恢复 / 预检 | 按短名、分类相对路径或本地目录路径挂载一个或多个只读知识包（检索 `local/knowledge/`、`knowledge/` 与 `<user_config_dir>/knowledge/`）；支持传入父级分类目录展开全部叶子知识包，校验双分支索引结构并快照至 `<session>/runtime/knowledge/`（`resume` 时增量追加），且不挂载至独立盲审 `Checker` 与 `check` 只读走查 |
| `--harness {pi,codex,claude,agy}` | `pi` | 启动 / 预检 | 未按角色单独指定后端时的默认 CLI 后端（同时兼容 `antigravity` 全称） |
| `--model STR` | 后端默认 | 启动 / 恢复 / 预检 | 入口角色（或 `check` 只读认知走查）使用的模型标识 |
| `--effort {off,minimal,low,medium,high,xhigh,max}` | 后端默认 | 启动 / 恢复 / 预检 | 入口角色（或 `check` 只读认知走查）的推理强度档位 |
| `--max-attempts INT` | `3` | 启动 / 恢复 | 必选工具调用、方向提案、代码审查或结束核验的最大重试次数（至少为 `1`） |
| `--elastic-slots` | `False` | 启动 / 恢复 | 允许角色在前序成员等待下游实验或审查时，按需弹性扩展至最高 2 倍并发槽位 |
| `--auto-resume-on-quota-reset` | `False` | 启动 / 恢复 | 在服务商滚动额度重置到期后自动从断点续跑，并在宿主进程意外终止时自动拉起 |

## 日志参数

非会话运行的管理子命令将诊断日志写到标准错误流。工作流宿主进程（无论前景还是后台模式）默认写入 `<session>/runtime/workflow.log` 滚动日志，单文件上限 64 MB 并保留最近 5 份 UTF-8 文件；传入 `--log-file` 时改为写入指定路径。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--log-level {TRACE,DEBUG,INFO,SUCCESS,WARNING,ERROR,CRITICAL}` | `INFO` | Python 诊断日志最低输出级别 |
| `--log-file PATH` | 无 | 覆盖工作流宿主默认日志路径，或为管理类子命令额外指定日志文件 |
| `--log-format {text,json}` | `text` | 所有已启用日志输出端的记录格式 |

## 环境变量

| 变量名 | 作用 |
| --- | --- |
| `FORERSI_HOST_TERMINAL` | 本地桌面终端切换策略：`auto`（默认，当前终端不支持 Kitty 图形时自动切换 Ghostty、Kitty 或 WezTerm）、`ghostty`、`kitty`、`wezterm`、`iterm`（仅 macOS）或 `current`（留在当前终端） |
| `FORERSI_CLAUDE_EXECUTABLE` | 当 `claude` 使用包装脚本或不在系统 PATH 中时，显式指定可执行文件路径 |
| `PI_CODING_AGENT_DIR` | 覆盖 Pi 配置目录（默认 `~/.pi/agent`） |
| `CODEX_HOME` | 覆盖 Codex 配置目录 |
| `CLAUDE_CONFIG_DIR` | 覆盖 Claude Code 配置目录 |
| `OPENAI_API_KEY`、`ANTHROPIC_API_KEY`、`CLAUDE_CODE_OAUTH_TOKEN`、`GEMINI_API_KEY`、`GOOGLE_API_KEY` | 启动或 `resume` 时读取的无头后端认证密钥；在账号与预算面板切换凭据模式、写入 `<session>/runtime/harnesses/<harness>/api_key`（`0600`）或携带新密钥执行 `forersi resume` 均可原地热更新，无需重启 `forersi-terminal` |
| `GEMINI_API_KEYS`、`OPENAI_API_KEYS`、`ANTHROPIC_API_KEYS`、`PI_API_KEYS` | 以逗号或空白分隔的显式 API 密钥池，在 `agy`、`codex`、`claude` 与 `pi` 上按成员槽位确定性分流绑定（`PI_API_KEYS` 支持 `deepseek:sk-...` 这类 `provider:key` 前缀）；经 1 个 Token 最小生成请求验活，支持在账号与预算面板或 `<session>/runtime/harnesses/<harness>/api_keys.json`（`0600`）按会话在线切换并在回合边界热生效 |
| `DEEPSEEK_API_KEY`、`OPENROUTER_API_KEY`、`MOONSHOT_API_KEY` | 供 Pi 调用模型及在账号与预算面板中查询可用余额的密钥 |
| `AGY_ADC_AUTH` | 设为 `true` 时使用 Google Cloud ADC（`gcloud auth application-default login`）认证 Antigravity |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS`、`CLAUDE_CODE_DISABLE_1M_CONTEXT`、`CLAUDE_CODE_AUTO_COMPACT_WINDOW`、`CLAUDE_AUTOCOMPACT_PCT_OVERRIDE` | 控制 Claude Code 1M 长上下文开关、自定义网关容量上限或自动压缩阈值 |
| `AGY_CLI_AUTO_COMPACT_OVERRIDE` | 显式覆盖 Antigravity 自动压缩 Token 阈值 |
| `XDG_CONFIG_HOME`、`XDG_STATE_HOME` | Linux 与 macOS 用户配置和状态根目录（默认 `~/.config` 与 `~/.local/state`） |

## 退出码

| 退出码 | 含义 |
| --- | --- |
| `0` | 命令正常完成、`--help`、`--version`，或 `forersi check` 第 1 层零违规且第 2 层三项支柱全部为 `READY`（或带 `--allow-risk` 确认放行 `RISK`） |
| `1` | 登录取消、`forersi check` 未通过（第 1 层契约或 `shared/*.py` 语法违规、第 2 层任一支柱为 `BLOCKED`、源码行号引用校验失败、三支柱裁决表不完整、预检超时、触达 `--budget` 预算上限，或当前后端与模型不支持 `--budget`），或工作流运行时异常 |
| `2` | 命令语法错误、参数组合冲突、`--skill` 或 `--knowledge` 未找到、结构不合法或短名存在多分类歧义，或会话目标不合法 |
| `3` | `forersi check` 未传入 `--allow-risk` 时，第 2 层无 `BLOCKED` 阻断但至少一项支柱报告了 `RISK` 条件性风险 |
| `128 + signal` | 进程收到系统信号终止：`129`（`SIGHUP`）、`130`（`SIGINT` / `Ctrl+C`）或 `143`（`SIGTERM`） |

## 会话目录结构

每个本地会话的数据与产物保存在 `<output-dir>/<session>/` 下：

```text
<output-dir>/<session>/
├── report.md                 # 实时更新的任务进展、成本与节点汇总报告
├── report_assets/            # 自动生成的 SVG 与 PNG 进展图表
├── explorations/             # 探索节点记录、frontier_brief.md 摘要与 lineage.sqlite3 图谱库
├── workspaces/               # 按候选节点隔离的独立 Git 工作目录
├── knowledge_base/           # 跨节点与跨轮次复用的领域和工作流知识条目
├── shared/                   # 实验运行手册、目标画像、文献记录与团队消息空间
├── watchdog/                 # 已发布的巡查报告与 published.json 索引
├── subworkflows/             # 内嵌挂载的 Sidecar 与子工作流目录（rsi-default 内层任务位于同级 <output-dir>/<inner-session>/）
└── runtime/                  # 会话状态、任务修订记录、各后端对话日志与断点文件
```

跨会话共享的用户级配置与状态保存在系统标准路径下。Linux 与 macOS 默认位于 `~/.config/forersi/` 和 `~/.local/state/forersi/`，Windows 默认位于 `%APPDATA%\forersi` 和 `%LOCALAPPDATA%\forersi`：

| 路径 | 用途 |
| --- | --- |
| `<user_config_dir>/ui-language` | 保存 `Work progress` 界面语言偏好（`en` 或 `zh`） |
| `<user_config_dir>/pricing.toml` | 自定义模型每百万 Token 美元单价覆盖表 |
| `<user_config_dir>/skills/` | 供 `--skill` 检索的用户级私有 Agent Skill 目录 |
| `<user_config_dir>/knowledge/` | 供 `--knowledge` 检索的用户级私有知识包目录 |
| `<user_state_dir>/sessions.sqlite3` | 记录 `--session` 短名称与本地会话目录的绑定索引 |
| `<user_state_dir>/account_profiles/` | 目录隔离多账号配置、当前激活标记、额度状态记录与仅存摘要哈希的 1-Token 密钥验活缓存 |
| `<user_state_dir>/subscription_quota/` | 本地缓存 5 分钟的各后端额度查询快照 |
| `<user_state_dir>/remote_sessions/` | `--ssh` 前景连接同步到本地的增量会话镜像 |

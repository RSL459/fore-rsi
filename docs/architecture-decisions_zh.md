<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# 架构决策与历史修改原因

[English](architecture-decisions.md) | 简体中文

本文件记录 ForeRSI 各项关键设计为什么这样定型，以及它们分别解决过什么真实故障。修改或删除已有机制前，请结合 `git log -S/-L` 阅读对应条目，避免重复踩进已经解决过的旧坑。

## 第一层任务执行与调度

- 实验前排序权归 `Experimenter`，不归 `Explorer`（`#160`）：早期 Explorer 经常夸大自身预期涨幅来插队。队列排序必须以 `Experimenter` 独立给出的 `assessed_gain_pct` 与误差校准记录为准，绝不能让作者自报数字主导调度或锚定评估。
- 兼顾第一波启动速度与防硬件踩踏（`#169`）：早期让 `explorer-2..N` 干等 30 分钟的 `#0` 全量跑完导致开局极慢；但如果不等 `shared/experiment_runbook.md` 与主机资源锁验证就放行全员，又会引发抢 GPU 和 NFS 卡死。因此第一波只等 `target_profile.md` 和 `experiment_runbook.md`（几分钟，不等 `#0` 全量跑完）。
- 不限流 Explorer 队列，且耗额度开关默认关闭（`#174`、`#178`、`#181`）：硬限流 Explorer 会让长任务构思断档，而默认自动扩槽或自动续跑会悄悄消耗用户额度。保持 Explorer 不限流，并保持 `--elastic-slots` 与 `--auto-resume-on-quota-reset` 默认为 `False`。
- 交付工作区指纹一致与多父血统核验（`#184`、`#188`）：历史上出现过测完再改代码或漏报合流父节点的问题。`Checker` 与 `ExplorationPool` 强制校验测量树与交付工作区指纹一致，并同时记录 `provisioned_from_parent_id` 与声明父节点。
- 终局盲审彻底去小抄，附着式 sidecar 暂停不写终态（`#198` 后续）：把作者结论或上游夸奖摘要塞给盲审 `Checker` 会让通过率膨胀成走过场；把暂停的附着式 sidecar 记为 `COMPLETED` 会导致 `forersi resume` 反复分裂出 `sidecar-checker-2/-3`。终局盲审必须剥离作者说服文案，暂停时记为 `STOPPED` 保证原地复用。
- 压缩单节点串联轮次且不降盲审门槛（`#202` 后续）：真实运行日志显示单个晋级节点常耗 6 到 7 个串行模型回合：`select_direction` 登记后未立即可写工作区被迫拆成两轮、快实验（约 2 到 3 分钟内）仍默认后台启动再等二次唤醒写报告、`#0` 已有测量数据却在过盲审前一直卡住 `#1` 结项，且冷启动隔离 `Verifier` 与冷启动独审 `Checker` 在同一配额池上重复重读全部代码和日志两遍。现改为 `submit_exploration_item` 立即克隆就绪工作区支持单轮登记加实现、短实验不阻塞空闲设备时当轮前台跑完直交 `submit_experiment_report`、`#0` 出数后立即放行 `#1` 并行结项（仅在 `#1+` 晋级 `mature` 前等待 `#0` 过审，若 `#0` 重测则自动退回重核），并将隔离工作区直接交给单步跨模型家族盲审 `Checker`。

## 监督机制、会话可迁移性与公共运行时

- 持续自包含的防崩会话目录，拒绝 `export`/`import` 额外命令（`#198`）：额外归档子命令增加上手负担并导致状态漂移。会话目录在磁盘上天然自包含、可任意搬移，借助 `.host-location.json` 兼容 `--ssh` 与搬移后路径恢复，并保留 Windows 盘符语义。
- 面向多天无人值守，禁止拍脑袋上限（`#198`）：固定轮数、重试上限或日历天数截断（如 `8 天`）会误杀正常的深度推导。只能由显式预算、停止条件、人工操作或一手物理反证来终止。
- Watchdog 隔离暂存提交与第一层/第二层清晰分工：早期直接改写运行中目标目录再做事后回滚，引发了数千行归因与锁文件复杂度，且在队友并发写入时频繁出错。现在 Watchdog 仅在 `<sidecar>/runtime/workflow/staging/review-<N>/{shared,knowledge_base}/` 隔离暂存区编辑，经盲审 `Checker` 确认后带 SHA-256 并发冲突检测原子提交；一旦驳回或中断，现场目录分毫未动。第一层 Watchdog 专注队友提醒、当前会话 `shared/` 与探索池纠偏以及唯一写入 `<session>/knowledge_base/`，第二层 `rsi-default` 独占可复用工作流代码与 `.workflow-switch`，两层互补共存且无锁冲突，`SessionMonitor` 仅在 Watchdog 产生已验收干预（`interventions.json`）时唤醒第二层而不被常规 `observe` 打扰。
- 跨后端按需容灾与三系统兼容（`#169`、`#187`、`#189`）：未显式开启绝不私自探测其他后端；全链路保持 UTF-8、无引号钩子、`CREATE_NO_WINDOW`、Job Objects 以及 Windows `WinError 5/32` 原子替换重试。

## 第三层工程规范与审查

- 首轮规则体量控制与专题文件拆分（`#185`、`#193`）：臃肿的 `AGENTS.md` 会在工具首轮注入时被静默截断尾部规范。保持 `AGENTS.md` 精简（`<= 12,000` 字节，硬上限 `23,500` 字节），详细标准拆到独立专题文件（`docs/code-style.md`、`docs/code-review.md`、`src/forersi/workflows/principles/`），并坚持 Pass 0 第一性原理先行、零污染盲审与默认禁止远端推送 PR（`allow_remote_pr_actions=False`）。

# 监督与改进 Inference 推理工作流（RSI 工作流层）

[English](rsi-inference.md) | 简体中文

以内置 `inference` 工作流目录作为初始基线 `#0`，直接查阅内层任务会话的原始记录找出流程短板，先理清角色协作流程与模块边界再动手重构，结合本地加载检查、历史节点回放和少量内层实跑验收，交付可直接传给 `forersi --workflow <dir>` 独立运行或在线热切换的 `mature` 工作流目录。

## 启动方式

基于已有任务会话（`--reference`）开展工作流改进：

```bash
forersi --session rsi-inference \
  --workflow rsi-default \
  --reference sglang-round1 \
  --task tasks/rsi-workflows/rsi-inference_zh.md
```

伴随内层任务边跑边改时，可在任务文件或对话中说明内层会话启动参数。`Supervisor` 会直接通过 Bash（`forersi run --detach ...`）启动内层任务会话，直接查阅各角色原始 `transcript.jsonl` 对话、评测产物与完整源码（不在场外向内层注入业务微操，保持实验对照干净），在 `workspaces/<id>-<name>/` 中完成模块化工作流重构并调用 `save_workflow_candidate` 执行 `<3s` 本地预检与 `explorations/<id>-<name>/archive/` 自动备份，随后通过 `runtime/.workflow-switch` 在线热切、`forersi resume --detach --workflow <dir>` 重载或基于 `--reference` 新开干净会话完成实测，最后提交 `promote_candidate` 由独立 `Checker` 终审晋级为 `mature`。

## 任务要求

- 起始 `#0` 代码空间：将 `inference`（`src/forersi/task_workflows/inference`）原样登记至 `<session>/workspaces/0-inference-baseline`（含 `workflow.py`、`__init__.py`、`prompts/` 与 `knowledge_base/`）。所有派生候选目录（`workspaces/<id>-<name>/`）都应结构清晰、自包含，既能通过 `forersi --workflow <candidate-dir>` 独立启动，也能通过 `runtime/.workflow-switch` 在线热切换。[固定]
- 优化目标：提高内层任务在单位时间内的真实指标推进速度（相对 `#0`、当前最好结果和硬件理论上限的净突破幅度），提升多 Agent 并发扩展效率（消除冷启动空转、并行选向撞车和实验队列饥饿），并改善 Token 与 GPU 算力投入产出比。
- 候选工作流目录内允许修改的范围：
  - `workflow.py` 及子模块（`effective_team_roles`、`explorer_quota_cap`、`extra_role_tools`、`role_conversation_reset_tokens`、`effective_watchdog_interval_seconds`、`validate_direction_submission`、`validate_exploration_submission`、`validate_experiment_report`、`validate_conclusion_submission`、`extra_prompt_context` 以及轻量预检或诊断逻辑）。
  - `prompts/` 下的 Jinja2 角色提示词模板（优先通过 `{% extends "default/<role>/<step>.j2" %}` 或 `{% extends "inference/<role>/<step>.j2" %}` 精简覆盖，不堆砌冗长提示词）。
  - `knowledge_base/`（`knowledge/`、`meta-knowledge/` 条目与 `index.md`）。
- 固定边界：
  - 不修改 `src/forersi/` 核心运行时源码，不直接改动在跑内层会话的候选代码工作树。[固定]
  - 不把单次任务里的具体技巧清单、硬编码分数门槛或静态派单公式写死进工作流；应从信息透明度、低成本前置检查、角色分工配比和简洁提示词层面解决根本问题。[固定]
  - 完整内层实跑次数有限（通常 `1–3` 场）：主要依靠详查内层原始记录（`outputs/<inner>/`、完整改动文件与 `git diff`、实验日志与集群状态）以及动笔前顺着完整角色流程推演吞吐与衔接，不靠大量盲目实跑试错。[固定]

## Agent 团队

配置 1 个 `Supervisor`（`effort = "high"`，统一负责工作流架构演进与内层生命周期管理）与 1 个尽量选用不同厂商模型的 `Checker`（`effort = "high"`，按需在全新上下文中对 `mature` 晋级与结项做独立终审），内层事件轮询上限 `watchdog_interval_seconds = 600`。

## 验证步骤

1. 查原始记录与流程推演（零 GPU）：直接查阅 `--reference` 或在跑 `outputs/` 会话的原始对话、工具报错、完整候选源码与单步耗时/Token 开销，定位多条分支共性问题背后的工作流成因；定稿前顺着 `Coordinator -> Explorer -> Experimenter -> Checker -> Watchdog` 完整链路推演各角色行为与队列吞吐是否顺畅。
2. `<30s` 本地确定性预检（`status: "reference"`）：验证候选目录可通过 `forersi.preflight_workflow_directory` 独立加载、在 `StrictUndefined` 下渲染全部角色模板、通过历史节点 `validate_*` 钩子回放与热挂载回退检查，并确认常驻提示词保持精简。
3. 在线热切换或内层短窗实跑验收（`status: "valid"`）：对通过本地预检与独立审查的候选，向在跑内层会话写入 `outputs/<inner-session>/runtime/.workflow-switch`（确认 `runtime/active_workflow.json` 状态为 `"active"` 并跟踪切换后的结项表现），或复用共享缓存与 `--reference` 基线启动受控内层会话，对比 `#0` 工作流的推进速度、GPU 有效利用率、重复撞车率与 Token/美元成本。

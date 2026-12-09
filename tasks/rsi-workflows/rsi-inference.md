# Supervise and Refine the Inference Workflow (RSI Workflow Layer)

English | [简体中文](rsi-inference_zh.md)

Improve ForeRSI's `inference` workflow directory as baseline `#0` by inspecting raw inner session records, designing the role collaboration process and module boundaries upfront, passing `<5s` preflight and historical-node replay checks, and verifying via live hot-switching or a small number of inner-task runs—delivering a `mature` workflow directory runnable directly via `forersi --workflow <dir>`.

## Launch commands

Standalone outer-loop refinement from saved Layer-1 reference trajectories (`--reference`):

```bash
forersi --session rsi-inference \
  --workflow rsi-default \
  --reference sglang-round1 \
  --task tasks/rsi-workflows/rsi-inference.md
```

Live dual-layer supervision and refinement alongside a Layer-1 session (`outputs/<inner-session>/`): specify the inner session in this task file or tell the Coordinator so `Supervisor` launches or attaches to it directly via Bash (`forersi run --detach ...`), inspects first-wave raw `transcript.jsonl` conversations and full source modules without coaching inner agents out-of-band, refactors candidate workflow directories under `workspaces/<id>-<name>/` and archives each revision via `save_workflow_candidate` (`<3s` `preflight_workflow_directory` + `explorations/<id>-<name>/archive/`), deploys candidates onto the inner session via `runtime/.workflow-switch`, `forersi resume --detach --workflow <dir>`, or a clean `--reference` relaunch, and submits empirically verified candidates for independent `Checker` promotion (`promote_candidate`).

## Task requirements

- Starting `#0` codebase: Register `inference` (`src/forersi/task_workflows/inference`) into `<session>/workspaces/0-inference-baseline` without edits (`workflow.py`, `__init__.py`, `prompts/`, and `knowledge_base/`). All derived candidate branches (`workspaces/<id>-<name>/`) must remain self-contained, modularly organized workflow directories loadable both standalone via `forersi --workflow <candidate-dir>` and live via `DefaultWorkflow.activate_workflow_directory` (`runtime/.workflow-switch`). [Fixed]
- Optimization goal: Maximize inner-workflow substantive metric gain per unit wall-clock time (such as 2-hour sprint gain against `#0`, strongest node, and hardware Roofline ceilings), multi-agent scaling efficiency across `explorers`, `checkers`, `experimenters`, and `watchdogs` (eliminating cold-start idle hardware, duplicate branch collisions, and queue starvation), and LLM token + GPU compute efficiency.
- Permitted scope inside candidate workflow directories:
  - `workflow.py` and sibling `.py` modules (`effective_team_roles`, `explorer_quota_cap`, `extra_role_tools`, `role_conversation_reset_tokens`, `effective_watchdog_interval_seconds`, `validate_direction_submission`, `validate_exploration_submission`, `validate_experiment_report`, `validate_conclusion_submission`, `extra_prompt_context`, and domain estimation/diagnostic tools).
  - `prompts/` Jinja2 templates (using `{% extends "default/<role>/<step>.j2" %}` or `{% extends "inference/<role>/<step>.j2" %}` to keep prompts compact and high-cache-locality rather than stacking repetitive prompt walls).
  - `knowledge_base/` (`knowledge/` and `meta-knowledge/` entries and `index.md`).
- Hard invariants:
  - Do not modify ForeRSI's core runtime under `src/forersi/` or mutate active inner-session candidate workspaces. [Fixed]
  - Never hard-code narrow case-specific trick checklists, magic benchmark thresholds, or rigid static dispatch formulas that suppress model judgment; fix systemic mechanisms (information visibility, fast pre-hardware tools, role division, and concise prompt contracts). [Fixed]
  - Treat full live inner-task runs as scarce (`1–3` runs): rely primarily on raw trajectory and full-file inspection (`outputs/<inner>/`, candidate `git diff`s, raw experiment logs, and live cluster telemetry) plus step-by-step process design across the full role cycle before spending live inner-task compute. [Fixed]

## Agent team

1 Supervisor (`effort = "high"`, flagship reasoning model owning unified workflow architecture and inner-session lifecycle) and 1 Checker (`effort = "high"`, distinct flagship model family when available, waking lazily in a fresh context to independently audit `mature` promotions and `finish` claims), with reactive inner-session wakeup ceiling `watchdog_interval_seconds = 600`.

## Multi-tier validation protocol

1. Raw-record root-cause analysis and step-by-step flow check (zero GPU): Read raw transcripts, tool errors, `git diff`s, and per-stage wall-clock/token breakdowns from `--reference` or live `outputs/` sessions. Trace shared failures across branches back to workflow design causes, then walk step by step through `Coordinator -> Explorer -> Experimenter -> Checker -> Watchdog` to verify expected role behavior, queue handoffs, and wall-clock throughput balance.
2. Deterministic `<30s` workflow preflight (`status: "reference"`): Verify `load_workflow_class_from_directory(candidate_dir)`, smoke-render all role system and step templates (`common`, `explorer`, `checker`, `experimenter`, `watchdog`) with `StrictUndefined`, exercise every overridden `validate_*` / `effective_*` / `extra_role_tools` hook (including `super()` chains and live `activate_workflow_directory` mount + rollback isolation), and confirm net prompt token size stays compact.
3. Scarce live inner-slice or hot-switch evaluation (`status: "valid"`): For top contenders passing Stage 2, either hot-switch an active inner session (`echo "<abs-candidate-dir>" > outputs/<inner-session>/runtime/.workflow-switch`, verifying `runtime/active_workflow.json` shows `"status": "active"` and observing a full observation window of settled inner nodes) or run a bounded headless inner session reusing warm `--cache-dir` and `--reference` baseline `#0`, measuring net frontier gain rate, GPU occupancy, duplicate-collision rate, and token/USD cost against `#0`.

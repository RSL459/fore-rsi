<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Structure Candidate Workflows as Self-Contained Packages Compatible with Standalone Launch and Live Overlays

Every candidate workflow directory under `<session>/workspaces/<id>-<name>/` should package `workflow.py`, optional sibling Python modules, `prompts/`, and `knowledge_base/` so it loads identically via standalone `forersi --workflow <dir>` and zero-downtime live `WorkflowOverlay` switching. Backed by source analysis and end-to-end verification of `forersi`'s runtime loader and overlay delegation implementation, keeping hook overrides cohesive and template inheritance minimal prevents mid-session `StrictUndefined` faults and preserves instant automatic rollback.

## Motivation

When evolving a workflow at the Workflow layer (`rsi-default`), two packaging mistakes commonly break deployment. First, copying and editing entire base prompt files or scattering ad-hoc helper scripts outside the workflow package causes drift against runtime prompt variables, resulting in Jinja2 `StrictUndefined` rendering errors mid-run or missing files when a user later launches `forersi --workflow <candidate-dir>` standalone. Second, mutating `BaseWorkflow` internals or changing `agent_roles` inside a candidate intended for live `.workflow-switch` deployment causes hot-mounting to fail or silently ignore the un-delegated methods, wasting outer-loop observation windows.

## Principles and Analysis

`load_workflow_class_from_directory(<dir>)` imports `<dir>/workflow.py` inside an isolated synthetic package namespace (`forersi_workflow_pkg_<slug>_<seq>`, loading `<dir>/__init__.py` first so intra-package relative imports resolve cleanly) and prepends `<dir>/prompts` to `prompts_dirs` and `<dir>/knowledge_base` to `knowledge_base_dirs` (giving the candidate package's own `knowledge_base/` highest overlay priority ahead of any snapshotted `BaseWorkflow.knowledge_bases` packages).

Prompt rendering uses Jinja2 `StrictUndefined` with a `PrefixLoader` exposing self-declared built-in prefixes `task-default/...`, `task-inference/...`, `rsi-default/...`, `forersi-maintain/...`, `sidecar-watchdog/...`, `sidecar-checker/...`, and `sidecar-knowledge/...`. Extending a built-in template via `{% extends "task-default/explorer/select_direction.j2" %}` and overriding only specific `{% block ... %}` sections keeps prompt-cache prefixes stable and ensures non-overridden variables stay synchronized with the runtime.

For zero-downtime live hot-switching (`runtime/.workflow-switch` -> `TaskDefaultWorkflow.activate_workflow_directory`), `compile_workflow_overlay` validates the candidate package and the host `TaskDefaultWorkflow` delegates a defined set of policy and validation hooks to the mounted `WorkflowOverlay` delegate while keeping active `Workgroups`, SQLite stores, and in-flight node snapshots intact:
- Configuration, team sizing, and handoffs: `workflow_name`, `prompts_dirs`, `knowledge_bases`, `knowledge_base_dirs`, `explorer_quota_cap`, `extra_prompt_context`, `effective_team_roles`, `extra_role_tools`, `compaction_reanchor_paths`, and `handoff_sections`.
- Boundary validators: `validate_direction_submission`, `validate_exploration_submission`, `validate_experiment_report`, and `validate_conclusion_submission` (raise `WorkflowValidationError` from `forersi` for intentional submission rejections so accidental `ValueError` or `json.JSONDecodeError` crashes still trigger automatic rollback).

If any delegated hook or template raises an unhandled exception during live execution, `TaskDefaultWorkflow` rolls back to the previous healthy workflow snapshot in under `1ms` and records the fault in `runtime/active_workflow.json`. Changes outside those delegated hooks (such as adding new `agent_roles` or overriding `run_workflow`) require a structural reload (`forersi stop` + `forersi resume --detach --workflow <dir>`) or a fresh session.

## Method

Design the workflow directory around clear module boundaries before editing files:

1. Package layout: keep `<dir>/__init__.py` and `<dir>/workflow.py` focused on the `TaskDefaultWorkflow` (or `TaskInferenceWorkflow`) subclass and its hook overrides, placing domain helpers or extra MCP tools in sibling `.py` modules imported via relative imports (`from . helpers import ...`).
2. Minimal Jinja2 block overrides: place only changed templates under `<dir>/prompts/<role>/<step>.j2`, inherit via `{% extends "task-default/<role>/<step>.j2" %}` (or `task-inference/...`, `sidecar-checker/...`, `sidecar-watchdog/...`), and keep prose plain, concise, and task-appropriate without `DO NOT` walls.
3. Validated knowledge trees: store curated domain `knowledge/` and process `meta-knowledge/` entries under `<dir>/knowledge_base/` following the five-section canonical templates and synchronized `index.md` links.
4. Pre-deployment Bash verification: before deploying or promoting `<dir>`, verify `load_workflow_class_from_directory`, `validate_knowledge_tree`, representative `render_role_prompt` calls, `ruff check`, and `ty check` directly in Bash.

## Results and Boundaries

- Verified behavior: workflow directories adhering to `TaskDefaultWorkflow` hook contracts load standalone via `forersi --workflow <dir>`, hot-mount onto live inner sessions without interrupting running external experiments (refreshing `extra_role_tools` via conversation-preserving `reconnect()`), and pass `validate_saved_session` across `stop`/`resume`/`standby` lifecycles.
- Boundaries: `WorkflowOverlay` deliberately does not hot-swap active `run_workflow` control loops or `agent_roles` class tables mid-process; deploy topological role changes through `resume --workflow <dir>` or a fresh inner session instead.

## References

- `load_workflow_class_from_directory` in `src/forersi/workflow_runtimes/loader.py`
- `TaskDefaultWorkflow` and `activate_workflow_directory` in `src/forersi/workflows/task/default/workflow.py` plus `WorkflowOverlay` and `compile_workflow_overlay` in `src/forersi/workflows/task/default/overlay.py`
- `validate_knowledge_tree` in `src/forersi/workflow_runtimes/knowledge_base.py`

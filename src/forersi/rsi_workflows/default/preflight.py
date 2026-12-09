# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Deterministic zero-LLM preflight and historical-node validation replay for workflows.

`preflight_workflow_directory` verifies candidate workflow directories in `<3s` without invoking
external LLM APIs or imposing heuristic scoring/prohibition formulas:
1. Reuses `ruff check --select E9,F821,F822,F823` (falling back to `ast.parse` syntax checks when
   `ruff` is unavailable) across all `.py` files to catch syntax and undefined-symbol errors;
2. Verifies isolated synthetic-package import, `BaseWorkflow` / `DefaultWorkflow` role SDK
   contracts, and `knowledge_base/` schema (`validate_knowledge_tree`);
3. Compiles and smoke-renders all resident and step `.j2` templates under `StrictUndefined`
   (`DefaultWorkflow` 24 system + step variants, `DefaultRsiWorkflow`, and custom workflows);
4. Exercises scheduling/validation hooks and live `WorkflowOverlay` mounting;
5. Reports objective per-role prompt character/token sizes and deltas against `#0`, plus optional
   historical-session validation replay (`replay_session_path`) showing how candidate quotas
   and `validate_*` hooks behave on real saved session nodes.
"""

import ast
import builtins
import inspect
import json
import math
import shutil
import subprocess
import symtable
import sys
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, cast

from jinja2 import Environment, nodes

from forersi.config import AgentConfig, WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.task_workflows.default.workflow import DefaultWorkflow
from forersi.task_workflows.inference.workflow import InferenceWorkflow
from forersi.utils.prompt_renderer import build_prompt_environment
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.base_agent import BaseAgent as RuntimeBaseAgent
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
    ExperimentMetricResult,
    ExperimentReport,
    ExperimentReportSubmission,
)
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATION_RECORD_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
    ExplorationSubmission,
)
from forersi.workflow_runtimes.knowledge_base import (
    KNOWLEDGE_BASE_DIR_NAME,
    validate_knowledge_tree,
)
from forersi.workflow_runtimes.loader import load_workflow_class_from_directory
from forersi.workflow_runtimes.task import TASK_DIR_NAME, Task

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent

__all__ = [
    "OVERLAY_DELEGATED_ATTRS",
    "check_python_tree_with_ruff",
    "preflight_workflow_directory",
    "replay_workflow_on_session",
]

OVERLAY_DELEGATED_ATTRS: frozenset[str] = frozenset(
    {
        "__annotations__",
        "__doc__",
        "__firstlineno__",
        "__init__",
        "__module__",
        "__qualname__",
        "__static_attributes__",
        "effective_team_roles",
        "effective_watchdog_interval_seconds",
        "explorer_quota_cap",
        "extra_prompt_context",
        "extra_role_tools",
        "inference_cache_directory",
        "knowledge_base_dirs",
        "prompts_dirs",
        "role_conversation_reset_tokens",
        "validate_conclusion_submission",
        "validate_direction_submission",
        "validate_experiment_report",
        "validate_exploration_submission",
        "workflow_name",
        "workflow_package_dir",
    }
)

DEFAULT_SYSTEM_TEMPLATES: tuple[tuple[str, str], ...] = (
    ("common/system.j2", "Explorer"),
    ("common/user.j2", "Explorer"),
    ("coordinator/system.j2", "Coordinator"),
    ("explorer/system.j2", "Explorer"),
    ("checker/system.j2", "Checker"),
    ("experimenter/system.j2", "Experimenter"),
    ("watchdog/system.j2", "Watchdog"),
)


async def preflight_workflow_directory(
    workflow_dir: str,
    baseline_dir: str | None = None,
    replay_session_path: str | None = None,
    *,
    caller: "BaseAgent | None" = None,
) -> dict[str, object]:
    """Run deterministic load, `ruff` undefined-name, `StrictUndefined` template, hook, & replay checks.

    Called either as an MCP tool by `Supervisor` / `Checker` (`caller` bound) or directly from
    Python verification scripts (`caller=None`). Never invokes external LLM APIs or mutates
    `workflow_dir` or `replay_session_path`.

    Preflight pipeline:
        resolve `workflow_dir`, `#0` `baseline_dir`, & optional `replay_session_path`
            --> `check_python_tree_with_ruff` (`E9,F821,F822,F823` or `ast.parse` fallback)
            --> `load_workflow_class_from_directory` + `BaseAgent` role contract checks
            --> validate `knowledge_base/` tree (when present)
            --> compile & smoke-render resident + step `.j2` templates (`StrictUndefined`)
            --> exercise scheduling/validation hooks & live `WorkflowOverlay` mount
            --> compute objective per-role prompt sizes/deltas vs `#0` & `replay_workflow_on_session`
    """
    issues: list[str] = []
    target_path = resolve_target_dir(workflow_dir, caller=caller)
    if not target_path.is_dir():
        return {
            "ok": False,
            "workflow_dir": str(target_path),
            "issues": [f"Directory does not exist: {target_path}"],
        }

    resolved_baseline = resolve_baseline_dir(baseline_dir, caller=caller)
    resolved_replay = resolve_replay_session_dir(replay_session_path, caller=caller)

    # Stage 1: Check `.py` syntax and undefined names via `ruff` (or `ast.parse` fallback).
    py_files_count, py_issues = check_python_tree_with_ruff(target_path)
    issues.extend(py_issues)

    # Stage 2: Load `<workflow_dir>/workflow.py` inside an isolated synthetic package.
    try:
        workflow_cls = load_workflow_class_from_directory(target_path)
    except Exception as error:  # noqa: BLE001 -- surface arbitrary candidate import errors as issues.
        return {
            "ok": False,
            "workflow_dir": str(target_path),
            "python_files_scanned": py_files_count,
            "issues": [*issues, f"Module load failed: {error}"],
        }

    if not getattr(workflow_cls, "workflow_name", "").strip():
        issues.append(f"{workflow_cls.__name__} must define a non-empty `workflow_name`.")
    agent_roles = getattr(workflow_cls, "agent_roles", None)
    if not isinstance(agent_roles, Mapping) or not agent_roles:
        issues.append(f"{workflow_cls.__name__} must register at least one role in `agent_roles`.")
    else:
        issues.extend(verify_agent_role_contracts(workflow_cls, agent_roles))

    # Stage 3: Validate `<workflow_dir>/knowledge_base/` when present.
    kb_counts = {"knowledge": 0, "meta-knowledge": 0}
    kb_dir = target_path / KNOWLEDGE_BASE_DIR_NAME
    if kb_dir.is_dir():
        try:
            validated_kb = validate_knowledge_tree(kb_dir, source="builtin")
            kb_counts = {
                "knowledge": len(validated_kb["knowledge"]),
                "meta-knowledge": len(validated_kb["meta-knowledge"]),
            }
        except (OSError, ValueError, KeyError, TypeError) as error:
            issues.append(f"Knowledge base validation failed: {error}")

    # Stage 4: Instantiate in a scratch sandbox, smoke-render templates, and exercise hooks/overlays.
    is_default_subclass = is_default_family_class(workflow_cls)
    is_strict_default_subclass = issubclass(workflow_cls, DefaultWorkflow)
    prompt_chars: dict[str, int] = {}
    step_templates_verified = 0
    compiled_templates: list[str] = []
    overlay_compatible = False
    replay_summary: dict[str, object] | None = None

    with tempfile.TemporaryDirectory(prefix="frsi-preflight-") as scratch_raw:
        scratch = Path(scratch_raw).resolve()
        try:
            instance = workflow_cls(
                WorkflowConfig(workflow_name=str(target_path)),
                scratch / "session",
                cache_directory=scratch / "cache",
            )
        except Exception as error:  # noqa: BLE001 -- capture arbitrary candidate `__init__` errors.
            issues.append(f"Workflow instantiation failed: {error}")
            instance = None

        if instance is not None:
            compiled_templates, tpl_issues = compile_candidate_templates(target_path, instance)
            issues.extend(tpl_issues)
            prompt_chars, render_issues = measure_resident_prompts(target_path, instance)
            issues.extend(render_issues)
            if is_default_subclass:
                def_inst = cast(DefaultWorkflow, instance)
                def_cls = cast(type[DefaultWorkflow], workflow_cls)
                step_templates_verified, step_issues = smoke_render_default_step_templates(
                    def_inst, scratch
                )
                issues.extend(step_issues)
                hook_issues, overlay_compatible = verify_default_hooks_and_overlay(
                    target_path,
                    def_cls,
                    def_inst,
                    scratch,
                    allow_overlay=is_strict_default_subclass,
                )
                issues.extend(hook_issues)
            else:
                step_templates_verified, custom_issues = verify_custom_workflow_instance(
                    target_path, instance, scratch
                )
                issues.extend(custom_issues)

            if resolved_replay is not None and resolved_replay.is_dir():
                replay_summary = replay_workflow_on_session(instance, resolved_replay)

    # Stage 5: Compute objective per-role prompt sizes and deltas against `#0`.
    total_chars = sum(prompt_chars.values())
    baseline_total: int | None = None
    delta_total: int | None = None
    per_role_deltas: dict[str, int] = {}
    if (
        resolved_baseline is not None
        and resolved_baseline.is_dir()
        and resolved_baseline.resolve() != target_path.resolve()
    ):
        base_chars = measure_directory_prompts(resolved_baseline)
        if base_chars is not None:
            baseline_total = sum(base_chars.values())
            delta_total = total_chars - baseline_total
            for tpl_key in sorted(set(prompt_chars) | set(base_chars)):
                per_role_deltas[tpl_key] = prompt_chars.get(tpl_key, 0) - base_chars.get(tpl_key, 0)

    if issues:
        tiers: list[str] = []
    elif is_default_subclass and overlay_compatible:
        tiers = ["hot_switch", "resume_reload", "new_session"]
    else:
        tiers = ["resume_reload", "new_session"]

    return {
        "ok": not issues,
        "workflow_dir": str(target_path),
        "class_name": workflow_cls.__name__,
        "workflow_name": getattr(workflow_cls, "workflow_name", ""),
        "roles": sorted(agent_roles.keys()) if isinstance(agent_roles, Mapping) else [],
        "is_default_subclass": is_default_subclass,
        "overlay_hot_switch_ready": bool(not issues and is_default_subclass and overlay_compatible),
        "compatible_switch_tiers": tiers,
        "python_files_scanned": py_files_count,
        "compiled_templates": compiled_templates,
        "step_templates_verified": step_templates_verified,
        "resident_prompt_chars": total_chars,
        "resident_prompt_est_tokens": round(total_chars / 3.8),
        "per_role_prompt_chars": prompt_chars,
        "baseline_resident_prompt_chars": baseline_total,
        "resident_prompt_delta_chars": delta_total,
        "per_role_prompt_deltas": per_role_deltas,
        "knowledge_entries": kb_counts,
        "historical_replay": replay_summary,
        "issues": issues,
    }


def check_python_tree_with_ruff(target_path: Path) -> tuple[int, list[str]]:
    """Run `ruff` (`E9,F821,F822,F823` or `ast`+`symtable` fallback) plus `ty` attribute/call checks."""
    py_files = [
        p
        for p in sorted(target_path.rglob("*.py"))
        if "__pycache__" not in p.parts and not p.name.startswith(".")
    ]
    if not py_files:
        return 0, []

    issues: list[str] | None = None
    ruff_bin = shutil.which("ruff")
    if ruff_bin is not None:
        proc = subprocess.run(
            [
                ruff_bin,
                "check",
                "--no-cache",
                "--isolated",
                "--target-version",
                "py313",
                "--select",
                "E9,F821,F822,F823",
                "--output-format",
                "json",
                str(target_path),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.stdout.strip().startswith("["):
            with suppress(json.JSONDecodeError):
                diagnostics = json.loads(proc.stdout)
                parsed_issues: list[str] = []
                for item in diagnostics:
                    if not isinstance(item, dict):
                        continue
                    filename = Path(str(item.get("filename") or "")).resolve()
                    rel = (
                        filename.relative_to(target_path.resolve()).as_posix()
                        if filename.is_relative_to(target_path.resolve())
                        else filename.name
                    )
                    loc = item.get("location") or {}
                    row = loc.get("row", "?") if isinstance(loc, dict) else "?"
                    code = item.get("code") or "ERR"
                    msg = item.get("message") or "Python diagnostic failure"
                    parsed_issues.append(f"{rel}:{row} [{code}]: {msg}")
                issues = parsed_issues

    if issues is None:
        issues = []
        for py_file in py_files:
            rel = py_file.relative_to(target_path).as_posix()
            try:
                source = py_file.read_text(encoding="utf-8")
                tree = ast.parse(source, filename=rel)
            except (OSError, SyntaxError) as error:
                lineno = getattr(error, "lineno", 1) or 1
                msg = getattr(error, "msg", str(error))
                issues.append(f"{rel}:{lineno} [E999]: {msg}")
                continue
            issues.extend(find_undefined_symbols_stdlib(source, rel, tree))

    if not issues:
        issues.extend(check_python_tree_with_ty(target_path))
    return len(py_files), issues


def check_python_tree_with_ty(target_path: Path) -> list[str]:
    """Run `ty check` for missing attributes and call-signature errors when `ty` is on `PATH`."""
    ty_bin = shutil.which("ty")
    if ty_bin is None:
        return []
    proc = subprocess.run(
        [
            ty_bin,
            "check",
            "--python",
            sys.executable,
            "--output-format",
            "concise",
            "--ignore",
            "unresolved-import",
            str(target_path),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    enforced_rules = (
        "error[missing-attribute]",
        "error[unresolved-attribute]",
        "error[unresolved-reference]",
        "error[missing-argument]",
        "error[unknown-argument]",
        "error[too-many-positional-arguments]",
    )
    issues: list[str] = []
    root_prefix = target_path.resolve().as_posix() + "/"
    for line in proc.stdout.splitlines():
        if not any(tag in line for tag in enforced_rules):
            continue
        cleaned = line.strip().removeprefix(root_prefix)
        issues.append(cleaned)
    return issues


def find_undefined_symbols_stdlib(source: str, filename: str, tree: ast.Module) -> list[str]:
    """Detect `[F821]` undefined names and `[F822]` undefined `__all__` exports via CPython `symtable`."""
    has_star_import = any(
        isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names)
        for node in ast.walk(tree)
    )
    if has_star_import:
        return []

    defined_globals: set[str] = set(dir(builtins)) | {
        "__annotations__",
        "__builtins__",
        "__cached__",
        "__dict__",
        "__doc__",
        "__file__",
        "__loader__",
        "__name__",
        "__package__",
        "__spec__",
    }
    for stmt in tree.body:
        if isinstance(stmt, ast.If) and "TYPE_CHECKING" in ast.unparse(stmt.test):
            for sub in ast.walk(stmt):
                if isinstance(sub, (ast.Import, ast.ImportFrom)):
                    for alias in sub.names:
                        defined_globals.add(alias.asname or alias.name.split(".", 1)[0])
                elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    defined_globals.add(sub.name)
                elif isinstance(sub, ast.TypeAlias):
                    defined_globals.add(sub.name.id)
                elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    defined_globals.add(sub.id)

    top = symtable.symtable(source, filename, "exec")

    def collect_defs(table: symtable.SymbolTable, *, is_top: bool) -> None:
        for sym in table.get_symbols():
            if (is_top or sym.is_declared_global()) and (
                sym.is_assigned() or sym.is_imported() or sym.is_namespace()
            ):
                defined_globals.add(sym.get_name())
        for child in table.get_children():
            collect_defs(child, is_top=False)

    collect_defs(top, is_top=True)

    missing: set[str] = set()

    def collect_refs(table: symtable.SymbolTable) -> None:
        for sym in table.get_symbols():
            if sym.is_global() and sym.is_referenced() and sym.get_name() not in defined_globals:
                missing.add(sym.get_name())
        for child in table.get_children():
            collect_refs(child)

    collect_refs(top)

    diagnostics: list[str] = []
    if missing:
        line_by_name: dict[str, int] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in missing:
                prev = line_by_name.get(node.id)
                if prev is None or node.lineno < prev:
                    line_by_name[node.id] = node.lineno
        for missing_name in sorted(missing, key=lambda n: (line_by_name.get(n, 1), n)):
            lineno = line_by_name.get(missing_name, 1)
            diagnostics.append(f"{filename}:{lineno} [F821]: Undefined name `{missing_name}`")

    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "__all__" for t in stmt.targets)
            and isinstance(stmt.value, (ast.List, ast.Tuple))
        ):
            for elt in stmt.value.elts:
                if (
                    isinstance(elt, ast.Constant)
                    and isinstance(elt.value, str)
                    and elt.value not in defined_globals
                ):
                    diagnostics.append(
                        f"{filename}:{elt.lineno} [F822]: Undefined name `{elt.value}` in `__all__`"
                    )
    return diagnostics


def verify_agent_role_contracts(
    workflow_cls: type[BaseWorkflow],
    agent_roles: Mapping[str, object],
) -> list[str]:
    """Verify every role registered in `workflow_cls.agent_roles` satisfies `BaseAgent` SDK rules."""
    issues: list[str] = []
    for role_key, role_cls in agent_roles.items():
        if not isinstance(role_cls, type) or not issubclass(role_cls, RuntimeBaseAgent):
            issues.append(
                f"{workflow_cls.__name__}.agent_roles[{role_key!r}] must subclass `BaseAgent`."
            )
            continue
        declared_name = getattr(role_cls, "role_name", None)
        if declared_name != role_key:
            issues.append(
                f"Role class {role_cls.__name__}.role_name={declared_name!r} does not match "
                f"agent_roles key {role_key!r}."
            )
        try:
            sig = inspect.signature(role_cls.__init__)
        except (TypeError, ValueError):
            continue
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if "workflow" not in params and not has_var_kw:
            issues.append(f"{role_cls.__name__}.__init__ must accept keyword argument `workflow`.")
    return issues


def replay_workflow_on_session(
    instance: BaseWorkflow,
    session_dir: Path,
) -> dict[str, object]:
    """Deterministically replay candidate quotas and `validate_*` hooks on a saved session."""
    resolved = session_dir.resolve()
    summary: dict[str, object] = {"session_directory": str(resolved)}

    if (resolved / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME).is_dir():
        with suppress(Exception):
            saved_task = Task(resolved, auto_start_clock=False)
            if (rev := saved_task.current_task) is not None:
                sub = rev.task_submission
                units_count = len(sub.constraints.resources.experiment_resources.units)
                raw_roles = sub.agent_team.roles
                before_quotas = summarize_role_quota_totals(raw_roles)
                eff_fn = getattr(instance, "effective_team_roles", None)
                after_roles = eff_fn(raw_roles) if callable(eff_fn) else raw_roles
                after_quotas = summarize_role_quota_totals(after_roles)
                cap = getattr(instance, "explorer_quota_cap", None)
                if isinstance(cap, int) and not isinstance(cap, bool) and cap >= 1:
                    exp_q = after_quotas.get("Explorer")
                    if isinstance(exp_q, int):
                        after_quotas["Explorer"] = min(exp_q, cap)
                experimenter_q = after_quotas.get("Experimenter", 0)
                unit_ratio = (
                    round(experimenter_q / units_count, 3)
                    if isinstance(experimenter_q, int) and units_count >= 1
                    else None
                )
                wd_fn = getattr(instance, "effective_watchdog_interval_seconds", None)
                wd_interval = (
                    wd_fn(sub.agent_team.watchdog_interval_seconds)
                    if callable(wd_fn)
                    else sub.agent_team.watchdog_interval_seconds
                )
                reset_by_role = {
                    role_name: instance.role_conversation_reset_tokens(role_name, continuous=True)
                    for role_name in getattr(instance, "agent_roles", {})
                }
                summary["team_and_resource_replay"] = {
                    "configured_hardware_units": units_count,
                    "before_role_quotas": before_quotas,
                    "after_role_quotas": after_quotas,
                    "explorer_quota_cap": cap,
                    "experimenter_to_unit_ratio": unit_ratio,
                    "watchdog_interval_seconds": wd_interval,
                    "reset_tokens_by_role": reset_by_role,
                }

    db_file = resolved / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
    if is_default_family_class(type(instance)) and db_file.is_file():
        def_inst = cast(DefaultWorkflow, instance)
        pool = ExplorationPool(resolved, read_only=True)
        items = [it for it in pool.list() if it.exploration_id and it.exploration_id != BASELINE_ID]
        replayed = 0
        rejected_non_mature: list[dict[str, str]] = []
        rejected_mature: list[dict[str, str]] = []
        for item in items[:40]:
            assert item.exploration_id is not None
            replayed += 1
            item_dir = pool.item_directory(item.exploration_id, item.name)
            rec_file = item_dir / EXPLORATION_RECORD_FILENAME
            rec_text = (
                rec_file.read_text(encoding="utf-8", errors="replace")
                if rec_file.is_file()
                else f"# {item.name}\n\n{item.description}\n"
            )
            sub_obj = ExplorationSubmission(
                name=item.name,
                description=item.description,
                parent_exploration_ids=list(item.parent_exploration_ids),
                required_units=item.required_units,
                target_metrics=list(item.target_metrics),
            )
            rejection: tuple[str, str] | None = None
            for hook_name, call in (
                (
                    "validate_direction_submission",
                    lambda s=sub_obj, r=rec_text: def_inst.validate_direction_submission(s, r),
                ),
                (
                    "validate_exploration_submission",
                    lambda it=item, r=rec_text: def_inst.validate_exploration_submission(
                        it,
                        record_markdown=r,
                        experiment_spec=it.experiment_spec,
                        evaluation_mode="full",
                    ),
                ),
            ):
                try:
                    call()
                except ValueError as err:
                    rejection = (hook_name, str(err))
                    break
                except Exception as err:  # noqa: BLE001 -- capture candidate hook runtime faults.
                    rejection = (hook_name, f"{type(err).__name__}: {err}")
                    break

            if rejection is None and (item.measurements or item.experiment_result):
                rep_obj = reconstruct_item_report(item, item_dir)
                if rep_obj is not None:
                    try:
                        def_inst.validate_experiment_report(item, rep_obj)
                    except ValueError as err:
                        rejection = ("validate_experiment_report", str(err))
                    except Exception as err:  # noqa: BLE001 -- capture candidate hook runtime faults.
                        rejection = ("validate_experiment_report", f"{type(err).__name__}: {err}")

            if rejection is None and item.status in ("mature", "retired"):
                try:
                    def_inst.validate_conclusion_submission(
                        item,
                        action="start_new_round",
                        analysis_summary=item.analysis_summary or item.description,
                        adopted_conditions=list(item.adopted_conditions),
                        publish=(item.status == "mature"),
                        conclusion_markdown=rec_text,
                    )
                except ValueError as err:
                    rejection = ("validate_conclusion_submission", str(err))
                except Exception as err:  # noqa: BLE001 -- capture candidate hook runtime faults.
                    rejection = ("validate_conclusion_submission", f"{type(err).__name__}: {err}")

            if rejection is not None:
                entry = {
                    "id": item.exploration_id,
                    "name": item.name,
                    "hook": rejection[0],
                    "reason": rejection[1][:240],
                }
                if item.status == "mature":
                    rejected_mature.append(entry)
                else:
                    rejected_non_mature.append(entry)

        summary["validation_hook_replay"] = {
            "nodes_replayed": replayed,
            "rejected_non_mature_count": len(rejected_non_mature),
            "rejected_non_mature_nodes": rejected_non_mature[:10],
            "rejected_mature_count": len(rejected_mature),
            "rejected_mature_nodes": rejected_mature[:10],
        }
    return summary


def summarize_role_quota_totals(
    roles: Mapping[str, Sequence[AgentAllocation]],
) -> dict[str, int | str]:
    """Sum active `AgentAllocation.quota` values per role."""
    totals: dict[str, int | str] = {}
    for role_name, allocs in roles.items():
        if any(a.quota == "unlimited" for a in allocs):
            totals[role_name] = "unlimited"
        else:
            totals[role_name] = sum(int(a.quota) for a in allocs if isinstance(a.quota, int))
    return totals


def reconstruct_item_report(item: ExplorationItem, item_dir: Path) -> ExperimentReport | None:
    """Load saved `experiment_report.json` + `.md` or reconstruct from `ExplorationItem`."""
    json_path = item_dir / EXPERIMENT_REPORT_FILENAME
    md_path = item_dir / EXPERIMENT_REPORT_MARKDOWN_FILENAME
    if json_path.is_file() and md_path.is_file() and item.exploration_id:
        with suppress(Exception):
            sub = ExperimentReportSubmission.model_validate_json(
                json_path.read_text(encoding="utf-8")
            )
            return sub.report_for(item.exploration_id, report_markdown_path=md_path)
    if not item.measurements and not item.experiment_result:
        return None
    return ExperimentReport(
        text=item.experiment_result or item.experiment_summary or "Historical measurement.",
        summary=item.experiment_summary,
        resources_released=not item.cleanup_pending,
        measurements=list(item.measurements),
        experiment_commands=list(item.experiment_commands),
        estimated_seconds=item.estimated_seconds,
    )


def resolve_target_dir(workflow_dir: str, *, caller: "BaseAgent | None") -> Path:
    """Resolve `workflow_dir` relative to the session directory or current working directory."""
    raw = Path(workflow_dir.strip()).expanduser()
    if raw.is_absolute():
        return raw.resolve()
    if caller is not None:
        in_session = (caller.base_workflow.session_directory / raw).resolve()
        if in_session.exists():
            return in_session
    return raw.resolve()


def resolve_baseline_dir(baseline_dir: str | None, *, caller: "BaseAgent | None") -> Path | None:
    """Resolve explicit `baseline_dir` or fall back to `#0`'s workspace path in `ExplorationPool`."""
    if baseline_dir and baseline_dir.strip():
        return resolve_target_dir(baseline_dir, caller=caller)
    if caller is not None:
        pool = getattr(caller.base_workflow, "exploration_pool", None)
        if pool is not None:
            try:
                base_item = pool.get(BASELINE_ID)
            except (FileNotFoundError, KeyError):
                base_item = None
            if base_item is not None and base_item.code_workspace_path:
                return Path(base_item.code_workspace_path).expanduser().resolve()
    return None


def resolve_replay_session_dir(
    replay_session_path: str | None,
    *,
    caller: "BaseAgent | None",
) -> Path | None:
    """Resolve explicit `replay_session_path` or default to the caller's inner/`--reference` session."""
    if replay_session_path and replay_session_path.strip():
        raw = Path(replay_session_path.strip()).expanduser()
        if raw.is_dir():
            return raw.resolve()
        if caller is not None:
            wf = caller.base_workflow
            for root in (wf.session_directory.parent, *wf.allowed_inspection_roots()):
                cand = (root / replay_session_path.strip()).resolve()
                if cand.is_dir():
                    return cand
        return raw.resolve()
    if caller is not None:
        wf = caller.base_workflow
        inspected = wf.inspected_session_directories()
        if inspected:
            return inspected[0]
        if wf.reference_sessions:
            return wf.reference_sessions[0].directory.resolve()
    return None


def build_jinja_environment(search_dirs: Sequence[Path]) -> Environment:
    """Create a `StrictUndefined` Jinja2 environment delegating to `build_prompt_environment`."""
    return build_prompt_environment(search_dirs)


def compile_candidate_templates(
    target_path: Path,
    instance: BaseWorkflow,
) -> tuple[list[str], list[str]]:
    """Compile `.j2` templates under `<target_path>/prompts` and verify `{% extends %}` block names."""
    prompts_dir = (target_path / "prompts").resolve()
    if not prompts_dir.is_dir():
        return [], []
    search_dirs: list[Path] = [Path(p) for p in getattr(instance, "prompts_dirs", ())]
    if prompts_dir not in search_dirs:
        search_dirs.insert(0, prompts_dir)
    env = build_jinja_environment(search_dirs)
    compiled: list[str] = []
    issues: list[str] = []
    for tpl_file in sorted(prompts_dir.rglob("*.j2")):
        rel = tpl_file.relative_to(prompts_dir).as_posix()
        try:
            env.get_template(rel)
            source = tpl_file.read_text(encoding="utf-8")
            parsed = env.parse(source)
            ext = parsed.find(nodes.Extends)
            if ext is not None and isinstance(ext.template, nodes.Const) and isinstance(ext.template.value, str):
                parent_name = ext.template.value
                ancestor_blocks = collect_ancestor_blocks(env, parent_name)
                if ancestor_blocks is not None:
                    child_blocks = sorted(
                        {blk.name for blk in parsed.find_all(nodes.Block) if blk.name not in ancestor_blocks}
                    )
                    if child_blocks:
                        issues.append(
                            f"Template {rel} overrides unknown block(s) {child_blocks} not defined in "
                            f"{parent_name!r} (available: {sorted(ancestor_blocks)})."
                        )
            compiled.append(rel)
        except Exception as error:  # noqa: BLE001 -- capture candidate Jinja compile faults.
            issues.append(f"Template compile failed for {rel}: {error}")
    return compiled, issues


def collect_ancestor_blocks(env: Environment, parent_name: str) -> set[str] | None:
    """Walk a static `{% extends %}` chain in `env` and return all valid ancestor block names."""
    if env.loader is None:
        return None
    blocks: set[str] = set()
    visited: set[str] = set()
    current: str | None = parent_name
    while current and current not in visited:
        visited.add(current)
        source, _, _ = env.loader.get_source(env, current)
        parsed = env.parse(source)
        for blk in parsed.find_all(nodes.Block):
            blocks.add(blk.name)
        ext = parsed.find(nodes.Extends)
        if ext is not None and isinstance(ext.template, nodes.Const) and isinstance(ext.template.value, str):
            current = ext.template.value
        else:
            current = None
    return blocks


def is_default_family_class(workflow_cls: type[BaseWorkflow]) -> bool:
    """Return `True` for `DefaultWorkflow` subclasses or standalone copies of `default/`."""
    return issubclass(workflow_cls, DefaultWorkflow) or (
        callable(getattr(workflow_cls, "validate_exploration_submission", None))
        and callable(getattr(workflow_cls, "mount_workflow_overlay", None))
    )


def measure_resident_prompts(
    target_path: Path,
    instance: BaseWorkflow,
) -> tuple[dict[str, int], list[str]]:
    """Smoke-render resident system prompts and return `(char_counts, issues)`."""
    counts: dict[str, int] = {}
    issues: list[str] = []
    if is_default_family_class(type(instance)):
        pool = getattr(instance, "exploration_pool", None)
        render_default_fn = getattr(instance, "render_role_prompt", None)
        if isinstance(pool, ExplorationPool) and callable(render_default_fn):
            default_ctx = {
                "exploration_database": pool.database_path.resolve(),
                "shared_cache": instance.shared_cache,
                "workgroup_name": "checkers",
            }
            for rel_name, role_name in DEFAULT_SYSTEM_TEMPLATES:
                try:
                    rendered = str(
                        render_default_fn(
                            rel_name,
                            {**default_ctx, "role_name": role_name},
                        )
                    )
                    counts[rel_name] = len(rendered)
                except Exception as error:  # noqa: BLE001 -- capture candidate Jinja render faults.
                    issues.append(f"System prompt render failed for {rel_name}: {error}")
            return counts, issues

    prompts_dir = (target_path / "prompts").resolve()
    search_dirs: list[Path] = [Path(p) for p in getattr(instance, "prompts_dirs", ())]
    if prompts_dir.is_dir() and prompts_dir not in search_dirs:
        search_dirs.insert(0, prompts_dir)
    if not search_dirs:
        return counts, issues
    render_fn = getattr(instance, "render_role_prompt", None)
    env = build_jinja_environment(search_dirs)
    extra_ctx_fn = getattr(instance, "extra_prompt_context", None)
    base_ctx = extra_ctx_fn() if callable(extra_ctx_fn) else {}
    scan_root = prompts_dir if prompts_dir.is_dir() else Path(search_dirs[0])
    for tpl_file in sorted(scan_root.rglob("*.j2")):
        if tpl_file.name not in ("system.j2", "user.j2"):
            continue
        rel = tpl_file.relative_to(scan_root).as_posix()
        role_guess = tpl_file.parent.name.title()
        try:
            if callable(render_fn):
                rendered = str(render_fn(rel, {"role_name": role_guess}))
            else:
                rendered = env.get_template(rel).render({**base_ctx, "role_name": role_guess})
            counts[rel] = len(rendered)
        except Exception as error:  # noqa: BLE001 -- capture candidate Jinja render faults.
            issues.append(f"System prompt render failed for {rel}: {error}")
    return counts, issues


def measure_directory_prompts(directory: Path) -> dict[str, int] | None:
    """Measure resident system-prompt character breakdown for `directory` without raising."""
    try:
        cls = load_workflow_class_from_directory(directory)
        with tempfile.TemporaryDirectory(prefix="frsi-base-pf-") as tmp:
            root = Path(tmp).resolve()
            inst = cls(
                WorkflowConfig(workflow_name=str(directory)),
                root / "session",
                cache_directory=root / "cache",
            )
            counts, errs = measure_resident_prompts(directory, inst)
            return counts if not errs else None
    except Exception:  # noqa: BLE001 -- best-effort `#0` prompt measurement without aborting preflight.
        return None


def verify_custom_workflow_instance(
    target_path: Path,
    instance: BaseWorkflow,
    scratch: Path,
) -> tuple[int, list[str]]:
    """Verify non-`DefaultWorkflow` custom/Layer-2 `BaseWorkflow` role construction and templates."""
    issues: list[str] = []
    verified_steps = 0
    for role_name, role_cls in instance.agent_roles.items():
        wg_name = "global" if role_name == "Coordinator" else f"{role_name.lower()}s"
        try:
            wg = instance.workgroups.ensure(wg_name)
            probe = role_cls(
                f"{role_name.lower()}-1",
                wg,
                AgentConfig(harness="pi", model="gpt-5.4"),
                workflow=instance,
            )
            if not getattr(probe, "system_prompt", "").strip():
                issues.append(f"{role_cls.__name__} did not initialize a non-empty `system_prompt`.")
        except Exception as error:  # noqa: BLE001 -- capture candidate role `__init__` errors.
            issues.append(f"Role `{role_name}` ({role_cls.__name__}) instantiation failed: {error}")

    render_fn = getattr(instance, "render_role_prompt", None)
    prompts_dir = (target_path / "prompts").resolve()
    if callable(render_fn) and prompts_dir.is_dir() and (
        (prompts_dir / "supervisor" / "supervise.j2").is_file()
    ):
        sample_cand = ExplorationItem(
            exploration_id="1",
            name="RsiProbe",
            description="Smoke-render RSI workflow step templates.",
            parent_exploration_ids=["0"],
            code_workspace_path=str(scratch / "cand"),
            status="exploring",
        )
        rsi_cases: list[tuple[str, dict[str, object]]] = [
            ("coordinator/parse_task.j2", {"startup_task_file": str(scratch / "task.md")}),
            (
                "supervisor/bootstrap.j2",
                {
                    "revision": 1,
                    "task_file": scratch / "task.md",
                    "output_directory": scratch,
                    "workspaces_directory": scratch / "workspaces",
                    "review_path": scratch / "review-1.md",
                    "save_tool": "save_workflow_candidate",
                    "tool": "submit_supervision_turn",
                },
            ),
            (
                "supervisor/supervise.j2",
                {
                    "revision": 1,
                    "task_file": scratch / "task.md",
                    "wake_reasons": ("early_first_wave_activity",),
                    "stop_conditions": (),
                    "inner_snapshot": {"state": "running", "total_items": 2},
                    "inner_digest": None,
                    "active_inner_session": "inner-1",
                    "managed_inner_sessions": ("inner-1",),
                    "observing_candidate_id": "1",
                    "feedback": None,
                    "baseline_path": scratch / "base",
                    "profile_excerpt": "# Workflow Profile\n",
                    "pool_items": [sample_cand],
                    "prior_reports": [],
                    "review_path": scratch / "review-2.md",
                    "workspaces_directory": scratch / "workspaces",
                    "output_directory": scratch,
                    "budget_status": None,
                    "save_tool": "save_workflow_candidate",
                    "tool": "submit_supervision_turn",
                },
            ),
        ]
        if (prompts_dir / "checker" / "check_workflow.j2").is_file():
            rsi_cases.append(
                (
                    "checker/check_workflow.j2",
                    {
                        "revision": 1,
                        "task_file": scratch / "task.md",
                        "is_finish": False,
                        "candidate": sample_cand,
                        "archive_dir": scratch / "explorations" / "1-rsiprobe" / "archive",
                        "patch_path": scratch / "explorations" / "1-rsiprobe" / "workspace.patch",
                        "patch_excerpt": "--- a/workflow.py\n+++ b/workflow.py\n",
                        "record_path": scratch / "explorations" / "1-rsiprobe" / "record.md",
                        "record_excerpt": "# Candidate\n",
                        "analysis_summary": "Verified clean workflow upgrade.",
                        "experiment_summary": "0 crashes across inner cohort.",
                        "proposed_measurements": [],
                        "confirmed_stop_condition": None,
                        "stop_conditions": (),
                        "active_inner_session": "inner-1",
                        "inner_snapshot": {"state": "running", "total_items": 4},
                        "inner_digest": None,
                        "baseline_path": scratch / "base",
                        "profile_excerpt": "# Workflow Profile\n",
                        "pool_items": [sample_cand],
                        "tool": "submit_workflow_check",
                    },
                )
            )
        for tpl_name, ctx in rsi_cases:
            try:
                rendered = str(render_fn(tpl_name, ctx))
                if not rendered.strip():
                    issues.append(f"Step prompt {tpl_name} rendered empty text.")
                else:
                    verified_steps += 1
            except Exception as error:  # noqa: BLE001 -- capture candidate step template render faults.
                issues.append(f"Step prompt render failed for {tpl_name}: {error}")
    return verified_steps, issues


def smoke_render_default_step_templates(
    workflow: DefaultWorkflow,
    scratch: Path,
) -> tuple[int, list[str]]:
    """Smoke-render all 17 `DefaultWorkflow` step prompt variants under `StrictUndefined`."""
    sample_item = ExplorationItem(
        exploration_id="1",
        name="PreflightProbe",
        description="Verify StrictUndefined step prompt rendering.",
        parent_exploration_ids=["0"],
        code_workspace_path=str(scratch / "ws"),
        experiment_spec="Run fast 1-GPU boundary and latency probe.",
        experiment_result="1.35x speedup verified.",
        estimated_seconds=20,
        experiment_duration_seconds=15,
        prior_stage_durations=[12],
        status="exploring",
    )
    base_explorer_ctx: dict[str, object] = {
        "task_file": scratch / "task.md",
        "workspaces_directory": workflow.workspaces_directory,
        "shared_cache": workflow.shared_cache,
        "record_draft_path": scratch / "draft-record.md",
        "spec_draft_path": scratch / "draft-spec.md",
        "tool": "submit_exploration_item",
        "comparison_catalog": [],
        "feedback": None,
        "prior_retries": 0,
        "in_node_rounds": 0,
        "node_spend": None,
    }
    item_explorer_ctx: dict[str, object] = {
        **base_explorer_ctx,
        "exploration_item": sample_item,
        "exploration_record_path": scratch / "record.md",
        "ancestor_ids": ["0"],
    }
    checker_entry: dict[str, object] = {
        "exploration_id": "1",
        "name": "PreflightProbe",
        "publish": True,
        "is_finish": False,
        "conclusion": "Verified +25% gain.",
        "exploration_item": sample_item.model_dump_json(exclude_none=True),
        "exploration_record_path": scratch / "record.md",
        "experiment_report_path": scratch / "experiment_report.json",
        "record_excerpt": "## Record\n",
        "workspace_diff_excerpt": "+def probe(): pass",
        "experiment_report_excerpt": "## Report\n",
        "in_node_rounds": 1,
        "node_spend": {"turns": 2, "cost_usd": "$0.25"},
    }
    checker_ctx: dict[str, object] = {
        "batch_items": [checker_entry],
        "batch_item_ids": ["1"],
        "frontier_brief_excerpt": "# Frontier Brief\n",
        "target_profile_excerpt": "# Target Profile\n",
        "stop_conditions": ["Target metric reached."],
        "tool": "submit_publication_check",
    }
    exp_base_ctx: dict[str, object] = {
        "task_file": scratch / "task.md",
        "runbook_path": workflow.runbook_path,
        "shared_cache": workflow.shared_cache,
        "artifacts_directory": scratch / "artifacts",
        "exploration_item": sample_item,
        "ancestor_ids": ["0"],
        "exploration_record_path": scratch / "record.md",
        "report_path": scratch / "experiment_report.json",
        "report_markdown_path": scratch / "experiment_report.md",
        "resource_grant": "gpu0",
        "batch_assignments": [],
        "inventory": {"gpu0": "A100-80GB", "gpu1": "A100-80GB"},
        "leased_units": ["gpu0"],
        "free_units": ["gpu1"],
        "allocations": {"1": ["gpu0"]},
        "active_experiments": [],
        "peer_active_experiments": [],
        "queued_experiments": [],
        "comparison_catalog": [],
        "node_spend": None,
        "resumed_interrupted": False,
        "interrupted_note": None,
        "tool": "submit_experiment_report",
        "track_tool": "track_experiment",
    }
    cases: tuple[tuple[str, str, dict[str, object]], ...] = (
        ("coordinator/parse_task.j2", "parse_task", {"startup_task_file": "task.md"}),
        (
            "explorer/study_framework.j2",
            "explorer_study",
            {"task_file": scratch / "task.md", "shared_cache": workflow.shared_cache},
        ),
        ("explorer/prepare_baseline.j2", "prepare_baseline", base_explorer_ctx),
        (
            "explorer/prepare_baseline.j2",
            "prepare_baseline_ref",
            {
                **base_explorer_ctx,
                "can_adopt_references": True,
                "adoption_tool": "submit_reference_adoption",
                "feedback": "Revise frontier subset.",
            },
        ),
        ("explorer/select_direction.j2", "select_direction", base_explorer_ctx),
        ("explorer/select_direction.j2", "select_direction_cont", item_explorer_ctx),
        ("explorer/exploration.j2", "exploration", item_explorer_ctx),
        ("explorer/conclude_exploration.j2", "conclude_single", item_explorer_ctx),
        (
            "explorer/conclude_exploration.j2",
            "conclude_synthesis",
            {
                **item_explorer_ctx,
                "exploration_item": sample_item.model_copy(
                    update={"parent_exploration_ids": ["2", "3"]}
                ),
            },
        ),
        ("checker/check_publication.j2", "check_publication", checker_ctx),
        (
            "checker/check_publication.j2",
            "check_publication_finish",
            {
                **checker_ctx,
                "batch_items": [
                    checker_entry,
                    {
                        **checker_entry,
                        "exploration_id": "2",
                        "name": "FinishClaim",
                        "publish": False,
                        "is_finish": True,
                    },
                ],
                "batch_item_ids": ["1", "2"],
            },
        ),
        (
            "checker/check_reference_adoption.j2",
            "check_reference",
            {"plan_summary": "- Adopt `#0`", "tool": "submit_reference_check"},
        ),
        (
            "experimenter/study_framework.j2",
            "experimenter_study",
            {
                "task_file": scratch / "task.md",
                "runbook_path": workflow.runbook_path,
                "shared_cache": workflow.shared_cache,
            },
        ),
        ("experimenter/run_experiment.j2", "run_experiment_single", exp_base_ctx),
        (
            "experimenter/run_experiment.j2",
            "run_experiment_menu",
            {
                **exp_base_ctx,
                "menu_mode": True,
                "menu_entries": [
                    {
                        "exploration_item": sample_item,
                        "ancestor_ids": ["0"],
                        "exploration_record_path": scratch / "record.md",
                        "artifacts_directory": scratch / "artifacts",
                        "report_path": scratch / "experiment_report.json",
                        "report_markdown_path": scratch / "experiment_report.md",
                        "evaluation_mode": "screen",
                        "requested_direction": True,
                        "coalescing_capacity": False,
                        "warm_free_units": [
                            {"unit": "gpu1", "warm_level": 2, "last_exploration_id": "0"}
                        ],
                        "node_spend": None,
                    }
                ],
                "wave_index": 1,
                "wave_size": 1,
                "wave_peers": [],
                "claim_tool": "claim_experiment",
                "return_tool": "return_queued_experiment",
            },
        ),
        (
            "experimenter/check_experiments.j2",
            "check_experiments",
            {
                "task_file": scratch / "task.md",
                "due_runs": [
                    {
                        "exploration_id": "1",
                        "name": "PreflightProbe",
                        "estimated_seconds": 60,
                        "units": ["gpu0"],
                        "elapsed_seconds": 30,
                        "pid": 12345,
                        "pid_running": False,
                        "note": "done",
                        "code_workspace_path": scratch / "ws",
                        "artifacts_directory": scratch / "artifacts",
                        "exploration_record_path": scratch / "record.md",
                        "report_path": scratch / "experiment_report.json",
                        "report_markdown_path": scratch / "experiment_report.md",
                    }
                ],
                "other_active_runs": [],
                "peer_active_experiments": [],
                "your_resources": ["gpu0"],
                "free_units": [],
                "allocations": {"1": ["gpu0"]},
                "queued_experiments": [],
                "comparison_catalog": [],
                "tool": "submit_experiment_report",
                "track_tool": "track_experiment",
            },
        ),
        (
            "watchdog/review.j2",
            "watchdog_review",
            {
                "revision": 1,
                "task_file": scratch / "task.md",
                "wake_reasons": (),
                "shard_focus": None,
                "pool": workflow.exploration_pool,
                "comparison_catalog": [],
                "team_configuration": {"role_quotas": {"Explorer": 2}, "experiment_resource_units": {}},
                "experiment_runtime": {"running": [], "queued": []},
                "budget_status": None,
                "usage_summary": {"total": {}, "by_role": {}, "by_model": {}},
                "members": {"explorers/explorer-1": ("ready", ())},
                "reports": [],
                "review_path": scratch / "watchdog-1.md",
                "tool": "submit_watchdog_report",
            },
        ),
    )
    issues: list[str] = []
    verified = 0
    for tpl_name, variant_label, ctx in cases:
        try:
            rendered = workflow.render_role_prompt(tpl_name, ctx)
            if not rendered.strip():
                issues.append(f"Step prompt {tpl_name} ({variant_label}) rendered empty text.")
            else:
                verified += 1
        except Exception as error:  # noqa: BLE001 -- capture candidate step template render faults.
            issues.append(f"Step prompt render failed for {tpl_name} ({variant_label}): {error}")
    return verified, issues


def exercise_validation_hooks(target: DefaultWorkflow, *, label: str) -> list[str]:
    """Smoke-call all 4 `DefaultWorkflow` validation hooks; `ValueError` is allowed as domain policy."""
    issues: list[str] = []
    sample_sub = ExplorationSubmission(
        name="PreflightProbe",
        description="Verify validation hooks execute cleanly without runtime faults.",
        parent_exploration_ids=["0"],
    )
    sample_item = ExplorationItem(
        exploration_id="1",
        **sample_sub.model_dump(),
        status="exploring",
    )
    sample_report = ExperimentReport(
        text="# Experiment Report\n\nVerified 1200 tok/s (+20%) with zero errors.",
        summary="Verified 1200 tok/s (+20%).",
        resources_released=True,
        measurements=[
            ExperimentMetricResult(
                condition="c16",
                metric="throughput",
                unit="tok/s",
                direction="higher",
                status="valid",
                value=1200.0,
                evidence="probe.json",
            )
        ],
        experiment_commands=["python run_probe.py --concurrency 16"],
        estimated_seconds=30,
    )
    hook_calls = (
        (
            "validate_direction_submission",
            lambda: target.validate_direction_submission(sample_sub, "# Probe\n"),
        ),
        (
            "validate_exploration_submission",
            lambda: target.validate_exploration_submission(
                sample_item,
                record_markdown="# Probe\n",
                experiment_spec="Run 1-GPU probe.",
                evaluation_mode="full",
            ),
        ),
        (
            "validate_experiment_report",
            lambda: target.validate_experiment_report(sample_item, sample_report),
        ),
        (
            "validate_conclusion_submission",
            lambda: target.validate_conclusion_submission(
                sample_item,
                action="start_new_round",
                analysis_summary="Verified +20% throughput gain.",
                adopted_conditions=["c16"],
                publish=True,
                conclusion_markdown="# Conclusion\n",
            ),
        ),
    )
    for hook_name, call in hook_calls:
        try:
            call()
        except ValueError:
            pass
        except Exception as error:  # noqa: BLE001 -- capture candidate validation hook runtime faults.
            issues.append(f"`{hook_name}` ({label}) raised {type(error).__name__}: {error}")
    return issues


def verify_default_hooks_and_overlay(
    target_path: Path,
    workflow_cls: type[DefaultWorkflow],
    instance: DefaultWorkflow,
    scratch: Path,
    *,
    allow_overlay: bool = True,
) -> tuple[list[str], bool]:
    """Smoke-test `DefaultWorkflow` scheduling + validation hooks and live `WorkflowOverlay` mount."""
    issues: list[str] = []
    sample_roles = {
        "Explorer": [AgentAllocation(model="gpt-5.4", effort="high", quota=2)],
        "Checker": [AgentAllocation(model="gpt-5.4", effort="high", quota=1)],
        "Experimenter": [AgentAllocation(model="gpt-5.4", effort="high", quota=1)],
        "Watchdog": [AgentAllocation(model="gpt-5.4", effort="high", quota=1)],
    }
    try:
        normalized = instance.effective_team_roles(sample_roles)
        if not isinstance(normalized, dict) or not normalized.get("Explorer"):
            issues.append(
                "`effective_team_roles` must return a dict containing non-empty `Explorer` allocations."
            )
    except Exception as error:  # noqa: BLE001 -- capture candidate hook runtime faults.
        issues.append(f"`effective_team_roles` raised {type(error).__name__}: {error}")

    for role_name in instance.agent_roles:
        for cont in (False, True):
            try:
                thresh = instance.role_conversation_reset_tokens(role_name, continuous=cont)
                if thresh is not None and (
                    not isinstance(thresh, int) or isinstance(thresh, bool) or thresh < 1
                ):
                    issues.append(
                        f"`role_conversation_reset_tokens({role_name!r})` returned invalid threshold {thresh!r}."
                    )
            except Exception as error:  # noqa: BLE001 -- capture candidate hook runtime faults.
                issues.append(f"`role_conversation_reset_tokens({role_name!r})` raised: {error}")

    try:
        interval = instance.effective_watchdog_interval_seconds(1800)
        if (
            isinstance(interval, bool)
            or not isinstance(interval, (int, float))
            or not math.isfinite(interval)
            or interval < 60.0
        ):
            issues.append(f"`effective_watchdog_interval_seconds` returned invalid {interval!r}.")
    except Exception as error:  # noqa: BLE001 -- capture candidate hook runtime faults.
        issues.append(f"`effective_watchdog_interval_seconds` raised: {error}")

    try:
        for role_name, role_cls in instance.agent_roles.items():
            wg_name = "global" if role_name == "Coordinator" else f"{role_name.lower()}s"
            wg = instance.workgroups.ensure(wg_name)
            probe_agent = role_cls(
                f"{role_name.lower()}-1",
                wg,
                AgentConfig(harness="pi", model="gpt-5.4"),
                workflow=instance,
            )
            extra = instance.extra_role_tools(probe_agent)
            if isinstance(extra, (str, bytes)) or not isinstance(extra, Sequence):
                issues.append("`extra_role_tools` must return a sequence of async tool callables.")
    except Exception as error:  # noqa: BLE001 -- capture candidate role/tool construction faults.
        issues.append(f"Role construction or `extra_role_tools` failed: {error}")

    issues.extend(exercise_validation_hooks(instance, label="standalone"))

    non_overlay_overrides: list[str] = []
    for cls in workflow_cls.__mro__:
        if cls in (DefaultWorkflow, InferenceWorkflow, BaseWorkflow, object):
            break
        for attr_name in cls.__dict__:
            if (
                attr_name.startswith("__") and attr_name.endswith("__")
            ) or attr_name == "_abc_impl":
                continue
            if attr_name not in OVERLAY_DELEGATED_ATTRS:
                non_overlay_overrides.append(f"{cls.__name__}.{attr_name}")
    roles_unchanged = set(workflow_cls.agent_roles.keys()) == set(DefaultWorkflow.agent_roles.keys())
    overlay_candidate = allow_overlay and roles_unchanged and not non_overlay_overrides

    if overlay_candidate and not issues:
        host_cls = InferenceWorkflow if issubclass(workflow_cls, InferenceWorkflow) else DefaultWorkflow
        live_host = host_cls(
            WorkflowConfig(workflow_name=host_cls.workflow_name),
            scratch / "overlay-host",
            cache_directory=scratch / "cache",
        )
        try:
            live_host.mount_workflow_overlay(target_path)
            _ = live_host.effective_team_roles(sample_roles)
            _, overlay_step_issues = smoke_render_default_step_templates(live_host, scratch)
            issues.extend(overlay_step_issues)
            issues.extend(exercise_validation_hooks(live_host, label="overlay"))
            if live_host.active_overlay is None:
                overlay_candidate = False
                issues.append(
                    "Overlay rolled back during hook/template smoke check; inspect active_workflow.json."
                )
        except Exception as error:  # noqa: BLE001 -- capture candidate overlay mount faults.
            overlay_candidate = False
            issues.append(f"Overlay mount smoke check failed: {error}")

    return issues, overlay_candidate

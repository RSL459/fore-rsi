# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Dynamic workflow directory overlay compiler, validator, and `<1ms` switch state persistence.

Owns compilation and validation of external workflow package directories mounted onto a live
`TaskDefaultWorkflow` session via `<session>/runtime/.workflow-switch` or `activate_workflow_directory`:

    candidate_dir/workflow.py
        --> load_workflow_class_from_directory() + lineage & hot-switch override check
        --> bind shared-state delegate (`delegate.__dict__ = host_workflow.__dict__`)
        --> merge prompt & knowledge-base directory chains ahead of built-in roots
        --> smoke-render core & optional sidecar system prompts
        --> parse & compile every `.j2` template + transitive `{% extends %}` / `{% include %}` graph
        --> return immutable `WorkflowOverlay` ready for atomic mount or `<1ms` fault rollback
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from jinja2 import meta as jinja_meta
from jinja2 import nodes as jinja_nodes

from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import (
    build_prompt_environment,
    render_prompt_from_dirs,
)
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.knowledge import (
    ResolvedKnowledgeBase,
    resolve_knowledge_base_specs,
)
from forersi.workflow_runtimes.knowledge_trees import validate_knowledge_tree
from forersi.workflow_runtimes.loader import load_workflow_class_from_directory
from forersi.workflow_runtimes.session_snapshots import snapshot_active_workflow_overlay
from forersi.workflow_runtimes.skills import ResolvedSkill, resolve_skill_specs
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner
from forersi.workflows.sidecar.checker import PROMPTS_DIR as SIDECAR_CHECKER_PROMPTS_DIR
from forersi.workflows.sidecar.watchdog import PROMPTS_DIR as SIDECAR_WATCHDOG_PROMPTS_DIR

if TYPE_CHECKING:
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "ACTIVE_WORKFLOW_STATE_NAME",
    "HOT_SWITCH_INCOMPATIBLE_OVERRIDES",
    "MAX_OVERLAY_FALLBACK_STACK",
    "OVERLAY_HOOK_RUNTIME_ERRORS",
    "WORKFLOW_SWITCH_REQUEST_NAME",
    "WorkflowOverlay",
    "WorkflowValidationError",
    "collect_optional_include_templates",
    "compile_workflow_overlay",
    "find_hot_switch_incompatible_overrides",
    "normalize_team_role_allocations",
    "write_active_workflow_state",
]

WORKFLOW_SWITCH_REQUEST_NAME = ".workflow-switch"
ACTIVE_WORKFLOW_STATE_NAME = "active_workflow.json"
MAX_OVERLAY_FALLBACK_STACK = 3
HOT_SWITCH_INCOMPATIBLE_OVERRIDES: tuple[str, ...] = (
    "__init__",
    "agent_roles",
    "extra_subflow_workers",
)
OVERLAY_HOOK_RUNTIME_ERRORS = (
    ArithmeticError,
    AttributeError,
    LookupError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)


class WorkflowValidationError(ValueError):
    """Intentional workflow submission rejection raised by `validate_*` hooks without rolling back overlays."""


@dataclass(frozen=True, slots=True)
class WorkflowOverlay:
    """Isolated candidate workflow directory hot-mounted onto a live `TaskDefaultWorkflow` session."""

    package_dir: Path
    workflow_cls: type[TaskDefaultWorkflow]
    delegate: TaskDefaultWorkflow
    prompts_dirs: tuple[Path, ...]
    knowledge_base_dirs: tuple[Path, ...]
    resolved_extra_knowledge_bases: tuple[ResolvedKnowledgeBase, ...] = ()
    resolved_extra_skills: tuple[ResolvedSkill, ...] = ()


def compile_workflow_overlay(
    host_workflow: TaskDefaultWorkflow,
    candidate_dir: Path,
) -> WorkflowOverlay:
    """Load, validate, and smoke-render `<candidate_dir>/workflow.py` into a `WorkflowOverlay`.

    Called by `TaskDefaultWorkflow.activate_workflow_directory` and `restore_pinned_node_overlays`.
    Returns an immutable `WorkflowOverlay` sharing `host_workflow.__dict__` without mutating live
    session state; raises `TypeError`, `ValueError`, `ImportError`, `SyntaxError`, `OSError`, or
    `TemplateError` before mount if any class contract or Jinja2 template link is invalid.
    """
    loaded_cls = load_workflow_class_from_directory(candidate_dir)
    base_cls = next(
        (
            cls
            for cls in type(host_workflow).__mro__
            if cls.__name__ == "TaskDefaultWorkflow" and hasattr(cls, "activate_workflow_directory")
        ),
        type(host_workflow),
    )
    is_default_family = issubclass(loaded_cls, base_cls) or any(
        base.__name__ == "TaskDefaultWorkflow" and hasattr(base, "activate_workflow_directory")
        for base in loaded_cls.__mro__
    )
    if not is_default_family:
        raise TypeError(
            f"Candidate workflow {candidate_dir} ({loaded_cls.__name__}) must subclass TaskDefaultWorkflow."
        )
    if incompatible := find_hot_switch_incompatible_overrides(loaded_cls):
        raise TypeError(
            f"Candidate workflow {candidate_dir} overrides {incompatible} incompatible with live hot-switch."
        )

    workflow_type = cast("type[TaskDefaultWorkflow]", loaded_cls)
    delegate = object.__new__(workflow_type)
    delegate.__dict__ = host_workflow.__dict__
    resolved_dir = candidate_dir.expanduser().resolve()
    declared_skills = getattr(workflow_type, "skills", ())
    resolved_declared_skills = (
        resolve_skill_specs(declared_skills, working_directory=resolved_dir)
        if declared_skills
        else ()
    )
    declared_kbs = getattr(workflow_type, "knowledge_bases", ())
    base_kbs = set(getattr(type(host_workflow), "knowledge_bases", ()))
    extra_declared_kbs = tuple(kb for kb in declared_kbs if kb not in base_kbs)
    resolved_declared_kbs = (
        resolve_knowledge_base_specs(declared_kbs, working_directory=resolved_dir)
        if declared_kbs
        else ()
    )
    resolved_extra_kbs = (
        resolve_knowledge_base_specs(extra_declared_kbs, working_directory=resolved_dir)
        if extra_declared_kbs
        else ()
    )
    candidate_kb_root = resolved_dir / "knowledge_base"
    if candidate_kb_root.is_dir():
        validate_knowledge_tree(candidate_kb_root)

    extra_prompts = tuple(
        Path(p).resolve()
        for p in getattr(workflow_type, "prompts_dirs", ())
        if Path(p).resolve() not in host_workflow.base_prompts_dirs
    )
    merged_prompts = tuple(dict.fromkeys((*extra_prompts, *host_workflow.base_prompts_dirs)))
    snap_sources = {
        Path(kb.source_directory).resolve()
        for kb in host_workflow.session_knowledge_bases
        if kb.source_directory
    }
    extra_declared_sources = {kb.source_directory.resolve() for kb in resolved_extra_kbs}
    candidate_kb_candidates: list[Path] = []
    if candidate_kb_root.is_dir():
        candidate_kb_candidates.append(candidate_kb_root.resolve())
    candidate_kb_candidates.extend(
        Path(p).resolve()
        for p in getattr(workflow_type, "knowledge_base_dirs", ())
        if Path(p).resolve() not in extra_declared_sources
    )
    candidate_kb_candidates.extend(
        kb.source_directory.resolve()
        for kb in resolved_declared_kbs
        if kb.source_directory.resolve() not in extra_declared_sources
    )
    extra_kb = tuple(
        dict.fromkeys(
            p
            for p in candidate_kb_candidates
            if p not in host_workflow.base_knowledge_roots and p not in snap_sources
        )
    )
    merged_kb = tuple(dict.fromkeys((*extra_kb, *host_workflow.base_knowledge_roots)))
    overlay = WorkflowOverlay(
        package_dir=resolved_dir,
        workflow_cls=workflow_type,
        delegate=delegate,
        prompts_dirs=merged_prompts,
        knowledge_base_dirs=merged_kb,
        resolved_extra_knowledge_bases=resolved_extra_kbs,
        resolved_extra_skills=resolved_declared_skills,
    )

    overlay_ctx = dict(host_workflow.extra_prompt_context())
    extra_fn = getattr(loaded_cls, "extra_prompt_context", None)
    base_extra_fn = getattr(base_cls, "extra_prompt_context", None)
    if callable(extra_fn) and extra_fn is not base_extra_fn:
        extra_map = extra_fn(delegate)
        if isinstance(extra_map, Mapping):
            overlay_ctx.update(extra_map)
    test_ctx = {
        **overlay_ctx,
        "role_name": "Coordinator",
        "workgroup_name": "checkers",
        "exploration_database": host_workflow.exploration_pool.database_path.resolve(),
        "shared_cache": host_workflow.shared_cache,
    }
    for tpl in ("common/system.j2", "explorer/system.j2", "experimenter/system.j2"):
        render_prompt_from_dirs(tpl, overlay.prompts_dirs, test_ctx)
    if (resolved_dir / "prompts" / "checker" / "system.j2").is_file():
        render_prompt_from_dirs(
            "checker/system.j2",
            (*overlay.prompts_dirs, SIDECAR_CHECKER_PROMPTS_DIR),
            test_ctx,
        )
    if (resolved_dir / "prompts" / "auditor" / "system.j2").is_file():
        render_prompt_from_dirs(
            "auditor/system.j2",
            (*overlay.prompts_dirs, SIDECAR_WATCHDOG_PROMPTS_DIR),
            test_ctx,
        )

    candidate_prompts_root = resolved_dir / "prompts"
    if candidate_prompts_root.is_dir():
        compile_env = build_prompt_environment(
            (*overlay.prompts_dirs, SIDECAR_CHECKER_PROMPTS_DIR, SIDECAR_WATCHDOG_PROMPTS_DIR)
        )
        checked_refs: set[str] = set()
        pending_refs: deque[str] = deque()
        for tpl_path in sorted(candidate_prompts_root.rglob("*.j2")):
            if not tpl_path.is_file():
                continue
            rel_name = tpl_path.relative_to(candidate_prompts_root).as_posix()
            parsed_ast = compile_env.parse(tpl_path.read_text(encoding="utf-8"))
            compile_env.get_template(rel_name)
            checked_refs.add(rel_name)
            optional_inc = collect_optional_include_templates(parsed_ast)
            for ref in jinja_meta.find_referenced_templates(parsed_ast):
                if (
                    isinstance(ref, str)
                    and ref
                    and ref not in optional_inc
                    and ref not in checked_refs
                ):
                    pending_refs.append(ref)
        while pending_refs:
            ref_name = pending_refs.popleft()
            if ref_name in checked_refs:
                continue
            checked_refs.add(ref_name)
            compile_env.get_template(ref_name)
    return overlay


def write_active_workflow_state(
    session_directory: Path,
    *,
    host_workflow_spec: str,
    status: Literal["active", "rolled_back", "rejected"],
    workflow_dir: Path,
    class_name: str = "",
    fallback_dir: Path | None = None,
    previous_dir: Path | None = None,
    error: str | None = None,
    switched_at_elapsed_seconds: float = 0.0,
    snapshot_portable: bool = True,
) -> None:
    """Atomically write `<session>/runtime/active_workflow.json` and snapshot active overlay files."""
    state_path = WorkflowRunner.runtime_directory(session_directory) / ACTIVE_WORKFLOW_STATE_NAME
    payload = {
        "status": status,
        "workflow_dir": str(workflow_dir),
        "class_name": class_name,
        "host_workflow_spec": host_workflow_spec,
        "fallback_dir": str(fallback_dir) if fallback_dir is not None else None,
        "previous_workflow_dir": str(previous_dir) if previous_dir is not None else None,
        "switched_at_elapsed_seconds": round(float(switched_at_elapsed_seconds), 3),
        "error": error,
    }
    with suppress(OSError):
        write_private_text(state_path, json.dumps(payload, indent=2) + "\n")
        if snapshot_portable:
            snapshot_active_workflow_overlay(session_directory)


def find_hot_switch_incompatible_overrides(workflow_class: type[BaseWorkflow]) -> list[str]:
    """Return structural class attributes overridden by candidate code that break `hot_switch` parity."""
    found: list[str] = []
    for cls in workflow_class.__mro__:
        if (
            cls is BaseWorkflow
            or cls is object
            or cls.__module__.startswith(("forersi.workflows.", "forersi.workflow_runtimes."))
        ):
            break
        for attr_name in HOT_SWITCH_INCOMPATIBLE_OVERRIDES:
            if attr_name in cls.__dict__ and attr_name not in found:
                found.append(attr_name)
    return found


def normalize_team_role_allocations(
    raw_roles: object,
    *,
    allowed_roles: Collection[str],
    required_role_names: Sequence[str],
    entry_role_name: str = "Coordinator",
) -> dict[str, list[AgentAllocation]]:
    """Validate and normalize a `Mapping[str, Sequence[AgentAllocation]]` from `effective_team_roles`."""
    if not isinstance(raw_roles, Mapping):
        raise TypeError(
            f"effective_team_roles must return a Mapping, got {type(raw_roles).__name__}."
        )
    normalized: dict[str, list[AgentAllocation]] = {}
    for role_name, raw_allocs in raw_roles.items():
        if not isinstance(role_name, str) or role_name == entry_role_name:
            continue
        if role_name not in allowed_roles:
            raise ValueError(f"Unknown role {role_name!r} in effective_team_roles.")
        if isinstance(raw_allocs, (str, bytes)) or not isinstance(raw_allocs, Sequence):
            raise TypeError(f"effective_team_roles[{role_name!r}] must be a Sequence.")
        normalized[role_name] = [
            item
            if isinstance(item, AgentAllocation)
            else AgentAllocation.model_validate(dict(item))
            for item in raw_allocs
        ]
    for req_role_name in required_role_names:
        allocs = normalized.get(req_role_name, ())
        if not any(a.quota == "unlimited" or a.quota > 0 for a in allocs):
            raise ValueError(
                f"effective_team_roles must retain nonzero quota for {req_role_name!r}."
            )
    return normalized


def collect_optional_include_templates(parsed_ast: jinja_nodes.Template) -> set[str]:
    """Collect static template names marked `ignore missing` across `{% include %}` AST nodes."""
    optional_names: set[str] = set()
    for node in parsed_ast.find_all(jinja_nodes.Include):
        if not getattr(node, "ignore_missing", False):
            continue
        target = node.template
        if isinstance(target, jinja_nodes.Const) and isinstance(target.value, str):
            optional_names.add(target.value)
        elif isinstance(target, (jinja_nodes.List, jinja_nodes.Tuple)):
            for item in target.items:
                if isinstance(item, jinja_nodes.Const) and isinstance(item.value, str):
                    optional_names.add(item.value)
    return optional_names

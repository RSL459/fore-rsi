# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Jinja2 template rendering and section-joining helpers for agent prompts and reports."""

import dataclasses
from collections.abc import Iterable, Mapping, Sequence
from enum import Enum
from pathlib import Path

from pydantic import BaseModel

from forersi.workflow_runtimes.loader import (
    discover_builtin_workflows,
    scan_workflow_file_name,
)

__all__ = [
    "build_prompt_environment",
    "merge_prompts",
    "prompt_json_default",
    "render_prompt",
    "render_prompt_from_dirs",
]


def prompt_json_default(value: object) -> object:
    """Serialize Pydantic models, dataclasses, `Path`s, `Enum`s, and sets safely in Jinja `tojson`."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=str)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def render_prompt(
    template_path: str | Path,
    context: Mapping[str, object] | None = None,
) -> str:
    """Render Jinja2 template `template_path` as plain text with `StrictUndefined` checking.

    Called by workflow role agents and `reporting.task_report.write_task_report`. Resolves
    `{% include %}` and `{% extends %}` relative to `template_path`'s parent directory, disables
    HTML autoescaping for Markdown/code prompts, and raises `jinja2.UndefinedError` immediately if
    any template variable is missing.
    """
    path = Path(template_path)
    return render_prompt_from_dirs(path.name, (path.parent,), context)


def build_prompt_environment(search_dirs: Sequence[str | Path]):
    """Build a `StrictUndefined` Jinja2 `Environment` mounting self-declared workflow prefixes."""
    from jinja2 import (
        ChoiceLoader,
        Environment,
        FileSystemLoader,
        PrefixLoader,
        StrictUndefined,
    )

    paths = [Path(directory).resolve() for directory in search_dirs if Path(directory).is_dir()]
    prefixed: dict[str, FileSystemLoader] = {}
    for path in paths:
        loader = FileSystemLoader(path)
        if path.parent.name:
            prefixed[path.parent.name] = loader
            prefixed[path.parent.name.replace("_", "-")] = loader
        declared = scan_workflow_file_name(path.parent / "workflow.py")
        if declared:
            prefixed[declared] = loader

    for decl in discover_builtin_workflows().values():
        builtin_prompts = decl.package_dir / "prompts"
        if builtin_prompts.is_dir():
            loader = FileSystemLoader(builtin_prompts)
            prefixed[decl.workflow_name] = loader
    principles_dir = Path(__file__).resolve().parent.parent / "workflows" / "principles"
    if principles_dir.is_dir():
        prefixed["principles"] = FileSystemLoader(principles_dir)
    environment = Environment(
        loader=ChoiceLoader([FileSystemLoader(paths), PrefixLoader(prefixed)]),
        undefined=StrictUndefined,
        autoescape=False,
        keep_trailing_newline=True,
    )
    environment.policies["json.dumps_kwargs"] = {
        "default": prompt_json_default,
        "ensure_ascii": False,
    }
    return environment


def render_prompt_from_dirs(
    template_name: str,
    search_dirs: Sequence[str | Path],
    context: Mapping[str, object] | None = None,
) -> str:
    """Render `template_name` from `search_dirs` with `<workflow_name>/...` template inheritance.

    Called by `TaskPoolWorkflow.render_role_prompt` and `render_prompt`. Searches `search_dirs` in
    priority order and mounts built-in workflows under their self-declared `<workflow_name>/...`
    prefixes (`task-default/...`, `task-inference/...`, `rsi-default/...`, `sidecar-watchdog/...`,
    `sidecar-checker/...`, `sidecar-knowledge/...`).
    """
    environment = build_prompt_environment(search_dirs)
    return environment.get_template(template_name).render(context or {})


def merge_prompts(prompts: Iterable[str]) -> str:
    """Join non-empty rendered prompt blocks with `\n\n`, trimming surrounding whitespace."""
    return "\n\n".join(prompt.strip() for prompt in prompts if prompt.strip())

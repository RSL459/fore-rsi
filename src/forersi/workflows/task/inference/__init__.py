# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `task-inference` workflow for model-, chip-, and cluster-specialized inference code."""

from pathlib import Path
from typing import TYPE_CHECKING

from forersi.workflow_runtimes.knowledge import resolve_builtin_knowledge_base_dir

PROMPTS_DIR = Path(__file__).with_name("prompts")
KNOWLEDGE_BASE_DIR = resolve_builtin_knowledge_base_dir("task-inference")

if TYPE_CHECKING:
    from .workflow import TaskInferenceWorkflow

__all__ = [
    "KNOWLEDGE_BASE_DIR",
    "PROMPTS_DIR",
    "TaskInferenceWorkflow",
]


def __getattr__(name: str) -> object:
    """Resolve `TaskInferenceWorkflow` lazily without circular imports from role or prompt helpers."""
    if name == "TaskInferenceWorkflow":
        from .workflow import TaskInferenceWorkflow

        globals()[name] = TaskInferenceWorkflow
        return TaskInferenceWorkflow
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

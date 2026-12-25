# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `task-default` general-purpose task execution workflow."""

from pathlib import Path
from typing import TYPE_CHECKING

from forersi.workflow_runtimes.knowledge import resolve_builtin_knowledge_base_dir

PROMPTS_DIR = Path(__file__).with_name("prompts")
KNOWLEDGE_BASE_DIR = resolve_builtin_knowledge_base_dir("task-default")

if TYPE_CHECKING:
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "KNOWLEDGE_BASE_DIR",
    "PROMPTS_DIR",
    "TaskDefaultWorkflow",
]


def __getattr__(name: str) -> object:
    """Resolve `TaskDefaultWorkflow` lazily to avoid circular imports."""
    if name == "TaskDefaultWorkflow":
        from .workflow import TaskDefaultWorkflow

        globals()[name] = TaskDefaultWorkflow
        return TaskDefaultWorkflow
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

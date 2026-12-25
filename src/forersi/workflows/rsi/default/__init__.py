# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `rsi-default` workflow package for supervising and improving workflows."""

from pathlib import Path
from typing import TYPE_CHECKING

from forersi.workflow_runtimes.knowledge import resolve_builtin_knowledge_base_dir

if TYPE_CHECKING:
    from .workflow import RsiDefaultWorkflow

PACKAGE_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = (PACKAGE_DIR / "prompts").resolve()
KNOWLEDGE_BASE_DIR = resolve_builtin_knowledge_base_dir("rsi-default")

__all__ = [
    "KNOWLEDGE_BASE_DIR",
    "PACKAGE_DIR",
    "PROMPTS_DIR",
    "RsiDefaultWorkflow",
]


def __getattr__(name: str) -> object:
    """Lazily resolve `RsiDefaultWorkflow` to avoid circular imports."""
    if name == "RsiDefaultWorkflow":
        from .workflow import RsiDefaultWorkflow

        return RsiDefaultWorkflow
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

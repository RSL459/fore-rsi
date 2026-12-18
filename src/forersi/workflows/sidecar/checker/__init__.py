# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `sidecar-checker` workflow for isolated blind candidate verification and audit sign-off."""

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .agents.checker.tools import (
        PublicationCandidateSpec,
        PublicationCheck,
        PublicationVerdict,
        ReferenceCheckDecision,
        TaskStopConfirmation,
    )
    from .attach import ATTACHED_SIDECAR_NAME, AttachedCheckerSidecar
    from .workflow import SidecarCheckerWorkflow

PACKAGE_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = (PACKAGE_DIR / "prompts").resolve()

__all__ = [
    "ATTACHED_SIDECAR_NAME",
    "PACKAGE_DIR",
    "PROMPTS_DIR",
    "AttachedCheckerSidecar",
    "PublicationCandidateSpec",
    "PublicationCheck",
    "PublicationVerdict",
    "ReferenceCheckDecision",
    "SidecarCheckerWorkflow",
    "TaskStopConfirmation",
]


def __getattr__(name: str) -> object:
    """Lazily resolve `SidecarCheckerWorkflow`, `AttachedCheckerSidecar`, and schema types."""
    if name == "SidecarCheckerWorkflow":
        from .workflow import SidecarCheckerWorkflow

        return SidecarCheckerWorkflow
    if name in ("ATTACHED_SIDECAR_NAME", "AttachedCheckerSidecar"):
        from . import attach

        return getattr(attach, name)
    if name in (
        "PublicationCandidateSpec",
        "PublicationCheck",
        "PublicationVerdict",
        "ReferenceCheckDecision",
        "TaskStopConfirmation",
    ):
        from .agents.checker import tools as checker_tools

        return getattr(checker_tools, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

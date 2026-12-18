# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in Layer-3 repository maintenance workflow package."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .default import ForersiMaintainWorkflow

__all__ = [
    "ForersiMaintainWorkflow",
]


def __getattr__(name: str) -> object:
    """Resolve `ForersiMaintainWorkflow` lazily."""
    if name == "ForersiMaintainWorkflow":
        from .default import ForersiMaintainWorkflow

        return ForersiMaintainWorkflow
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

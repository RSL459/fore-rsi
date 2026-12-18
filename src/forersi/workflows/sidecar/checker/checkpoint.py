# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Durable `SidecarCheckerCheckpoint` persistence for `SidecarCheckerWorkflow`."""

from __future__ import annotations

from pathlib import Path

from pydantic import model_validator

from forersi.workflow_runtimes.lead_checker_workflow import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    LeadCheckerCheckpoint,
    load_pool_checkpoint,
    pool_checkpoint_path,
    save_pool_checkpoint,
)

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "SidecarCheckerCheckpoint",
    "checker_checkpoint_path",
    "load_checker_checkpoint",
    "save_checker_checkpoint",
]


class SidecarCheckerCheckpoint(LeadCheckerCheckpoint):
    """Durable runtime checkpoint persisted at `<session>/runtime/workflow/checkpoint.json`."""

    verification_count: int = 0
    target_session: str | None = None

    @model_validator(mode="before")
    @classmethod
    def drop_legacy_verifier_field(cls, data: object) -> object:
        """Ignore retired `verifier_name` when resuming pre-unification sidecar checkpoints."""
        if isinstance(data, dict) and "verifier_name" in data:
            cleaned = dict(data)
            cleaned.pop("verifier_name", None)
            return cleaned
        return data


def checker_checkpoint_path(session_directory: Path) -> Path:
    """Return `<session>/runtime/workflow/checkpoint.json`."""
    return pool_checkpoint_path(session_directory)


def load_checker_checkpoint(session_directory: Path) -> SidecarCheckerCheckpoint:
    """Read `SidecarCheckerCheckpoint` from disk, returning an empty checkpoint if absent."""
    return load_pool_checkpoint(session_directory, SidecarCheckerCheckpoint)


def save_checker_checkpoint(
    session_directory: Path,
    checkpoint: SidecarCheckerCheckpoint,
) -> None:
    """Atomically write `SidecarCheckerCheckpoint` to `<session>/runtime/workflow/checkpoint.json`."""
    save_pool_checkpoint(session_directory, checkpoint)

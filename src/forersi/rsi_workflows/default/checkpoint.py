# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Durable `RsiCheckpoint` persistence for `DefaultRsiWorkflow` (`Coordinator`, `Supervisor`, `Checker`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from forersi.config import WorkflowConfig
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.workgroup import InboxNoticeCheckpoint

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "SUPERVISORS_WORKGROUP_NAME",
    "WORKFLOW_PROFILE_FILENAME",
    "RsiCheckpoint",
    "RsiSwitchMode",
    "load_rsi_checkpoint",
    "rsi_checkpoint_path",
    "save_rsi_checkpoint",
]

SUPERVISORS_WORKGROUP_NAME = "supervisors"
CHECKERS_WORKGROUP_NAME = "checkers"
WORKFLOW_PROFILE_FILENAME = "workflow_profile.md"
CHECKPOINT_FILENAME = "checkpoint.json"

type RsiSwitchMode = Literal[
    "hot_switch",
    "resume_reload",
    "new_session",
    "offline_only",
]


class RsiCheckpoint(BaseModel):
    """Durable runtime checkpoint persisted at `<session>/runtime/workflow/checkpoint.json`."""

    model_config = ConfigDict(extra="forbid")

    agent_name_counters: dict[str, int] = Field(default_factory=dict)
    coordinator_name: str | None = None
    supervisor_name: str | None = None
    checker_name: str | None = None
    supervisor_review_number: int = 0
    cold_start_baseline: bool = False
    active_inner_session: str | None = None
    managed_inner_sessions: list[str] = Field(default_factory=list)
    candidate_inner_sessions: dict[str, list[str]] = Field(default_factory=dict)
    observing_candidate_id: str | None = None
    next_check_after_seconds: int = 600
    wake_after_inner_events: int = 1
    pending_feedback: str | None = None
    pending_wake_reasons: list[str] = Field(default_factory=list)
    pending_agent_inboxes: dict[str, list[InboxNoticeCheckpoint]] = Field(default_factory=dict)
    retired_records: dict[str, list[str]] = Field(default_factory=dict)


def rsi_checkpoint_path(session_directory: Path) -> Path:
    """Return `<session>/runtime/workflow/checkpoint.json`."""
    return (
        session_directory.resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / CHECKPOINT_FILENAME
    )


def load_rsi_checkpoint(session_directory: Path) -> RsiCheckpoint:
    """Read `RsiCheckpoint` from disk, returning an empty checkpoint if absent."""
    path = rsi_checkpoint_path(session_directory)
    if not path.is_file():
        return RsiCheckpoint()
    raw = json.loads(path.read_text(encoding="utf-8"))
    return RsiCheckpoint.model_validate(raw)


def save_rsi_checkpoint(session_directory: Path, checkpoint: RsiCheckpoint) -> None:
    """Atomically write `RsiCheckpoint` to `<session>/runtime/workflow/checkpoint.json`."""
    path = rsi_checkpoint_path(session_directory)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(
        path,
        json.dumps(checkpoint.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
    )

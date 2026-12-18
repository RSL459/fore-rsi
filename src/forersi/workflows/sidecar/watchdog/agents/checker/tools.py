# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Structured submission schema and check for `SidecarWatchdogWorkflow`'s `CheckerAgent`."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from forersi.workflow_runtimes.session_monitor import filter_non_report_primary_paths
from forersi.workflow_runtimes.types import RequiredText

from ..auditor.staging import resolve_watchdog_path
from ..auditor.tools import validate_staged_knowledge_tree

__all__ = [
    "InterventionCheckDecision",
    "validate_intervention_check",
]


class InterventionCheckDecision(BaseModel):
    """Submit the blind verification verdict for a high-impact `Auditor` intervention."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_intervention_check"

    approved: bool = Field(
        description=(
            "True only when every staged file edit (`shared/`, `knowledge_base/`), measurement "
            "invalidation, tainted mature-node demotion, queued experiment cancellation, and "
            "quota/resource rebalance is backed by primary transcripts, raw artifacts, checkouts, "
            "and execution/queue telemetry without broken scripts or false impossibility walls."
        )
    )
    inspected_primary_paths: list[str] = Field(
        default_factory=list,
        description=(
            "Primary target transcripts, `lineage.sqlite3`, raw `artifacts/`, `shared/` harnesses, "
            "candidate checkouts, or staged `shared/`/`knowledge_base/` files inspected firsthand."
        ),
    )
    summary: RequiredText = Field(
        description=(
            "Primary evidence verified, false-positive check, and concrete fixes required when "
            "`approved=False`."
        )
    )


def validate_intervention_check(
    *,
    staged_knowledge_base_dir: Path | None = None,
    staging_root: Path | None = None,
    decision: InterventionCheckDecision,
    target_dir: Path | None = None,
    require_primary_inspection: bool = False,
) -> InterventionCheckDecision:
    """Require primary-file inspection and valid staged `knowledge_base/` structure on approval."""
    preferred_roots = tuple(
        root for root in (staged_knowledge_base_dir, staging_root) if root is not None
    )
    verified_paths: list[str] = []
    for raw_path in decision.inspected_primary_paths:
        cleaned = raw_path.strip()
        if not cleaned:
            continue
        candidate_path = resolve_watchdog_path(
            cleaned,
            target_dir=target_dir,
            preferred_roots=preferred_roots,
        )
        if candidate_path.exists():
            verified_paths.append(str(candidate_path.resolve()))

    if require_primary_inspection:
        if not verified_paths:
            raise ToolError(
                "Blind intervention verification requires reading actual primary target or staged "
                "files on disk; list existing paths in `inspected_primary_paths`."
            )
        if not filter_non_report_primary_paths(verified_paths):
            raise ToolError(
                "`inspected_primary_paths` lists only derived summary reports (`report.md`, "
                "`frontier_brief.md`, `record.md`, `experiment_report.md`, or `watchdog/` drafts). "
                "Inspect underlying `runtime/harnesses/` transcripts, `lineage.sqlite3`, raw "
                "`artifacts/`, `shared/` harnesses, candidate workspaces, or staged files directly."
            )

    if (
        decision.approved
        and staged_knowledge_base_dir is not None
        and any(staged_knowledge_base_dir.rglob("*"))
    ):
        validate_staged_knowledge_tree(staged_knowledge_base_dir)

    return decision.model_copy(
        update={
            "inspected_primary_paths": verified_paths
            or [path.strip() for path in decision.inspected_primary_paths if path and path.strip()],
        }
    )

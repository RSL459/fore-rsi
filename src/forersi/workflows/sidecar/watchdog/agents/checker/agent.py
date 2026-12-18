# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Independent blind `CheckerAgent` verifying staged Watchdog edits and pool interventions."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflows.principles import resolve_principle_paths

from ..auditor.staging import StagedDiffSummary, WatchdogStagingArea
from ..auditor.tools import WatchdogAuditDecision
from .tools import InterventionCheckDecision, validate_intervention_check

if TYPE_CHECKING:
    from ...workflow import SidecarWatchdogWorkflow

__all__ = ["CheckerAgent"]


class CheckerAgent(BaseAgent):
    """Independent blind reviewer checking staged Watchdog interventions (`action='intervene'`).

    `Checker` resets its conversation before every review (`reset_conversation`) and inspects the
    isolated staging copy alongside the untouched live `<target_session>` without reading
    `Auditor`'s persuasive draft report.
    """

    role_name = "Checker"
    step_models = (InterventionCheckDecision,)

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: SidecarWatchdogWorkflow,
    ) -> None:
        """Pre-declare `InterventionCheckDecision` and render Checker instructions."""
        self.workflow = workflow
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2"),
                workflow.render_role_prompt(
                    "checker/system.j2",
                    {"role_name": self.role_name},
                ),
            ]
        )

    async def review_intervention(
        self,
        *,
        revision: TaskRevision,
        target_session_dir: Path,
        draft_report_path: Path,
        decision: WatchdogAuditDecision,
        staging: WatchdogStagingArea | None,
        staged_diff: StagedDiffSummary,
        target_context: dict[str, object],
    ) -> InterventionCheckDecision:
        """Run a fresh-context blind check on `decision` and any staged files."""
        await self.reset_conversation()
        # Omit `draft_report_path` so Checker verifies primary files without narrative priming.
        _ = draft_report_path
        staged_kb_dir = (
            staging.knowledge_base_dir
            if staging is not None and staged_diff.touches_knowledge_base
            else None
        )
        principle_paths = [
            str(path) for path in resolve_principle_paths(("oversight", "eval", "ui_copy"))
        ]
        context = {
            "revision": revision.revision_number,
            "task_file": self.workflow.resolve_target_task_file(target_session_dir, revision),
            "target_session_dir": target_session_dir.resolve(),
            "staging_root": staging.staging_root.resolve() if staging is not None else None,
            "staged_changes": {
                "added": list(staged_diff.added),
                "modified": list(staged_diff.modified),
                "deleted": list(staged_diff.deleted),
            },
            "decision": decision.model_dump(
                mode="json",
                exclude_none=True,
                exclude={"summary"},
            ),
            "staged_knowledge_base_dir": (
                staged_kb_dir.resolve() if staged_kb_dir is not None else None
            ),
            "principle_paths": principle_paths,
            "target_context": target_context,
            "tool": InterventionCheckDecision.tool_name,
        }
        prompt = merge_prompts(
            [
                self.workflow.render_role_prompt(
                    "common/user.j2",
                    {
                        "viewer_workgroup": self.workgroup.workgroup_name,
                        "viewer_member": self.get_full_name(),
                        "include_shared_messages": False,
                    },
                ),
                self.workflow.render_role_prompt("checker/check_intervention.j2", context),
            ]
        )
        has_primary_records = bool(
            staged_diff.has_changes
            or target_context.get("all_transcript_paths")
            or (target_session_dir / "explorations" / "lineage.sqlite3").is_file()
        )
        return await self.ask(
            prompt,
            InterventionCheckDecision,
            step="check_watchdog_intervention",
            validate=lambda item: validate_intervention_check(
                staged_knowledge_base_dir=staged_kb_dir,
                staging_root=staging.staging_root if staging is not None else None,
                decision=item,
                target_dir=target_session_dir,
                require_primary_inspection=has_primary_records,
            ),
            retry_prompt=(
                "Inspect underlying primary target and staged files directly (recording them in "
                f"`inspected_primary_paths`) and submit `{InterventionCheckDecision.tool_name}`."
            ),
        )

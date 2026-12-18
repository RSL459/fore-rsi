# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Entry `CoordinatorAgent` parsing verification tasks and relaying operator steering."""

from __future__ import annotations

from typing import TYPE_CHECKING

from forersi.config import AgentConfig
from forersi.workflow_runtimes.task_pool_workflow import BaseCoordinatorAgent
from forersi.workflow_runtimes.workgroup import Workgroup

from .tools import resume_workflow, steer_checker, stop_workflow, submit_task

if TYPE_CHECKING:
    from ...workflow import SidecarCheckerWorkflow

__all__ = ["CoordinatorAgent"]


class CoordinatorAgent(BaseCoordinatorAgent):
    """User-facing entry agent publishing standalone verification tasks and relaying steering."""

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: SidecarCheckerWorkflow,
    ) -> None:
        """Bind verification Coordinator MCP tools and render its system prompt."""
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            coordinator_tools=(submit_task, steer_checker, resume_workflow, stop_workflow),
        )

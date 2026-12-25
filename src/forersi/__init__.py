# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""ForeRSI: an open-source framework for recursive self-improvement with agent teams.

Custom workflows subclass `BaseWorkflow` and `BaseAgent`, register role tools with
`register_agent_tool`, and run through the `forersi` CLI via `--workflow`.
Imports are resolved lazily so CLI startup only loads modules needed for the active command.
"""

from pkgutil import resolve_name
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from forersi.agent_runtimes.pricing import ModelPricing, PricingTier
    from forersi.agent_runtimes.tool_mcp import AgentTool, register_agent_tool
    from forersi.agent_runtimes.usage import (
        MemberUsage,
        SessionUsageSummary,
        TokenUsage,
        collect_session_usage,
    )
    from forersi.config import (
        AgentConfig,
        AgentHarness,
        ReasoningEffort,
        WorkflowConfig,
    )
    from forersi.workflow_runtimes.agent_scheduler import (
        AgentAllocation,
        AgentScheduler,
        Quota,
    )
    from forersi.workflow_runtimes.base_agent import (
        AgentState,
        BaseAgent,
    )
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow, SharedCache
    from forersi.workflow_runtimes.knowledge import (
        ResolvedKnowledgeBase,
        SnapshottedKnowledgeBase,
        resolve_knowledge_base_specs,
    )
    from forersi.workflow_runtimes.knowledge_base import (
        KnowledgeBase,
        KnowledgeEntry,
        KnowledgeKind,
        knowledge_template_path,
        validate_knowledge_markdown,
        validate_knowledge_tree,
    )
    from forersi.workflow_runtimes.lead_checker_workflow import (
        LeadCheckerCheckpoint,
        LeadCheckerPoolWorkflow,
    )
    from forersi.workflow_runtimes.loader import load_workflow_class_from_directory
    from forersi.workflow_runtimes.run_state import WorkflowState
    from forersi.workflow_runtimes.shared_docs import (
        SharedDocEntry,
        SharedDocs,
        SharedVisibilityScope,
    )
    from forersi.workflow_runtimes.step_tools import (
        ExpectedToolCalls,
        InboxMessage,
    )
    from forersi.workflow_runtimes.subworkflows import (
        SubworkflowBinding,
        SubworkflowResult,
    )
    from forersi.workflow_runtimes.task_pool_workflow import (
        BaseCoordinatorAgent,
        TaskPoolWorkflow,
    )
    from forersi.workflow_runtimes.turn1_briefing import (
        AttributionCategory,
        DeadEndAutopsy,
        HandoffSection,
        KickDirective,
        Turn1Briefing,
        VerifiedFact,
    )
    from forersi.workflow_runtimes.turn_errors import AgentKickedTurnError
    from forersi.workflow_runtimes.workgroup import Workgroup, Workgroups
    from forersi.workflows.maintain.default.workflow import ForersiMaintainWorkflow
    from forersi.workflows.rsi.default.workflow import RsiDefaultWorkflow
    from forersi.workflows.sidecar.checker.workflow import SidecarCheckerWorkflow
    from forersi.workflows.sidecar.knowledge.workflow import SidecarKnowledgeWorkflow
    from forersi.workflows.sidecar.watchdog.workflow import SidecarWatchdogWorkflow
    from forersi.workflows.task.default.overlay import WorkflowValidationError
    from forersi.workflows.task.default.workflow import TaskDefaultWorkflow
    from forersi.workflows.task.inference.workflow import TaskInferenceWorkflow

LAZY_EXPORTS = {
    "AgentAllocation": "forersi.workflow_runtimes.agent_scheduler:AgentAllocation",
    "AgentConfig": "forersi.config:AgentConfig",
    "AgentHarness": "forersi.config:AgentHarness",
    "AgentKickedTurnError": "forersi.workflow_runtimes.turn_errors:AgentKickedTurnError",
    "AgentScheduler": "forersi.workflow_runtimes.agent_scheduler:AgentScheduler",
    "AgentState": "forersi.workflow_runtimes.base_agent:AgentState",
    "AgentTool": "forersi.agent_runtimes.tool_mcp:AgentTool",
    "AttributionCategory": "forersi.workflow_runtimes.turn1_briefing:AttributionCategory",
    "BaseAgent": "forersi.workflow_runtimes.base_agent:BaseAgent",
    "BaseCoordinatorAgent": "forersi.workflow_runtimes.task_pool_workflow:BaseCoordinatorAgent",
    "BaseWorkflow": "forersi.workflow_runtimes.base_workflow:BaseWorkflow",
    "DeadEndAutopsy": "forersi.workflow_runtimes.turn1_briefing:DeadEndAutopsy",
    "ExpectedToolCalls": "forersi.workflow_runtimes.step_tools:ExpectedToolCalls",
    "HandoffSection": "forersi.workflow_runtimes.turn1_briefing:HandoffSection",
    "InboxMessage": "forersi.workflow_runtimes.step_tools:InboxMessage",
    "KickDirective": "forersi.workflow_runtimes.turn1_briefing:KickDirective",
    "KnowledgeBase": "forersi.workflow_runtimes.knowledge_base:KnowledgeBase",
    "KnowledgeEntry": "forersi.workflow_runtimes.knowledge_base:KnowledgeEntry",
    "KnowledgeKind": "forersi.workflow_runtimes.knowledge_base:KnowledgeKind",
    "LeadCheckerCheckpoint": "forersi.workflow_runtimes.lead_checker_workflow:LeadCheckerCheckpoint",
    "LeadCheckerPoolWorkflow": "forersi.workflow_runtimes.lead_checker_workflow:LeadCheckerPoolWorkflow",
    "ForersiMaintainWorkflow": "forersi.workflows.maintain.default.workflow:ForersiMaintainWorkflow",
    "MemberUsage": "forersi.agent_runtimes.usage:MemberUsage",
    "ModelPricing": "forersi.agent_runtimes.pricing:ModelPricing",
    "PricingTier": "forersi.agent_runtimes.pricing:PricingTier",
    "Quota": "forersi.workflow_runtimes.agent_scheduler:Quota",
    "ReasoningEffort": "forersi.config:ReasoningEffort",
    "ResolvedKnowledgeBase": "forersi.workflow_runtimes.knowledge:ResolvedKnowledgeBase",
    "RsiDefaultWorkflow": "forersi.workflows.rsi.default.workflow:RsiDefaultWorkflow",
    "SessionUsageSummary": "forersi.agent_runtimes.usage:SessionUsageSummary",
    "SharedCache": "forersi.workflow_runtimes.base_workflow:SharedCache",
    "SharedDocEntry": "forersi.workflow_runtimes.shared_docs:SharedDocEntry",
    "SharedDocs": "forersi.workflow_runtimes.shared_docs:SharedDocs",
    "SharedVisibilityScope": "forersi.workflow_runtimes.shared_docs:SharedVisibilityScope",
    "SidecarCheckerWorkflow": "forersi.workflows.sidecar.checker.workflow:SidecarCheckerWorkflow",
    "SidecarKnowledgeWorkflow": "forersi.workflows.sidecar.knowledge.workflow:SidecarKnowledgeWorkflow",
    "SidecarWatchdogWorkflow": "forersi.workflows.sidecar.watchdog.workflow:SidecarWatchdogWorkflow",
    "SnapshottedKnowledgeBase": "forersi.workflow_runtimes.knowledge:SnapshottedKnowledgeBase",
    "SubworkflowBinding": "forersi.workflow_runtimes.subworkflows:SubworkflowBinding",
    "SubworkflowResult": "forersi.workflow_runtimes.subworkflows:SubworkflowResult",
    "TaskDefaultWorkflow": "forersi.workflows.task.default.workflow:TaskDefaultWorkflow",
    "TaskInferenceWorkflow": "forersi.workflows.task.inference.workflow:TaskInferenceWorkflow",
    "TaskPoolWorkflow": "forersi.workflow_runtimes.task_pool_workflow:TaskPoolWorkflow",
    "TokenUsage": "forersi.agent_runtimes.usage:TokenUsage",
    "Turn1Briefing": "forersi.workflow_runtimes.turn1_briefing:Turn1Briefing",
    "VerifiedFact": "forersi.workflow_runtimes.turn1_briefing:VerifiedFact",
    "Workgroup": "forersi.workflow_runtimes.workgroup:Workgroup",
    "Workgroups": "forersi.workflow_runtimes.workgroup:Workgroups",
    "WorkflowConfig": "forersi.config:WorkflowConfig",
    "WorkflowState": "forersi.workflow_runtimes.run_state:WorkflowState",
    "WorkflowValidationError": "forersi.workflows.task.default.overlay:WorkflowValidationError",
    "collect_session_usage": "forersi.agent_runtimes.usage:collect_session_usage",
    "knowledge_template_path": "forersi.workflow_runtimes.knowledge_base:knowledge_template_path",
    "load_workflow_class_from_directory": "forersi.workflow_runtimes.loader:load_workflow_class_from_directory",
    "register_agent_tool": "forersi.agent_runtimes.tool_mcp:register_agent_tool",
    "resolve_knowledge_base_specs": "forersi.workflow_runtimes.knowledge:resolve_knowledge_base_specs",
    "validate_knowledge_markdown": "forersi.workflow_runtimes.knowledge_base:validate_knowledge_markdown",
    "validate_knowledge_tree": "forersi.workflow_runtimes.knowledge_base:validate_knowledge_tree",
}

__all__ = [
    "AgentAllocation",
    "AgentConfig",
    "AgentHarness",
    "AgentKickedTurnError",
    "AgentScheduler",
    "AgentState",
    "AgentTool",
    "AttributionCategory",
    "BaseAgent",
    "BaseCoordinatorAgent",
    "BaseWorkflow",
    "DeadEndAutopsy",
    "ExpectedToolCalls",
    "ForersiMaintainWorkflow",
    "HandoffSection",
    "InboxMessage",
    "KickDirective",
    "KnowledgeBase",
    "KnowledgeEntry",
    "KnowledgeKind",
    "LeadCheckerCheckpoint",
    "LeadCheckerPoolWorkflow",
    "MemberUsage",
    "ModelPricing",
    "PricingTier",
    "Quota",
    "ReasoningEffort",
    "ResolvedKnowledgeBase",
    "RsiDefaultWorkflow",
    "SessionUsageSummary",
    "SharedCache",
    "SharedDocEntry",
    "SharedDocs",
    "SharedVisibilityScope",
    "SidecarCheckerWorkflow",
    "SidecarKnowledgeWorkflow",
    "SidecarWatchdogWorkflow",
    "SnapshottedKnowledgeBase",
    "SubworkflowBinding",
    "SubworkflowResult",
    "TaskDefaultWorkflow",
    "TaskInferenceWorkflow",
    "TaskPoolWorkflow",
    "TokenUsage",
    "Turn1Briefing",
    "VerifiedFact",
    "WorkflowConfig",
    "WorkflowState",
    "WorkflowValidationError",
    "Workgroup",
    "Workgroups",
    "collect_session_usage",
    "knowledge_template_path",
    "load_workflow_class_from_directory",
    "register_agent_tool",
    "resolve_knowledge_base_specs",
    "validate_knowledge_markdown",
    "validate_knowledge_tree",
]


def __getattr__(name: str) -> object:
    """Resolve public framework symbols on first access."""
    target = LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = resolve_name(target)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return sorted module attributes including all lazy SDK exports."""
    return sorted([*globals(), *LAZY_EXPORTS])

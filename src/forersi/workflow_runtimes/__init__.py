# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared runtime primitives for scheduling agents, workgroups, tasks, and session artifacts."""

from pkgutil import resolve_name
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from forersi.agent_runtimes.usage import (
        MemberUsage,
        ModelPricing,
        PricingTier,
        SessionUsageSummary,
        TokenUsage,
        collect_session_usage,
    )
    from forersi.workflow_runtimes.agent_scheduler import (
        AgentAllocation,
        AgentScheduler,
        Quota,
    )
    from forersi.workflow_runtimes.base_agent import (
        AgentState,
        BaseAgent,
        ExpectedToolCalls,
        InboxMessage,
    )
    from forersi.workflow_runtimes.base_workflow import (
        BaseWorkflow,
        ReferenceSession,
        SharedCache,
    )
    from forersi.workflow_runtimes.ephemeral_subagent import delegate_subagent
    from forersi.workflow_runtimes.experiment_report import (
        ExperimentMetricResult,
        ExperimentReport,
        ExperimentReportSubmission,
        MetricTarget,
    )
    from forersi.workflow_runtimes.exploration_pool import (
        ACTIVE_EXPLORATION_STATUSES,
        ExplorationItem,
        ExplorationPool,
        ExplorationSubmission,
    )
    from forersi.workflow_runtimes.hygiene import (
        WorkflowHygieneReport,
        check_workflow_hygiene,
    )
    from forersi.workflow_runtimes.knowledge_base import (
        KnowledgeBase,
        KnowledgeEntry,
        KnowledgeKind,
        knowledge_template_path,
        validate_knowledge_markdown,
        validate_knowledge_tree,
    )
    from forersi.workflow_runtimes.knowledge_trees import (
        KnowledgeTreeDiff,
        copy_knowledge_tree,
        diff_knowledge_trees,
        initialize_empty_knowledge_tree,
        mirror_knowledge_tree,
        resolve_source_knowledge_dir,
    )
    from forersi.workflow_runtimes.lead_checker_workflow import (
        LeadCheckerCheckpoint,
        LeadCheckerPoolWorkflow,
    )
    from forersi.workflow_runtimes.run_state import WorkflowState
    from forersi.workflow_runtimes.session_monitor import (
        SessionMonitor,
        SessionSnapshot,
        build_monitored_session_context,
        capture_session_snapshot,
        evaluate_wakeup_reasons,
        resolve_monitored_session_target,
        summarize_session_agent_conversations,
    )
    from forersi.workflow_runtimes.shared_docs import (
        MESSAGES_DIR_NAME,
        SHARED_DIR_NAME,
        WORKGROUPS_SHARED_DIR_NAME,
        SharedDocEntry,
        SharedDocs,
        SharedVisibilityScope,
    )
    from forersi.workflow_runtimes.subworkflows import (
        SubworkflowBinding,
        SubworkflowResult,
    )
    from forersi.workflow_runtimes.task import (
        ReferenceBenchmark,
        Task,
        TaskBudgets,
        TaskRevision,
        TaskStop,
        TaskSubmission,
    )
    from forersi.workflow_runtimes.task_pool_workflow import (
        BaseCoordinatorAgent,
        TaskPoolWorkflow,
    )
    from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
    from forersi.workflow_runtimes.workflow_runner import WorkflowRunner
    from forersi.workflow_runtimes.workgroup import Workgroup, Workgroups
    from forersi.workflow_runtimes.workspace_provisioning import (
        provision_workspace_checkout,
        prune_git_worktrees,
        remove_provisioned_workspace,
    )

LAZY_EXPORTS = {
    "ACTIVE_EXPLORATION_STATUSES": "forersi.workflow_runtimes.exploration_pool:ACTIVE_EXPLORATION_STATUSES",
    "AgentAllocation": "forersi.workflow_runtimes.agent_scheduler:AgentAllocation",
    "AgentScheduler": "forersi.workflow_runtimes.agent_scheduler:AgentScheduler",
    "AgentState": "forersi.workflow_runtimes.base_agent:AgentState",
    "BaseAgent": "forersi.workflow_runtimes.base_agent:BaseAgent",
    "BaseCoordinatorAgent": "forersi.workflow_runtimes.task_pool_workflow:BaseCoordinatorAgent",
    "BaseWorkflow": "forersi.workflow_runtimes.base_workflow:BaseWorkflow",
    "ExpectedToolCalls": "forersi.workflow_runtimes.base_agent:ExpectedToolCalls",
    "ExperimentMetricResult": "forersi.workflow_runtimes.experiment_report:ExperimentMetricResult",
    "ExperimentReport": "forersi.workflow_runtimes.experiment_report:ExperimentReport",
    "ExperimentReportSubmission": "forersi.workflow_runtimes.experiment_report:ExperimentReportSubmission",
    "ExplorationItem": "forersi.workflow_runtimes.exploration_pool:ExplorationItem",
    "ExplorationPool": "forersi.workflow_runtimes.exploration_pool:ExplorationPool",
    "ExplorationSubmission": "forersi.workflow_runtimes.exploration_pool:ExplorationSubmission",
    "InboxMessage": "forersi.workflow_runtimes.base_agent:InboxMessage",
    "KnowledgeBase": "forersi.workflow_runtimes.knowledge_base:KnowledgeBase",
    "KnowledgeEntry": "forersi.workflow_runtimes.knowledge_base:KnowledgeEntry",
    "KnowledgeKind": "forersi.workflow_runtimes.knowledge_base:KnowledgeKind",
    "KnowledgeTreeDiff": "forersi.workflow_runtimes.knowledge_trees:KnowledgeTreeDiff",
    "LeadCheckerCheckpoint": "forersi.workflow_runtimes.lead_checker_workflow:LeadCheckerCheckpoint",
    "LeadCheckerPoolWorkflow": "forersi.workflow_runtimes.lead_checker_workflow:LeadCheckerPoolWorkflow",
    "MESSAGES_DIR_NAME": "forersi.workflow_runtimes.shared_docs:MESSAGES_DIR_NAME",
    "MemberUsage": "forersi.agent_runtimes.usage:MemberUsage",
    "MetricTarget": "forersi.workflow_runtimes.experiment_report:MetricTarget",
    "ModelPricing": "forersi.agent_runtimes.usage:ModelPricing",
    "PricingTier": "forersi.agent_runtimes.usage:PricingTier",
    "Quota": "forersi.workflow_runtimes.agent_scheduler:Quota",
    "ReferenceBenchmark": "forersi.workflow_runtimes.task:ReferenceBenchmark",
    "ReferenceSession": "forersi.workflow_runtimes.base_workflow:ReferenceSession",
    "SHARED_DIR_NAME": "forersi.workflow_runtimes.shared_docs:SHARED_DIR_NAME",
    "SessionMonitor": "forersi.workflow_runtimes.session_monitor:SessionMonitor",
    "SessionSnapshot": "forersi.workflow_runtimes.session_monitor:SessionSnapshot",
    "SessionUsageSummary": "forersi.agent_runtimes.usage:SessionUsageSummary",
    "SharedCache": "forersi.workflow_runtimes.base_workflow:SharedCache",
    "SharedDocEntry": "forersi.workflow_runtimes.shared_docs:SharedDocEntry",
    "SharedDocs": "forersi.workflow_runtimes.shared_docs:SharedDocs",
    "SharedVisibilityScope": "forersi.workflow_runtimes.shared_docs:SharedVisibilityScope",
    "SubworkflowBinding": "forersi.workflow_runtimes.subworkflows:SubworkflowBinding",
    "SubworkflowResult": "forersi.workflow_runtimes.subworkflows:SubworkflowResult",
    "Task": "forersi.workflow_runtimes.task:Task",
    "TaskBudgets": "forersi.workflow_runtimes.task:TaskBudgets",
    "TaskPoolWorkflow": "forersi.workflow_runtimes.task_pool_workflow:TaskPoolWorkflow",
    "TaskRevision": "forersi.workflow_runtimes.task:TaskRevision",
    "TaskStop": "forersi.workflow_runtimes.task:TaskStop",
    "TaskSubmission": "forersi.workflow_runtimes.task:TaskSubmission",
    "TokenUsage": "forersi.agent_runtimes.usage:TokenUsage",
    "WORKGROUPS_SHARED_DIR_NAME": "forersi.workflow_runtimes.shared_docs:WORKGROUPS_SHARED_DIR_NAME",
    "WatchdogReports": "forersi.workflow_runtimes.watchdog_reports:WatchdogReports",
    "WorkflowHygieneReport": "forersi.workflow_runtimes.hygiene:WorkflowHygieneReport",
    "WorkflowRunner": "forersi.workflow_runtimes.workflow_runner:WorkflowRunner",
    "WorkflowState": "forersi.workflow_runtimes.run_state:WorkflowState",
    "Workgroup": "forersi.workflow_runtimes.workgroup:Workgroup",
    "Workgroups": "forersi.workflow_runtimes.workgroup:Workgroups",
    "build_monitored_session_context": "forersi.workflow_runtimes.session_monitor:build_monitored_session_context",
    "capture_session_snapshot": "forersi.workflow_runtimes.session_monitor:capture_session_snapshot",
    "check_workflow_hygiene": "forersi.workflow_runtimes.hygiene:check_workflow_hygiene",
    "collect_session_usage": "forersi.agent_runtimes.usage:collect_session_usage",
    "copy_knowledge_tree": "forersi.workflow_runtimes.knowledge_trees:copy_knowledge_tree",
    "delegate_subagent": "forersi.workflow_runtimes.ephemeral_subagent:delegate_subagent",
    "diff_knowledge_trees": "forersi.workflow_runtimes.knowledge_trees:diff_knowledge_trees",
    "evaluate_wakeup_reasons": "forersi.workflow_runtimes.session_monitor:evaluate_wakeup_reasons",
    "initialize_empty_knowledge_tree": "forersi.workflow_runtimes.knowledge_trees:initialize_empty_knowledge_tree",
    "knowledge_template_path": "forersi.workflow_runtimes.knowledge_base:knowledge_template_path",
    "mirror_knowledge_tree": "forersi.workflow_runtimes.knowledge_trees:mirror_knowledge_tree",
    "provision_workspace_checkout": "forersi.workflow_runtimes.workspace_provisioning:provision_workspace_checkout",
    "prune_git_worktrees": "forersi.workflow_runtimes.workspace_provisioning:prune_git_worktrees",
    "remove_provisioned_workspace": "forersi.workflow_runtimes.workspace_provisioning:remove_provisioned_workspace",
    "resolve_monitored_session_target": "forersi.workflow_runtimes.session_monitor:resolve_monitored_session_target",
    "resolve_source_knowledge_dir": "forersi.workflow_runtimes.knowledge_trees:resolve_source_knowledge_dir",
    "summarize_session_agent_conversations": "forersi.workflow_runtimes.session_monitor:summarize_session_agent_conversations",
    "validate_knowledge_markdown": "forersi.workflow_runtimes.knowledge_base:validate_knowledge_markdown",
    "validate_knowledge_tree": "forersi.workflow_runtimes.knowledge_base:validate_knowledge_tree",
}

__all__ = [
    "ACTIVE_EXPLORATION_STATUSES",
    "MESSAGES_DIR_NAME",
    "SHARED_DIR_NAME",
    "WORKGROUPS_SHARED_DIR_NAME",
    "AgentAllocation",
    "AgentScheduler",
    "AgentState",
    "BaseAgent",
    "BaseCoordinatorAgent",
    "BaseWorkflow",
    "ExpectedToolCalls",
    "ExperimentMetricResult",
    "ExperimentReport",
    "ExperimentReportSubmission",
    "ExplorationItem",
    "ExplorationPool",
    "ExplorationSubmission",
    "InboxMessage",
    "KnowledgeBase",
    "KnowledgeEntry",
    "KnowledgeKind",
    "KnowledgeTreeDiff",
    "LeadCheckerCheckpoint",
    "LeadCheckerPoolWorkflow",
    "MemberUsage",
    "MetricTarget",
    "ModelPricing",
    "PricingTier",
    "Quota",
    "ReferenceBenchmark",
    "ReferenceSession",
    "SessionMonitor",
    "SessionSnapshot",
    "SessionUsageSummary",
    "SharedCache",
    "SharedDocEntry",
    "SharedDocs",
    "SharedVisibilityScope",
    "SubworkflowBinding",
    "SubworkflowResult",
    "Task",
    "TaskBudgets",
    "TaskPoolWorkflow",
    "TaskRevision",
    "TaskStop",
    "TaskSubmission",
    "TokenUsage",
    "WatchdogReports",
    "WorkflowHygieneReport",
    "WorkflowRunner",
    "WorkflowState",
    "Workgroup",
    "Workgroups",
    "build_monitored_session_context",
    "capture_session_snapshot",
    "check_workflow_hygiene",
    "collect_session_usage",
    "copy_knowledge_tree",
    "delegate_subagent",
    "diff_knowledge_trees",
    "evaluate_wakeup_reasons",
    "initialize_empty_knowledge_tree",
    "knowledge_template_path",
    "mirror_knowledge_tree",
    "provision_workspace_checkout",
    "prune_git_worktrees",
    "remove_provisioned_workspace",
    "resolve_monitored_session_target",
    "resolve_source_knowledge_dir",
    "summarize_session_agent_conversations",
    "validate_knowledge_markdown",
    "validate_knowledge_tree",
]


def __getattr__(name: str) -> object:
    """Resolve workflow runtime symbols on first access."""
    target = LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = resolve_name(target)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return sorted workflow runtime attributes including lazy SDK symbols."""
    return sorted([*globals(), *LAZY_EXPORTS])

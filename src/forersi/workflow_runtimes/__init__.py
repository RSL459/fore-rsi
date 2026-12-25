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
    )
    from forersi.workflow_runtimes.base_workflow import (
        BaseWorkflow,
        ReferenceSession,
        SharedCache,
    )
    from forersi.workflow_runtimes.ephemeral_subagent import delegate_subagent
    from forersi.workflow_runtimes.experiment_report import (
        ExecutionMode,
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
        validate_and_select_parent_anchors,
    )
    from forersi.workflow_runtimes.hygiene import (
        WorkflowHygieneReport,
        check_workflow_hygiene,
    )
    from forersi.workflow_runtimes.knowledge import (
        ResolvedKnowledgeBase,
        SnapshottedKnowledgeBase,
        discover_available_knowledge_bases,
        load_snapshotted_session_knowledge_bases,
        resolve_builtin_knowledge_base_dir,
        resolve_knowledge_base_specs,
        session_knowledge_bases_root,
        snapshot_session_knowledge_bases,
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
        InFlightPulseMonitor,
        MemberInFlightPulse,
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
    from forersi.workflow_runtimes.state_graph import (
        StateGraph,
        StateTransitionError,
        StepSpec,
        TransitionRecord,
    )
    from forersi.workflow_runtimes.step_tools import (
        ExpectedToolCalls,
        InboxMessage,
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
    from forersi.workflow_runtimes.telemetry_header import (
        build_global_situation_snapshot,
        build_zero_prose_telemetry_header,
    )
    from forersi.workflow_runtimes.turn1_briefing import (
        MAX_TURN1_BRIEFING_BYTES,
        AttributionCategory,
        BriefingKind,
        DeadEndAutopsy,
        HandoffSection,
        KickDirective,
        Turn1Briefing,
        VerifiedFact,
    )
    from forersi.workflow_runtimes.turn_errors import AgentKickedTurnError
    from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
    from forersi.workflow_runtimes.workflow_runner import WorkflowRunner
    from forersi.workflow_runtimes.workgroup import Workgroup, Workgroups
    from forersi.workflow_runtimes.working_register import (
        WORKING_REGISTER_FILENAME,
        WORKING_REGISTER_NOTE_FILENAME,
        append_working_register_reminder,
        build_and_persist_working_register,
        format_working_register_reminder,
        match_sensitive_principle_paths,
        working_register_path,
    )
    from forersi.workflow_runtimes.workspace_change_ledger import collect_workspace_numstat_lines
    from forersi.workflow_runtimes.workspace_provisioning import (
        provision_workspace_checkout,
        prune_git_worktrees,
        remove_provisioned_workspace,
    )

LAZY_EXPORTS = {
    "ACTIVE_EXPLORATION_STATUSES": "forersi.workflow_runtimes.exploration_pool:ACTIVE_EXPLORATION_STATUSES",
    "AgentAllocation": "forersi.workflow_runtimes.agent_scheduler:AgentAllocation",
    "AgentKickedTurnError": "forersi.workflow_runtimes.turn_errors:AgentKickedTurnError",
    "AgentScheduler": "forersi.workflow_runtimes.agent_scheduler:AgentScheduler",
    "AgentState": "forersi.workflow_runtimes.base_agent:AgentState",
    "AttributionCategory": "forersi.workflow_runtimes.turn1_briefing:AttributionCategory",
    "BaseAgent": "forersi.workflow_runtimes.base_agent:BaseAgent",
    "BaseCoordinatorAgent": "forersi.workflow_runtimes.task_pool_workflow:BaseCoordinatorAgent",
    "BaseWorkflow": "forersi.workflow_runtimes.base_workflow:BaseWorkflow",
    "BriefingKind": "forersi.workflow_runtimes.turn1_briefing:BriefingKind",
    "DeadEndAutopsy": "forersi.workflow_runtimes.turn1_briefing:DeadEndAutopsy",
    "ExecutionMode": "forersi.workflow_runtimes.experiment_report:ExecutionMode",
    "ExpectedToolCalls": "forersi.workflow_runtimes.step_tools:ExpectedToolCalls",
    "ExperimentMetricResult": "forersi.workflow_runtimes.experiment_report:ExperimentMetricResult",
    "ExperimentReport": "forersi.workflow_runtimes.experiment_report:ExperimentReport",
    "ExperimentReportSubmission": "forersi.workflow_runtimes.experiment_report:ExperimentReportSubmission",
    "ExplorationItem": "forersi.workflow_runtimes.exploration_pool:ExplorationItem",
    "ExplorationPool": "forersi.workflow_runtimes.exploration_pool:ExplorationPool",
    "ExplorationSubmission": "forersi.workflow_runtimes.exploration_pool:ExplorationSubmission",
    "HandoffSection": "forersi.workflow_runtimes.turn1_briefing:HandoffSection",
    "InFlightPulseMonitor": "forersi.workflow_runtimes.session_monitor:InFlightPulseMonitor",
    "InboxMessage": "forersi.workflow_runtimes.step_tools:InboxMessage",
    "KickDirective": "forersi.workflow_runtimes.turn1_briefing:KickDirective",
    "MAX_TURN1_BRIEFING_BYTES": "forersi.workflow_runtimes.turn1_briefing:MAX_TURN1_BRIEFING_BYTES",
    "MemberInFlightPulse": "forersi.workflow_runtimes.session_monitor:MemberInFlightPulse",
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
    "ResolvedKnowledgeBase": "forersi.workflow_runtimes.knowledge:ResolvedKnowledgeBase",
    "SHARED_DIR_NAME": "forersi.workflow_runtimes.shared_docs:SHARED_DIR_NAME",
    "SessionMonitor": "forersi.workflow_runtimes.session_monitor:SessionMonitor",
    "SessionSnapshot": "forersi.workflow_runtimes.session_monitor:SessionSnapshot",
    "SessionUsageSummary": "forersi.agent_runtimes.usage:SessionUsageSummary",
    "SharedCache": "forersi.workflow_runtimes.base_workflow:SharedCache",
    "SharedDocEntry": "forersi.workflow_runtimes.shared_docs:SharedDocEntry",
    "SharedDocs": "forersi.workflow_runtimes.shared_docs:SharedDocs",
    "SharedVisibilityScope": "forersi.workflow_runtimes.shared_docs:SharedVisibilityScope",
    "SnapshottedKnowledgeBase": "forersi.workflow_runtimes.knowledge:SnapshottedKnowledgeBase",
    "StateGraph": "forersi.workflow_runtimes.state_graph:StateGraph",
    "StateTransitionError": "forersi.workflow_runtimes.state_graph:StateTransitionError",
    "StepSpec": "forersi.workflow_runtimes.state_graph:StepSpec",
    "SubworkflowBinding": "forersi.workflow_runtimes.subworkflows:SubworkflowBinding",
    "SubworkflowResult": "forersi.workflow_runtimes.subworkflows:SubworkflowResult",
    "Task": "forersi.workflow_runtimes.task:Task",
    "TaskBudgets": "forersi.workflow_runtimes.task:TaskBudgets",
    "TaskPoolWorkflow": "forersi.workflow_runtimes.task_pool_workflow:TaskPoolWorkflow",
    "TaskRevision": "forersi.workflow_runtimes.task:TaskRevision",
    "TaskStop": "forersi.workflow_runtimes.task:TaskStop",
    "TaskSubmission": "forersi.workflow_runtimes.task:TaskSubmission",
    "TokenUsage": "forersi.agent_runtimes.usage:TokenUsage",
    "TransitionRecord": "forersi.workflow_runtimes.state_graph:TransitionRecord",
    "Turn1Briefing": "forersi.workflow_runtimes.turn1_briefing:Turn1Briefing",
    "VerifiedFact": "forersi.workflow_runtimes.turn1_briefing:VerifiedFact",
    "WORKGROUPS_SHARED_DIR_NAME": "forersi.workflow_runtimes.shared_docs:WORKGROUPS_SHARED_DIR_NAME",
    "WORKING_REGISTER_FILENAME": "forersi.workflow_runtimes.working_register:WORKING_REGISTER_FILENAME",
    "WORKING_REGISTER_NOTE_FILENAME": "forersi.workflow_runtimes.working_register:WORKING_REGISTER_NOTE_FILENAME",
    "WatchdogReports": "forersi.workflow_runtimes.watchdog_reports:WatchdogReports",
    "WorkflowHygieneReport": "forersi.workflow_runtimes.hygiene:WorkflowHygieneReport",
    "WorkflowRunner": "forersi.workflow_runtimes.workflow_runner:WorkflowRunner",
    "WorkflowState": "forersi.workflow_runtimes.run_state:WorkflowState",
    "Workgroup": "forersi.workflow_runtimes.workgroup:Workgroup",
    "Workgroups": "forersi.workflow_runtimes.workgroup:Workgroups",
    "append_working_register_reminder": "forersi.workflow_runtimes.working_register:append_working_register_reminder",
    "build_and_persist_working_register": "forersi.workflow_runtimes.working_register:build_and_persist_working_register",
    "build_global_situation_snapshot": "forersi.workflow_runtimes.telemetry_header:build_global_situation_snapshot",
    "build_monitored_session_context": "forersi.workflow_runtimes.session_monitor:build_monitored_session_context",
    "build_zero_prose_telemetry_header": "forersi.workflow_runtimes.telemetry_header:build_zero_prose_telemetry_header",
    "capture_session_snapshot": "forersi.workflow_runtimes.session_monitor:capture_session_snapshot",
    "check_workflow_hygiene": "forersi.workflow_runtimes.hygiene:check_workflow_hygiene",
    "collect_session_usage": "forersi.agent_runtimes.usage:collect_session_usage",
    "collect_workspace_numstat_lines": "forersi.workflow_runtimes.workspace_change_ledger:collect_workspace_numstat_lines",
    "copy_knowledge_tree": "forersi.workflow_runtimes.knowledge_trees:copy_knowledge_tree",
    "delegate_subagent": "forersi.workflow_runtimes.ephemeral_subagent:delegate_subagent",
    "diff_knowledge_trees": "forersi.workflow_runtimes.knowledge_trees:diff_knowledge_trees",
    "discover_available_knowledge_bases": "forersi.workflow_runtimes.knowledge:discover_available_knowledge_bases",
    "evaluate_wakeup_reasons": "forersi.workflow_runtimes.session_monitor:evaluate_wakeup_reasons",
    "format_working_register_reminder": "forersi.workflow_runtimes.working_register:format_working_register_reminder",
    "initialize_empty_knowledge_tree": "forersi.workflow_runtimes.knowledge_trees:initialize_empty_knowledge_tree",
    "knowledge_template_path": "forersi.workflow_runtimes.knowledge_base:knowledge_template_path",
    "load_snapshotted_session_knowledge_bases": "forersi.workflow_runtimes.knowledge:load_snapshotted_session_knowledge_bases",
    "match_sensitive_principle_paths": "forersi.workflow_runtimes.working_register:match_sensitive_principle_paths",
    "mirror_knowledge_tree": "forersi.workflow_runtimes.knowledge_trees:mirror_knowledge_tree",
    "provision_workspace_checkout": "forersi.workflow_runtimes.workspace_provisioning:provision_workspace_checkout",
    "prune_git_worktrees": "forersi.workflow_runtimes.workspace_provisioning:prune_git_worktrees",
    "remove_provisioned_workspace": "forersi.workflow_runtimes.workspace_provisioning:remove_provisioned_workspace",
    "resolve_builtin_knowledge_base_dir": "forersi.workflow_runtimes.knowledge:resolve_builtin_knowledge_base_dir",
    "resolve_knowledge_base_specs": "forersi.workflow_runtimes.knowledge:resolve_knowledge_base_specs",
    "resolve_monitored_session_target": "forersi.workflow_runtimes.session_monitor:resolve_monitored_session_target",
    "resolve_source_knowledge_dir": "forersi.workflow_runtimes.knowledge_trees:resolve_source_knowledge_dir",
    "session_knowledge_bases_root": "forersi.workflow_runtimes.knowledge:session_knowledge_bases_root",
    "snapshot_session_knowledge_bases": "forersi.workflow_runtimes.knowledge:snapshot_session_knowledge_bases",
    "summarize_session_agent_conversations": "forersi.workflow_runtimes.session_monitor:summarize_session_agent_conversations",
    "validate_and_select_parent_anchors": "forersi.workflow_runtimes.exploration_pool:validate_and_select_parent_anchors",
    "validate_knowledge_markdown": "forersi.workflow_runtimes.knowledge_base:validate_knowledge_markdown",
    "validate_knowledge_tree": "forersi.workflow_runtimes.knowledge_base:validate_knowledge_tree",
    "working_register_path": "forersi.workflow_runtimes.working_register:working_register_path",
}

__all__ = [
    "ACTIVE_EXPLORATION_STATUSES",
    "MAX_TURN1_BRIEFING_BYTES",
    "MESSAGES_DIR_NAME",
    "SHARED_DIR_NAME",
    "WORKGROUPS_SHARED_DIR_NAME",
    "WORKING_REGISTER_FILENAME",
    "WORKING_REGISTER_NOTE_FILENAME",
    "AgentAllocation",
    "AgentKickedTurnError",
    "AgentScheduler",
    "AgentState",
    "AttributionCategory",
    "BaseAgent",
    "BaseCoordinatorAgent",
    "BaseWorkflow",
    "BriefingKind",
    "DeadEndAutopsy",
    "ExecutionMode",
    "ExpectedToolCalls",
    "ExperimentMetricResult",
    "ExperimentReport",
    "ExperimentReportSubmission",
    "ExplorationItem",
    "ExplorationPool",
    "ExplorationSubmission",
    "HandoffSection",
    "InFlightPulseMonitor",
    "InboxMessage",
    "KickDirective",
    "KnowledgeBase",
    "KnowledgeEntry",
    "KnowledgeKind",
    "KnowledgeTreeDiff",
    "LeadCheckerCheckpoint",
    "LeadCheckerPoolWorkflow",
    "MemberInFlightPulse",
    "MemberUsage",
    "MetricTarget",
    "ModelPricing",
    "PricingTier",
    "Quota",
    "ReferenceBenchmark",
    "ReferenceSession",
    "ResolvedKnowledgeBase",
    "SessionMonitor",
    "SessionSnapshot",
    "SessionUsageSummary",
    "SharedCache",
    "SharedDocEntry",
    "SharedDocs",
    "SharedVisibilityScope",
    "SnapshottedKnowledgeBase",
    "StateGraph",
    "StateTransitionError",
    "StepSpec",
    "SubworkflowBinding",
    "SubworkflowResult",
    "Task",
    "TaskBudgets",
    "TaskPoolWorkflow",
    "TaskRevision",
    "TaskStop",
    "TaskSubmission",
    "TokenUsage",
    "TransitionRecord",
    "Turn1Briefing",
    "VerifiedFact",
    "WatchdogReports",
    "WorkflowHygieneReport",
    "WorkflowRunner",
    "WorkflowState",
    "Workgroup",
    "Workgroups",
    "append_working_register_reminder",
    "build_and_persist_working_register",
    "build_global_situation_snapshot",
    "build_monitored_session_context",
    "build_zero_prose_telemetry_header",
    "capture_session_snapshot",
    "check_workflow_hygiene",
    "collect_session_usage",
    "collect_workspace_numstat_lines",
    "copy_knowledge_tree",
    "delegate_subagent",
    "diff_knowledge_trees",
    "discover_available_knowledge_bases",
    "evaluate_wakeup_reasons",
    "format_working_register_reminder",
    "initialize_empty_knowledge_tree",
    "knowledge_template_path",
    "load_snapshotted_session_knowledge_bases",
    "match_sensitive_principle_paths",
    "mirror_knowledge_tree",
    "provision_workspace_checkout",
    "prune_git_worktrees",
    "remove_provisioned_workspace",
    "resolve_builtin_knowledge_base_dir",
    "resolve_knowledge_base_specs",
    "resolve_monitored_session_target",
    "resolve_source_knowledge_dir",
    "session_knowledge_bases_root",
    "snapshot_session_knowledge_bases",
    "summarize_session_agent_conversations",
    "validate_and_select_parent_anchors",
    "validate_knowledge_markdown",
    "validate_knowledge_tree",
    "working_register_path",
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

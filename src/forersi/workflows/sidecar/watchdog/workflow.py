# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `sidecar-watchdog` workflow for zero-idle-token Priority-0 work-logic supervision."""

from __future__ import annotations

import json
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from jinja2 import TemplateError
from loguru import logger

from forersi.config import WorkflowConfig
from forersi.utils.paths import prune_covered_directories
from forersi.utils.prompt_renderer import render_prompt_from_dirs
from forersi.workflow_runtimes import HandoffSection
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.exploration_pool import EXPLORATIONS_DIR_NAME
from forersi.workflow_runtimes.knowledge import (
    SnapshottedKnowledgeBase,
    load_snapshotted_session_knowledge_bases,
    session_knowledge_bases_root,
)
from forersi.workflow_runtimes.knowledge_base import KnowledgeBase
from forersi.workflow_runtimes.lead_checker_workflow import LeadCheckerPoolWorkflow
from forersi.workflow_runtimes.metric_comparisons import FRONTIER_BRIEF_FILENAME
from forersi.workflow_runtimes.pool_handoff import (
    extract_recent_decision_ledger_lines,
    extract_recent_operator_intent_lines,
)
from forersi.workflow_runtimes.session_monitor import (
    SessionMonitor,
    collect_target_accessible_directories,
    resolve_monitored_session_target,
)
from forersi.workflow_runtimes.shared_docs import SharedDocs
from forersi.workflow_runtimes.skills import (
    SnapshottedSkill,
    load_snapshotted_session_skills,
)
from forersi.workflow_runtimes.subworkflows import (
    read_persisted_session_references,
    resolve_enclosing_parent_session_dir,
    resolve_session_sibling_root,
)
from forersi.workflow_runtimes.task_pool_workflow import (
    decision_ledger_file_path,
    operator_intent_file_path,
)
from forersi.workflow_runtimes.task_state import resolve_exploration_cadence_policy

from . import PROMPTS_DIR
from .checkpoint import (
    AUDITORS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    SidecarWatchdogCheckpoint,
)
from .watchdog_loop import (
    AuditorAgent,
    CoordinatorAgent,
    format_active_wake_policy_summary,
    resolve_target_task_declaration_path,
    run_watchdog_loop,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from forersi.agent_runtimes.tool_mcp import AgentTool
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "AUDITORS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "SidecarWatchdogCheckpoint",
    "SidecarWatchdogWorkflow",
]


class SidecarWatchdogWorkflow(
    LeadCheckerPoolWorkflow[SidecarWatchdogCheckpoint, AuditorAgent, AuditorAgent]
):
    """Orchestrate zero-idle-token anomaly-driven Priority-0 `Watchdog` (`AuditorAgent`) supervision."""

    workflow_name = "sidecar-watchdog"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR,)
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        CoordinatorAgent.role_name: CoordinatorAgent,
        AuditorAgent.role_name: AuditorAgent,
    }
    checkpoint_cls = SidecarWatchdogCheckpoint
    coordinator_role_cls = CoordinatorAgent
    lead_role_cls = AuditorAgent
    checker_role_cls = AuditorAgent
    lead_workgroup_name = AUDITORS_WORKGROUP_NAME
    checker_workgroup_name = AUDITORS_WORKGROUP_NAME
    lead_checkpoint_field = "auditor_name"
    session_concluded_reason = "Watchdog sidecar session concluded."
    owns_exploration_pool: ClassVar[bool] = False

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.attached_parent: TaskPoolWorkflow | None = None
        self.parent_prompts_dirs: tuple[Path, ...] = ()
        self.synced_parent_revision: int = -1
        self.synced_parent_prompts: tuple[Path, ...] = ()
        self.target_monitor = SessionMonitor(resolve_session_sibling_root(self.session_directory))
        self.alerted_zero_probe_keys: set[tuple[str, str]] = set()
        self.cached_target_reset_origins: tuple[Path, frozenset[str]] | None = None
        self._cached_target_shared_docs: tuple[Path, SharedDocs] | None = None

    def after_checkpoint_restored(self) -> None:
        """Restore Coordinator state and align cold-start + hardware-settled watermarks on resume."""
        super().after_checkpoint_restored()
        if not self.checkpoint.initial_checkin_done or self.checkpoint.review_number <= 0:
            return
        target_dir = self.resolve_target_session_dir()
        snap = (
            self.target_monitor.snapshot(str(target_dir))
            if target_dir is not None and target_dir.is_dir()
            else None
        )
        inner_dir = (
            self.resolve_managed_inner_session_dir(target_dir)
            if target_dir is not None and target_dir.is_dir()
            else None
        )
        if snap is not None:
            if snap.target_profile_ready:
                self.checkpoint.seen_target_profile_ready = True
            if snap.experiment_runbook_ready:
                self.checkpoint.seen_experiment_runbook_ready = True
            if snap.baseline_settled:
                self.checkpoint.seen_baseline_settled = True
        if snap is not None and inner_dir is None:
            raw_hw = self.checkpoint.last_checkin_metrics.get("hardware_settled_nodes")
            if isinstance(raw_hw, int | float) and not isinstance(raw_hw, bool):
                self.checkpoint.seen_settled_candidate_count = min(
                    snap.hardware_settled_items,
                    max(self.checkpoint.seen_settled_candidate_count, int(raw_hw)),
                )
            elif (
                self.checkpoint.seen_settled_candidate_count == 0
                or self.checkpoint.seen_settled_candidate_count > snap.hardware_settled_items
            ):
                self.checkpoint.seen_settled_candidate_count = snap.hardware_settled_items
            return
        raw_settled = self.checkpoint.last_checkin_metrics.get("settled_nodes")
        if isinstance(raw_settled, int | float) and not isinstance(raw_settled, bool):
            self.checkpoint.seen_settled_candidate_count = max(
                self.checkpoint.seen_settled_candidate_count,
                int(raw_settled),
            )

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Drive the anomaly-triggered `AuditorAgent` Priority-0 supervision loop."""
        await run_watchdog_loop(self, workspace_id)

    # ------------------------------------------------------------------
    # Read-only directory access, handoff, and prompt context queries
    # ------------------------------------------------------------------

    def resolve_managed_inner_session_dir(self, target_dir: Path | None = None) -> Path | None:
        """Resolve an active inner session directory when supervising a Layer-2 `rsi-default` session.

        Returns `None` for Layer-1 sessions (`task-default`, `task-inference`, `forersi-maintain`)
        so Layer-1 `Watchdog` remains strictly scoped to Layer-1 artifacts.
        """
        resolved_target = target_dir or self.resolve_target_session_dir()
        if resolved_target is None or not resolved_target.is_dir():
            return None
        resolved_target = resolved_target.resolve()

        raw_candidates: list[str] = []
        parent = self.attached_parent
        if parent is not None:
            inner_hook = getattr(parent, "resolve_active_inner_directory", None)
            if callable(inner_hook):
                hook_dir = inner_hook()
                if isinstance(hook_dir, Path) and hook_dir.is_dir():
                    resolved_inner = hook_dir.resolve()
                    if resolved_inner != resolved_target:
                        return resolved_inner
            parent_ckpt = getattr(parent, "checkpoint", None)
            active_inner = getattr(parent_ckpt, "active_inner_session", None)
            if isinstance(active_inner, str) and active_inner.strip():
                raw_candidates.append(active_inner.strip())

        ckpt_file = (
            resolved_target
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
            / CHECKPOINT_FILENAME
        )
        if ckpt_file.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                payload = json.loads(ckpt_file.read_text(encoding="utf-8"))
                if isinstance(payload, Mapping):
                    active_raw = payload.get("active_inner_session")
                    if isinstance(active_raw, str) and active_raw.strip():
                        raw_candidates.append(active_raw.strip())
                    managed_raw = payload.get("managed_inner_sessions")
                    if isinstance(managed_raw, list):
                        for entry in managed_raw:
                            if isinstance(entry, str) and entry.strip():
                                raw_candidates.append(entry.strip())

        for raw_ref in raw_candidates:
            with suppress(OSError, ValueError):
                _, _, candidate_dir = resolve_monitored_session_target(
                    resolved_target.parent, raw_ref
                )
                resolved_inner = candidate_dir.resolve()
                if resolved_inner.is_dir() and resolved_inner != resolved_target:
                    return resolved_inner
        return None

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        """Grant read access to `<session>`, `<target_session>`, parent scope, and managed inner checkouts."""
        target_dir = self.resolve_target_session_dir()
        dirs: list[Path] = [*super().workflow_accessible_directories()]
        if self.attached_parent is not None:
            dirs.extend(self.attached_parent.workflow_accessible_directories())
        dirs.extend(
            collect_target_accessible_directories(
                target_dir,
                pool=self.attached_parent.exploration_pool
                if self.attached_parent is not None
                else None,
            )
        )
        inner_dir = self.resolve_managed_inner_session_dir(target_dir)
        if inner_dir is not None:
            dirs.extend(collect_target_accessible_directories(inner_dir))
        return prune_covered_directories(dirs)

    def compaction_reanchor_paths(self, agent: BaseAgent) -> tuple[Path, ...]:
        """Prioritize monitored `<target_session>` (and managed inner) ledger and frontier files."""
        base_paths = list(super().compaction_reanchor_paths(agent))
        priority: list[Path] = []
        target_dir = self.resolve_target_session_dir()
        scan_roots: list[Path] = []
        if target_dir is not None:
            scan_roots.append(target_dir)
            inner_dir = self.resolve_managed_inner_session_dir(target_dir)
            if inner_dir is not None and inner_dir != target_dir:
                scan_roots.append(inner_dir)
        for root_dir in scan_roots:
            candidates: list[Path] = [
                decision_ledger_file_path(root_dir),
                (root_dir / "shared" / "target_profile.md").resolve(),
                (root_dir / EXPLORATIONS_DIR_NAME / FRONTIER_BRIEF_FILENAME).resolve(),
            ]
            if target_dir is not None and root_dir != target_dir:
                candidates.insert(0, operator_intent_file_path(root_dir))
            for candidate in candidates:
                if candidate.is_file() and candidate not in priority:
                    priority.append(candidate)
        for extra in base_paths:
            if extra not in priority:
                priority.append(extra)
        return tuple(priority)

    def handoff_sections(self, agent: BaseAgent) -> tuple[HandoffSection, ...]:
        """Include monitored `<target_session>` task requirements and decision ledger lines."""
        sections = list(super().handoff_sections(agent))
        target_dir = self.resolve_target_session_dir()
        if target_dir is not None and target_dir != self.session_directory.resolve():
            target_lines = [
                *extract_recent_operator_intent_lines(operator_intent_file_path(target_dir)),
                *extract_recent_decision_ledger_lines(decision_ledger_file_path(target_dir))[0],
            ]
            if target_lines:
                sections.insert(
                    0, ("Monitored Target Session Directives & Decisions", tuple(target_lines))
                )
        return tuple(sections)

    def target_shared_docs(self) -> SharedDocs:
        """Return `SharedDocs` bound to the monitored target session."""
        if self.attached_parent is not None:
            return self.attached_parent.shared_docs
        target_dir = self.resolve_target_session_dir()
        if not target_dir or target_dir.resolve() == self.session_directory.resolve():
            return self.shared_docs
        resolved_target = target_dir.resolve()
        if (
            self._cached_target_shared_docs is None
            or self._cached_target_shared_docs[0] != resolved_target
        ):
            self._cached_target_shared_docs = (resolved_target, SharedDocs(resolved_target))
        return self._cached_target_shared_docs[1]

    def target_knowledge_base(self) -> KnowledgeBase:
        """Return `KnowledgeBase` bound to the monitored target session."""
        if self.attached_parent is not None:
            return self.attached_parent.knowledge_base
        target_dir = self.resolve_target_session_dir()
        return (
            KnowledgeBase(target_dir)
            if target_dir and target_dir != self.session_directory.resolve()
            else self.knowledge_base
        )

    def target_session_skills(
        self,
        target_dir: Path | None = None,
        *,
        inner_dir: Path | None = None,
    ) -> tuple[Path | None, tuple[SnapshottedSkill, ...]]:
        """Return `(skills_directory, snapshotted_skills)` mounted on the monitored target session."""
        resolved_target = (
            target_dir or self.resolve_target_session_dir() or self.session_directory
        ).resolve()
        parent = self.attached_parent
        if (
            parent is not None
            and parent.session_directory.resolve() == resolved_target
            and parent.session_skills
        ):
            return (parent.session_skills_root / "skills").resolve(), parent.session_skills
        for candidate_root in (resolved_target, inner_dir):
            if candidate_root is None or not candidate_root.is_dir():
                continue
            if loaded := load_snapshotted_session_skills(candidate_root):
                return (
                    (
                        candidate_root / WorkflowConfig.RUNTIME_DIR_NAME / "skills" / "skills"
                    ).resolve(),
                    loaded,
                )
        return None, ()

    def target_session_knowledge_bases(
        self,
        target_dir: Path | None = None,
        *,
        inner_dir: Path | None = None,
    ) -> tuple[Path | None, tuple[SnapshottedKnowledgeBase, ...]]:
        """Return `(knowledge_bases_directory, snapshotted_knowledge_bases)` mounted on the target session."""
        resolved_target = (
            target_dir or self.resolve_target_session_dir() or self.session_directory
        ).resolve()
        parent = self.attached_parent
        if (
            parent is not None
            and parent.session_directory.resolve() == resolved_target
            and parent.session_knowledge_bases
        ):
            return (
                parent.session_knowledge_bases_root.resolve(),
                parent.session_knowledge_bases,
            )
        for candidate_root in (resolved_target, inner_dir):
            if candidate_root is None or not candidate_root.is_dir():
                continue
            if loaded := load_snapshotted_session_knowledge_bases(candidate_root):
                return session_knowledge_bases_root(candidate_root).resolve(), loaded
        return None, ()

    def extra_prompt_context(self) -> dict[str, Any]:
        """Expose target-session paths, mounted skills, and inherited parent overlay prompt variables."""
        parent = self.attached_parent
        inherited: dict[str, Any] = {}
        if parent is not None:
            hook = getattr(parent, "active_prompt_context", None)
            raw = hook() if callable(hook) else parent.extra_prompt_context()
            if isinstance(raw, Mapping):
                inherited.update(raw)
        target_root = (self.resolve_target_session_dir() or self.session_directory).resolve()
        inner_dir = self.resolve_managed_inner_session_dir(target_root)
        skills_dir, target_skills = self.target_session_skills(target_root, inner_dir=inner_dir)
        kbs_dir, target_kbs = self.target_session_knowledge_bases(target_root, inner_dir=inner_dir)
        intent_path = operator_intent_file_path(target_root)
        local_intent = operator_intent_file_path(self.session_directory)
        local_intent_path = (
            local_intent
            if (self.session_directory.resolve() != target_root and local_intent.is_file())
            else None
        )
        raw_decl_path = resolve_target_task_declaration_path(target_root) or (
            target_root / WorkflowConfig.RUNTIME_DIR_NAME / "task" / "revision_1.json"
        )
        policy = resolve_exploration_cadence_policy(inner_dir or target_root)
        return {
            **inherited,
            "session_directory": self.session_directory,
            "workspaces_directory": self.workspaces_directory,
            "target_session_directory": target_root,
            "managed_inner_session_directory": inner_dir,
            "standalone_readonly_mode": self.attached_parent is None,
            "operator_intent_path": intent_path,
            "operator_intent_exists": intent_path.is_file(),
            "local_operator_intent_path": local_intent_path,
            "raw_task_declaration_path": raw_decl_path,
            "shared_directory": (target_root / "shared").resolve(),
            "shared_docs": self.target_shared_docs(),
            "knowledge_base": self.target_knowledge_base(),
            "target_profile_path": (target_root / "shared" / "target_profile.md").resolve(),
            "runbook_path": (target_root / "shared" / "experiment_runbook.md").resolve(),
            "upstream_graduation_path": (
                target_root / "shared" / "upstream_graduation.md"
            ).resolve(),
            "frontier_brief_path": (target_root / "explorations" / "frontier_brief.md").resolve(),
            "target_session_skills": target_skills,
            "target_session_skills_directory": skills_dir,
            "target_session_knowledge_bases": target_kbs,
            "target_session_knowledge_bases_directory": kbs_dir,
            "exploration_policy": policy,
            "max_inflight_syntheses": policy.max_inflight_syntheses,
            "min_non_merge_nodes_between_syntheses": policy.min_non_merge_nodes_between_syntheses,
            "impasse_restudy_streak": policy.impasse_restudy_streak,
            "active_wake_policy_summary": format_active_wake_policy_summary(
                self.checkpoint.wake_policy,
                snoozed_member_steps=self.checkpoint.snoozed_member_steps,
            ),
        }

    # ------------------------------------------------------------------
    # Target-session binding, parent sync, member provisioning, and prompt rendering
    # ------------------------------------------------------------------

    def resolve_target_session_dir(self) -> Path | None:
        """Resolve attached parent, explicit/persisted `--reference`, or enclosing parent session."""
        if self.attached_parent is not None:
            return self.attached_parent.session_directory.resolve()
        enclosing = resolve_enclosing_parent_session_dir(self.session_directory)
        sibling_root = enclosing.parent if enclosing is not None else self.session_directory.parent
        persisted_refs = read_persisted_session_references(self.session_directory)
        resolved: Path | None = None
        if self.reference_sessions:
            _, _, resolved = resolve_monitored_session_target(
                sibling_root, str(self.reference_sessions[0].directory)
            )
        elif enclosing is not None and not persisted_refs:
            resolved = enclosing
        else:
            raw = (self.checkpoint.target_session or "").strip()
            if raw:
                _, _, candidate = resolve_monitored_session_target(sibling_root, raw)
                if candidate.is_dir() or not persisted_refs:
                    resolved = candidate
            if resolved is None and persisted_refs:
                _, _, resolved = resolve_monitored_session_target(sibling_root, persisted_refs[0])
        if resolved is None:
            return None
        self.checkpoint.target_session = str(resolved)
        return resolved

    def extra_role_tools(self, agent: BaseAgent) -> Sequence[AgentTool]:
        """Forward read-only inspection tools from `attached_parent.extra_role_tools` onto `Watchdog`."""
        from .attach import resolve_attached_watchdog_extra_tools

        if self.attached_parent is not None and isinstance(agent, AuditorAgent):
            return resolve_attached_watchdog_extra_tools(self.attached_parent, agent)
        return super().extra_role_tools(agent)

    def notify_team_message_received(self, *, direct: bool, urgent: bool) -> None:
        """Wake attached `Watchdog` immediately when teammates send a direct or urgent message."""
        if not (direct or urgent):
            return
        if "team_message_received" not in self.checkpoint.pending_wake_reasons:
            self.checkpoint.pending_wake_reasons.append("team_message_received")
        self.notify_operator_interrupt()

    async def sync_from_attached_parent(self) -> None:
        """Synchronize `TaskRevision`, `Watchdog` allocations, exhaustion, extra tools, and overlay prompts."""
        from .attach import build_watchdog_sidecar_submission

        parent = self.attached_parent
        if parent is None or parent.shutting_down or self.shutting_down:
            return
        parent_revision = parent.task.current_task
        if parent_revision is None:
            return
        active_prompts_hook = getattr(parent, "active_prompts_dirs", None)
        if callable(active_prompts_hook):
            prompts_dirs = tuple(Path(p).resolve() for p in active_prompts_hook())
        else:
            prompts_dirs = tuple(Path(p).resolve() for p in parent.prompts_dirs)
        prompts_changed = prompts_dirs != self.synced_parent_prompts
        if prompts_changed:
            self.parent_prompts_dirs = prompts_dirs
            self.synced_parent_prompts = prompts_dirs
        for member in (
            *tuple(self.agent_scheduler.active_agents),
            *tuple(self.agent_scheduler.dormant_agents),
        ):
            if isinstance(member, AuditorAgent) and member.state != AgentState.RUNNING:
                member.sync_extra_role_tools(self.extra_role_tools(member))
                if prompts_changed:
                    member.refresh_system_prompt()

        if parent_revision.revision_number != self.synced_parent_revision:
            had_synced_revision = self.synced_parent_revision >= 0
            new_submission = build_watchdog_sidecar_submission(parent, parent_revision)
            if new_submission is None:
                self.request_operator_stop("Watchdog disabled on parent session")
                return
            self.cached_standby_targets = parent.cached_standby_targets
            effective_roles = await self.with_standby_harness_allocations(
                self.effective_team_roles(new_submission.agent_team.roles),
                constraints=parent_revision.task_submission.constraints,
            )
            async with self.agent_scheduler.role_quota_update(
                effective_roles,
                auto_compact_tokens=new_submission.agent_team.effective_auto_compact_tokens,
                elastic_slots=new_submission.agent_team.elastic_slots,
            ):
                self.task.publish_task(new_submission)
            self.synced_parent_revision = parent_revision.revision_number
            if (
                had_synced_revision
                and "task_revision_updated" not in self.checkpoint.pending_wake_reasons
            ):
                self.checkpoint.pending_wake_reasons.append("task_revision_updated")

        await self.agent_scheduler.sync_exhaustion_from(parent.agent_scheduler)
        if (group := self.workgroups.workgroups_by_name.get(self.lead_workgroup_name)) is not None:
            for member in list(group.agents.values()):
                await member.retire_if_over_quota()

    def render_role_prompt(
        self,
        template: str,
        context: Mapping[str, Any] | None = None,
        *,
        exploration_id: str | None = None,
    ) -> str:
        """Render `template`, propagating parent/overlay `auditor/` prompts with `<1ms` fault rollback."""
        if (self.attached_parent is not None or self.parent_prompts_dirs) and template.startswith(
            "auditor/"
        ):
            merged: dict[str, Any] = {
                "session_directory": self.session_directory,
                "workspaces_directory": self.workspaces_directory,
                "shared_directory": self.shared_directory,
                "shared_docs": self.target_shared_docs(),
                "shared_cache": self.shared_cache,
                "knowledge_base": self.target_knowledge_base(),
                "overview_report_path": self.overview_report_path,
                "frontier_brief_path": self.frontier_brief_path,
                "reference_sessions": self.reference_sessions,
                **self.extra_prompt_context(),
            }
            if context:
                merged.update(context)
            parent = self.attached_parent
            target_overlay = None
            effective_parent_dirs = self.parent_prompts_dirs
            if parent is not None:
                overlay_hook = getattr(parent, "overlay_for_node", None)
                if callable(overlay_hook):
                    target_overlay = overlay_hook(None)
                    if target_overlay is not None and getattr(target_overlay, "prompts_dirs", None):
                        effective_parent_dirs = tuple(
                            Path(p).resolve() for p in target_overlay.prompts_dirs
                        )
                    else:
                        effective_parent_dirs = tuple(
                            Path(p).resolve() for p in parent.prompts_dirs
                        )
            search_dirs = tuple(dict.fromkeys((*effective_parent_dirs, *self.prompts_dirs)))
            try:
                return render_prompt_from_dirs(template, search_dirs, merged)
            except (TemplateError, TypeError, ValueError) as error:
                if parent is not None and target_overlay is not None:
                    rollback_hook = getattr(parent, "rollback_overlay", None)
                    if callable(rollback_hook):
                        rollback_hook(
                            target_overlay,
                            f"sidecar_watchdog.render_role_prompt({template})",
                            error,
                        )
                logger.warning(
                    "Falling back to built-in sidecar-watchdog template {}: {}", template, error
                )
                return render_prompt_from_dirs(template, self.prompts_dirs, merged)
        return super().render_role_prompt(template, context, exploration_id=exploration_id)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workgroup containers that manage collaborating agent sessions within a workflow."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AsyncExitStack
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent, InboxMessage

if TYPE_CHECKING:
    from pathlib import Path

    from forersi.workflow_runtimes.base_workflow import BaseWorkflow

__all__ = [
    "InboxNoticeCheckpoint",
    "Workgroup",
    "Workgroups",
]


class InboxNoticeCheckpoint(BaseModel):
    """Unread workflow, Watchdog, or Supervisor notice persisted for an agent's next turn on resume."""

    model_config = ConfigDict(extra="forbid")

    sender: str = "workflow"
    message: str


class Workgroup:
    """Own the collaborating agent instances belonging to one logical workgroup."""

    def __init__(
        self,
        workgroup_name: str,
        *,
        saved_agent_names: Mapping[str, str] | None = None,
        saved_member_names: Sequence[str] = (),
    ) -> None:
        """Bind `workgroup_name` and optional saved resume member names."""
        self.workgroup_name = workgroup_name
        self.saved_agent_names: dict[str, str] = dict(saved_agent_names or {})
        self.saved_member_names: list[str] = list(dict.fromkeys(saved_member_names))
        self.agents: dict[str, BaseAgent] = {}
        self.retired_records: dict[str, tuple[Path, ...]] = {}
        self.saved_inboxes: dict[str, list[InboxMessage]] = {}

    def member[AgentT: BaseAgent](self, role: type[AgentT]) -> AgentT:
        """Return the active member of `role` in a workgroup with one instance per role."""
        (member,) = (agent for agent in self.agents.values() if isinstance(agent, role))
        return member

    def members_of_role[AgentT: BaseAgent](self, role: type[AgentT]) -> list[AgentT]:
        """Return active and dormant members of `role` currently registered in this workgroup."""
        return [agent for agent in self.agents.values() if isinstance(agent, role)]

    def pop_saved_member_name(self, role_prefix: str) -> str | None:
        """Pop the earliest unused saved member name matching `role_prefix` (`<role>` or `<role>-N`)."""
        for idx, candidate in enumerate(self.saved_member_names):
            if candidate in self.agents:
                continue
            if candidate == role_prefix or (
                candidate.startswith(f"{role_prefix}-")
                and candidate.removeprefix(f"{role_prefix}-").isdecimal()
            ):
                return self.saved_member_names.pop(idx)
        return None

    def pop_saved_inbox(
        self,
        agent_name: str,
        *,
        role_prefix: str | None = None,
    ) -> list[InboxMessage]:
        """Pop unread inbox notices for `agent_name`, falling back to retired same-role failover buffers."""
        if saved := self.saved_inboxes.pop(agent_name, None):
            return list(saved)
        if not role_prefix or not self.saved_inboxes:
            return []
        if not (agent_name == role_prefix or agent_name.startswith(f"{role_prefix}-")):
            return []
        reserved_names = {
            *self.agents.keys(),
            *self.saved_member_names,
            *self.saved_agent_names.values(),
        }
        for candidate_name in tuple(self.saved_inboxes):
            if candidate_name in reserved_names:
                continue
            if candidate_name == role_prefix or (
                candidate_name.startswith(f"{role_prefix}-")
                and candidate_name.removeprefix(f"{role_prefix}-").isdecimal()
            ):
                orphaned = self.saved_inboxes.pop(candidate_name, None)
                if orphaned:
                    return list(orphaned)
        return []

    def stash_saved_inbox(
        self,
        agent_name: str,
        messages: Sequence[InboxMessage],
        *,
        prepend: bool = False,
    ) -> None:
        """Preserve unread inbox notices for `agent_name` across member replacement or resume."""
        cleaned: list[InboxMessage] = [
            {"sender": str(entry["sender"]), "message": str(entry["message"])}
            for entry in messages
            if entry.get("message")
        ]
        if not cleaned:
            return
        existing = self.saved_inboxes.setdefault(agent_name, [])
        if prepend:
            existing[:0] = cleaned
        else:
            existing.extend(cleaned)

    async def start_members(
        self,
        workflow: BaseWorkflow,
        agents: Sequence[type[BaseAgent]],
        *,
        workspace_id: str,
    ) -> None:
        """Launch `agents` concurrently via `AgentScheduler`, rolling back this batch on failure.

        Startup flow:
            spawn create_agent task per role --> all ready: keep members in self.agents
                                             +-> error/cancel: discard_member on started batch --> raise
        """
        starts: list[asyncio.Task[BaseAgent]] = []
        try:
            async with asyncio.TaskGroup() as startup:
                for role in agents:
                    task = startup.create_task(
                        workflow.agent_scheduler.create_agent(
                            agent_class=role,
                            workgroup=self,
                            workflow=workflow,
                            workspace_id=workspace_id,
                            is_entry_agent=False,
                        )
                    )
                    starts.append(task)
            for task in starts:
                task.result()
        except BaseException:
            async with AsyncExitStack() as cleanup:
                for task in starts:
                    if not task.cancelled() and task.exception() is None:
                        cleanup.push_async_callback(self.discard_member, task.result())
            raise

    def has_active_members(self, roles: Sequence[type[BaseAgent]] = ()) -> bool:
        """Return whether every required role (or existing member) is live and non-dormant."""
        if roles:
            return all(
                any(
                    isinstance(agent, role)
                    and agent.state not in (AgentState.RETIRED, AgentState.FAILED)
                    for agent in self.agents.values()
                )
                for role in roles
            )
        return bool(self.agents) and all(
            agent.state not in (AgentState.RETIRED, AgentState.FAILED)
            for agent in self.agents.values()
        )

    async def park_members(self) -> None:
        """Park all live members into `RETIRED` dormancy without closing their terminal panes."""
        live = [
            agent
            for agent in self.agents.values()
            if agent.state not in (AgentState.RETIRED, AgentState.FAILED)
        ]
        if not live:
            return
        await asyncio.gather(*(agent.park_in_place() for agent in live))

    async def reactivate_members(self, workflow: BaseWorkflow) -> bool:
        """Reactivate dormant `RETIRED` members in place, discarding only failed or quota-ineligible ones."""
        await self.discard_failed_members()
        for agent in tuple(self.agents.values()):
            if (
                agent.state == AgentState.RETIRED
                and not await workflow.agent_scheduler.reactivate_agent(agent)
            ):
                await self.discard_member(agent)
        return self.has_active_members()

    async def close_members(self) -> None:
        """Close all active members concurrently and retain their transcript paths."""
        members = tuple(self.agents.values())
        if not members:
            return
        results = await asyncio.gather(
            *(self.discard_member(agent) for agent in members),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def discard_member(self, agent: BaseAgent) -> None:
        """Close `agent`, archive its conversation transcript paths, and remove it from `self.agents`."""
        prior_files = agent.agent_runtime.conversation_files()
        try:
            await agent.close()
        finally:
            if unread := agent.take_inbox():
                self.stash_saved_inbox(agent.agent_name, unread, prepend=True)
            key = agent.get_full_name()
            current_files = agent.agent_runtime.conversation_files() or prior_files
            self.retired_records[key] = tuple(
                dict.fromkeys((*self.retired_records.get(key, ()), *current_files))
            )
            self.agents.pop(agent.agent_name, None)

    async def discard_failed_members(self) -> list[BaseAgent]:
        """Close and remove any `FAILED` members, clearing their `saved_agent_names` for fresh replacement."""
        failed = [agent for agent in self.agents.values() if agent.state == AgentState.FAILED]
        if not failed:
            return []
        for agent in failed:
            if self.saved_agent_names.get(agent.role_name) == agent.agent_name:
                self.saved_agent_names.pop(agent.role_name, None)
            if agent.agent_name in self.saved_member_names:
                self.saved_member_names.remove(agent.agent_name)
        results = await asyncio.gather(
            *(self.discard_member(agent) for agent in failed),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return failed


class Workgroups(Mapping[str, Workgroup]):
    """Registry of named workgroups owned by a `BaseWorkflow` instance."""

    def __init__(self, workflow: BaseWorkflow) -> None:
        """Create the workflow's `global` workgroup before any agents launch."""
        self.workflow = workflow
        self.workgroup_sequence = 0
        self.global_workgroup = Workgroup(workflow.config.GLOBAL_WORKGROUP_NAME)
        self.workgroups_by_name = {self.global_workgroup.workgroup_name: self.global_workgroup}

    def __getitem__(self, workgroup_name: str) -> Workgroup:
        """Return the registered `Workgroup` named `workgroup_name`."""
        return self.workgroups_by_name[workgroup_name]

    def __iter__(self) -> Iterator[str]:
        """Iterate over registered workgroup names in creation order."""
        return iter(self.workgroups_by_name)

    def __len__(self) -> int:
        """Return the number of registered workgroups."""
        return len(self.workgroups_by_name)

    def ensure(
        self,
        workgroup_name: str,
        *,
        saved_agent_names: Mapping[str, str] | None = None,
        saved_member_names: Sequence[str] = (),
    ) -> Workgroup:
        """Return existing `workgroup_name` or register a named role pool / workgroup container."""
        existing = self.workgroups_by_name.get(workgroup_name)
        if existing is not None:
            if saved_agent_names:
                for role_key, name in saved_agent_names.items():
                    existing.saved_agent_names.setdefault(role_key, name)
            for member_name in saved_member_names:
                if (
                    member_name not in existing.saved_member_names
                    and member_name not in existing.agents
                ):
                    existing.saved_member_names.append(member_name)
            return existing
        created = Workgroup(
            workgroup_name,
            saved_agent_names=saved_agent_names,
            saved_member_names=saved_member_names,
        )
        self.workgroups_by_name[workgroup_name] = created
        return created

    async def create(
        self,
        *,
        workspace_id: str,
        workgroup_name: str | None = None,
        agents: Sequence[type[BaseAgent]] = (),
        saved_agent_names: Mapping[str, str] | None = None,
    ) -> Workgroup:
        """Register a new `Workgroup` (`workgroup-N` by default) and start any requested `agents`."""
        if workgroup_name is None:
            while True:
                self.workgroup_sequence += 1
                workgroup_name = f"workgroup-{self.workgroup_sequence}"
                if workgroup_name not in self.workgroups_by_name:
                    break
        elif workgroup_name in self.workgroups_by_name:
            raise ValueError(f"Workgroup {workgroup_name!r} already exists in this workflow.")

        workgroup = Workgroup(
            workgroup_name,
            saved_agent_names=saved_agent_names,
        )
        self.workgroups_by_name[workgroup_name] = workgroup
        if agents:
            try:
                await workgroup.start_members(self.workflow, agents, workspace_id=workspace_id)
            except BaseException:
                # Keep the group registered if any member failed to close so workflow teardown retries it.
                if not workgroup.agents:
                    del self.workgroups_by_name[workgroup_name]
                raise
        return workgroup

    def snapshot_pending_inboxes(self) -> dict[str, list[InboxNoticeCheckpoint]]:
        """Snapshot unread notices across saved workgroup buffers and live agents for checkpointing."""
        snapshots: dict[str, list[InboxNoticeCheckpoint]] = {}
        for group in self.values():
            for agent_name, saved_entries in group.saved_inboxes.items():
                items = [
                    InboxNoticeCheckpoint(sender=str(e["sender"]), message=str(e["message"]))
                    for e in saved_entries
                    if e.get("message")
                ]
                if items:
                    snapshots[f"{group.workgroup_name}/{agent_name}"] = items
            for agent_name, agent in group.agents.items():
                if not (pending := agent.pending_inbox()):
                    continue
                items = [
                    InboxNoticeCheckpoint(sender=str(e["sender"]), message=str(e["message"]))
                    for e in pending
                    if e.get("message")
                ]
                if items:
                    key = f"{group.workgroup_name}/{agent_name}"
                    snapshots.setdefault(key, []).extend(items)
        return snapshots

    def restore_pending_inboxes(
        self,
        pending_inboxes: Mapping[str, Sequence[InboxNoticeCheckpoint]],
    ) -> None:
        """Restore checkpointed unread agent notices into their owning `Workgroup.saved_inboxes`."""
        for full_name, notices in pending_inboxes.items():
            group_name, sep, member_name = full_name.partition("/")
            if not sep or not group_name or not member_name or not notices:
                continue
            group = self.ensure(group_name)
            group.stash_saved_inbox(
                member_name,
                [{"sender": notice.sender, "message": notice.message} for notice in notices],
            )

    def clear_pending_inboxes(self) -> None:
        """Clear saved and live unread agent inbox buffers when a workflow concludes."""
        for group in self.values():
            group.saved_inboxes.clear()
            for agent in group.agents.values():
                agent.clear_pending_inbox()

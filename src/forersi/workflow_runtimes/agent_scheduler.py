# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Role, backend harness, model, and reasoning-effort slot scheduler for workflow agents."""

import asyncio
from collections import Counter, deque
from collections.abc import AsyncGenerator, Callable, Collection, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, Field, NonNegativeInt

from forersi.agent_runtimes import canonical_harness_name, find_saved_member_harnesses
from forersi.config import AgentConfig, AgentHarness, CanonicalHarness, ReasoningEffort
from forersi.workflow_runtimes.base_agent import (
    TURN_RUNTIME_EXCEPTIONS,
    AgentQuotaExhaustedError,
    AgentState,
    AgentTurnError,
    BaseAgent,
    classify_turn_error,
)
from forersi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.workgroup import Workgroup

__all__ = [
    "AgentAllocation",
    "AgentCreationRequest",
    "AgentScheduler",
    "ModelSettings",
    "Quota",
    "Slot",
    "infer_model_family",
]


type Quota = int | Literal["unlimited"]
type ModelSettings = tuple[CanonicalHarness, str | None, ReasoningEffort | None]
type Slot = tuple[type[BaseAgent], ModelSettings]


class AgentAllocation(BaseModel):
    """Declared backend harness, model, reasoning effort, subagent cap, and concurrency quota for one role."""

    harness: AgentHarness | None = Field(
        default=None,
        description=(
            "Optional native agent CLI backend ('pi', 'codex', 'claude', or 'agy'). "
            "Omit or use null when no role-specific backend was requested so the role inherits "
            "the session's default --harness."
        ),
    )
    model: RequiredText
    effort: ReasoningEffort
    quota: NonNegativeInt | Literal["unlimited"]
    max_subagents: NonNegativeInt | None = Field(
        default=None,
        description=(
            "Optional maximum number of concurrent subagents each member of this allocation may run "
            "(defaults to 5 when omitted or null; 0 disables subagents)."
        ),
    )
    elastic_slots: Annotated[bool, Field(strict=True)] | None = Field(
        default=None,
        description=(
            "Optional per-role override enabling (`true`) or disabling (`false`) elastic `2 * quota` "
            "slot expansion while members of this role passively await downstream work."
        ),
    )


@dataclass(eq=False)
class AgentCreationRequest:
    """Pending request to launch an agent of `role`, optionally pinned or affine to saved harnesses."""

    role: type[BaseAgent]
    settings: ModelSettings | None
    preferred_harnesses: tuple[CanonicalHarness, ...] = ()
    preferred_exclude_family: str | None = None
    allow_over_quota: bool = False


class AgentScheduler:
    """Admit agent startups against configured role, harness, model, and effort quotas.

    Workflows query `max_concurrent_workgroups` to plan concurrency, update quotas
    atomically via `role_quota_update`, and launch agents through `create_agent`.

    Slot lifecycle:
        create_agent() --> enqueue AgentCreationRequest --> wait under scheduler_condition
                       --> reserve (role, (harness, model, effort)) slot --> release condition lock
                       --> start AgentRuntime
                           +-- startup succeeds --> slot held until close
                           +-- startup fails    --> mark FAILED & release slot immediately
    """

    def __init__(
        self,
        role_classes: Mapping[str, type[BaseAgent]] | None = None,
        *,
        default_harness: str = AgentConfig.harness,
        companion_role_names: Collection[str] = (),
        default_elastic_slots: bool = False,
    ) -> None:
        """Initialize each registered role with a default quota of 1 native-model slot."""
        self.role_classes = dict(role_classes or {})
        self.companion_role_names: frozenset[str] = frozenset(companion_role_names)
        self.companion_allocations: dict[str, tuple[AgentAllocation, ...]] = {
            name: () for name in self.companion_role_names
        }
        self.default_harness: CanonicalHarness = canonical_harness_name(default_harness)
        self.entry_roles: set[type[BaseAgent]] = set()
        self.agent_name_counters: Counter[str] = Counter()
        self.quotas: dict[type[BaseAgent], dict[ModelSettings, Quota]] = {
            role: {(self.default_harness, None, None): 1} for role in self.role_classes.values()
        }
        self.subagent_limits: dict[Slot, int | None] = {}
        self.default_elastic_slots: bool = default_elastic_slots
        self.team_elastic_slots: bool | None = None
        self.role_elastic_slots: dict[type[BaseAgent], bool] = {}
        self.context_window_tokens: int = AgentConfig.CONTEXT_WINDOW_TOKENS
        self.auto_compact_percent: int = AgentConfig.AUTO_COMPACT_PERCENT
        self.exhausted_models: set[tuple[CanonicalHarness, str | None]] = set()
        self.exhausted_reasons: dict[tuple[CanonicalHarness, str | None], str] = {}
        self.exhausted_harnesses: dict[CanonicalHarness, str] = {}
        self.quota_changed = asyncio.Event()
        self.on_capacity_change: Callable[[], None] | None = None
        self.waiting_requests: deque[AgentCreationRequest] = deque()
        self.active_agents: dict[BaseAgent, Slot] = {}
        self.dormant_agents: dict[BaseAgent, Slot] = {}
        self.scheduler_condition = asyncio.Condition()

    async def create_agent[AgentT: BaseAgent](
        self,
        *,
        agent_class: type[AgentT],
        workgroup: "Workgroup",
        agent_config: AgentConfig | None = None,
        workflow: "BaseWorkflow",
        workspace_id: str,
        is_entry_agent: bool,
        focus_pane: bool | None = None,
        dormant: bool = False,
        initial_state: AgentState | None = None,
        saved_agent_name: str | None = None,
        preferred_exclude_family: str | None = None,
        allow_over_quota: bool = False,
    ) -> AgentT:
        """Reserve an eligible role slot, construct the agent, and start its native runtime.

        Called by `BaseWorkflow.start_entry_agent`, `Workgroup.start_members`, and shared role
        pools (`ExperimentSubflow`). Reuses explicit `saved_agent_name` (or single-role
        `workgroup.saved_agent_names`) and prefers slots matching that member's saved harness.

        Slot reservation and startup flow:
            [Stage 1: under `scheduler_condition`]
                wait for eligible `(harness, model, effort)` quota slot --> bind `agent_name`
                --> construct `agent_class` --> register in `workgroup.agents` & `active_agents`
            [Stage 2: outside lock]
                `agent_runtime.start(...)`
                +-- [startup error] --> mark `FAILED`, release slot reservation, classify turn error
        """
        requested_settings: ModelSettings | None = (
            (
                canonical_harness_name(agent_config.harness),
                agent_config.model,
                agent_config.effort,
            )
            if agent_config is not None
            else None
        )
        resolved_saved_name = (
            saved_agent_name
            if saved_agent_name is not None
            else workgroup.saved_agent_names.get(agent_class.role_name)
        )
        preferred_harnesses = (
            find_saved_member_harnesses(
                workflow.session_directory, workgroup.workgroup_name, resolved_saved_name
            )
            if resolved_saved_name is not None and requested_settings is None
            else ()
        )
        request = AgentCreationRequest(
            agent_class,
            requested_settings,
            preferred_harnesses=preferred_harnesses,
            preferred_exclude_family=preferred_exclude_family,
            allow_over_quota=allow_over_quota,
        )

        # Stage 1: wait for an available quota slot and reserve it atomically under the condition lock.
        async with self.scheduler_condition:
            if agent_class not in self.quotas:
                raise ValueError(
                    f"Agent role {agent_class.role_name!r} is not registered in workflow agent_roles."
                )
            default_slot: ModelSettings = (self.default_harness, None, None)
            if is_entry_agent:
                self.entry_roles.add(agent_class)
                existing_settings, existing_quota = next(
                    iter(self.quotas[agent_class].items()), (default_slot, 1)
                )
                entry_quota: Quota = (
                    "unlimited" if existing_quota == "unlimited" else max(1, existing_quota)
                )
                effective_settings: ModelSettings = (
                    existing_settings[0]
                    if existing_settings != default_slot
                    else (
                        requested_settings[0]
                        if requested_settings is not None
                        else self.default_harness
                    ),
                    requested_settings[1]
                    if requested_settings is not None and requested_settings[1] is not None
                    else existing_settings[1],
                    requested_settings[2]
                    if requested_settings is not None and requested_settings[2] is not None
                    else existing_settings[2],
                )
                request.settings = effective_settings
                current_limit = self.quotas[agent_class].get(effective_settings)
                if current_limit is None or (current_limit != "unlimited" and current_limit < 1):
                    self.quotas[agent_class] = {effective_settings: entry_quota}
            elif (
                agent_config is not None
                and requested_settings is not None
                and requested_settings not in self.quotas[agent_class]
                and default_slot in self.quotas[agent_class]
            ):
                self.quotas[agent_class] = {
                    requested_settings: self.quotas[agent_class][default_slot]
                }

            self.waiting_requests.append(request)
            try:
                while (selected := self.select_next_agent_to_start()) is None or selected[
                    0
                ] is not request:
                    await self.scheduler_condition.wait()
                _, settings = selected
                slot_harness, model, effort = settings
                slot_key = (agent_class, settings)
                if slot_key in self.subagent_limits:
                    slot_max_subagents = self.subagent_limits[slot_key]
                elif agent_config is not None and agent_config.max_subagents is not None:
                    slot_max_subagents = agent_config.max_subagents
                else:
                    slot_max_subagents = AgentConfig.DEFAULT_MAX_SUBAGENTS
                config = replace(
                    agent_config or workflow.default_agent_config,
                    harness=slot_harness,
                    model=model,
                    effort=effort,
                    max_subagents=slot_max_subagents,
                    context_window_tokens=self.context_window_tokens,
                    auto_compact_percent=self.auto_compact_percent,
                )
                role_prefix = agent_class.role_name.lower()
                role_saved = workgroup.saved_agent_names.get(agent_class.role_name)
                if saved_agent_name is not None and saved_agent_name not in workgroup.agents:
                    saved_name: str | None = saved_agent_name
                    if saved_name in workgroup.saved_member_names:
                        workgroup.saved_member_names.remove(saved_name)
                elif (pooled_saved := workgroup.pop_saved_member_name(role_prefix)) is not None:
                    saved_name = pooled_saved
                elif role_saved is not None and role_saved not in workgroup.agents:
                    saved_name = role_saved
                else:
                    saved_name = None
                if saved_name is not None:
                    agent_name = saved_name
                    if saved_name == role_prefix:
                        self.agent_name_counters[role_prefix] = max(
                            self.agent_name_counters[role_prefix], 1
                        )
                    else:
                        suffix = saved_name.removeprefix(f"{role_prefix}-")
                        if suffix.isdecimal():
                            self.agent_name_counters[role_prefix] = max(
                                self.agent_name_counters[role_prefix], int(suffix)
                            )
                elif is_entry_agent and self.agent_name_counters[role_prefix] == 0:
                    self.agent_name_counters[role_prefix] = 1
                    agent_name = role_prefix
                    workgroup.saved_agent_names[agent_class.role_name] = agent_name
                else:
                    self.agent_name_counters[role_prefix] += 1
                    agent_name = f"{role_prefix}-{self.agent_name_counters[role_prefix]}"
                    if agent_class.role_name not in workgroup.saved_agent_names:
                        workgroup.saved_agent_names[agent_class.role_name] = agent_name
                agent = agent_class(agent_name, workgroup, config, workflow=workflow)
                if initial_state is not None:
                    agent.state = initial_state
                workgroup.agents[agent_name] = agent
                self.active_agents[agent] = (agent_class, settings)
                workflow.publish_agent_states()
            finally:
                self.waiting_requests.remove(request)
                self.scheduler_condition.notify_all()

        # Stage 2: launch the native pane outside the lock while holding the slot reservation.
        try:
            if self.on_capacity_change is not None:
                self.on_capacity_change()
            await agent.agent_runtime.start(
                workspace_id,
                initial_state=agent.state.value,
                is_entry=is_entry_agent,
                focus_pane=focus_pane,
                dormant=dormant,
                system_prompt=agent.system_prompt,
            )
            workflow.publish_agent_states()
        except BaseException as error:
            workgroup.agents.pop(agent_name, None)
            if unread := agent.take_inbox():
                workgroup.stash_saved_inbox(agent_name, unread, prepend=True)
            try:
                await agent.set_state(AgentState.FAILED)
            finally:
                await self.release(agent)
            if isinstance(error, AgentQuotaExhaustedError) and error.agent is None:
                error.agent = agent
            elif (
                not workflow.shutting_down
                and isinstance(error, TURN_RUNTIME_EXCEPTIONS)
                and not isinstance(error, AgentTurnError)
            ):
                label = (
                    f"{agent.get_full_name()} ({agent.agent_runtime.agent_config.model})"
                    if agent.agent_runtime.agent_config.model
                    else agent.get_full_name()
                )
                typed_error, _ = classify_turn_error(label, error, model_verified=False)
                if isinstance(typed_error, AgentQuotaExhaustedError):
                    typed_error.agent = agent
                raise typed_error from error
            raise

        return agent

    async def park_agent(self, agent: BaseAgent) -> bool:
        """Move `agent` from `active_agents` to `dormant_agents`, freeing its quota slot without closing its pane."""
        async with self.scheduler_condition:
            slot = self.active_agents.pop(agent, None)
            if slot is None:
                return False
            self.dormant_agents[agent] = slot
            self.scheduler_condition.notify_all()
            if self.on_capacity_change is not None:
                self.on_capacity_change()
            return True

    async def reactivate_agent(
        self,
        agent: BaseAgent,
        *,
        allow_over_quota: bool = False,
    ) -> bool:
        """Re-admit a dormant `agent` into `active_agents` when healthy and within (or temporarily exempt from) quota."""
        if agent.state == AgentState.FAILED or agent.agent_runtime.closed:
            await self.release(agent)
            return False
        async with self.scheduler_condition:
            if agent in self.active_agents:
                return True
            slot = self.dormant_agents.get(agent)
            if slot is None:
                return False
            role, settings = slot
            if self.is_pair_exhausted(settings[0], settings[1]):
                return False
            if allow_over_quota:
                if not self.has_healthy_role_quota(role):
                    return False
            else:
                limit = self.quotas.get(role, {}).get(settings, 0)
                occupied = Counter(self.active_agents.values())
                if limit != "unlimited" and occupied[role, settings] >= limit:
                    return False
            self.active_agents[agent] = self.dormant_agents.pop(agent)
            self.scheduler_condition.notify_all()
            if self.on_capacity_change is not None:
                self.on_capacity_change()
        await agent.set_state(AgentState.SLEEPING)
        return True

    async def release(self, agent: BaseAgent) -> bool:
        """Release `agent`'s reserved or dormant slot and wake any queued `create_agent` requests."""
        async with self.scheduler_condition:
            was_active = self.active_agents.pop(agent, None) is not None
            was_dormant = self.dormant_agents.pop(agent, None) is not None
            if not was_active and not was_dormant:
                return False
            if was_active:
                self.scheduler_condition.notify_all()
                if self.on_capacity_change is not None:
                    self.on_capacity_change()
            return True

    @asynccontextmanager
    async def role_quota_update(
        self,
        role_allocations: Mapping[str, Sequence[AgentAllocation]],
        *,
        context_window_tokens: int | None = None,
        auto_compact_percent: int | None = None,
        elastic_slots: bool | None = None,
    ) -> AsyncGenerator[None]:
        """Validate `role_allocations` before the caller commits, then publish new quotas.

        Used as an async context manager around `Task.publish_task` in `submit_task` so
        invalid role or harness names fail before writing a task revision, and quota updates
        only take effect once task validation succeeds. Running agents finish their turns on
        their existing reservations; idle over-quota groups are retired at turn boundaries.
        """
        for role_name in role_allocations:
            if role_name not in self.role_classes and role_name not in self.companion_role_names:
                available = ", ".join(sorted({*self.role_classes, *self.companion_role_names}))
                raise ValueError(f"Unknown agent role {role_name!r}. Available roles: {available}.")

        updated: dict[type[BaseAgent], dict[ModelSettings, Quota]] = {}
        updated_companions: dict[str, tuple[AgentAllocation, ...]] = {}
        updated_subagents: dict[Slot, int | None] = {}
        updated_role_elastic: dict[type[BaseAgent], bool] = {}
        refreshed_models: set[tuple[CanonicalHarness, str | None]] = set()
        for comp_name in self.companion_role_names:
            comp_allocs = tuple(role_allocations.get(comp_name, ()))
            for allocation in comp_allocs:
                norm_harness = (
                    canonical_harness_name(allocation.harness)
                    if allocation.harness is not None
                    else self.default_harness
                )
                refreshed_models.add((norm_harness, allocation.model))
            updated_companions[comp_name] = comp_allocs
        for name, role in self.role_classes.items():
            if name not in role_allocations and role in self.entry_roles:
                updated[role] = dict(self.quotas[role])
                if role in self.role_elastic_slots:
                    updated_role_elastic[role] = self.role_elastic_slots[role]
                for slot_key, sub_cap in self.subagent_limits.items():
                    if slot_key[0] is role:
                        updated_subagents[slot_key] = sub_cap
                continue
            merged_role: dict[ModelSettings, Quota] = {}
            explicit_elastic: list[bool] = []
            for allocation in role_allocations.get(name, ()):
                if allocation.elastic_slots is not None:
                    explicit_elastic.append(bool(allocation.elastic_slots))
                norm_harness = (
                    canonical_harness_name(allocation.harness)
                    if allocation.harness is not None
                    else self.default_harness
                )
                refreshed_models.add((norm_harness, allocation.model))
                key: ModelSettings = (norm_harness, allocation.model, allocation.effort)
                prior = merged_role.get(key, 0)
                if prior == "unlimited" or allocation.quota == "unlimited":
                    merged_role[key] = "unlimited"
                else:
                    merged_role[key] = prior + allocation.quota
                if allocation.max_subagents is not None:
                    existing_cap = updated_subagents.get((role, key))
                    updated_subagents[role, key] = (
                        max(existing_cap, allocation.max_subagents)
                        if existing_cap is not None
                        else allocation.max_subagents
                    )
            if explicit_elastic:
                updated_role_elastic[role] = any(explicit_elastic)
            updated[role] = merged_role or {(self.default_harness, None, None): 1}

        configured_models: set[tuple[CanonicalHarness, str | None]] = {
            (settings[0], settings[1])
            for role, rq in updated.items()
            if role not in self.entry_roles
            for settings in rq
        }
        configured_harnesses: set[CanonicalHarness] = {h for h, _ in configured_models}

        async with self.scheduler_condition:
            yield
            prior_exhausted = set(self.exhausted_models)
            prior_harnesses = dict(self.exhausted_harnesses)
            stale_models = {
                pair
                for pair in self.exhausted_models
                if pair in refreshed_models or pair not in configured_models
            }
            self.exhausted_models -= stale_models
            for rh, rm in stale_models:
                self.exhausted_reasons.pop((rh, rm), None)
            for rh in list(self.exhausted_harnesses):
                if any(h == rh for h, _ in refreshed_models) or rh not in configured_harnesses:
                    self.exhausted_harnesses.pop(rh, None)
            subagents_changed = self.subagent_limits != updated_subagents
            self.subagent_limits = updated_subagents
            next_window = (
                context_window_tokens
                if context_window_tokens is not None
                else self.context_window_tokens
            )
            next_compact = (
                auto_compact_percent
                if auto_compact_percent is not None
                else self.auto_compact_percent
            )
            context_changed = (
                next_window != self.context_window_tokens
                or next_compact != self.auto_compact_percent
            )
            self.context_window_tokens = next_window
            self.auto_compact_percent = next_compact
            for member, slot in (*self.active_agents.items(), *self.dormant_agents.items()):
                if slot[0] not in self.entry_roles or slot[0].role_name in role_allocations:
                    cfg = member.agent_runtime.agent_config
                    new_cap = updated_subagents.get(slot, AgentConfig.DEFAULT_MAX_SUBAGENTS)
                    cap_changed = cfg.max_subagents != new_cap
                    member_ctx_changed = (
                        cfg.context_window_tokens != next_window
                        or cfg.auto_compact_percent != next_compact
                    )
                    if cap_changed or member_ctx_changed:
                        cfg.max_subagents = new_cap
                        cfg.context_window_tokens = next_window
                        cfg.auto_compact_percent = next_compact
                        member.agent_runtime.refresh_agent_config()
                        if cap_changed:
                            async with member.subagent_condition:
                                member.subagent_condition.notify_all()
            companions_changed = self.companion_allocations != updated_companions
            self.companion_allocations = updated_companions
            elastic_changed = (
                self.team_elastic_slots != elastic_slots
                or self.role_elastic_slots != updated_role_elastic
            )
            self.team_elastic_slots = elastic_slots
            self.role_elastic_slots = updated_role_elastic
            if (
                self.quotas != updated
                or companions_changed
                or elastic_changed
                or self.exhausted_models != prior_exhausted
                or self.exhausted_harnesses != prior_harnesses
                or subagents_changed
                or context_changed
            ):
                self.quota_changed.set()
                self.quota_changed = asyncio.Event()
                self.scheduler_condition.notify_all()
            self.quotas = updated
            if self.on_capacity_change is not None:
                self.on_capacity_change()

    def companion_role_quota(self, role_name: str) -> Quota:
        """Return healthy total quota configured for companion sidecar role `role_name`."""
        total = 0
        for alloc in self.companion_allocations.get(role_name, ()):
            norm_harness = (
                canonical_harness_name(alloc.harness)
                if alloc.harness is not None
                else self.default_harness
            )
            if self.is_pair_exhausted(norm_harness, alloc.model):
                continue
            if alloc.quota == "unlimited":
                return "unlimited"
            total += max(0, int(alloc.quota))
        return total

    def is_pair_exhausted(self, harness: CanonicalHarness, model: str | None) -> bool:
        """Return whether `harness` as a whole or `(harness, model)` is depleted."""
        return harness in self.exhausted_harnesses or (harness, model) in self.exhausted_models

    def transfer_depleted_role_quotas(self) -> bool:
        """Shift nonzero non-entry role quotas off any depleted `(harness, model)` onto healthy slots."""
        quotas_mutated = False
        for role, role_quotas in self.quotas.items():
            if role in self.entry_roles:
                continue
            healthy_settings = [
                settings
                for settings in role_quotas
                if not self.is_pair_exhausted(settings[0], settings[1])
            ]
            if not healthy_settings:
                continue
            for settings, limit in list(role_quotas.items()):
                if self.is_pair_exhausted(settings[0], settings[1]) and limit != 0:
                    fallback = next(
                        (cand for cand in healthy_settings if role_quotas[cand] != 0),
                        healthy_settings[0],
                    )
                    role_quotas[settings] = 0
                    prior = role_quotas[fallback]
                    if prior == "unlimited" or limit == "unlimited":
                        role_quotas[fallback] = "unlimited"
                    else:
                        role_quotas[fallback] = prior + limit
                    if (role, fallback) not in self.subagent_limits and (
                        role,
                        settings,
                    ) in self.subagent_limits:
                        self.subagent_limits[role, fallback] = self.subagent_limits[role, settings]
                    quotas_mutated = True
        return quotas_mutated

    async def report_harness_exhausted(self, harness_name: str, reason: str) -> bool:
        """Mark all slots on `harness_name` budget-depleted and fail over quotas to healthy harnesses."""
        norm_harness = canonical_harness_name(harness_name)
        async with self.scheduler_condition:
            newly_exhausted = norm_harness not in self.exhausted_harnesses
            self.exhausted_harnesses[norm_harness] = reason
            quotas_mutated = self.transfer_depleted_role_quotas()
            if newly_exhausted or quotas_mutated:
                self.quota_changed.set()
                self.quota_changed = asyncio.Event()
                self.scheduler_condition.notify_all()
                if self.on_capacity_change is not None:
                    self.on_capacity_change()
            return all(
                self.has_healthy_role_quota(role)
                for role, rq in self.quotas.items()
                if role not in self.entry_roles and any(lim != 0 for lim in rq.values())
            )

    async def report_quota_exhausted(
        self,
        agent: BaseAgent,
        *,
        reason: str | None = None,
    ) -> bool:
        """Mark `agent`'s `(harness, model)` depleted and shift its role quotas to healthy models.

        Transfers nonzero quotas from the exhausted `(harness, model)` onto the first remaining
        non-exhausted `ModelSettings` configured on each non-entry role (preferring active
        `quota > 0` slots ahead of `quota == 0` standby fallback allocations) so total working
        agent concurrency stays intact. Returns `True` if `agent`'s role retains at least one
        non-exhausted model with nonzero capacity, or `False` when no healthy fallback exists.
        """
        async with self.scheduler_condition:
            slot = self.active_agents.get(agent)
            if slot is not None:
                exhausted_pair = (slot[1][0], slot[1][1])
            else:
                cfg = agent.agent_runtime.agent_config
                exhausted_pair = (canonical_harness_name(cfg.harness), cfg.model)

            newly_exhausted = exhausted_pair not in self.exhausted_models
            self.exhausted_models.add(exhausted_pair)
            if reason:
                self.exhausted_reasons[exhausted_pair] = reason
            quotas_mutated = self.transfer_depleted_role_quotas()

            if newly_exhausted or quotas_mutated:
                self.quota_changed.set()
                self.quota_changed = asyncio.Event()
            self.scheduler_condition.notify_all()
            if self.on_capacity_change is not None:
                self.on_capacity_change()
            return self.has_healthy_role_quota(type(agent))

    def latest_quota_exhaustion_detail(self) -> str:
        """Return the latest recorded quota exhaustion detail (including `Resets in ...` when present)."""
        for detail in reversed(list(self.exhausted_reasons.values())):
            if detail.strip():
                return detail.strip()
        for detail in reversed(list(self.exhausted_harnesses.values())):
            if detail.strip():
                return detail.strip()
        return ""

    def quota_notices_snapshot(self) -> list[dict[str, object]]:
        """Summarize partial or full harness/model quota depletion and active failover targets."""
        if not self.exhausted_harnesses and not self.exhausted_models:
            return []
        import re

        reset_re = re.compile(
            r"resets?\s+in\s+([0-9a-zA-Z\s.:]+?)(?:[.)]|$)",
            flags=re.IGNORECASE,
        )
        healthy_active: list[str] = []
        seen_healthy: set[str] = set()
        for role, rq in self.quotas.items():
            if role in self.entry_roles:
                continue
            for settings, lim in rq.items():
                if lim == 0 or self.is_pair_exhausted(settings[0], settings[1]):
                    continue
                badge = "agy" if settings[0] == "antigravity" else settings[0]
                label = f"{badge}/{settings[1]}" if settings[1] else badge
                if label not in seen_healthy:
                    seen_healthy.add(label)
                    healthy_active.append(label)

        affected_harnesses = list(
            dict.fromkeys(
                [
                    *self.exhausted_harnesses.keys(),
                    *(
                        h
                        for h, _ in sorted(self.exhausted_models, key=lambda p: (p[0], p[1] or ""))
                    ),
                ]
            )
        )
        notices: list[dict[str, object]] = []
        for hk in affected_harnesses:
            models = sorted({m for h, m in self.exhausted_models if h == hk and m})
            reasons = [
                *([self.exhausted_harnesses[hk]] if hk in self.exhausted_harnesses else []),
                *(r for (h, _), r in self.exhausted_reasons.items() if h == hk and r),
            ]
            reset_hint: str | None = None
            for r_txt in reasons:
                if (m_res := reset_re.search(r_txt)) is not None:
                    reset_hint = m_res.group(1).strip()
                    break
            notices.append(
                {
                    "harness": hk,
                    "whole_harness": hk in self.exhausted_harnesses,
                    "models": models,
                    "reset_hint": reset_hint,
                    "active_fallbacks": healthy_active,
                    "reason": reasons[0] if reasons else "",
                }
            )
        return notices

    # ------------------------------------------------------------------
    # Capacity planning and idle workgroup retirement selection
    # ------------------------------------------------------------------

    def has_healthy_role_quota(self, role: type[BaseAgent]) -> bool:
        """Return whether `role` has at least one non-exhausted model slot with nonzero quota."""
        return any(
            not self.is_pair_exhausted(settings[0], settings[1])
            and (limit == "unlimited" or limit > 0)
            for settings, limit in self.quotas.get(role, {}).items()
        )

    def can_keep_slot_agent(
        self,
        agent: BaseAgent,
        *,
        allow_over_quota: bool = False,
    ) -> bool:
        """Return whether `agent` (active or dormant) can keep its warm conversation without replacement.

        Preserves warm conversations across dormant wakeups and quota downscales unless `agent` is
        `FAILED`/closed, its `(harness, model)` is exhausted, or (when `not allow_over_quota`) its
        `ModelSettings` exceeds its configured limit while an alternative healthy `ModelSettings`
        on the same role currently has free quota capacity to replace it.
        """
        if agent.state == AgentState.FAILED or agent.agent_runtime.closed:
            return False
        slot = self.active_agents.get(agent) or self.dormant_agents.get(agent)
        if slot is None:
            return False
        role, settings = slot
        if (settings[0], settings[1]) in self.exhausted_models:
            return False
        if not self.has_healthy_role_quota(role):
            return False
        if allow_over_quota:
            return True
        role_quotas = self.quotas.get(role, {})
        limit = role_quotas.get(settings, 0)
        if limit == "unlimited":
            return True
        occupied = Counter(self.active_agents.values())
        cur = occupied[slot]
        fits_own_slot = cur <= limit if agent in self.active_agents else cur < limit
        if fits_own_slot:
            return True
        has_free_alternative = any(
            other_settings != settings
            and not self.is_pair_exhausted(other_settings[0], other_settings[1])
            and (other_limit == "unlimited" or occupied[role, other_settings] < other_limit)
            for other_settings, other_limit in role_quotas.items()
        )
        return not has_free_alternative

    def has_healthy_quota(self, roles: Sequence[type[BaseAgent]]) -> bool:
        """Return whether every role in `roles` retains non-exhausted nonzero quota."""
        return all(self.has_healthy_role_quota(role) for role in Counter(roles))

    def is_role_elastic(self, role: type[BaseAgent]) -> bool:
        """Return whether `role` may expand up to `2 * quota` slots while earlier members wait passively."""
        if role in self.role_elastic_slots:
            return self.role_elastic_slots[role]
        if self.team_elastic_slots is not None:
            return self.team_elastic_slots
        return bool(self.default_elastic_slots)

    def max_role_slots(
        self,
        role: type[BaseAgent],
        base_quota: Quota | None = None,
    ) -> int | None:
        """Return total non-dormant slot ceiling for `role` (`2 * quota` when elastic, else `quota`)."""
        quota = self.max_concurrent_workgroups((role,)) if base_quota is None else base_quota
        if quota == "unlimited":
            return None
        return max(0, int(quota) * 2) if self.is_role_elastic(role) else max(0, int(quota))

    def max_concurrent_role(self, role: type[BaseAgent]) -> Quota:
        """Return healthy concurrent member capacity for `role`."""
        return self.max_concurrent_workgroups((role,))

    def max_concurrent_workgroups(self, roles: Sequence[type[BaseAgent]]) -> Quota:
        """Return how many workgroups with member composition `roles` fit within healthy quotas."""
        limits: list[int] = []
        for member_role, count in Counter(roles).items():
            total = 0
            for settings, limit in self.quotas[member_role].items():
                if self.is_pair_exhausted(settings[0], settings[1]):
                    continue
                if limit == "unlimited":
                    break
                total += limit
            else:
                limits.append(total // count)
        return min(limits) if limits else "unlimited"

    def can_reuse_workgroup(self, workgroup: "Workgroup") -> bool:
        """Return whether every member in `workgroup` still fits within current model quotas."""
        return self.select_workgroup_to_retire([workgroup]) is None

    def select_workgroup_to_retire(
        self,
        idle_groups: Sequence["Workgroup"],
        *,
        capacity: int | None = None,
    ) -> "Workgroup | None":
        """Choose one idle workgroup to retire when failed, over model quota, or above `capacity`.

        Scores groups by how many over-quota slots they free so retiring a single
        `Explorer` + `Checker` pair can satisfy simultaneous cuts to both roles.
        """
        occupied = Counter(self.active_agents.values())
        over_quota: set[Slot] = set()
        for slot, count in occupied.items():
            role, settings = slot
            limit: Quota = (
                0
                if self.is_pair_exhausted(settings[0], settings[1])
                else self.quotas.get(role, {}).get(settings, 0)
            )
            if limit != "unlimited" and count > limit:
                over_quota.add(slot)

        retiring = idle_groups[-1] if capacity is not None and len(idle_groups) > capacity else None
        most_released = 0
        for group in reversed(idle_groups):
            excess = 0
            for member in group.agents.values():
                if member.state == AgentState.FAILED:
                    return group
                slot = self.active_agents.get(member)
                if slot is None or slot in over_quota:
                    excess += 1
            if excess > most_released:
                retiring, most_released = group, excess
        return retiring

    def select_agent_to_retire[AgentT: BaseAgent](
        self,
        idle_agents: Sequence[AgentT],
        *,
        capacity: int | None = None,
    ) -> AgentT | None:
        """Choose one idle member from a shared-workgroup pool when failed, over quota, or above `capacity`."""
        occupied = Counter(self.active_agents.values())
        over_quota: set[Slot] = set()
        for slot, count in occupied.items():
            role, settings = slot
            limit: Quota = (
                0
                if self.is_pair_exhausted(settings[0], settings[1])
                else self.quotas.get(role, {}).get(settings, 0)
            )
            if limit != "unlimited" and count > limit:
                over_quota.add(slot)

        for member in reversed(idle_agents):
            if member.state == AgentState.FAILED:
                return member
        for member in reversed(idle_agents):
            slot = self.active_agents.get(member)
            if slot is None or slot in over_quota:
                return member
        if capacity is not None and len(idle_agents) > capacity:

            def retire_score(candidate: AgentT) -> tuple[float, int]:
                slot = self.active_agents.get(candidate)
                if slot is None:
                    return (float("inf"), 0)
                role, settings = slot
                count = occupied[slot]
                limit = self.quotas.get(role, {}).get(settings, 1)
                ratio = float(count) if limit == "unlimited" else (count / max(1, int(limit)))
                return (ratio, count)

            return max(reversed(idle_agents), key=retire_score)
        return None

    def select_next_agent_to_start(self) -> tuple[AgentCreationRequest, ModelSettings] | None:
        """Return the earliest waiting request whose role/harness/model/effort slot has capacity.

        Ranks eligible free slots by cross-family diversity (`request.preferred_exclude_family`)
        first so deliberate cross-family `Checker` rotation wins over same-family saved-harness
        affinity, then saved-harness affinity (`preferred_harnesses`), then lowest occupancy ratio
        (`occupied / limit`) so multi-model role allocations actively interleave across parallel
        Explorers and Checkers instead of piling onto the first configured slot.
        """
        occupied = Counter(self.active_agents.values())
        for request in self.waiting_requests:
            if request.allow_over_quota and not self.has_healthy_role_quota(request.role):
                continue
            role_quotas = self.quotas.get(request.role, {})
            pref_rank = {h: idx for idx, h in enumerate(request.preferred_harnesses)}
            best_settings: ModelSettings | None = None
            best_key: tuple[int, int, int, float, int, int] | None = None
            for slot_idx, (settings, limit) in enumerate(role_quotas.items()):
                if self.is_pair_exhausted(settings[0], settings[1]):
                    continue
                if request.settings is not None and request.settings != settings:
                    continue
                cur = occupied[request.role, settings]
                if not request.allow_over_quota and limit != "unlimited" and cur >= limit:
                    continue
                zero_limit_penalty = 1 if limit == 0 else 0
                harness_penalty = pref_rank.get(settings[0], len(pref_rank) + 1)
                family_penalty = (
                    1
                    if request.preferred_exclude_family is not None
                    and infer_model_family(settings[0], settings[1])
                    == request.preferred_exclude_family
                    else 0
                )
                occ_ratio = float(cur) if limit == "unlimited" else (cur / max(1, int(limit)))
                candidate_key = (
                    zero_limit_penalty,
                    family_penalty,
                    harness_penalty,
                    occ_ratio,
                    cur,
                    slot_idx,
                )
                if best_key is None or candidate_key < best_key:
                    best_key = candidate_key
                    best_settings = settings
            if best_settings is not None:
                return request, best_settings
        return None


def infer_model_family(harness: str, model: str | None) -> str:
    """Classify `(harness, model)` into a coarse provider/architecture family for cross-model review."""
    slug = (model or "").strip().lower()
    if "/" in slug:
        slug = slug.rpartition("/")[2]
    if slug.startswith(("gpt-", "o1", "o3", "o4", "codex")):
        return "openai"
    if slug.startswith("claude"):
        return "anthropic"
    if slug.startswith(("gemini", "gemma")):
        return "google"
    if slug.startswith("qwen"):
        return "qwen"
    if slug.startswith("deepseek"):
        return "deepseek"
    if slug.startswith(("kimi", "moonshot")):
        return "moonshot"
    if slug.startswith(("glm", "chatglm")):
        return "zhipu"
    if slug.startswith("llama"):
        return "meta"
    norm = "antigravity" if harness == "agy" else harness.strip().lower()
    return {
        "codex": "openai",
        "claude": "anthropic",
        "antigravity": "google",
    }.get(norm, norm or "unknown")

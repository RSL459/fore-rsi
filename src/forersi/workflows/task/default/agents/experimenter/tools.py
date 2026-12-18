# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers exposed to `ExperimenterAgent` for menu triage, claims, leases, tracking, cleanup, and reports.

Docstrings on `assess_queued_experiment`, `claim_experiment`, `return_queued_experiment`,
`set_experiment_resources`, `set_experiment_capacity`, `track_experiment`, `list_experiments`,
`confirm_experiment_cleanup`, and `submit_experiment_report` are surfaced directly to the
Experimenter LLM; shared-pool exclusivity, atomic claim arbitration, capacity coalescing, and
PID/timer reminders live in `ExperimentSubflow`.
"""

from typing import TYPE_CHECKING, Literal

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import FiniteFloat, PositiveInt

from forersi.workflow_runtimes.types import RequiredText, SingleLineText

if TYPE_CHECKING:
    from .agent import ExperimenterAgent

__all__ = [
    "assess_queued_experiment",
    "claim_experiment",
    "confirm_experiment_cleanup",
    "list_experiments",
    "return_queued_experiment",
    "set_experiment_capacity",
    "set_experiment_resources",
    "submit_experiment_report",
    "track_experiment",
]


async def assess_queued_experiment(
    exploration_id: RequiredText,
    expected_gain_pct: FiniteFloat,
    rationale: SingleLineText,
    *,
    experimenter: "ExperimenterAgent",
) -> dict[str, object]:
    """Record or update your independent pre-experiment expected frontier gain (`%`) for a queued candidate.

    Inspect the candidate's actual workspace code/diff, `record.md` offline probe outputs, and
    `target_profile.md` bottleneck shares—never trusting an Explorer's unverified self-claim
    blindly—then record your estimated percentage improvement (`> 0` when expected either to
    advance the measured frontier directly OR to land a verified higher-ceiling architectural,
    component, or turnaround stepping stone that unlocks larger compounding gains via in-node
    refinement or sibling synthesis; `<= 0` when trapped in a low-ceiling tweak or dominated with
    no compounding value) and a concise causal `rationale`. The pending candidate menu re-sorts
    immediately by Experimenter `assessed_gain_pct` while leaving Explorer self-claims out of queue
    ordering. Prefer `return_queued_experiment(..., retire=True)` to prune duplicates, hallucinated
    claims, or dead-end micro-tweaks outright, and `retire=False` to fast-bounce fixable
    pre-measurement build/startup bugs.
    """
    try:
        return experimenter.workflow.experiments.assess_member_queued_experiment(
            experimenter,
            exploration_id,
            float(expected_gain_pct),
            rationale,
        )
    except ValueError as error:
        raise ToolError(str(error)) from error


async def claim_experiment(
    exploration_id: RequiredText,
    resource_ids: list[RequiredText],
    reason: RequiredText,
    *,
    experimenter: "ExperimenterAgent",
) -> dict[str, object]:
    """Atomically claim a queued candidate from the pending menu and lease `resource_ids` for it.

    Inspect the pending queue menu, metric progress (`#0` baseline and strongest node),
    warm units, and active peer runs, then claim your chosen candidate(s) onto free units in
    `free_resources` (or onto your own leased unit when multiplexing), including your intended
    physical `host=... devices=... port=...` placement in `reason` so peer Experimenters launching
    concurrently see your physical reservation immediately in `peer_active_runs`. If a peer
    Experimenter claimed the same item or resource unit moments earlier, this tool returns an error
    listing the remaining unclaimed queue items and currently free units so you can pick another
    item immediately in the same turn. Settle every claimed item before ending your turn: run fast
    evaluations (`<= ~2-3 min`, when not delaying parallel launches on other free units) inline and
    settle directly via `submit_experiment_report` in the same turn, or detach multi-minute /
    multi-unit runs via `track_experiment`, or return duplicates/faults via `return_queued_experiment`.
    """
    try:
        return experimenter.workflow.experiments.claim_member_experiment(
            experimenter,
            exploration_id,
            resource_ids,
            reason,
        )
    except ValueError as error:
        raise ToolError(str(error)) from error


async def return_queued_experiment(
    exploration_id: RequiredText,
    reason: RequiredText,
    retire: bool = True,
    resources_released: bool = True,
    disposition: Literal["retire", "bounce", "defer", "supersede"] | None = None,
    *,
    experimenter: "ExperimenterAgent",
) -> dict[str, object]:
    """Return, defer, supersede, or retire a queued or pre-measurement crashed candidate cleanly.

    Use `disposition='supersede'` (or `retire=True`) when a stronger frontier has overtaken a queued
    candidate or it duplicates/repeats a falsified idea; use `disposition='defer'` to park a lower-
    priority queued item at the back of the menu without killing it; use `disposition='bounce'` (or
    `retire=False`) to fast-bounce a fixable pre-measurement build/startup fault back to its author
    Explorer (`resources_released=True` required once processes/locks are stopped). Cannot be used on `#0`.
    """
    in_step = experimenter.active_step_calls is not None
    if in_step:
        experimenter.require_tool_submission(return_queued_experiment.__name__, allow_multiple=True)
    try:
        result = experimenter.workflow.experiments.return_member_queued_experiment(
            experimenter,
            exploration_id,
            reason,
            retire=retire,
            resources_released=resources_released,
            disposition=disposition,
        )
    except ValueError as error:
        raise ToolError(str(error)) from error
    if not in_step:
        logger.info(
            "{} returned queued experiment {} out of step (retire={}, disposition={})",
            experimenter.get_full_name(),
            exploration_id,
            retire,
            disposition,
        )
    return result


async def set_experiment_resources(
    resource_ids: list[RequiredText],
    reason: RequiredText,
    exploration_id: RequiredText | None = None,
    *,
    experimenter: "ExperimenterAgent",
) -> dict[str, object]:
    """Expand, shrink, or swap the resource units leased for a claimed or active experiment.

    Units in the shared free pool (`free_resources`) can be claimed directly in a single call
    without messaging teammates; units leased by another Experimenter or awaiting cleanup cannot
    be claimed until released. Pass `exploration_id` explicitly whenever multiple unsettled
    experiments are active on your session. `resource_ids` cannot be empty—to defer an unstarted
    item and return its leased units to the shared pool, call
    `track_experiment(..., state="waiting_for_capacity")`.
    """
    try:
        return experimenter.workflow.experiments.set_member_resources(
            experimenter, resource_ids, reason, exploration_id=exploration_id
        )
    except ValueError as error:
        raise ToolError(str(error)) from error


async def set_experiment_capacity(
    accept_additional: bool | None = None,
    reason: RequiredText = "Updated experiment capacity",
    *,
    pause_member: bool = False,
    resource_units: dict[str, str] | None = None,
    experimenter: "ExperimenterAgent",
) -> dict[str, object]:
    """Sync live usable `resource_units`, control unit multiplexing, or pause host-saturated dispatches.

    Pass `resource_units={unit_id: description, ...}` whenever bring-up or mid-run fault recovery
    changes the live set of usable physical execution units (keeping any unit IDs currently leased
    by in-flight runs present until those runs settle) so shared leases, wave sizing, and queue
    backpressure immediately reflect actual hardware capacity.

    Dedicated free units in `free_resources` wake idle Experimenters automatically once your
    foreground turn settles—you do NOT need to call this tool to claim queued work onto free pool
    units, and `accept_additional=False` (with `pause_member=False`) never blocks free-unit waves.
    Call `set_experiment_capacity(accept_additional=True, reason=...)` when an active background run
    leaves sufficient headroom on your already-leased unit(s) to multiplex 1 concurrent 1-unit item
    (consumed on the next claim). Pass `pause_member=True` (`accept_additional=False`) only when
    shared host CPU, RAM, or I/O is saturated and no new items (even from `free_resources`) should
    wake your session until one of your active runs finishes.
    """
    if resource_units is None and accept_additional is None and not pause_member:
        raise ToolError(
            "Specify `resource_units`, `accept_additional`, or `pause_member` when calling set_experiment_capacity."
        )
    try:
        out: dict[str, object] = {}
        if resource_units is not None:
            rebalanced = await experimenter.workflow.apply_watchdog_rebalance(
                reviewed_revision=experimenter.workflow.task.current_task,
                experiment_resource_units=resource_units,
            )
            out.update(rebalanced)
            out["resource_units"] = dict(experimenter.workflow.experiments.resource_units)
        if accept_additional is not None or pause_member:
            cap_result = experimenter.workflow.experiments.set_member_capacity(
                experimenter,
                bool(accept_additional) if accept_additional is not None else False,
                reason,
                pause_member=pause_member,
            )
            out.update(cap_result)
        return out or {"resource_units": dict(experimenter.workflow.experiments.resource_units)}
    except ValueError as error:
        raise ToolError(str(error)) from error


async def track_experiment(
    exploration_id: RequiredText,
    state: Literal["running", "waiting_for_capacity"],
    note: SingleLineText,
    experiment_commands: list[RequiredText] | None = None,
    estimated_seconds: PositiveInt | None = None,
    pid: int | None = None,
    check_after_seconds: float | None = None,
    resource_ids: list[RequiredText] | None = None,
    required_units: int | None = None,
    *,
    experimenter: "ExperimenterAgent",
) -> dict[str, object]:
    """Register or refresh background execution or capacity deferral for a claimed or queued item.

    Claim your chosen menu item via `claim_experiment` first (or pass `resource_ids=[...]` here to
    claim and track in a single call). Before starting commands, estimate the run's wall-clock
    duration (`estimated_seconds`). For fast runs (`<= ~2-3 min`) that will not leave other free
    units idle, prefer running synchronously in the foreground and calling `submit_experiment_report`
    in the same turn instead of detaching. For multi-minute runs or parallel multi-unit waves, detach
    a local wrapper process immediately and call `state="running"` with `experiment_commands`,
    `estimated_seconds`, and `pid` (the local wrapper PID) so the runtime wakes you within 2 seconds
    on PID exit while also scheduling periodic trajectory checks on multi-minute runs. Pass
    `check_after_seconds` (`5-1800s`) whenever you want the next check aligned to a concrete stage
    boundary (such as right after startup/canary warmup or between conditions); if a streaming
    trajectory is clearly broken or hopeless in steady state, stop the run early and submit its
    diagnostic report rather than burning the full window.

    Use `state="waiting_for_capacity"` before starting commands when active experiments across the
    team (or external cluster jobs) occupy the units or co-located host capacity an item requires;
    any pre-leased units return to the shared free pool immediately, and passing `required_units`
    (for example `3` when an experiment needs 3 resource units simultaneously) reserves free units
    to coalesce enough capacity without starvation.

    Keep `note` a concise single-line summary of host, assigned devices/slots, ports, and log
    identifiers so peer Experimenters see your live physical placement at a glance. May also
    be called during reactive background-task wakeups between scheduled check turns.
    """
    in_step = experimenter.active_step_calls is not None
    if in_step:
        experimenter.require_tool_submission(track_experiment.__name__, allow_multiple=True)
    try:
        result = experimenter.workflow.experiments.track_member_experiment(
            experimenter,
            exploration_id,
            state,
            note,
            experiment_commands=experiment_commands,
            estimated_seconds=estimated_seconds,
            pid=pid,
            check_after_seconds=check_after_seconds,
            resource_ids=resource_ids,
            required_units=required_units,
        )
    except ValueError as error:
        raise ToolError(str(error)) from error
    if not in_step:
        logger.info(
            "{} tracked experiment {} out of step (state={})",
            experimenter.get_full_name(),
            exploration_id,
            state,
        )
    return result


async def list_experiments(*, experimenter: "ExperimenterAgent") -> dict[str, object]:
    """Query your active background experiments, shared free resources, active leases, and queue."""
    return experimenter.workflow.experiments.list_member_experiments(experimenter)


async def confirm_experiment_cleanup(
    exploration_id: RequiredText,
    evidence: RequiredText,
    *,
    experimenter: "ExperimenterAgent",
) -> dict[str, str]:
    """Release a `cleanup-pending` resource hold after verifying leftover jobs/devices on the host are clean.

    Inspect live processes, device memory, and ports on the host first; once any orphan processes from
    `exploration_id` are terminated and the held units are confirmed clean for reuse, pass concise
    verification `evidence` to return those units to the shared free pool.
    """
    try:
        measured_fp = await experimenter.workflow.experiments.compute_item_workspace_fingerprint(
            exploration_id
        )
        experimenter.workflow.experiments.confirm_cleanup(
            exploration_id,
            evidence,
            measured_workspace_fingerprint=measured_fp,
            fingerprint_checked=True,
        )
    except ValueError as error:
        raise ToolError(str(error)) from error
    return {"exploration_id": exploration_id}


async def submit_experiment_report(
    exploration_id: RequiredText | None = None,
    *,
    experimenter: "ExperimenterAgent",
) -> dict[str, str]:
    """Read, validate, and publish `<item>/experiment_report.md` + `<item>/experiment_report.json`.

    Write the detailed Markdown narrative to `<item>/experiment_report.md` and structured fields
    (`exploration_id`, `experiment_commands`, `estimated_seconds`, `experiment_summary`,
    `resources_released`, `measurements`) to `<item>/experiment_report.json` before calling.
    When `resources_released` is `true`, the units leased for `exploration_id` return automatically
    to the shared free pool. Pass `exploration_id` explicitly whenever multiple experiments are
    assigned to you; it may be omitted only when you hold a single unsettled experiment. May also
    be called immediately on reactive background-task completion without waiting for a check poll.
    """
    in_step = experimenter.active_step_calls is not None
    if in_step:
        experimenter.require_tool_submission(submit_experiment_report.__name__, allow_multiple=True)
    try:
        target_id = experimenter.workflow.experiments.resolve_owned_experiment_id(
            experimenter, exploration_id
        )
        measured_fp = await experimenter.workflow.experiments.compute_item_workspace_fingerprint(
            target_id
        )
        item_id = experimenter.workflow.experiments.record_member_report(
            experimenter,
            target_id,
            measured_workspace_fingerprint=measured_fp,
            fingerprint_checked=True,
        )
    except (OSError, ValueError) as error:
        raise ToolError(str(error)) from error
    if not in_step:
        logger.info(
            "{} submitted experiment report for item {} out of step",
            experimenter.get_full_name(),
            item_id,
        )
    return {"exploration_id": item_id}

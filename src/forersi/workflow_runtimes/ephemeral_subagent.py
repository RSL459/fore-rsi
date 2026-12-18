# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cross-harness headless ephemeral subagent MCP tool and token/cost attribution.

When an agent running on one CLI backend needs an isolated research, review, or implementation
subagent on another CLI or model (`agy`, `codex`, `claude`, or `pi`), `delegate_subagent` invokes
the target `AgentRuntime.run_ephemeral_subagent` without opening a TUI pane or exposing workflow
submission MCP tools, enforces the parent agent's `max_subagents` concurrency limit, cleans up
transient conversation storage, and attributes consumed tokens and USD cost to the parent member
and active exploration node(s).
"""

from datetime import UTC, datetime
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from forersi.agent_runtimes import canonical_harness_name, get_agent_runtime_class
from forersi.agent_runtimes.ephemeral import (
    DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
    EphemeralSubagentResult,
)
from forersi.agent_runtimes.pricing import estimate_call_cost, load_pricing_overrides
from forersi.agent_runtimes.usage import TokenUsage
from forersi.config import ReasoningEffort
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent

__all__ = [
    "EphemeralSubagentResult",
    "delegate_subagent",
]

EPHEMERAL_DIR_NAME = "ephemeral_subagents"
SUBAGENT_SEQ = count(1)


async def delegate_subagent(
    prompt: RequiredText,
    harness: Literal["agy", "codex", "claude", "pi"] | None = None,
    model: str | None = None,
    effort: ReasoningEffort | None = None,
    working_directory: str | None = None,
    timeout_seconds: int = DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
    *,
    caller: "BaseAgent",
) -> dict[str, object]:
    """Run an isolated one-shot ephemeral subagent on `agy`, `codex`, `claude`, or `pi`.

    Defaults `harness` (and omitted `model`/`effort` on the same backend) to the calling agent's
    configured runtime. Prefer your CLI's built-in subagent tool when available; use
    `delegate_subagent` when your CLI has no native subagent tool (such as `pi`), when a subtask
    needs another CLI backend, or when overriding `model` and `effort`. Counts toward
    `max_subagents`, kills hung runs after `timeout_seconds`, and attributes token/cost usage.
    """
    from mcp.server.mcpserver.exceptions import ToolError

    if timeout_seconds < 1:
        raise ToolError("timeout_seconds must be at least 1 second.")
    caller_cfg = caller.agent_runtime.agent_config
    requested_harness = harness if harness is not None else caller_cfg.harness
    try:
        canonical = canonical_harness_name(requested_harness)
    except ValueError as error:
        raise ToolError(str(error)) from error
    runtime_class = get_agent_runtime_class(canonical)
    if not runtime_class.supports_ephemeral_subagent:
        raise ToolError(
            f"Harness {requested_harness!r} does not expose a headless ephemeral subagent mode; "
            "pass `harness='agy'`, `'codex'`, `'claude'`, or `'pi'`."
        )

    cwd = (
        Path(working_directory).expanduser().resolve()
        if working_directory
        else Path.cwd().resolve()
    )
    if not cwd.is_dir():
        raise ToolError(f"working_directory does not exist or is not a directory: {cwd}")

    clean_model = model.strip() if model and model.strip() else None
    effective_effort = effort
    if harness is None:
        if clean_model is None and caller_cfg.model and caller_cfg.model.strip():
            clean_model = caller_cfg.model.strip()
        if effective_effort is None:
            effective_effort = caller_cfg.effort
    short_harness = runtime_class.harness_name
    if not await runtime_class.can_open_standby(model=clean_model):
        if any(
            member.agent_runtime.harness_name == short_harness
            for workgroup in caller.base_workflow.workgroups.values()
            for member in workgroup.agents.values()
        ):
            caller.base_workflow.set_harness_auth_required(short_harness, True)
        raise ToolError(
            f"Target subagent harness {canonical!r} is not installed or signed in on this host"
            + (f" for model {clean_model!r}." if clean_model else ".")
        )
    executable = await runtime_class.ensure_installed()

    try:
        async with caller.acquire_subagent_slot():
            result = await runtime_class.run_ephemeral_subagent(
                executable,
                prompt=prompt,
                cwd=cwd,
                model=clean_model,
                effort=effective_effort,
                timeout_seconds=float(timeout_seconds),
                extra_directories=caller.agent_runtime.accessible_directories(),
            )
    except ToolError as error:
        from forersi.workflow_runtimes.base_agent import (
            INVALID_API_KEY_RE,
            SESSION_AUTH_EXPIRED_RE,
        )

        detail = str(error)
        if SESSION_AUTH_EXPIRED_RE.search(detail) or INVALID_API_KEY_RE.search(detail):
            caller.base_workflow.set_harness_auth_required(short_harness, True)
        raise
    if not result.timed_out:
        caller.base_workflow.set_harness_auth_required(short_harness, False)

    transcript_path = write_ephemeral_audit_log(
        caller,
        prompt=prompt,
        cwd=cwd,
        result=result,
        timeout_seconds=timeout_seconds if result.timed_out else None,
    )
    call_usage = record_ephemeral_subagent_usage(caller, result)
    if result.timed_out:
        raise ToolError(
            f"Ephemeral `{result.harness}` subagent timed out after {timeout_seconds}s; "
            f"partial transcript saved to {transcript_path}."
        )
    return {
        "harness": result.harness,
        "model": result.model,
        "output": result.output,
        "total_tokens": call_usage.total_tokens,
        "cost_usd": round(call_usage.cost_usd, 6),
        "transcript_path": str(transcript_path),
    }


def record_ephemeral_subagent_usage(
    caller: "BaseAgent",
    result: EphemeralSubagentResult,
) -> TokenUsage:
    """Fold `result` into `<session>/runtime/usage.json` and `caller`'s active `by_node_usage`."""
    input_tokens = max(0, result.input_tokens)
    cache_read_tokens = max(0, result.cache_read_tokens)
    cache_write_tokens = max(0, result.cache_write_tokens)
    output_tokens = max(0, result.output_tokens)
    total_tokens = input_tokens + cache_read_tokens + cache_write_tokens + output_tokens
    if total_tokens == 0 and not (result.provider_cost_usd and result.provider_cost_usd > 0.0):
        return TokenUsage()

    overrides = load_pricing_overrides()
    clean_model = result.model.strip() if result.model and result.model.strip() else None
    model_label = clean_model or f"{result.harness}:default"
    cost_usd, is_priced = estimate_call_cost(
        clean_model,
        input_tokens=input_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        output_tokens=output_tokens,
        provider_cost_usd=result.provider_cost_usd,
        custom_pricing=overrides,
    )
    call_usage = TokenUsage(
        turns=1,
        input_tokens=input_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        output_tokens=output_tokens,
        cost_usd=cost_usd,
        priced_tokens=total_tokens if is_priced else 0,
        unpriced_tokens=0 if is_priced else total_tokens,
    )
    caller.base_workflow.record_ephemeral_member_usage(
        caller,
        harness=result.harness,
        model_label=model_label,
        call_usage=call_usage,
        node_ids=tuple(caller.active_usage_node_ids()),
    )
    return call_usage


def write_ephemeral_audit_log(
    caller: "BaseAgent",
    *,
    prompt: str,
    cwd: Path,
    result: EphemeralSubagentResult,
    timeout_seconds: int | None = None,
) -> Path:
    """Persist a readable Markdown audit record for an ephemeral subagent invocation."""
    seq = next(SUBAGENT_SEQ)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    log_dir = caller.base_workflow.runtime_directory / EPHEMERAL_DIR_NAME
    log_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = log_dir / f"{stamp}-{seq:04d}-{caller.agent_name}-{result.harness}.md"
    status_line = (
        f"- Status: `[TIMED OUT after {timeout_seconds}s]`\n"
        if timeout_seconds is not None
        else "- Status: `completed`\n"
    )
    body = (
        f"# Ephemeral Subagent ({result.harness})\n\n"
        f"- Caller: `{caller.get_full_name()}` ({caller.role_name})\n"
        f"- Model: `{result.model or 'default'}`\n"
        f"{status_line}"
        f"- Working directory: `{cwd}`\n\n"
        f"## Prompt\n\n{prompt.strip()}\n\n"
        f"## Output\n\n{result.output.strip()}\n"
    )
    write_private_text(path, body)
    return path

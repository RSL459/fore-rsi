# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Lazy backend resolution and factory entry points for native agent CLI runtimes."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from pkgutil import resolve_name
from typing import TYPE_CHECKING

from forersi.config import AgentConfig, CanonicalHarness, WorkflowConfig

if TYPE_CHECKING:
    from forersi.agent_runtimes.base_runtime import AgentRuntime
    from forersi.agent_runtimes.tool_mcp import AgentTool, ToolMcpHost

AGENT_ENTRY_POINTS: dict[CanonicalHarness, str] = {
    "pi": "forersi.agent_runtimes.pi:PiAgentRuntime",
    "codex": "forersi.agent_runtimes.codex:CodexAgentRuntime",
    "claude": "forersi.agent_runtimes.claude_code:ClaudeCodeAgentRuntime",
    "antigravity": "forersi.agent_runtimes.antigravity:AntigravityAgentRuntime",
}

HARNESS_STORAGE_DIRS: dict[CanonicalHarness, str] = {
    "pi": "pi",
    "codex": "codex",
    "claude": "claude",
    "antigravity": "agy",
}

LAZY_RUNTIME_EXPORTS: dict[str, str] = {
    "AgentRuntime": "forersi.agent_runtimes.base_runtime:AgentRuntime",
    "AgentTool": "forersi.agent_runtimes.tool_mcp:AgentTool",
    "ToolMcpHost": "forersi.agent_runtimes.tool_mcp:ToolMcpHost",
}

__all__ = [
    "AGENT_ENTRY_POINTS",
    "HARNESS_STORAGE_DIRS",
    "AgentRuntime",
    "AgentTool",
    "ToolMcpHost",
    "canonical_harness_name",
    "create_agent_runtime",
    "find_saved_member_harnesses",
    "get_agent_runtime_class",
]


def canonical_harness_name(harness_name: str) -> CanonicalHarness:
    """Normalize `harness_name` (`"agy"` -> `"antigravity"`) and validate against registered backends."""
    canonical = "antigravity" if harness_name == "agy" else harness_name
    if canonical not in AGENT_ENTRY_POINTS:
        available = ", ".join(AGENT_ENTRY_POINTS)
        raise ValueError(f"Unknown harness {harness_name!r}. Available harnesses: {available}.")
    return canonical  # type: ignore[return-value]


def create_agent_runtime(
    agent_config: AgentConfig,
    workflow_directory: Path,
    *,
    workgroup_name: str,
    agent_name: str,
    tool_mcp_host: ToolMcpHost,
    tools: Sequence[AgentTool],
    extra_directories: Sequence[Path] = (),
    agent_working_directory: Path | None = None,
    context_scope_root: Path | None = None,
) -> AgentRuntime:
    """Construct the configured native runtime for one workflow agent without starting its pane.

    Called by `BaseAgent.__init__` when assembling a workflow member. Resolves only the selected
    backend module so unused CLI SDKs and transports are not imported, binds the member's
    identity and MCP tools, and defers subprocess/pane allocation to `AgentRuntime.start()`.
    """
    runtime_class = get_agent_runtime_class(agent_config.harness)
    return runtime_class(
        agent_config,
        workflow_directory,
        workgroup_name=workgroup_name,
        agent_name=agent_name,
        tool_mcp_host=tool_mcp_host,
        tools=tools,
        extra_directories=extra_directories,
        agent_working_directory=agent_working_directory,
        context_scope_root=context_scope_root,
    )


def get_agent_runtime_class(harness_name: str) -> type[AgentRuntime]:
    """Import and return the `AgentRuntime` subclass registered for `harness_name`.

    Called by `create_agent_runtime`, pre-session installation and authentication checks in
    `sessions.host`, and storage teardown in `WorkflowRunner`. Accepts `"agy"` as an alias for
    `"antigravity"` to match the terminal's canonical agent kind.
    """
    canonical_name = canonical_harness_name(harness_name)
    return resolve_name(AGENT_ENTRY_POINTS[canonical_name])


def find_saved_member_harnesses(
    workflow_directory: Path,
    workgroup_name: str,
    agent_name: str,
    *,
    include_seat_lineage: bool = False,
) -> tuple[CanonicalHarness, ...]:
    """Return canonical harness names holding a saved conversation for `(workgroup_name, agent_name)`, newest first.

    When `include_seat_lineage=True` and `agent_name` is a freshly rotated seat generation
    (such as `explorer-1-3` before its first turn), falls back to earlier generations on that
    exact seat (`explorer-1-2`, `explorer-1`) so seat rotation preserves backend affinity.
    """
    harnesses_root = (
        workflow_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
    )
    if not harnesses_root.is_dir():
        return ()

    def probe_candidate_name(target_name: str) -> list[tuple[float, CanonicalHarness]]:
        matches: list[tuple[float, CanonicalHarness]] = []
        for harness_key, storage_dir in HARNESS_STORAGE_DIRS.items():
            with suppress(OSError):
                if not (harnesses_root / storage_dir).is_dir():
                    continue
                runtime_class = get_agent_runtime_class(harness_key)
                if runtime_class.has_saved_member(workflow_directory, workgroup_name, target_name):
                    mtime = runtime_class.saved_member_mtime(
                        workflow_directory, workgroup_name, target_name
                    )
                    matches.append((mtime, harness_key))
        return matches

    found = probe_candidate_name(agent_name)
    if not found and include_seat_lineage:
        from forersi.agent_runtimes.usage_store import parse_member_seat_and_generation

        prefix, seat_num, gen_num = parse_member_seat_and_generation(agent_name)
        predecessors: list[str] = []
        if seat_num > 0 and gen_num > 1:
            predecessors.extend(f"{prefix}-{seat_num}-{g}" for g in range(gen_num - 1, 1, -1))
            predecessors.append(f"{prefix}-{seat_num}")
        elif seat_num >= 2 and gen_num == 1 and probe_candidate_name(prefix):
            predecessors.extend(f"{prefix}-{s}" for s in range(seat_num - 1, 1, -1))
            predecessors.append(prefix)
        for pred_name in predecessors:
            found = probe_candidate_name(pred_name)
            if found:
                break
    found.sort(key=lambda item: item[0], reverse=True)
    return tuple(harness_key for _, harness_key in found)


def __getattr__(name: str) -> object:
    """Lazily resolve `AgentRuntime`, `AgentTool`, and `ToolMcpHost` on first attribute access."""
    target = LAZY_RUNTIME_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    resolved = resolve_name(target)
    globals()[name] = resolved
    return resolved

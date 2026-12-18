# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Lazy backend resolution and factory entry points for native agent CLI runtimes."""

from __future__ import annotations

from collections.abc import Sequence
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
) -> tuple[CanonicalHarness, ...]:
    """Return canonical harness names holding a saved conversation for `(workgroup_name, agent_name)`, newest first."""
    harnesses_root = (
        workflow_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
    )
    if not harnesses_root.is_dir():
        return ()
    found: list[tuple[float, CanonicalHarness]] = []
    for harness_key, storage_dir in HARNESS_STORAGE_DIRS.items():
        if not (harnesses_root / storage_dir).is_dir():
            continue
        runtime_class = get_agent_runtime_class(harness_key)
        if runtime_class.has_saved_member(workflow_directory, workgroup_name, agent_name):
            mtime = runtime_class.saved_member_mtime(workflow_directory, workgroup_name, agent_name)
            found.append((mtime, harness_key))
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

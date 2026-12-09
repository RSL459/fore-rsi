# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-owned loopback MCP host and dependency-binding helpers for agent role tools."""

from __future__ import annotations

import asyncio
import json
import socket
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import AbstractContextManager, asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from functools import cache, partial, update_wrapper
from inspect import signature
from pathlib import Path
from secrets import token_urlsafe
from typing import TYPE_CHECKING, Any, Protocol, cast

from forersi.utils.paths import write_private_text

if TYPE_CHECKING:
    import anyio
    from anyio.abc import TaskGroup, TaskStatus
    from mcp.server import MCPServer
    from starlette.routing import Router
    from starlette.types import ASGIApp, Message, Receive, Scope, Send


class AgentTool(Protocol):
    """Bound async MCP tool callable exposing a stable function `__name__`."""

    __name__: str

    def __call__(self, *args: Any, **kwargs: Any) -> Awaitable[Any]: ...

__all__ = [
    "AgentTool",
    "ToolMcpHost",
    "create_tool_mcp",
    "register_agent_tool",
]


class ToolMcpHost:
    """Serve per-agent MCP tool sets over one shared `127.0.0.1` HTTP listener per workflow.

    Owned by `BaseWorkflow` and entered once for the lifetime of `WorkflowRunner.run()`. Each
    `AgentRuntime` publishes its own `MCPServer` under an unguessable capability path
    (`/<24-byte-token>/mcp`) on `start()` and unpublishes that route on `close()` without
    interrupting sibling agents sharing the listener.

    Host & per-agent endpoint lifecycle:
        WorkflowRunner.run() --> async with tool_mcp_host.serve(): (opens TaskGroup)
            AgentRuntime.start() --> publish(server, address_file)
                +-- first publish --> LocalMcpServer.listen (bind 127.0.0.1:0) --> server_origin
                +-> serve_tools   --> run session_manager --> mount /<token>/mcp --> write .mcp-url
            AgentRuntime.close() --> unpublish(server)
                --> stop_event.set() --> unmount route & delete matching .mcp-url --> closed_event
            serve() exit --> cancel TaskGroup --> graceful Uvicorn shutdown
    """

    def __init__(self) -> None:
        """Initialize an idle router; the loopback socket binds lazily on the first `publish()`."""
        from starlette.routing import Router

        self.mcp_router = Router()
        self.task_group: TaskGroup | None = None
        self.server_origin: str | None = None
        self.tool_endpoints: dict[MCPServer, ToolServerEndpoint] = {}
        self.host_lock = asyncio.Lock()

    @asynccontextmanager
    async def serve(self) -> AsyncIterator[None]:
        """Run the background `anyio.TaskGroup` owning the loopback Uvicorn server and routes.

        Entered by `WorkflowRunner.run()` around `workflow.run()`. Cancels all active routes and
        shuts down the loopback socket when the workflow exits.
        """
        import anyio

        async with anyio.create_task_group() as task_group:
            self.task_group = task_group
            try:
                yield
            finally:
                self.task_group = None
                self.server_origin = None
                task_group.cancel_scope.cancel()

    async def publish(self, server: MCPServer, *, address_file: Path | None = None) -> str:
        """Mount `server` on a capability URL, optionally write `address_file`, and return the URL.

        Called by `AgentRuntime.start()` before launching the member's CLI pane. Serialized by
        `self.host_lock`; idempotent if `server` is already published.
        """
        async with self.host_lock:
            if self.task_group is None:
                raise RuntimeError("The workflow's MCP host is not running.")
            if server in self.tool_endpoints:
                return self.tool_endpoints[server].url
            if self.server_origin is None:
                self.server_origin = await self.task_group.start(
                    create_local_mcp_server(self.mcp_router).listen
                )
            return await self.task_group.start(
                self.serve_tools, server, self.server_origin, address_file
            )

    async def unpublish(self, server: MCPServer) -> None:
        """Unmount `server`'s route and wait for its MCP session manager to close cleanly.

        Called by `AgentRuntime.close()` and `rollback_failed_start()`. Shielded from outer task
        cancellation so route removal and `.mcp-url` cleanup complete deterministically.
        """
        import anyio

        with anyio.CancelScope(shield=True):
            async with self.host_lock:
                endpoint = self.tool_endpoints.get(server)
                if endpoint is not None:
                    endpoint.stop_event.set()
                    await endpoint.closed_event.wait()

    def has_listed_tools(self, server: MCPServer) -> bool:
        """Return whether a native MCP client has completed `tools/list` on `server`."""
        endpoint = self.tool_endpoints.get(server)
        return endpoint is not None and endpoint.tools_listed.is_set()

    async def wait_for_tools_listed(self, server: MCPServer, *, timeout: float) -> None:
        """Wait up to `timeout` seconds for a native MCP client to complete `tools/list` on `server`."""
        endpoint = self.tool_endpoints.get(server)
        if endpoint is None:
            raise RuntimeError("The member's MCP server is not published.")
        await asyncio.wait_for(endpoint.tools_listed.wait(), timeout=timeout)

    async def serve_tools(
        self,
        server: MCPServer,
        server_origin: str,
        address_file: Path | None,
        *,
        task_status: TaskStatus[str],
    ) -> None:
        """Run one agent's `MCPServer` session manager and capability route until `stop_event` fires.

        Spawned inside `self.task_group` by `publish()`. Writes `address_file` atomically before
        signaling `task_status.started(url)`, and unlinks `address_file` on teardown only if it
        still points to this endpoint's URL.
        """
        import anyio
        from starlette.routing import Mount

        path = f"/{token_urlsafe(24)}"
        endpoint = ToolServerEndpoint(
            url=f"{server_origin}{path}/mcp",
            stop_event=anyio.Event(),
            closed_event=anyio.Event(),
        )
        route = Mount(
            path,
            app=observe_mcp_tools_list(
                server.streamable_http_app(stateless_http=True, json_response=True),
                endpoint,
            ),
        )
        try:
            async with server.session_manager.run():
                self.mcp_router.routes.append(route)
                self.tool_endpoints[server] = endpoint
                try:
                    if address_file is not None:
                        write_private_text(address_file, endpoint.url)
                    task_status.started(endpoint.url)
                    await endpoint.stop_event.wait()
                finally:
                    self.mcp_router.routes.remove(route)
                    del self.tool_endpoints[server]
                    if address_file is not None:
                        try:
                            if address_file.read_text(encoding="utf-8") == endpoint.url:
                                address_file.unlink()
                        except FileNotFoundError:
                            pass
        finally:
            endpoint.closed_event.set()


def register_agent_tool(
    tool: Callable[..., Awaitable[Any]],
    **dependencies: object,
) -> AgentTool:
    """Bind workflow-internal `dependencies` onto `tool` and strip them from its MCP schema.

    Part of the public ForeRSI workflow SDK, called by `BaseAgent` subclasses when wiring role
    tools (e.g., binding `task`, `exploration_pool`, or `agent`). Because `MCPServer` derives the
    JSON input schema from `inspect.signature(tool)`, bound dependency parameters are removed so
    models only see arguments they are permitted to supply.
    """
    registered_tool: Any = partial(tool, **dependencies)
    update_wrapper(registered_tool, tool)
    public = signature(tool)
    registered_tool.__signature__ = public.replace(
        parameters=[
            parameter
            for parameter in public.parameters.values()
            if parameter.name not in dependencies
        ]
    )
    return cast(AgentTool, registered_tool)


def create_tool_mcp(tools: Sequence[AgentTool]) -> MCPServer:
    """Create a ForeRSI `MCPServer` instance with `tools` registered for structured JSON output.

    Called by `AgentRuntime.__init__` to package one workflow member's peer-messaging and role
    tools before `ToolMcpHost.publish()` mounts the server.
    """
    from mcp.server import MCPServer

    server = MCPServer("forersi")
    for tool in tools:
        server.add_tool(tool, structured_output=True)
    return server


@dataclass
class ToolServerEndpoint:
    """Capability URL, `tools/list` readiness flag, and shutdown events for one mounted `MCPServer`."""

    url: str
    stop_event: anyio.Event
    closed_event: anyio.Event
    tools_listed: asyncio.Event = field(default_factory=asyncio.Event)


def observe_mcp_tools_list(app: ASGIApp, endpoint: ToolServerEndpoint) -> ASGIApp:
    """Latch `endpoint.tools_listed` once a client completes a `2xx` JSON-RPC `tools/list` call."""

    async def observed(scope: Scope, receive: Receive, send: Send) -> None:
        if (
            endpoint.tools_listed.is_set()
            or scope.get("type") != "http"
            or scope.get("method") != "POST"
            or not str(scope.get("path", "")).endswith("/mcp")
        ):
            await app(scope, receive, send)
            return

        buffered: list[Message] = []
        body_chunks: list[bytes] = []
        while True:
            message = await receive()
            buffered.append(message)
            if message.get("type") == "http.request":
                chunk = message.get("body", b"")
                if isinstance(chunk, bytes):
                    body_chunks.append(chunk)
                if not message.get("more_body", False):
                    break
            else:
                break

        replay_index = 0

        async def replay_receive() -> Message:
            nonlocal replay_index
            if replay_index < len(buffered):
                item = buffered[replay_index]
                replay_index += 1
                return item
            return await receive()

        if not is_tools_list_payload(b"".join(body_chunks)):
            await app(scope, replay_receive, send)
            return

        status_ok = False

        async def tracked_send(message: Message) -> None:
            nonlocal status_ok
            if message.get("type") == "http.response.start":
                status = message.get("status")
                status_ok = isinstance(status, int) and 200 <= status < 300
            await send(message)
            if (
                status_ok
                and message.get("type") == "http.response.body"
                and not message.get("more_body", False)
            ):
                endpoint.tools_listed.set()

        await app(scope, replay_receive, tracked_send)

    return observed


def is_tools_list_payload(raw_body: bytes) -> bool:
    """Return whether `raw_body` is a JSON-RPC request or batch containing `method == 'tools/list'`."""
    if b"tools/list" not in raw_body:
        return False
    try:
        parsed = json.loads(raw_body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    if isinstance(parsed, dict):
        return parsed.get("method") == "tools/list"
    if isinstance(parsed, list):
        return any(isinstance(entry, dict) and entry.get("method") == "tools/list" for entry in parsed)
    return False


@cache
def local_mcp_server_class() -> type:
    """Import `uvicorn` on demand and return the `LocalMcpServer` subclass."""
    import anyio
    import uvicorn

    class LocalMcpServer(uvicorn.Server):
        """Embedded loopback `uvicorn.Server` that leaves process signal handling to ForeRSI."""

        def __init__(self, config: uvicorn.Config) -> None:
            """Bind `config` and prepare the `anyio` task-status handshake state."""
            super().__init__(config)
            self.ready_status: TaskStatus[str] | None = None
            self.server_origin: str | None = None

        async def listen(self, *, task_status: TaskStatus[str]) -> None:
            """Bind an ephemeral `127.0.0.1` TCP socket and serve HTTP until the host task cancels."""
            self.ready_status = task_status
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
                listener.bind((self.config.host, self.config.port))
                host, port = listener.getsockname()
                self.server_origin = f"http://{host}:{port}"
                try:
                    await self.serve(sockets=[listener])
                except asyncio.CancelledError:
                    if self.started:
                        with anyio.CancelScope(shield=True):
                            await self.shutdown(sockets=[listener])
                    raise

        async def startup(self, sockets: list[socket.socket] | None = None) -> None:
            """Notify `ToolMcpHost.publish()` only after Uvicorn is actively accepting connections."""
            await super().startup(sockets=sockets)
            if self.ready_status is None or self.server_origin is None:
                raise RuntimeError("The MCP loopback server was not initialized before startup.")
            self.ready_status.started(self.server_origin)

        def capture_signals(self) -> AbstractContextManager[None]:
            """Disable Uvicorn's signal handlers so `SIGINT`/`SIGTERM` stay with the workflow host."""
            return nullcontext()

    return LocalMcpServer


def create_local_mcp_server(router: Router) -> object:
    """Create a loopback `LocalMcpServer` bound to `router`, importing `uvicorn` lazily."""
    import uvicorn

    config = uvicorn.Config(
        router,
        host="127.0.0.1",
        port=0,
        lifespan="off",
        ws="none",
        access_log=False,
        log_config=None,
    )
    server_cls = local_mcp_server_class()
    return server_cls(config)

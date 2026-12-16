"""Connect to MCP servers and expose their tools as normal LangChain tools.

MCP tools from langchain-mcp-adapters are async-only, but the chatbot graph
runs synchronously (Streamlit calls it from a normal function). This module
runs the MCP connections on a background event loop and wraps every tool in a
synchronous version that forwards the call to that loop.

The connections stay open for the life of the app, so each tool call reuses
the running server instead of starting a new process.
"""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import os
import threading
from contextlib import AsyncExitStack
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

# Seconds to wait for the servers to start; very slow hosts need more
START_TIMEOUT = float(os.getenv("MCP_START_TIMEOUT") or 60)
CALL_TIMEOUT = 60  # Seconds to wait for one tool call


class MCPToolbox:
    """Keeps MCP servers connected and offers their tools synchronously."""

    def __init__(self, servers: dict[str, dict[str, Any]]) -> None:
        self._servers = servers
        self._loop = asyncio.new_event_loop()
        threading.Thread(
            target=self._loop.run_forever, name="mcp-event-loop", daemon=True
        ).start()
        self._stop: asyncio.Event | None = None
        ready: concurrent.futures.Future[list[BaseTool]] = concurrent.futures.Future()
        asyncio.run_coroutine_threadsafe(self._serve(ready), self._loop)
        async_tools = ready.result(timeout=START_TIMEOUT)
        self.tools: list[BaseTool] = [self._make_sync(t) for t in async_tools]
        atexit.register(self.close)

    async def _serve(self, ready: concurrent.futures.Future[list[BaseTool]]) -> None:
        """Open every server's session and keep them open until close()."""
        self._stop = asyncio.Event()
        client = MultiServerMCPClient(self._servers)
        try:
            async with AsyncExitStack() as stack:
                tools: list[BaseTool] = []
                for name in self._servers:
                    session = await stack.enter_async_context(client.session(name))
                    tools += await load_mcp_tools(session, server_name=name)
                ready.set_result(tools)
                await self._stop.wait()
        except BaseException as exc:
            if not ready.done():
                ready.set_exception(exc)
            else:
                raise

    def _make_sync(self, tool: BaseTool) -> BaseTool:
        """A synchronous copy of an async MCP tool."""

        def call(**kwargs: Any) -> Any:
            future = asyncio.run_coroutine_threadsafe(tool.ainvoke(kwargs), self._loop)
            return future.result(timeout=CALL_TIMEOUT)

        return StructuredTool.from_function(
            func=call,
            name=tool.name,
            description=tool.description,
            args_schema=tool.args_schema,
        )

    def close(self) -> None:
        """Close the sessions, which stops the server processes."""
        if self._stop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._stop.set)

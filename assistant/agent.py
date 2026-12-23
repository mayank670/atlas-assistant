"""High-level Assistant: wires the runtime, tools (built-in + MCP), LLM and checkpointed graph."""
from __future__ import annotations

import inspect
from contextlib import AsyncExitStack
from typing import Awaitable, Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from .config import Settings, get_settings
from .graph import build_graph, final_answer, recursion_limit
from .llm import get_chat_model
from .mcp_client import load_mcp_tools
from .runtime import Runtime
from .scheduler import Notifier
from .tools import build_tools

# Called with the list of pending tool calls; returns {call_id: approved} or a single bool.
Approver = Callable[[list[dict]], "dict[str, bool] | bool | Awaitable[dict[str, bool] | bool]"]
EventSink = Callable[[str, dict], None]


class Assistant:
    def __init__(self, settings: Settings | None = None, llm: BaseChatModel | None = None,
                 notifier: Notifier | None = None, use_mcp: bool = True, runtime: Runtime | None = None):
        self.settings = settings or get_settings()
        self._llm = llm
        self._notifier = notifier
        self._use_mcp = use_mcp
        self.runtime = runtime
        self.graph = None
        self.mcp_status: dict[str, str] = {}
        self.tools = []
        self._stack = AsyncExitStack()

    async def __aenter__(self) -> "Assistant":
        await self.start()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.close()

    async def start(self) -> None:
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        self.runtime = self.runtime or Runtime.create(self.settings, notifier=self._notifier)
        self.tools = build_tools(self.runtime)
        if self._use_mcp:
            mcp_tools, self.mcp_status = await load_mcp_tools(
                self.settings.mcp_config, timeout=self.settings.mcp_connect_timeout)
            self.tools += mcp_tools
        checkpointer = await self._stack.enter_async_context(
            AsyncSqliteSaver.from_conn_string(str(self.settings.checkpoint_path)))
        self.graph = build_graph(self.runtime, self._llm or get_chat_model(self.settings),
                                 self.tools, checkpointer)

    async def close(self) -> None:
        await self._stack.aclose()
        if self.runtime:
            self.runtime.close()

    async def chat(self, text: str, thread_id: str = "default", approver: Approver | None = None,
                   on_event: EventSink | None = None) -> str:
        """Run one user turn to completion, resolving any approval interrupts via `approver`."""
        config = {"configurable": {"thread_id": thread_id},
                  "recursion_limit": recursion_limit(self.settings)}
        payload: object = {"messages": [HumanMessage(text)]}
        while True:
            async for update in self.graph.astream(payload, config, stream_mode="updates"):
                if on_event:
                    for node, data in update.items():
                        if node != "__interrupt__":
                            on_event(node, data or {})
            snapshot = await self.graph.aget_state(config)
            pending = [i for task in snapshot.tasks for i in task.interrupts]
            if not pending:
                return final_answer(snapshot.values)
            request = pending[0].value
            calls = request.get("tool_calls", []) if isinstance(request, dict) else []
            if approver is None:
                decision: object = False
            else:
                decision = approver(calls)
                if inspect.isawaitable(decision):
                    decision = await decision
            payload = Command(resume=decision)

    async def history(self, thread_id: str = "default") -> list:
        snapshot = await self.graph.aget_state({"configurable": {"thread_id": thread_id}})
        return snapshot.values.get("messages", [])

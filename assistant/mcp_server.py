"""Expose the assistant's capabilities as an MCP server.

Any MCP client (Claude Desktop, IDEs, other agents) can then use this assistant's memory,
documents, tasks, reminders and sandboxed skills - and `ask_assistant` runs the full agent.

    python -m assistant mcp-server                    # stdio (for desktop clients)
    python -m assistant.mcp_server --http --port 8765 # streamable HTTP on localhost
"""
from __future__ import annotations

import argparse
import json

from mcp.server.fastmcp import FastMCP

from .runtime import Runtime

mcp = FastMCP("atlas-assistant")
_rt: Runtime | None = None
_assistant = None


def rt() -> Runtime:
    global _rt
    if _rt is None:
        # No scheduler here: this process cannot show a notification, and firing would mark
        # reminders as delivered. The chat process picks them up via its periodic sync.
        _rt = Runtime.create(start_scheduler=False)
    return _rt


def _j(o) -> str:
    return json.dumps(o, ensure_ascii=False, default=str, indent=1)


# ------------------------------------------------------------------ memory
@mcp.tool()
def remember(content: str, kind: str = "fact", importance: float = 0.5) -> str:
    """Store a fact/preference/episode about the user in long-term memory."""
    mid, created = rt().memory.add(content, kind, importance)
    return f"{'saved' if created else 'updated'} memory #{mid}"


@mcp.tool()
def recall(query: str, k: int = 5) -> str:
    """Semantic search of the assistant's long-term memory."""
    return "\n".join(h.render() for h in rt().memory.search(query, k)) or "no matches"


# --------------------------------------------------------------- documents
@mcp.tool()
def search_documents(query: str, k: int = 4) -> str:
    """Semantic search over the user's indexed local documents."""
    return "\n\n---\n\n".join(h.render() for h in rt().documents.search(query, k)) or "no matches"


@mcp.tool()
def ingest_document(path: str) -> str:
    """Index a local file so it becomes searchable."""
    return _j(rt().documents.ingest(path))


# ------------------------------------------------------------ tasks/reminders
@mcp.tool()
def add_task(title: str, notes: str = "", priority: str = "medium", due: str = "") -> str:
    """Add a to-do item."""
    return f"task #{rt().tasks.add(title, notes, priority, due or None)}"


@mcp.tool()
def list_tasks(include_done: bool = False) -> str:
    """List to-do items."""
    return _j(rt().tasks.list(include_done=include_done))


@mcp.tool()
def schedule_reminder(text: str, when: str = "", cron: str = "") -> str:
    """Schedule a reminder: `when` = ISO datetime (one-off) or `cron` = crontab string (recurring)."""
    return _j(rt().scheduler.add(text, when or None, cron or None))


@mcp.tool()
def list_reminders() -> str:
    """List pending reminders."""
    return _j(rt().scheduler.list())


# ------------------------------------------------------------------ skills
@mcp.tool()
def list_skills() -> str:
    """List installed sandboxed skills."""
    return _j(rt().skills.list())


@mcp.tool()
def run_skill(name: str, params: dict | None = None) -> str:
    """Run a sandboxed skill with the given parameters."""
    return _j(rt().skills.run(name, params or {}).to_dict())


# ------------------------------------------------------------ full agent
@mcp.tool()
async def ask_assistant(message: str, thread_id: str = "mcp") -> str:
    """Send a request to the full planning agent (uses all tools; sensitive actions are refused
    automatically because no human is present to approve them)."""
    global _assistant
    if _assistant is None:
        from .agent import Assistant

        _assistant = Assistant(runtime=rt(), use_mcp=False)  # avoid recursive MCP loading
        await _assistant.start()
    return await _assistant.chat(message, thread_id, approver=lambda calls: False)


@mcp.resource("assistant://memories")
def memories_resource() -> str:
    """All stored memories."""
    return _j(rt().memory.list(limit=500))


@mcp.resource("assistant://tasks")
def tasks_resource() -> str:
    """Open tasks."""
    return _j(rt().tasks.list())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--http", action="store_true", help="serve streamable HTTP instead of stdio")
    parser.add_argument("--port", type=int, default=8765)
    args, _ = parser.parse_known_args()
    if args.http:
        mcp.settings.host = "127.0.0.1"
        mcp.settings.port = args.port
        mcp.run(transport="streamable-http")
    else:
        mcp.run()


if __name__ == "__main__":
    main()

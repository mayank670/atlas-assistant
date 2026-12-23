"""Load external tools from MCP servers listed in mcp_servers.json.

Format (same shape as Claude Desktop's config; `transport` defaults to stdio):
{
  "mcpServers": {
    "filesystem": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "D:/notes"]},
    "remote":     {"transport": "streamable_http", "url": "http://localhost:8000/mcp"},
    "disabled-one": {"command": "...", "disabled": true}
  }
}
"""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

from langchain_core.tools import BaseTool

log = logging.getLogger(__name__)


def load_mcp_config(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    servers = raw.get("mcpServers", raw)
    out = {}
    for name, cfg in servers.items():
        if cfg.get("disabled"):
            continue
        cfg = {k: v for k, v in cfg.items() if k not in ("disabled", "description")}
        cfg.setdefault("transport", "stdio" if "command" in cfg else "streamable_http")
        out[name] = cfg
    return out


async def load_mcp_tools(path: Path, timeout: float = 30.0) -> tuple[list[BaseTool], dict[str, str]]:
    """Return (tools, status-per-server). One failing server never blocks the others."""
    config = load_mcp_config(path)
    if not config:
        return [], {}
    from langchain_mcp_adapters.client import MultiServerMCPClient

    tools: list[BaseTool] = []
    status: dict[str, str] = {}
    for name, cfg in config.items():
        try:
            client = MultiServerMCPClient({name: cfg})
            server_tools = await asyncio.wait_for(client.get_tools(), timeout)
            for t in server_tools:  # namespace to avoid collisions with built-ins
                t.name = f"{name}__{t.name}"
            tools.extend(server_tools)
            status[name] = f"ok ({len(server_tools)} tools)"
        except asyncio.TimeoutError:
            status[name] = f"failed: no response within {timeout:.0f}s"
            log.warning("MCP server %s timed out", name)
        except Exception as exc:
            status[name] = f"failed: {exc.__class__.__name__}: {exc}"
            log.warning("MCP server %s failed to load: %s", name, exc)
    return tools, status

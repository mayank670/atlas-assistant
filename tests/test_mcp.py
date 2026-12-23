import json
import sys

from assistant import mcp_server
from assistant.config import PROJECT_ROOT
from assistant.mcp_client import load_mcp_config, load_mcp_tools


async def test_mcp_server_tools(runtime):
    mcp_server._rt = runtime
    try:
        names = {t.name for t in await mcp_server.mcp.list_tools()}
        assert {"remember", "recall", "search_documents", "add_task", "schedule_reminder",
                "run_skill", "ask_assistant"} <= names

        await mcp_server.mcp.call_tool("remember", {"content": "The user prefers tea over coffee"})
        out = await mcp_server.mcp.call_tool("recall", {"query": "drink preference"})
        assert "tea" in json.dumps(out, default=str)

        out = await mcp_server.mcp.call_tool("run_skill", {"name": "unit_convert", "params": {
            "value": 1, "from_unit": "mi", "to_unit": "km"}})
        assert "1.609344" in json.dumps(out, default=str)
    finally:
        mcp_server._rt = None


def test_mcp_config_parsing(tmp_path):
    cfg = tmp_path / "m.json"
    cfg.write_text(json.dumps({"mcpServers": {
        "a": {"command": "x", "args": []},
        "b": {"url": "http://localhost:1/mcp"},
        "c": {"command": "y", "disabled": True}}}))
    parsed = load_mcp_config(cfg)
    assert parsed["a"]["transport"] == "stdio" and parsed["b"]["transport"] == "streamable_http"
    assert "c" not in parsed


async def test_mcp_client_round_trip_against_own_server(tmp_path, settings):
    """Spawn our own MCP server over stdio and load its tools through the MCP client adapter."""
    cfg = tmp_path / "servers.json"
    cfg.write_text(json.dumps({"mcpServers": {"atlas": {
        "command": sys.executable, "args": ["-m", "assistant.mcp_server"],
        "cwd": str(PROJECT_ROOT),
        "env": {"ASSISTANT_DATA_DIR": str(settings.data_dir), "ASSISTANT_EMBED_PROVIDER": "hash",
                "ASSISTANT_SKILLS_DIR": str(settings.skills_dir),
                "ASSISTANT_WORKSPACE_DIR": str(settings.workspace_dir),
                "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")}}}}))
    tools, status = await load_mcp_tools(cfg)
    assert status["atlas"].startswith("ok"), status
    by_name = {t.name: t for t in tools}
    assert "atlas__add_task" in by_name
    out = await by_name["atlas__run_skill"].ainvoke({"name": "date_calc",
                                                      "params": {"op": "weekday", "date": "2026-12-25"}})
    assert "Friday" in str(out)

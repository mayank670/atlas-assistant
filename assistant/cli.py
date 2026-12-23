"""Interactive terminal UI.

    python -m assistant                 chat (default thread)
    python -m assistant --thread work   separate conversation thread
    python -m assistant --verbose       show plan, tool calls and node transitions
    python -m assistant ingest PATH     index a file or folder
    python -m assistant doctor          check the installation (Ollama, models, sandbox)
    python -m assistant reindex         re-embed everything after changing embedding model
    python -m assistant mcp-server      expose the assistant as an MCP server (stdio)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Confirm
from rich.table import Table

console = Console()

HELP = """[bold]Commands[/bold]
  /help              this help
  /tasks             open tasks             /reminders   pending reminders
  /memories          stored memories        /forget ID   delete a memory
  /docs              indexed documents      /ingest PATH index a file/folder
  /skills            installed skills       /tools       all tools (incl. MCP)
  /thread NAME       switch conversation    /verbose     toggle trace
  /quit"""


def notify(reminder: dict) -> None:
    console.print(Panel(f"[bold]{reminder['text']}[/bold]", title=f"Reminder #{reminder['id']}",
                        border_style="yellow"))
    console.bell()


def approve(calls: list[dict]) -> dict[str, bool]:
    decisions = {}
    for c in calls:
        args = json.dumps(c["args"], indent=1, ensure_ascii=False)
        if len(args) > 1500:
            args = args[:1500] + "\n..."
        console.print(Panel(args, title=f"Approval needed: {c['name']}", border_style="red"))
        decisions[c["id"]] = Confirm.ask("Allow this action?", default=False)
    return decisions


def table(rows: list[dict], title: str, cols: list[str] | None = None) -> None:
    if not rows:
        console.print(f"[dim]No {title.lower()}.[/dim]")
        return
    cols = cols or list(rows[0].keys())
    t = Table(title=title, show_lines=False)
    for c in cols:
        t.add_column(c)
    for r in rows:
        t.add_row(*(("" if r.get(c) is None else str(r.get(c)))[:80] for c in cols))
    console.print(t)


def trace(node: str, data: dict) -> None:
    if node == "planner" and len(data.get("plan", [])) > 1:
        console.print("[cyan]Plan:[/cyan]\n" + "\n".join(f"  {i + 1}. {p}" for i, p in enumerate(data["plan"])))
    elif node == "executor":
        for m in data.get("messages", []):
            for c in getattr(m, "tool_calls", []) or []:
                console.print(f"[magenta]-> {c['name']}[/magenta] [dim]{json.dumps(c['args'], ensure_ascii=False)[:200]}[/dim]")
    elif node == "tools":
        for m in data.get("messages", []):
            console.print(f"[dim]<- {m.name}: {str(m.content)[:200]}[/dim]")
    elif node == "reflect" and data.get("plan"):
        console.print("[yellow]Reflection added steps:[/yellow] " + "; ".join(data["plan"][-3:]))
    elif node == "advance_step":
        console.print(f"[dim]step {data.get('step')} done[/dim]")


async def repl(thread: str, verbose: bool) -> None:
    from .agent import Assistant

    async with Assistant(notifier=notify) as bot:
        rt = bot.runtime
        s = bot.settings
        console.print(Panel.fit(
            f"[bold]Atlas[/bold] - local personal assistant\nmodel: {s.llm_provider}/{s.llm_model}   "
            f"embeddings: {type(rt.embedder).__name__}   tools: {len(bot.tools)}   thread: {thread}\n"
            + "".join(f"MCP {k}: {v}\n" for k, v in bot.mcp_status.items())
            + "Type /help for commands.", border_style="blue"))
        while True:
            try:
                text = (await asyncio.to_thread(console.input, "[bold green]you> [/bold green]")).strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text:
                continue
            if text.startswith("/"):
                try:
                    keep, thread, verbose = handle_command(text, bot, thread, verbose)
                except Exception as exc:  # a bad path or id must not end the session
                    console.print(f"[red]{exc.__class__.__name__}: {exc}[/red]")
                    keep = True
                if not keep:
                    break
                continue
            status = console.status("[dim]thinking...[/dim]")

            async def approver(calls):
                status.stop()  # the spinner would garble the prompt
                try:
                    return await asyncio.to_thread(approve, calls)
                finally:
                    if not verbose:
                        status.start()

            try:
                if not verbose:
                    status.start()
                try:
                    answer = await bot.chat(text, thread, approver=approver,
                                            on_event=trace if verbose else None)
                finally:
                    status.stop()
                console.print(Panel(Markdown(answer or "_(no answer)_"), title="Atlas", border_style="blue"))
            except Exception as exc:
                console.print(f"[red]Error: {exc.__class__.__name__}: {exc}[/red]")
                if "Connection" in exc.__class__.__name__ or "connect" in str(exc).lower():
                    console.print("[yellow]Is Ollama running? Start it with `ollama serve` and pull the model "
                                  f"(`ollama pull {s.llm_model}`).[/yellow]")


def handle_command(text: str, bot, thread: str, verbose: bool) -> tuple[bool, str, bool]:
    """Run a /command. Returns (keep_running, thread, verbose)."""
    from pathlib import Path

    rt = bot.runtime
    cmd, _, arg = text[1:].partition(" ")
    arg = arg.strip()
    if cmd in ("quit", "exit", "q"):
        return False, thread, verbose
    if cmd == "help":
        console.print(HELP)
    elif cmd == "tasks":
        table(rt.tasks.list(), "Tasks", ["id", "title", "status", "priority", "due"])
    elif cmd == "reminders":
        table(rt.scheduler.list(), "Reminders", ["id", "text", "run_at", "cron", "next_run"])
    elif cmd == "memories":
        table(rt.memory.list(), "Memories", ["id", "kind", "content", "importance"])
    elif cmd == "forget":
        if not arg.isdigit():
            console.print("Usage: /forget ID   (see /memories for ids)")
        else:
            console.print("Deleted." if rt.memory.delete(int(arg)) else f"No memory #{arg}.")
    elif cmd == "docs":
        table(rt.documents.list(), "Documents")
    elif cmd == "ingest":
        if not arg:
            console.print("Usage: /ingest PATH")
        else:
            path = Path(arg.strip('"'))
            table(rt.documents.ingest_dir(path) if path.is_dir() else [rt.documents.ingest(path)], "Ingested")
    elif cmd == "skills":
        table(rt.skills.list(), "Skills", ["name", "description", "network"])
        for name, err in rt.skills.errors.items():
            console.print(f"[red]skill {name} failed to load: {err}[/red]")
    elif cmd == "tools":
        console.print(", ".join(t.name for t in bot.tools))
    elif cmd == "thread":
        if not arg:
            console.print(f"Current thread: [bold]{thread}[/bold]. Usage: /thread NAME")
        else:
            thread = arg
            console.print(f"Switched to thread [bold]{thread}[/bold].")
    elif cmd == "verbose":
        verbose = not verbose
        console.print(f"verbose = {verbose}")
    else:
        console.print(f"Unknown command /{cmd}. Type /help")
    return True, thread, verbose


def doctor() -> int:
    """Check the installation and print what to fix. Returns the number of problems."""
    import json as _json
    import shutil
    import urllib.request

    from .config import get_settings
    from .runtime import Runtime

    s = get_settings()
    problems = 0

    def line(ok: bool, what: str, fix: str = "") -> None:
        nonlocal problems
        problems += 0 if ok else 1
        console.print(f"[{'green' if ok else 'red'}]{'OK ' if ok else 'FIX'}[/] {what}" + (f"\n    -> {fix}" if not ok and fix else ""))

    line(sys.version_info >= (3, 11), f"Python {sys.version.split()[0]}", "Install Python 3.11 or newer")
    if s.llm_provider == "ollama":
        try:
            with urllib.request.urlopen(f"{s.llm_base_url}/api/tags", timeout=3) as r:
                names = {m["name"] for m in _json.load(r).get("models", [])}
            line(True, f"Ollama reachable at {s.llm_base_url}")
            has = lambda m: m in names or f"{m}:latest" in names
            line(has(s.llm_model), f"chat model {s.llm_model}", f"ollama pull {s.llm_model}")
            if s.embed_provider == "ollama":
                line(has(s.embed_model), f"embedding model {s.embed_model}", f"ollama pull {s.embed_model}")
        except Exception as exc:
            line(False, f"Ollama not reachable at {s.llm_base_url} ({exc.__class__.__name__})",
                 "Install from https://ollama.com/download and start the Ollama app (or `ollama serve`)")
    else:
        console.print(f"[dim]--  LLM provider {s.llm_provider} at {s.llm_base_url} (not checked)[/dim]")

    rt = Runtime.create(start_scheduler=False)
    try:
        emb = type(rt.embedder).__name__
        line(emb != "HashEmbedder" or s.embed_provider == "hash", f"embeddings: {emb} (dim {rt.embedder.dim})",
             "Using the offline fallback; semantic search is weaker until the embedding model is available")
        r = rt.sandbox.run_code("RESULT = sum(range(10))")
        line(r.ok and r.result == 45, "sandbox runs code", r.error or "")
        blocked = rt.sandbox.run_code("import socket\nsocket.create_connection(('1.1.1.1', 53))")
        line(not blocked.ok and "network" in (blocked.error or ""), "sandbox blocks network")
        line(not rt.skills.errors, f"{len(rt.skills.skills)} skills loaded",
             "; ".join(f"{k}: {v}" for k, v in rt.skills.errors.items()))
        console.print(f"[dim]--  data: {s.data_dir}  |  {rt.memory.count()} memories, "
                      f"{len(rt.documents.list())} documents, {len(rt.tasks.list())} open tasks[/dim]")
    finally:
        rt.close()
    if s.sandbox_backend == "docker":
        line(shutil.which("docker") is not None, "docker available for the sandbox", "Install Docker Desktop")
    from .mcp_client import load_mcp_config
    servers = load_mcp_config(s.mcp_config)
    console.print(f"[dim]--  MCP servers enabled: {', '.join(servers) or 'none'}[/dim]")
    console.print("[bold green]All good.[/bold green]" if not problems else f"[bold red]{problems} problem(s) to fix.[/bold red]")
    return problems


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="assistant", description="Local autonomous personal assistant")
    parser.add_argument("command", nargs="?", default="chat", choices=["chat", "ingest", "reindex", "doctor", "mcp-server"])
    parser.add_argument("path", nargs="?")
    parser.add_argument("--thread", default="default")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--log", default="WARNING")
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log.upper(), format="%(levelname)s %(name)s: %(message)s",
                        stream=sys.stderr)

    if args.command == "doctor":
        sys.exit(1 if doctor() else 0)
    elif args.command == "mcp-server":
        from .mcp_server import main as serve
        serve()
    elif args.command == "reindex":
        from .runtime import Runtime
        rt = Runtime.create(start_scheduler=False)
        n = rt.reindex()
        console.print(f"Re-embedded {n} memories/chunks with {type(rt.embedder).__name__} (dim {rt.embedder.dim}).")
        rt.close()
    elif args.command == "ingest":
        from pathlib import Path

        from .runtime import Runtime
        if not args.path:
            parser.error("ingest needs a PATH")
        rt = Runtime.create(start_scheduler=False)
        p = Path(args.path)
        try:
            table(rt.documents.ingest_dir(p) if p.is_dir() else [rt.documents.ingest(p)], "Ingested")
        except (OSError, ValueError) as exc:
            console.print(f"[red]{exc.__class__.__name__}: {exc}[/red]")
            sys.exit(1)
        finally:
            rt.close()
    else:
        asyncio.run(repl(args.thread, args.verbose))

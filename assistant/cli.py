"""Interactive terminal UI.

    python -m assistant                 chat (default thread)
    python -m assistant --thread work   separate conversation thread
    python -m assistant --verbose       show plan, tool calls and node transitions
    python -m assistant ingest PATH     index a file or folder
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
                cmd, _, arg = text[1:].partition(" ")
                arg = arg.strip()
                if cmd in ("quit", "exit", "q"):
                    break
                elif cmd == "help":
                    console.print(HELP)
                elif cmd == "tasks":
                    table(rt.tasks.list(), "Tasks", ["id", "title", "status", "priority", "due"])
                elif cmd == "reminders":
                    table(rt.scheduler.list(), "Reminders", ["id", "text", "run_at", "cron", "next_run"])
                elif cmd == "memories":
                    table(rt.memory.list(), "Memories", ["id", "kind", "content", "importance"])
                elif cmd == "forget" and arg.isdigit():
                    console.print("Deleted." if rt.memory.delete(int(arg)) else "Not found.")
                elif cmd == "docs":
                    table(rt.documents.list(), "Documents")
                elif cmd == "ingest" and arg:
                    from pathlib import Path
                    p = Path(arg.strip('"'))
                    res = rt.documents.ingest_dir(p) if p.is_dir() else [rt.documents.ingest(p)]
                    table(res, "Ingested")
                elif cmd == "skills":
                    table(rt.skills.list(), "Skills", ["name", "description", "network"])
                    for name, err in rt.skills.errors.items():
                        console.print(f"[red]skill {name} failed to load: {err}[/red]")
                elif cmd == "tools":
                    console.print(", ".join(t.name for t in bot.tools))
                elif cmd == "thread" and arg:
                    thread = arg
                    console.print(f"Switched to thread [bold]{thread}[/bold].")
                elif cmd == "verbose":
                    verbose = not verbose
                    console.print(f"verbose = {verbose}")
                else:
                    console.print("Unknown command. /help")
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="assistant", description="Local autonomous personal assistant")
    parser.add_argument("command", nargs="?", default="chat", choices=["chat", "ingest", "reindex", "mcp-server"])
    parser.add_argument("path", nargs="?")
    parser.add_argument("--thread", default="default")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--log", default="WARNING")
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log.upper(), format="%(levelname)s %(name)s: %(message)s",
                        stream=sys.stderr)

    if args.command == "mcp-server":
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
        table(rt.documents.ingest_dir(p) if p.is_dir() else [rt.documents.ingest(p)], "Ingested")
        rt.close()
    else:
        asyncio.run(repl(args.thread, args.verbose))

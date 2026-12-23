"""LangChain tools exposed to the agent. Each is a thin, typed wrapper around a Runtime service."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from langchain_core.tools import BaseTool, tool

from .runtime import Runtime

MAX_READ = 15_000


def _j(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str, indent=1)


def _safe_path(rt: Runtime, rel: str) -> Path:
    """Resolve a path inside the workspace; refuse anything that escapes it."""
    root = rt.settings.workspace_dir.resolve()
    p = (root / rel).resolve()
    if p != root and root not in p.parents:
        raise PermissionError(f"'{rel}' is outside the workspace ({root})")
    return p


def _as_object(value) -> tuple[dict, str | None]:
    """Accept a dict, or a JSON string of one (some models stringify nested arguments)."""
    if value is None or value == "":
        return {}, None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            return {}, f"Expected a JSON object, got invalid JSON: {exc}"
    if not isinstance(value, dict):
        return {}, f"Expected an object, got {type(value).__name__}"
    return value, None


def build_tools(rt: Runtime) -> list[BaseTool]:
    # ---------------------------------------------------------------- memory
    @tool
    def remember(content: str, kind: str = "fact", importance: float = 0.5) -> str:
        """Save something to long-term memory so it is available in future conversations.
        kind: fact | preference | episode | instruction. importance: 0.0-1.0."""
        mid, created = rt.memory.add(content, kind, importance)
        return f"{'Saved' if created else 'Updated existing'} memory #{mid}."

    @tool
    def recall(query: str, k: int = 5) -> str:
        """Semantic search over long-term memory (facts, preferences, past events about the user)."""
        hits = rt.memory.search(query, k)
        return "\n".join(h.render() for h in hits) or "No relevant memories."

    @tool
    def list_memories(kind: str = "") -> str:
        """List stored memories, newest first. Optionally filter by kind."""
        return _j(rt.memory.list(kind or None)) if rt.memory.count() else "Memory is empty."

    @tool
    def delete_memory(memory_id: int) -> str:
        """Permanently delete a memory by id (use when the user asks to forget something)."""
        return "Deleted." if rt.memory.delete(memory_id) else f"No memory #{memory_id}."

    # ------------------------------------------------------------- documents
    @tool
    def ingest_document(path: str) -> str:
        """Index a local file (pdf, docx, txt, md, html, csv, json, code) or a whole folder so it
        can be searched. Relative paths are resolved against the workspace."""
        p = Path(path).expanduser()
        if not p.is_absolute():
            p = rt.settings.workspace_dir / p
        if p.is_dir():
            return _j(rt.documents.ingest_dir(p))
        return _j(rt.documents.ingest(p))

    @tool
    def search_documents(query: str, k: int = 4, doc_name: str = "") -> str:
        """Semantic search across indexed documents. Returns the most relevant passages with
        their source. Optionally restrict to documents whose name contains doc_name."""
        hits = rt.documents.search(query, k, doc_name or None)
        return "\n\n---\n\n".join(h.render() for h in hits) or "No matching passages (is anything indexed?)."

    @tool
    def list_documents() -> str:
        """List all indexed documents with their ids."""
        return _j(rt.documents.list()) or "No documents indexed."

    @tool
    def read_document(doc_id: int) -> str:
        """Return the full text (truncated) of an indexed document - useful for summarising it."""
        return rt.documents.get_text(doc_id) or f"No document #{doc_id}."

    @tool
    def delete_document(doc_id: int) -> str:
        """Remove a document and its passages from the index."""
        return "Deleted." if rt.documents.delete(doc_id) else f"No document #{doc_id}."

    # ----------------------------------------------------------------- tasks
    @tool
    def add_task(title: str, notes: str = "", priority: str = "medium", due: str = "") -> str:
        """Add an item to the user's to-do list. priority: low|medium|high. due: ISO date/time or empty."""
        return f"Task #{rt.tasks.add(title, notes, priority, due or None)} added."

    @tool
    def update_task(task_id: int, status: str = "", title: str = "", notes: str = "",
                    priority: str = "", due: str = "") -> str:
        """Update a task. status: todo | in_progress | done | cancelled. Empty fields stay unchanged."""
        ok = rt.tasks.update(task_id, status=status or None, title=title or None, notes=notes or None,
                             priority=priority or None, due=due or None)
        return "Updated." if ok else f"Nothing changed (task #{task_id} missing or no fields given)."

    @tool
    def list_tasks(status: str = "", include_done: bool = False) -> str:
        """List to-do items ordered by priority and due date."""
        return _j(rt.tasks.list(status or None, include_done)) or "No tasks."

    # ------------------------------------------------------------ scheduling
    @tool
    def get_current_time() -> str:
        """Current local date, time, weekday and timezone."""
        now = datetime.now().astimezone()
        return now.strftime("%A %Y-%m-%d %H:%M:%S %Z (UTC%z)")

    @tool
    def schedule_reminder(text: str, when: str = "", cron: str = "") -> str:
        """Schedule a reminder. Give EITHER `when` as an absolute ISO-8601 local datetime
        (e.g. 2026-12-24T09:00) for a one-off, OR `cron` as a 5-field crontab string
        (minute hour day month weekday, e.g. '0 8 * * mon-fri') for a recurring one.
        Convert relative times ('in 2 hours', 'tomorrow 9am') to absolute first using get_current_time."""
        row = rt.scheduler.add(text, when or None, cron or None)
        return f"Reminder #{row['id']} scheduled: {_j(row)}"

    @tool
    def list_reminders(include_done: bool = False) -> str:
        """List scheduled reminders and their next run time."""
        return _j(rt.scheduler.list(include_done)) or "No reminders."

    @tool
    def cancel_reminder(reminder_id: int) -> str:
        """Cancel a pending reminder by id."""
        return "Cancelled." if rt.scheduler.cancel(reminder_id) else f"No pending reminder #{reminder_id}."

    # -------------------------------------------------------------- workspace
    @tool
    def list_workspace(subdir: str = "") -> str:
        """List files in the assistant's workspace folder (the only place it may read/write files)."""
        base = _safe_path(rt, subdir)
        if not base.exists():
            return "Folder does not exist."
        items = [f"{'[dir] ' if p.is_dir() else ''}{p.relative_to(rt.settings.workspace_dir.resolve())}"
                 for p in sorted(base.iterdir())]
        return "\n".join(items) or "(empty)"

    @tool
    def read_file(path: str) -> str:
        """Read a text file from the workspace."""
        p = _safe_path(rt, path)
        text = p.read_text(encoding="utf-8", errors="replace")
        return text[:MAX_READ] + ("\n...[truncated]" if len(text) > MAX_READ else "")

    @tool
    def write_file(path: str, content: str, append: bool = False) -> str:
        """Create or overwrite (or append to) a text file in the workspace."""
        p = _safe_path(rt, path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a" if append else "w", encoding="utf-8") as fh:
            fh.write(content)
        return f"Wrote {len(content)} chars to {p.relative_to(rt.settings.workspace_dir.resolve())}."

    # ----------------------------------------------------------------- skills
    @tool
    def list_skills() -> str:
        """List installed sandboxed skills with their parameters."""
        return _j(rt.skills.list()) or "No skills installed."

    @tool
    def run_skill(name: str, params: dict | str | None = None) -> str:
        """Run an installed skill inside the sandbox. `params` is an object with the skill's
        parameters, e.g. {"value": 5, "from_unit": "km", "to_unit": "mi"} (see list_skills)."""
        params, err = _as_object(params)
        if err:
            return err
        res = rt.skills.run(name, params)
        return _j({k: v for k, v in res.to_dict().items() if v not in (None, "", [])})

    @tool
    def run_python(code: str) -> str:
        """Execute a Python snippet in the sandbox (stdlib only, no network, no files outside its
        temp dir, time-limited). Use print() or set RESULT. Good for maths, data wrangling, dates."""
        res = rt.sandbox.run_code(code, policy=rt.skills.default_policy)
        return _j({k: v for k, v in res.to_dict().items() if v not in (None, "", [])})

    @tool
    def create_skill(name: str, description: str, code: str, parameters: dict | str | None = None) -> str:
        """Create a new reusable sandboxed skill. `code` must define run(params: dict) returning
        JSON-serialisable data, using only the standard library. `parameters` is a JSON schema
        like {"type":"object","properties":{"x":{"type":"number"}},"required":["x"]}."""
        schema, err = _as_object(parameters)
        if err:
            return err
        skill = rt.skills.create(name, description, code, schema or {"type": "object", "properties": {}})
        return f"Skill '{skill.name}' created. Test it with run_skill."

    return [remember, recall, list_memories, delete_memory,
            ingest_document, search_documents, list_documents, read_document, delete_document,
            add_task, update_task, list_tasks,
            get_current_time, schedule_reminder, list_reminders, cancel_reminder,
            list_workspace, read_file, write_file,
            list_skills, run_skill, run_python, create_skill]

"""Persistent to-do / task list."""
from __future__ import annotations

from .db import Database, now_iso

STATUSES = ("todo", "in_progress", "done", "cancelled")
PRIORITIES = ("low", "medium", "high")


class TaskStore:
    def __init__(self, db: Database):
        self.db = db

    def add(self, title: str, notes: str = "", priority: str = "medium", due: str | None = None) -> int:
        priority = priority if priority in PRIORITIES else "medium"
        cur = self.db.execute(
            "INSERT INTO tasks(title, notes, priority, due, created_at) VALUES (?,?,?,?,?)",
            (title.strip(), notes, priority, due or None, now_iso()),
        )
        return cur.lastrowid

    def update(self, task_id: int, **fields) -> bool:
        allowed = {k: v for k, v in fields.items()
                   if k in {"title", "notes", "status", "priority", "due"} and v is not None}
        if "status" in allowed and allowed["status"] not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        if not allowed:
            return False
        if allowed.get("status") == "done":
            allowed["completed_at"] = now_iso()
        sets = ", ".join(f"{k}=?" for k in allowed)
        return self.db.execute(f"UPDATE tasks SET {sets} WHERE id=?",
                               (*allowed.values(), task_id)).rowcount > 0

    def list(self, status: str | None = None, include_done: bool = False) -> list[dict]:
        sql = "SELECT * FROM tasks"
        params: tuple = ()
        if status:
            sql += " WHERE status=?"
            params = (status,)
        elif not include_done:
            sql += " WHERE status IN ('todo','in_progress')"
        sql += (" ORDER BY CASE priority WHEN 'high' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END,"
                " COALESCE(due, '9999') , id")
        return [dict(r) for r in self.db.query(sql, params)]

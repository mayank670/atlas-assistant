"""Scheduling: persistent one-off and recurring reminders driven by APScheduler.

Reminders live in SQLite (the source of truth); on start-up every pending reminder is
re-registered with APScheduler, so they survive restarts without pickled job stores.
A periodic sync picks up reminders added or cancelled by other processes (e.g. the MCP
server), and each firing is claimed atomically in SQLite so a reminder is delivered once.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Callable

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from apscheduler.triggers.interval import IntervalTrigger

from .db import Database, now_iso

log = logging.getLogger(__name__)
Notifier = Callable[[dict], None]


def parse_when(when: str) -> datetime:
    """Parse ISO-8601 (e.g. 2026-12-24T09:00 or 2026-12-24 09:00). Naive times are local."""
    dt = datetime.fromisoformat(when.strip().replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.astimezone()


class ReminderScheduler:
    def __init__(self, db: Database, notifier: Notifier | None = None, sync_seconds: int = 30):
        self.db = db
        self.sync_seconds = sync_seconds
        self.notifiers: list[Notifier] = [notifier] if notifier else []
        self._sched = BackgroundScheduler()
        self._started = False

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        if self._started:
            return
        self._sched.start()
        self._started = True
        for row in self.db.query("SELECT * FROM reminders WHERE status='pending'"):
            self._register(dict(row), catch_up=True)
        self._sched.add_job(self.sync, IntervalTrigger(seconds=self.sync_seconds), id="sync",
                            replace_existing=True, coalesce=True, max_instances=1)

    def sync(self) -> None:
        """Reconcile APScheduler jobs with the database (changes made by other processes)."""
        if not self._started:
            return
        pending = {r["id"]: dict(r) for r in self.db.query("SELECT * FROM reminders WHERE status='pending'")}
        for job in self._sched.get_jobs():
            if job.id.startswith("reminder-") and int(job.id.split("-")[1]) not in pending:
                job.remove()
        for rid, row in pending.items():
            if self._sched.get_job(self._job_id(rid)) is None:
                self._register(row, catch_up=True)

    def shutdown(self) -> None:
        if self._started:
            self._sched.shutdown(wait=False)
            self._started = False

    def add_notifier(self, fn: Notifier) -> None:
        self.notifiers.append(fn)

    # -- API ---------------------------------------------------------------
    def add(self, text: str, when: str | None = None, cron: str | None = None) -> dict:
        if bool(when) == bool(cron):
            raise ValueError("Give exactly one of `when` (ISO datetime) or `cron` (crontab string)")
        run_at = None
        if when:
            dt = parse_when(when)
            if dt <= datetime.now().astimezone():
                raise ValueError(f"{dt.isoformat()} is in the past")
            run_at = dt.isoformat(timespec="seconds")
        else:
            CronTrigger.from_crontab(cron)  # validate early
        cur = self.db.execute(
            "INSERT INTO reminders(text, run_at, cron, created_at) VALUES (?,?,?,?)",
            (text, run_at, cron, now_iso()),
        )
        row = dict(self.db.query("SELECT * FROM reminders WHERE id=?", (cur.lastrowid,))[0])
        if self._started:
            self._register(row)
        return row

    def cancel(self, reminder_id: int) -> bool:
        ok = self.db.execute("UPDATE reminders SET status='cancelled' WHERE id=? AND status='pending'",
                             (reminder_id,)).rowcount > 0
        job = self._sched.get_job(self._job_id(reminder_id)) if self._started else None
        if job:
            job.remove()
        return ok

    def list(self, include_done: bool = False) -> list[dict]:
        sql = "SELECT * FROM reminders" + ("" if include_done else " WHERE status='pending'")
        rows = [dict(r) for r in self.db.query(sql + " ORDER BY COALESCE(run_at, '9999'), id")]
        for r in rows:
            job = self._sched.get_job(self._job_id(r["id"])) if self._started else None
            r["next_run"] = job.next_run_time.isoformat(timespec="seconds") if job and job.next_run_time else None
        return rows

    def upcoming(self, limit: int = 5) -> list[dict]:
        rows = [r for r in self.list() if r.get("next_run") or r.get("run_at")]
        rows.sort(key=lambda r: r.get("next_run") or r.get("run_at") or "9999")
        return rows[:limit]

    # -- internals ---------------------------------------------------------
    @staticmethod
    def _job_id(reminder_id: int) -> str:
        return f"reminder-{reminder_id}"

    def _register(self, row: dict, catch_up: bool = False) -> None:
        if row["cron"]:
            trigger = CronTrigger.from_crontab(row["cron"])
        else:
            run_at = parse_when(row["run_at"])
            if run_at <= datetime.now().astimezone():
                if catch_up:  # missed while the assistant was offline: deliver now
                    self._fire(row["id"])
                return
            trigger = DateTrigger(run_date=run_at)
        self._sched.add_job(self._fire, trigger, args=[row["id"]], id=self._job_id(row["id"]),
                            replace_existing=True, misfire_grace_time=3600)

    def _fire(self, reminder_id: int) -> None:
        rows = self.db.query("SELECT * FROM reminders WHERE id=?", (reminder_id,))
        if not rows or rows[0]["status"] != "pending":
            return
        row = dict(rows[0])
        # Atomic claim: only one process (or one duplicate trigger) gets to deliver this firing.
        if row["cron"]:
            recent = (datetime.now().astimezone() - timedelta(seconds=50)).isoformat(timespec="seconds")
            claimed = self.db.execute(
                "UPDATE reminders SET last_fired=? WHERE id=? AND status='pending' "
                "AND (last_fired IS NULL OR last_fired < ?)", (now_iso(), reminder_id, recent)).rowcount
        else:
            claimed = self.db.execute(
                "UPDATE reminders SET status='fired', last_fired=? WHERE id=? AND status='pending'",
                (now_iso(), reminder_id)).rowcount
        if not claimed:
            return
        for fn in self.notifiers:
            try:
                fn(row)
            except Exception:  # a broken notifier must not kill the scheduler thread
                log.exception("reminder notifier failed")

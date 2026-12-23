import time
from datetime import datetime, timedelta

import pytest

from assistant.documents import chunk_text


# ------------------------------------------------------------------ memory
def test_memory_add_search_dedup_delete(runtime):
    mem = runtime.memory
    a, created = mem.add("The user's favourite programming language is Python", "preference", 0.8)
    assert created
    mem.add("The user lives in Pune, India", "fact")
    mem.add("The user has a dentist appointment every six months", "fact")

    hits = mem.search("which programming language does the user like?")
    assert hits and hits[0].id == a

    b, created = mem.add("The user's favourite programming language is Python.", "preference")
    assert b == a and not created  # near-duplicate updates instead of inserting
    assert mem.count() == 3

    assert mem.delete(a) and mem.count() == 2


def test_memory_rejects_empty(runtime):
    with pytest.raises(ValueError):
        runtime.memory.add("   ")


# --------------------------------------------------------------- documents
def test_chunking_overlap_and_size():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(20))
    chunks = chunk_text(text, size=500, overlap=80)
    assert len(chunks) > 5
    assert all(len(c) <= 600 for c in chunks)


def test_document_ingest_and_search(runtime, tmp_path):
    doc = tmp_path / "handbook.md"
    doc.write_text("# Leave policy\n\nEmployees get 24 days of paid annual leave.\n\n"
                   "# Expenses\n\nTravel expenses must be filed within 30 days with receipts.\n\n"
                   "# Security\n\nLaptops must use full disk encryption.", encoding="utf-8")
    res = runtime.documents.ingest(doc)
    assert res["status"] == "indexed"
    assert runtime.documents.ingest(doc)["status"] == "already indexed"

    hits = runtime.documents.search("how many days of annual leave", k=1)
    assert "24 days" in hits[0].text and hits[0].doc_name == "handbook.md"
    assert runtime.documents.list()[0]["name"] == "handbook.md"


def test_document_unsupported(runtime, tmp_path):
    f = tmp_path / "x.exe"
    f.write_bytes(b"MZ")
    with pytest.raises(ValueError):
        runtime.documents.ingest(f)


# ------------------------------------------------------------------- tasks
def test_tasks_lifecycle(runtime):
    t = runtime.tasks
    low = t.add("water plants", priority="low")
    high = t.add("submit report", priority="high", due="2026-12-30")
    assert [x["id"] for x in t.list()] == [high, low]
    assert t.update(high, status="done")
    assert [x["id"] for x in t.list()] == [low]
    assert t.list(include_done=True)[0]["completed_at"]
    with pytest.raises(ValueError):
        t.update(low, status="bogus")


# --------------------------------------------------------------- scheduler
def test_reminder_fires(runtime):
    fired = []
    runtime.scheduler.add_notifier(fired.append)
    when = (datetime.now() + timedelta(seconds=1.5)).isoformat(timespec="seconds")
    row = runtime.scheduler.add("stretch", when=when)
    assert runtime.scheduler.list()[0]["next_run"]
    deadline = time.time() + 6
    while not fired and time.time() < deadline:
        time.sleep(0.2)
    assert fired and fired[0]["id"] == row["id"]
    assert runtime.scheduler.list() == []  # one-off is no longer pending


def test_reminder_validation_and_cancel(runtime):
    sched = runtime.scheduler
    with pytest.raises(ValueError):
        sched.add("past", when="2000-01-01T00:00")
    with pytest.raises(ValueError):
        sched.add("both", when="2099-01-01T00:00", cron="0 9 * * *")
    with pytest.raises(ValueError):
        sched.add("bad cron", cron="every day")
    r = sched.add("standup", cron="30 9 * * mon-fri")
    assert sched.list()[0]["next_run"]
    assert sched.cancel(r["id"]) and sched.list() == []


def test_missed_reminder_delivered_on_restart(settings):
    from assistant.embeddings import HashEmbedder
    from assistant.runtime import Runtime

    rt = Runtime.create(settings, embedder=HashEmbedder(), start_scheduler=False)
    rt.db.execute("INSERT INTO reminders(text, run_at, created_at) VALUES ('missed', '2020-01-01T00:00:00+00:00', 'x')")
    got = []
    rt.scheduler.add_notifier(got.append)
    rt.scheduler.start()
    assert got and got[0]["text"] == "missed"
    rt.close()


def test_reindex_after_embedder_change(runtime, tmp_path):
    from assistant.embeddings import HashEmbedder

    runtime.memory.add("The user drives a blue bicycle")
    doc = tmp_path / "d.txt"
    doc.write_text("Quarterly budget is 5000 rupees.")
    runtime.documents.ingest(doc)
    new = HashEmbedder(dim=256)  # simulate switching to a model with another dimension
    runtime.embedder = runtime.memory.embedder = runtime.documents.embedder = new
    assert runtime.memory.search("bicycle") == []  # old vectors are incompatible
    assert runtime.reindex() == 2
    assert runtime.memory.search("bicycle")[0].content.startswith("The user drives")
    assert "5000" in runtime.documents.search("budget")[0].text


def test_scheduler_syncs_reminders_from_other_processes(settings):
    """A reminder added by another process (e.g. the MCP server) is delivered without a restart."""
    from assistant.db import Database
    from assistant.scheduler import ReminderScheduler

    got = []
    db_a, db_b = Database(settings.db_path), Database(settings.db_path)
    chat = ReminderScheduler(db_a, got.append)
    chat.start()
    other = ReminderScheduler(db_b)  # never started, like the MCP server
    try:
        when = (datetime.now() + timedelta(seconds=1.5)).isoformat(timespec="seconds")
        rid = other.add("from another process", when=when)["id"]
        doomed = other.add("cancelled elsewhere", cron="0 9 * * *")["id"]
        chat.sync()
        assert {r["id"] for r in chat.list() if r["next_run"]} == {rid, doomed}
        other.cancel(doomed)
        chat.sync()
        assert [r["id"] for r in chat.list()] == [rid]
        deadline = time.time() + 6
        while not got and time.time() < deadline:
            time.sleep(0.2)
        assert [g["id"] for g in got] == [rid]
    finally:
        chat.shutdown()
        db_a.close()
        db_b.close()


def test_reminder_delivered_once_even_if_fired_twice(runtime):
    got = []
    runtime.scheduler.add_notifier(got.append)
    once = runtime.scheduler.add("one-off", when=(datetime.now() + timedelta(hours=1)).isoformat())["id"]
    cron = runtime.scheduler.add("recurring", cron="0 9 * * *")["id"]
    for rid in (once, once, cron, cron):  # e.g. two processes firing the same reminder
        runtime.scheduler._fire(rid)
    assert sorted(g["text"] for g in got) == ["one-off", "recurring"]


def test_stale_vectors_reembedded_on_startup(settings):
    from assistant.embeddings import HashEmbedder
    from assistant.runtime import Runtime

    rt = Runtime.create(settings, embedder=HashEmbedder(dim=512), start_scheduler=False)
    rt.memory.add("The user plays the violin")
    rt.close()
    rt = Runtime.create(settings, embedder=HashEmbedder(dim=256), start_scheduler=False)
    try:
        assert rt.stale_vectors() == 0
        assert rt.memory.search("violin")[0].content == "The user plays the violin"
    finally:
        rt.close()

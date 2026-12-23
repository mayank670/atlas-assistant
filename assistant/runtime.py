"""Runtime container: builds and owns every service the agent and the MCP server use."""
from __future__ import annotations

import logging
from dataclasses import dataclass

from .config import Settings, get_settings
from .db import Database, to_blob
from .documents import DocumentStore
from .embeddings import Embedder, get_embedder
from .memory import MemoryStore
from .sandbox import Sandbox, SandboxPolicy
from .scheduler import Notifier, ReminderScheduler
from .skills import SkillRegistry
from .tasks import TaskStore

log = logging.getLogger(__name__)


@dataclass
class Runtime:
    settings: Settings
    db: Database
    embedder: Embedder
    memory: MemoryStore
    documents: DocumentStore
    tasks: TaskStore
    scheduler: ReminderScheduler
    sandbox: Sandbox
    skills: SkillRegistry

    @classmethod
    def create(cls, settings: Settings | None = None, notifier: Notifier | None = None,
               start_scheduler: bool = True, embedder: Embedder | None = None) -> "Runtime":
        s = settings or get_settings()
        s.ensure_dirs()
        db = Database(s.db_path)
        emb = embedder or get_embedder(s)
        sandbox = Sandbox(s.data_dir / "sandbox_runs", backend=s.sandbox_backend)
        policy = SandboxPolicy(timeout=s.sandbox_timeout, memory_mb=s.sandbox_memory_mb,
                               max_output=s.sandbox_max_output)
        rt = cls(
            settings=s, db=db, embedder=emb,
            memory=MemoryStore(db, emb), documents=DocumentStore(db, emb), tasks=TaskStore(db),
            scheduler=ReminderScheduler(db, notifier), sandbox=sandbox,
            skills=SkillRegistry(s.skills_dir, sandbox, policy),
        )
        stale = rt.stale_vectors()
        if stale:
            # Vectors from another embedding model are invisible to search; fix them now.
            log.warning("re-embedding %d items made with a different embedding model", stale)
            rt.reindex()
        if start_scheduler:
            rt.scheduler.start()
        return rt

    def stale_vectors(self) -> int:
        """How many stored vectors do not match the current embedder's dimension."""
        d = self.embedder.dim
        return sum(self.db.query(f"SELECT COUNT(*) AS n FROM {t} WHERE dim != ?", (d,))[0]["n"]
                   for t in ("memories", "chunks"))

    def reindex(self, batch: int = 64) -> int:
        """Re-embed all memories and document chunks (needed after switching embedding model)."""
        n = 0
        for table, col in (("memories", "content"), ("chunks", "text")):
            rows = self.db.query(f"SELECT id, {col} AS t FROM {table}")
            for i in range(0, len(rows), batch):
                part = rows[i : i + batch]
                vecs = self.embedder.embed([r["t"] for r in part])
                for r, v in zip(part, vecs):
                    self.db.execute(f"UPDATE {table} SET vector=?, dim=? WHERE id=?",
                                    (to_blob(v), v.shape[0], r["id"]))
                n += len(part)
        return n

    def close(self) -> None:
        self.scheduler.shutdown()
        self.db.close()

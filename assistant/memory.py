"""Persistent long-term memory: semantic recall with importance and recency weighting."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

from .db import Database, cosine_top_k, now_iso, to_blob
from .embeddings import Embedder

KINDS = ("fact", "preference", "episode", "instruction")
DUPLICATE_THRESHOLD = 0.92


@dataclass
class MemoryHit:
    id: int
    kind: str
    content: str
    importance: float
    created_at: str
    score: float

    def render(self) -> str:
        return f"[#{self.id} {self.kind}] {self.content}"


class MemoryStore:
    def __init__(self, db: Database, embedder: Embedder):
        self.db = db
        self.embedder = embedder

    def add(self, content: str, kind: str = "fact", importance: float = 0.5) -> tuple[int, bool]:
        """Store a memory. Returns (id, created). Near-duplicates update the existing row instead."""
        content = content.strip()
        if not content:
            raise ValueError("empty memory")
        kind = kind if kind in KINDS else "fact"
        importance = min(max(float(importance), 0.0), 1.0)
        vec = self.embedder.embed([content])[0]

        existing = cosine_top_k(vec, self.db.query("SELECT * FROM memories"), 1)
        if existing and existing[0][1] >= DUPLICATE_THRESHOLD:
            row = existing[0][0]
            self.db.execute(
                "UPDATE memories SET content=?, vector=?, dim=?, importance=MAX(importance, ?), "
                "last_accessed=? WHERE id=?",
                (content, to_blob(vec), vec.shape[0], importance, now_iso(), row["id"]),
            )
            return row["id"], False

        cur = self.db.execute(
            "INSERT INTO memories(kind, content, importance, created_at, vector, dim) VALUES (?,?,?,?,?,?)",
            (kind, content, importance, now_iso(), to_blob(vec), vec.shape[0]),
        )
        return cur.lastrowid, True

    def search(self, query: str, k: int = 5, min_score: float = 0.15, touch: bool = True) -> list[MemoryHit]:
        rows = self.db.query("SELECT * FROM memories")
        if not rows:
            return []
        vec = self.embedder.embed([query])[0]
        candidates = cosine_top_k(vec, rows, k * 3)
        now = datetime.now().astimezone()
        hits: list[MemoryHit] = []
        for row, sim in candidates:
            if sim < min_score:
                continue
            age_days = (now - datetime.fromisoformat(row["created_at"])).total_seconds() / 86400
            recency = math.exp(-age_days / 30)  # 30-day decay
            score = 0.75 * sim + 0.15 * row["importance"] + 0.10 * recency
            hits.append(MemoryHit(row["id"], row["kind"], row["content"], row["importance"],
                                  row["created_at"], score))
        hits.sort(key=lambda h: -h.score)
        hits = hits[:k]
        for h in hits if touch else []:
            self.db.execute(
                "UPDATE memories SET access_count = access_count + 1, last_accessed=? WHERE id=?",
                (now_iso(), h.id),
            )
        return hits

    def list(self, kind: str | None = None, limit: int = 50) -> list[dict]:
        sql = "SELECT id, kind, content, importance, created_at FROM memories"
        params: tuple = ()
        if kind:
            sql += " WHERE kind=?"
            params = (kind,)
        sql += " ORDER BY id DESC LIMIT ?"
        return [dict(r) for r in self.db.query(sql, params + (limit,))]

    def delete(self, memory_id: int) -> bool:
        return self.db.execute("DELETE FROM memories WHERE id=?", (memory_id,)).rowcount > 0

    def count(self) -> int:
        return self.db.query("SELECT COUNT(*) AS n FROM memories")[0]["n"]

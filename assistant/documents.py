"""Document handling: ingest local files, chunk, embed, and answer semantic queries over them."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from .db import Database, cosine_top_k, now_iso, to_blob
from .embeddings import Embedder

TEXT_SUFFIXES = {".txt", ".md", ".py", ".json", ".csv", ".yaml", ".yml", ".log", ".rst", ".ini", ".toml"}
SUPPORTED = TEXT_SUFFIXES | {".pdf", ".html", ".htm", ".docx"}


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n\n".join(f"[page {i + 1}]\n{p.extract_text() or ''}" for i, p in enumerate(reader.pages))
    if suffix in {".html", ".htm"}:
        raw = path.read_text(encoding="utf-8", errors="ignore")
        raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
        return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", raw))
    if suffix == ".docx":
        import zipfile

        with zipfile.ZipFile(path) as z:
            xml = z.read("word/document.xml").decode("utf-8", errors="ignore")
        xml = xml.replace("</w:p>", "\n")
        return re.sub(r"<[^>]+>", "", xml)
    if suffix in TEXT_SUFFIXES:
        return path.read_text(encoding="utf-8", errors="ignore")
    raise ValueError(f"Unsupported file type: {suffix} (supported: {', '.join(sorted(SUPPORTED))})")


def chunk_text(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    """Paragraph-aware chunking with a character overlap between neighbouring chunks."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    buf = ""
    for para in paragraphs:
        while len(para) > size:  # hard-split very long paragraphs
            head, para = para[:size], para[size - overlap :]
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.append(head)
        if len(buf) + len(para) + 2 <= size:
            buf = f"{buf}\n\n{para}" if buf else para
        else:
            if buf:
                chunks.append(buf)
            tail = buf[-overlap:] if buf else ""
            buf = f"{tail}\n\n{para}" if tail else para
    if buf:
        chunks.append(buf)
    return chunks


@dataclass
class DocHit:
    doc_id: int
    doc_name: str
    chunk_idx: int
    text: str
    score: float

    def render(self) -> str:
        return f"[{self.doc_name} #chunk{self.chunk_idx} score={self.score:.2f}]\n{self.text}"


class DocumentStore:
    def __init__(self, db: Database, embedder: Embedder):
        self.db = db
        self.embedder = embedder

    def ingest(self, path: Path | str) -> dict:
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        dup = self.db.query("SELECT id, name FROM documents WHERE sha256=?", (digest,))
        if dup:
            return {"id": dup[0]["id"], "name": dup[0]["name"], "status": "already indexed"}

        chunks = chunk_text(extract_text(path))
        if not chunks:
            raise ValueError(f"No text could be extracted from {path.name}")
        vectors = self.embedder.embed(chunks)
        cur = self.db.execute(
            "INSERT INTO documents(name, path, sha256, added_at, n_chunks) VALUES (?,?,?,?,?)",
            (path.name, str(path), digest, now_iso(), len(chunks)),
        )
        doc_id = cur.lastrowid
        for i, (text, vec) in enumerate(zip(chunks, vectors)):
            self.db.execute(
                "INSERT INTO chunks(doc_id, idx, text, vector, dim) VALUES (?,?,?,?,?)",
                (doc_id, i, text, to_blob(vec), vec.shape[0]),
            )
        return {"id": doc_id, "name": path.name, "chunks": len(chunks), "status": "indexed"}

    def ingest_dir(self, folder: Path | str) -> list[dict]:
        results = []
        for p in sorted(Path(folder).rglob("*")):
            if p.is_file() and p.suffix.lower() in SUPPORTED:
                try:
                    results.append(self.ingest(p))
                except Exception as exc:
                    results.append({"name": p.name, "status": f"error: {exc}"})
        return results

    def search(self, query: str, k: int = 4, doc_name: str | None = None) -> list[DocHit]:
        sql = ("SELECT c.id, c.doc_id, c.idx, c.text, c.vector, c.dim, d.name AS doc_name "
               "FROM chunks c JOIN documents d ON d.id = c.doc_id")
        params: tuple = ()
        if doc_name:
            sql += " WHERE d.name LIKE ?"
            params = (f"%{doc_name}%",)
        rows = self.db.query(sql, params)
        if not rows:
            return []
        vec = self.embedder.embed([query])[0]
        return [DocHit(r["doc_id"], r["doc_name"], r["idx"], r["text"], s)
                for r, s in cosine_top_k(vec, rows, k)]

    def get_text(self, doc_id: int, max_chars: int = 12_000) -> str:
        rows = self.db.query("SELECT text FROM chunks WHERE doc_id=? ORDER BY idx", (doc_id,))
        return "\n\n".join(r["text"] for r in rows)[:max_chars]

    def list(self) -> list[dict]:
        return [dict(r) for r in self.db.query(
            "SELECT id, name, n_chunks, added_at FROM documents ORDER BY id DESC")]

    def delete(self, doc_id: int) -> bool:
        return self.db.execute("DELETE FROM documents WHERE id=?", (doc_id,)).rowcount > 0

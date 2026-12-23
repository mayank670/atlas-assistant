"""Embedding backends. Ollama for quality; a hashing embedder as a zero-dependency offline fallback."""
from __future__ import annotations

import hashlib
import logging
import re
from typing import Protocol

import numpy as np

from .config import Settings, get_settings

log = logging.getLogger(__name__)


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashEmbedder:
    """Feature-hashing bag of words + character trigrams. Fast and deterministic, needs no model."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        words = re.findall(r"\w+", text.lower())
        grams = [w[i : i + 3] for w in words for i in range(max(1, len(w) - 2))]
        return words + grams

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for f in self._features(text):
                h = int.from_bytes(hashlib.md5(f.encode()).digest()[:8], "little")
                out[row, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class OllamaEmbedder:
    def __init__(self, model: str, base_url: str):
        from langchain_ollama import OllamaEmbeddings

        self._client = OllamaEmbeddings(model=model, base_url=base_url)
        self.dim = len(self._client.embed_query("probe"))

    def embed(self, texts: list[str]) -> np.ndarray:
        arr = np.asarray(self._client.embed_documents(texts), dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.where(norms == 0, 1, norms)


_cached: Embedder | None = None


def get_embedder(settings: Settings | None = None) -> Embedder:
    global _cached
    if _cached is not None:
        return _cached
    s = settings or get_settings()
    if s.embed_provider == "ollama":
        try:
            _cached = OllamaEmbedder(s.embed_model, s.llm_base_url)
            return _cached
        except Exception as exc:  # Ollama not running / model not pulled
            log.warning("Ollama embeddings unavailable (%s); falling back to hash embedder", exc)
    _cached = HashEmbedder()
    return _cached

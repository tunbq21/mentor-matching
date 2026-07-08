"""
cache_tools.py — Persistent caching for LLM responses and embeddings.

- LLM responses: keyed by (prompt_hash) → JSON result, stored via diskcache
- Embeddings: stored as numpy .npy file (id → vector dict, then stacked)
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

try:
    import diskcache

    _DISKCACHE_AVAILABLE = True
except ImportError:
    _DISKCACHE_AVAILABLE = False


# ─── LLM Cache ────────────────────────────────────────────────────────────────

class LLMCache:
    """Simple disk-backed cache for LLM JSON responses."""

    def __init__(self, cache_dir: str = ".cache/llm"):
        self._dir = Path(cache_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        if _DISKCACHE_AVAILABLE:
            self._cache = diskcache.Cache(str(self._dir))
        else:
            self._cache = None  # type: ignore

    def _key(self, text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def get(self, prompt: str) -> Any | None:
        if self._cache is None:
            return None
        key = self._key(prompt)
        val = self._cache.get(key)
        return val

    def set(self, prompt: str, value: Any) -> None:
        if self._cache is None:
            return
        key = self._key(prompt)
        self._cache.set(key, value)

    def __contains__(self, prompt: str) -> bool:
        if self._cache is None:
            return False
        return self._key(prompt) in self._cache


# ─── Embedding Cache ──────────────────────────────────────────────────────────

class EmbeddingCache:
    """
    Stores embeddings as a dict {key: vector} serialised to a .npy file.
    Keys are typically "<student|mentor>_<id>_<field>".
    """

    def __init__(self, cache_path: str = ".cache/embeddings.npy"):
        self._path = Path(cache_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, list[float]] = {}
        self._load()

    def _load(self) -> None:
        if self._path.exists():
            raw = np.load(str(self._path), allow_pickle=True).item()
            self._data = {k: v.tolist() for k, v in raw.items()}

    def save(self) -> None:
        np.save(str(self._path), {k: np.array(v) for k, v in self._data.items()})

    def get(self, key: str) -> list[float] | None:
        return self._data.get(key)

    def set(self, key: str, vector: list[float]) -> None:
        self._data[key] = vector

    def has_all(self, keys: list[str]) -> bool:
        return all(k in self._data for k in keys)

    def items(self):
        return self._data.items()

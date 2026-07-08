"""
embedder.py — Agent: Compute sentence embeddings for all text fields.

Uses `paraphrase-multilingual-MiniLM-L12-v2` — a local model that supports
both Vietnamese and English text without any API calls.

Embeddings are cached to `.cache/embeddings.npy` and reused across runs.
"""
from __future__ import annotations

import logging

from state import MatchingState
from tools.cache_tools import EmbeddingCache
from tools.text_tools import combine_texts

logger = logging.getLogger(__name__)


def _make_key(role: str, record_id: str, field: str) -> str:
    return f"{role}_{record_id}_{field}"


def embedding_agent(state: MatchingState) -> MatchingState:
    cfg = state["config"]
    messages = list(state.get("messages", []))
    errors = list(state.get("errors", []))

    embed_cfg = cfg.get("embedding", {})
    model_name = embed_cfg.get("model", "paraphrase-multilingual-MiniLM-L12-v2")
    cache_path = embed_cfg.get("cache_path", ".cache/embeddings.npy")
    fields_cfg: dict = embed_cfg.get("fields", {})

    student_fields: list[str] = fields_cfg.get("student", ["expectation", "symptom"])
    mentor_fields: list[str] = fields_cfg.get("mentor", ["personalites", "expectation"])

    cache = EmbeddingCache(cache_path)

    # ── Determine which texts need embedding ──────────────────────────────────
    texts_to_embed: dict[str, str] = {}

    for student in state["students"]:
        sid = student["ID"]
        for field in student_fields:
            key = _make_key("student", sid, field)
            if cache.get(key) is None:
                texts_to_embed[key] = student.get(field, "") or ""

    for mentor in state["mentors"]:
        mid = mentor["ID"]
        for field in mentor_fields:
            key = _make_key("mentor", mid, field)
            if cache.get(key) is None:
                texts_to_embed[key] = mentor.get(field, "") or ""

    # ── Load model and encode ─────────────────────────────────────────────────
    new_count = len(texts_to_embed)
    if new_count > 0:
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name)
            keys = list(texts_to_embed.keys())
            raw_texts = [texts_to_embed[k] for k in keys]
            vectors = model.encode(raw_texts, batch_size=64, show_progress_bar=False)
            for key, vec in zip(keys, vectors):
                cache.set(key, vec.tolist())
            cache.save()
        except Exception as e:
            err = f"[Embedder] Embedding failed: {e}"
            logger.error(err)
            errors.append(err)

    # ── Collect all embeddings into state ─────────────────────────────────────
    embeddings: dict[str, list[float]] = {}
    for student in state["students"]:
        sid = student["ID"]
        for field in student_fields:
            key = _make_key("student", sid, field)
            vec = cache.get(key)
            if vec is not None:
                embeddings[key] = vec

    for mentor in state["mentors"]:
        mid = mentor["ID"]
        for field in mentor_fields:
            key = _make_key("mentor", mid, field)
            vec = cache.get(key)
            if vec is not None:
                embeddings[key] = vec

    msg = (f"[Embedder] {new_count} new embeddings computed, "
           f"{len(embeddings)} total in cache.")
    logger.info(msg)
    messages.append(msg)

    return {
        **state,
        "embeddings": embeddings,
        "messages": messages,
        "errors": errors,
    }

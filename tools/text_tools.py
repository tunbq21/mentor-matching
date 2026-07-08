"""
text_tools.py — Text / embedding utilities.

Provides cosine similarity between embedding vectors and keyword overlap scoring.
"""
from __future__ import annotations

import re
from typing import Sequence

import numpy as np


# ─── Cosine similarity ────────────────────────────────────────────────────────

def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity between two vectors. Returns value in [0, 1]."""
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    norm_a = np.linalg.norm(va)
    norm_b = np.linalg.norm(vb)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    raw = float(np.dot(va, vb) / (norm_a * norm_b))
    # Clamp to [0, 1] — negative cosine treated as 0 (no penalty)
    return max(0.0, raw)


# ─── Keyword overlap score ────────────────────────────────────────────────────

# Domain keyword groups relevant to mentor-student matching
KEYWORD_GROUPS: dict[str, list[str]] = {
    "emotional_support": [
        "cảm xúc", "emotion", "nervous", "anxiety", "lo lắng", "tâm lý",
        "mental", "stress", "tự ti", "confidence", "cảm giác an toàn",
    ],
    "academic": [
        "học tập", "academic", "bài tập", "homework", "study", "study habit",
        "thói quen học", "kỹ năng học", "time management", "quản lý thời gian",
    ],
    "life_skills": [
        "kỹ năng sống", "life skills", "tự quản lý", "self-management",
        "trách nhiệm", "responsibility", "discipline", "kỷ luật",
    ],
    "communication": [
        "giao tiếp", "communicate", "cởi mở", "open up", "trò chuyện",
        "nói chuyện", "sharing", "chia sẻ",
    ],
    "procrastination": [
        "trì hoãn", "procrastination", "chậm trễ", "delay", "laziness", "lười",
    ],
    "distraction": [
        "mất tập trung", "distracted", "điện thoại", "phone", "mạng xã hội",
        "social media", "focus",
    ],
}


def _tokenize(text: str) -> set[str]:
    """Lowercase + remove punctuation → set of tokens."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return set(text.split())


def keyword_overlap_score(text_a: str, text_b: str) -> float:
    """
    Score [0, 1] based on shared domain keyword groups between two texts.
    A group counts as matched if BOTH texts contain at least one keyword from it.
    """
    if not text_a or not text_b:
        return 0.0

    tokens_a = _tokenize(text_a)
    tokens_b = _tokenize(text_b)

    matched_groups = 0
    for keywords in KEYWORD_GROUPS.values():
        hit_a = any(kw in text_a.lower() for kw in keywords)
        hit_b = any(kw in text_b.lower() for kw in keywords)
        if hit_a and hit_b:
            matched_groups += 1

    return matched_groups / len(KEYWORD_GROUPS)


def combine_texts(*texts: str) -> str:
    """Join multiple text fields into one string for embedding."""
    return " ".join(t.strip() for t in texts if t and t.strip())

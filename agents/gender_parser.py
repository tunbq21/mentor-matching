"""
gender_parser.py — Agent: Extract gender preference from free-form text.

Strategy:
  1. Try LLM (structured output via Pydantic) — best for bilingual nuance
  2. Fallback to regex keyword matching when LLM is disabled or fails

Output: state["gender_requirements"] = {student_id: "Male" | "Female" | None}
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel

from state import MatchingState
from tools.cache_tools import LLMCache

load_dotenv()
logger = logging.getLogger(__name__)


# ─── Pydantic schema for LLM structured output ────────────────────────────────

class GenderExtraction(BaseModel):
    required_gender: Literal["Male", "Female"] | None
    confidence: float          # 0–1
    evidence: str              # Quoted snippet that led to this conclusion


# ─── Regex fallback ───────────────────────────────────────────────────────────

_MALE_PATTERNS = [
    r"\bMale\b", r"\bnam\b", r"mentor nam", r"cùng giới.*male",
    r"male mentor", r"mentor.*male", r"giới.*nam",
]
_FEMALE_PATTERNS = [
    r"\bFemale\b", r"\bnữ\b", r"mentor nữ", r"cùng giới.*female",
    r"female mentor", r"mentor.*female", r"giới.*nữ",
]


def _regex_extract(text: str) -> str | None:
    t = text.lower()
    for pat in _MALE_PATTERNS:
        if re.search(pat, t, re.IGNORECASE):
            return "Male"
    for pat in _FEMALE_PATTERNS:
        if re.search(pat, t, re.IGNORECASE):
            return "Female"
    return None


# ─── LLM extraction ───────────────────────────────────────────────────────────

_SYSTEM_PROMPT = (
    "You extract gender preference from parent notes about mentor matching. "
    "Return null if no clear gender preference is stated."
)

_USER_TEMPLATE = 'Parent note: "{text}"'


def _llm_extract(text: str, provider: str, model: str, cache: LLMCache) -> GenderExtraction:
    """Call LLM with structured output. Falls back gracefully on any error."""
    prompt = _USER_TEMPLATE.format(text=text)
    cache_key = f"gender|{hashlib.sha256(text.encode()).hexdigest()[:12]}"

    # Check cache first
    cached = cache.get(cache_key)
    if cached is not None:
        return GenderExtraction(**cached)

    try:
        if provider == "openai":
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(model=model, temperature=0).with_structured_output(GenderExtraction)
        elif provider == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(model=model, temperature=0).with_structured_output(
                GenderExtraction
            )
        else:
            raise ValueError(f"Unknown provider: {provider}")

        from langchain_core.messages import HumanMessage, SystemMessage

        result: GenderExtraction = llm.invoke(
            [SystemMessage(content=_SYSTEM_PROMPT), HumanMessage(content=prompt)]
        )
        cache.set(cache_key, result.model_dump())
        return result

    except Exception as e:
        logger.warning(f"LLM extraction failed, using regex fallback: {e}")
        # Graceful fallback: use regex
        gender = _regex_extract(text)
        return GenderExtraction(
            required_gender=gender,
            confidence=0.5,
            evidence=f"(LLM failed: {e!s}; used regex fallback)",
        )


# ─── Agent ────────────────────────────────────────────────────────────────────

def gender_parser_agent(state: MatchingState) -> MatchingState:
    cfg = state["config"]
    messages = list(state.get("messages", []))
    errors = list(state.get("errors", []))

    llm_cfg = cfg.get("llm", {})
    provider = os.getenv("LLM_PROVIDER") or llm_cfg.get("provider", "none")
    model = llm_cfg.get("model", "gpt-4o-mini")
    use_llm = provider != "none"
    use_cache = llm_cfg.get("cache", True)

    cache = LLMCache(llm_cfg.get("cache_dir", ".cache/llm")) if use_cache else LLMCache.__new__(LLMCache)

    gender_requirements: dict[str, str | None] = {}
    llm_count = regex_count = no_pref_count = 0

    for student in state["students"]:
        sid = student["ID"]
        text = student.get("expectation", "")

        if not text.strip():
            gender_requirements[sid] = None
            no_pref_count += 1
            continue

        if use_llm:
            result = _llm_extract(text, provider, model, cache)
            gender_requirements[sid] = result.required_gender
            if result.required_gender:
                llm_count += 1
            else:
                no_pref_count += 1
        else:
            gender = _regex_extract(text)
            gender_requirements[sid] = gender
            if gender:
                regex_count += 1
            else:
                no_pref_count += 1

    total = len(state["students"])
    pref_count = llm_count + regex_count
    msg = (f"[GenderParser] {pref_count}/{total} students have gender preference "
           f"({'LLM' if use_llm else 'regex'} mode). No-preference: {no_pref_count}.")
    logger.info(msg)
    messages.append(msg)

    return {
        **state,
        "gender_requirements": gender_requirements,
        "messages": messages,
        "errors": errors,
    }

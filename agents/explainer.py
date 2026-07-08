"""
explainer.py — Agent: Generate natural-language explanations for each assignment (Q3).

Uses LLM to write 2–3 sentence explanations of WHY a pair was chosen.
Async batch processing to keep latency manageable across 2000 pairs.
Results cached to avoid re-calling on re-runs.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os

from dotenv import load_dotenv

from state import MatchingState
from tools.cache_tools import LLMCache

load_dotenv()
logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are an intelligent mentor-student matching system. "
    "Your task is to briefly explain why a mentor-student pair is a good match, "
    "based on the provided information. Reply in English, 2-3 sentences."
)

_TEMPLATE = """Match Information:
- Student: {student_name} | Expectation: {student_expectation} | Symptom: {symptom}
- Mentor: {mentor_name} | Personality: {personalites} | Mentor expects: {mentor_expectation}
- Match score: {score}/1.00 | Fit quality: {fit_quality}

Write 2-3 sentences explaining why this is a good or acceptable match.
"""


def _cache_key(sid: str, mid: str) -> str:
    return f"explain|{sid[:8]}|{mid[:8]}"


async def _explain_one(
    assignment: dict,
    student_map: dict,
    mentor_map: dict,
    cache: LLMCache,
    provider: str,
    model: str,
    semaphore: asyncio.Semaphore,
) -> str:
    sid = assignment["student_id"]
    mid = assignment["mentor_id"]
    cache_key = _cache_key(sid, mid)

    cached = cache.get(cache_key)
    if cached:
        return cached

    student = student_map.get(sid, {})
    mentor = mentor_map.get(mid, {})

    prompt = _TEMPLATE.format(
        student_name=student.get("Name", ""),
        student_expectation=student.get("expectation", "")[:200],
        symptom=student.get("symptom", "")[:150],
        mentor_name=mentor.get("Name", ""),
        personalites=mentor.get("personalites", "")[:200],
        mentor_expectation=mentor.get("expectation", "")[:200],
        score=assignment.get("score", 0),
        fit_quality=assignment.get("fit_quality", ""),
    )

    async with semaphore:
        try:
            if provider == "openai":
                from langchain_openai import ChatOpenAI
                from langchain_core.messages import HumanMessage, SystemMessage

                llm = ChatOpenAI(model=model, temperature=0.3)
                resp = await llm.ainvoke(
                    [SystemMessage(content=_SYSTEM_PROMPT), HumanMessage(content=prompt)]
                )
                explanation = resp.content.strip()

            elif provider == "gemini":
                from langchain_google_genai import ChatGoogleGenerativeAI
                from langchain_core.messages import HumanMessage, SystemMessage

                llm = ChatGoogleGenerativeAI(model=model, temperature=0.3)
                resp = await llm.ainvoke(
                    [SystemMessage(content=_SYSTEM_PROMPT), HumanMessage(content=prompt)]
                )
                explanation = resp.content.strip()
            else:
                explanation = _fallback_explanation(assignment, student, mentor)

            cache.set(cache_key, explanation)
            return explanation

        except Exception as e:
            logger.warning(f"LLM explanation failed for {sid}-{mid}: {e}")
            return _fallback_explanation(assignment, student, mentor)


def _fallback_explanation(assignment: dict, student: dict, mentor: dict) -> str:
    """Rule-based explanation when LLM is unavailable."""
    score = assignment.get("score", 0)
    day = assignment.get("assigned_day", "")
    time = assignment.get("assigned_time", "")
    gender_ok = assignment.get("gender_matched")

    parts = []
    if gender_ok:
        parts.append("Mentor matches the requested gender preference.")
    if day and time:
        parts.append(f"Schedule aligns on {day} at {time}.")
    if score >= 0.6:
        parts.append("Mentor's personality and expectations strongly align with the student's needs.")
    elif score >= 0.3:
        parts.append("This is a feasible match based on available criteria.")
    else:
        parts.append("This is a fallback assignment due to schedule and capacity constraints.")
    return " ".join(parts)


def explainer_agent(state: MatchingState) -> MatchingState:
    cfg = state["config"]
    messages = list(state.get("messages", []))
    errors = list(state.get("errors", []))

    llm_cfg = cfg.get("llm", {})
    provider = os.getenv("LLM_PROVIDER") or llm_cfg.get("provider", "none")
    model = llm_cfg.get("model", "gpt-4o-mini")
    batch_size: int = llm_cfg.get("async_batch_size", 50)
    use_cache = llm_cfg.get("cache", True)

    cache = LLMCache(llm_cfg.get("cache_dir", ".cache/llm"))

    # Use final_assignments if Q4 ran, else assignments
    target_assignments = state.get("final_assignments") or state.get("assignments", [])

    student_map = {s["ID"]: s for s in state["students"]}
    mentor_map = {m["ID"]: m for m in state["mentors"]}

    semaphore = asyncio.Semaphore(batch_size)

    async def run_all():
        tasks = [
            _explain_one(a, student_map, mentor_map, cache, provider, model, semaphore)
            for a in target_assignments
        ]
        return await asyncio.gather(*tasks)

    logger.info(f"Generating explanations for {len(target_assignments)} assignments...")
    explanations = asyncio.run(run_all())

    # Write explanations back into assignments
    updated = []
    for a, expl in zip(target_assignments, explanations):
        updated.append({**a, "match_reason": expl})

    msg = (f"[Explainer] Generated {len(updated)} explanations "
           f"({'LLM' if provider != 'none' else 'rule-based fallback'}).")
    logger.info(msg)
    messages.append(msg)

    # Update the right list
    if state.get("final_assignments") is not None:
        return {**state, "final_assignments": updated, "messages": messages, "errors": errors}
    return {**state, "assignments": updated, "messages": messages, "errors": errors}

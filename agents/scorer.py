"""
scorer.py — Agent: Multi-dimensional scoring for all feasible (student, mentor) pairs.

Score formula (weights configurable in config.yaml):

  score(s, m) = w_gender  * gender_score
              + w_time    * time_quality_score
              + w_s2m     * cosine(embed(s.expectation), embed(m.personalites))  [Q2]
              + w_m2s     * cosine(embed(m.expectation), embed(s.expectation + s.symptom))  [Q3]
              + w_kw      * keyword_overlap(s.symptom, m.expectation)  [Q3]

Also computes a baseline score (random valid assignment) for comparison.
"""
from __future__ import annotations

import logging
import random

from state import MatchingState
from tools.text_tools import cosine_similarity, keyword_overlap_score
from tools.time_tools import time_quality_score

logger = logging.getLogger(__name__)


def _emb(embeddings: dict, role: str, record_id: str, field: str) -> list[float] | None:
    return embeddings.get(f"{role}_{record_id}_{field}")


def _score_pair(
    student: dict,
    mentor: dict,
    slots: list[dict],
    gender_req: str | None,
    embeddings: dict,
    weights: dict,
    thresholds: dict,
) -> float:
    scores: dict[str, float] = {}

    # ── Gender score ──────────────────────────────────────────────────────────
    if gender_req is None:
        scores["gender"] = 1.0   # No preference → full score
    else:
        scores["gender"] = 1.0 if mentor.get("gender") == gender_req else 0.0

    # ── Time quality score ────────────────────────────────────────────────────
    scores["time"] = time_quality_score(slots, max_buffer=thresholds.get("time_buffer_minutes", 120))

    # ── Semantic: student expectation ↔ mentor personalites (Q2) ──────────────
    s_exp_emb = _emb(embeddings, "student", student["ID"], "expectation")
    m_per_emb = _emb(embeddings, "mentor", mentor["ID"], "personalites")
    if s_exp_emb and m_per_emb:
        scores["s2m"] = cosine_similarity(s_exp_emb, m_per_emb)
    else:
        scores["s2m"] = 0.0

    # ── Semantic: mentor expectation ↔ student profile (Q3 two-way) ───────────
    m_exp_emb = _emb(embeddings, "mentor", mentor["ID"], "expectation")
    s_sym_emb = _emb(embeddings, "student", student["ID"], "symptom")
    if m_exp_emb and s_exp_emb:
        scores["m2s"] = cosine_similarity(m_exp_emb, s_exp_emb)
    else:
        scores["m2s"] = 0.0

    # ── Keyword overlap: symptom ↔ mentor expertise (Q3) ─────────────────────
    scores["kw"] = keyword_overlap_score(
        student.get("symptom", ""),
        mentor.get("expectation", "") + " " + mentor.get("personalites", ""),
    )

    # ── Weighted sum (Normalized) ──────────────────────────────────────────────
    w = weights
    raw_weights = [
        w.get("gender_match", 0.25),
        w.get("time_quality", 0.15),
        w.get("semantic_student_mentor", 0.25),
        w.get("semantic_mentor_student", 0.20),
        w.get("keyword_symptom", 0.15)
    ]
    weight_sum = sum(raw_weights) or 1.0
    
    total = (
        (raw_weights[0] / weight_sum) * scores["gender"]
        + (raw_weights[1] / weight_sum) * scores["time"]
        + (raw_weights[2] / weight_sum) * scores["s2m"]
        + (raw_weights[3] / weight_sum) * scores["m2s"]
        + (raw_weights[4] / weight_sum) * scores["kw"]
    )
    return round(float(total), 4)


def scorer_agent(state: MatchingState) -> MatchingState:
    cfg = state["config"]
    messages = list(state.get("messages", []))
    errors = list(state.get("errors", []))

    weights = cfg.get("weights", {})
    thresholds = cfg.get("thresholds", {})

    student_map = {s["ID"]: s for s in state["students"]}
    mentor_map = {m["ID"]: m for m in state["mentors"]}
    gender_req = state.get("gender_requirements", {})
    feasible_pairs = state.get("feasible_pairs", {})
    feasible_slots = state.get("feasible_slots", {})
    embeddings = state.get("embeddings", {})

    score_matrix: dict[str, dict[str, float]] = {}

    for sid, mentor_ids in feasible_pairs.items():
        if not mentor_ids:
            continue
        student = student_map[sid]
        req = gender_req.get(sid)
        score_matrix[sid] = {}

        for mid in mentor_ids:
            mentor = mentor_map[mid]
            slots = feasible_slots.get(sid, {}).get(mid, [])
            score_matrix[sid][mid] = _score_pair(
                student, mentor, slots, req, embeddings, weights, thresholds
            )

    # ── Baseline: random valid assignment ─────────────────────────────────────
    rng = random.Random(42)
    baseline_scores: list[float] = []
    for sid, mentor_ids in feasible_pairs.items():
        if mentor_ids:
            chosen = rng.choice(mentor_ids)
            baseline_scores.append(score_matrix.get(sid, {}).get(chosen, 0.0))

    baseline_score = float(round(sum(baseline_scores) / len(baseline_scores), 4)) if baseline_scores else 0.0

    # Summary
    all_scores = [s for sm in score_matrix.values() for s in sm.values()]
    avg = float(round(sum(all_scores) / len(all_scores), 4)) if all_scores else 0.0
    msg = (f"[Scorer] {len(score_matrix)} students scored | "
           f"avg best score: {avg:.3f} | baseline: {baseline_score:.3f}")
    logger.info(msg)
    messages.append(msg)

    return {
        **state,
        "score_matrix": score_matrix,
        "baseline_score": baseline_score,
        "phase": "Q2",
        "messages": messages,
        "errors": errors,
    }

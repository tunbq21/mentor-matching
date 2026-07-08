"""
MatchingState — shared state TypedDict flowing through all LangGraph nodes.
Every agent reads from and writes to this single state object.
"""
from __future__ import annotations

from typing import Any, TypedDict


class MatchingState(TypedDict, total=False):
    # ── Raw data ──────────────────────────────────────────────────────────────
    mentors: list[dict]           # Loaded from CSV, JSON fields already parsed
    students: list[dict]          # Loaded from CSV, JSON fields already parsed

    # ── Q1: Feasibility ───────────────────────────────────────────────────────
    gender_requirements: dict[str, str | None]
    # student_id → "Male" | "Female" | None (no preference)

    feasible_pairs: dict[str, list[str]]
    # student_id → [mentor_ids that pass time + gender constraints]

    feasible_slots: dict[str, dict[str, list[dict]]]
    # student_id → mentor_id → [{day, start_time}] matched slots

    # ── Q2/Q3: Scoring ────────────────────────────────────────────────────────
    embeddings: dict[str, list[float]]
    # "<student|mentor>_<id>_<field>" → embedding vector

    score_matrix: dict[str, dict[str, float]]
    # student_id → {mentor_id: combined_score}

    baseline_score: float
    # Average score of a random valid assignment (for comparison)

    # ── Assignment results ────────────────────────────────────────────────────
    assignments: list[dict]
    # [{student_id, mentor_id, score, fit_quality, assigned_day,
    #   assigned_time, gender_matched, match_reason, phase}]

    unassigned: list[dict]
    # [{student_id, student_name, reason}]

    # ── Q4: Rejection ─────────────────────────────────────────────────────────
    rejected_pairs: list[dict]
    # [{student_id, mentor_id, score}]

    final_assignments: list[dict]
    # Assignments after rejection + re-matching

    final_unassigned: list[dict]
    # Students who couldn't be re-matched after rejection

    # ── Config & overrides ────────────────────────────────────────────────────
    config: dict[str, Any]
    overrides: dict[str, Any]

    # ── Pipeline metadata ─────────────────────────────────────────────────────
    phase: str
    # "init" | "Q1" | "Q2" | "Q3" | "Q4" | "done"

    messages: list[str]    # Agent log messages
    errors: list[str]      # Non-fatal errors / warnings

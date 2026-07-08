"""
feasibility_checker.py — Agent: Hard constraint filtering (Q1).

For each student, build the list of mentors that satisfy:
  1. Time overlap: student slot fits inside a mentor availability window
  2. Gender match: mentor gender matches student's required gender (if any)
  3. Not blocked via overrides

Also pre-fills `unassigned` for students with zero feasible mentors.
"""
from __future__ import annotations

import logging

from state import MatchingState
from tools.time_tools import check_time_overlap

logger = logging.getLogger(__name__)


def feasibility_checker_agent(state: MatchingState) -> MatchingState:
    cfg = state["config"]
    messages = list(state.get("messages", []))
    errors = list(state.get("errors", []))

    session_duration: int = cfg["pipeline"]["session_duration_minutes"]
    gender_hard: bool = cfg["pipeline"]["gender_as_hard_constraint"]

    gender_requirements: dict[str, str | None] = state.get("gender_requirements", {})
    overrides = state.get("overrides", {})
    block_pairs: list[dict] = overrides.get("block_pairs", [])

    # Build block set for fast lookup
    blocked: set[tuple[str, str]] = {
        (b["student_id"], b["mentor_id"]) for b in block_pairs
    }

    mentors = state["mentors"]
    students = state["students"]

    feasible_pairs: dict[str, list[str]] = {}
    feasible_slots: dict[str, dict[str, list[dict]]] = {}
    unassigned: list[dict] = list(state.get("unassigned", []))

    stats = {"no_time": 0, "no_gender": 0, "ok": 0}

    for student in students:
        sid = student["ID"]
        req_gender: str | None = gender_requirements.get(sid)

        candidate_mentors: list[str] = []
        candidate_slots: dict[str, list[dict]] = {}

        for mentor in mentors:
            mid = mentor["ID"]

            # Skip blocked pairs
            if (sid, mid) in blocked:
                continue

            # ── Hard constraint 1: Gender ─────────────────────────────────────
            if gender_hard and req_gender is not None:
                if mentor.get("gender") != req_gender:
                    continue

            # ── Hard constraint 2: Time overlap ───────────────────────────────
            matched = check_time_overlap(student, mentor, session_duration)
            if not matched:
                continue

            candidate_mentors.append(mid)
            candidate_slots[mid] = matched

        feasible_pairs[sid] = candidate_mentors
        feasible_slots[sid] = candidate_slots

        # Track unassigned at this stage
        if not candidate_mentors:
            # Determine reason
            time_only = [
                m for m in mentors
                if check_time_overlap(student, m, session_duration)
            ]
            if not time_only:
                reason = "no_time_overlap"
                stats["no_time"] += 1
            else:
                reason = "no_gender_match"
                stats["no_gender"] += 1

            unassigned.append(
                {
                    "student_id": sid,
                    "student_name": student.get("Name", ""),
                    "reason": reason,
                    "phase": "Q1",
                }
            )
        else:
            stats["ok"] += 1

    msg = (f"[FeasibilityChecker] Feasible: {stats['ok']} students | "
           f"No time: {stats['no_time']} | No gender match: {stats['no_gender']}")
    logger.info(msg)
    messages.append(msg)

    return {
        **state,
        "feasible_pairs": feasible_pairs,
        "feasible_slots": feasible_slots,
        "unassigned": unassigned,
        "messages": messages,
        "errors": errors,
    }

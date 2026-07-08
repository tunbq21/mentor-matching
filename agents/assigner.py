"""
assigner.py — Agent: Find optimal student-mentor assignment.

Uses scipy's Hungarian algorithm (linear_sum_assignment) to maximise total
score while respecting mentor capacity (max_students_per_mentor).

When a mentor is full, affected students are removed from feasible pairs and
re-scored with remaining mentors (greedy fallback).
"""
from __future__ import annotations

import logging

import numpy as np
from scipy.optimize import linear_sum_assignment

from state import MatchingState
from tools.time_tools import best_slot

logger = logging.getLogger(__name__)


def _fit_quality(score: float, thresholds: dict) -> str:
    good = thresholds.get("good_score_threshold", 0.60)
    poor = thresholds.get("min_acceptable_score", 0.30)
    if score >= good:
        return "good"
    elif score >= poor:
        return "acceptable"
    return "poor"


def assigner_agent(state: MatchingState) -> MatchingState:
    cfg = state["config"]
    messages = list(state.get("messages", []))
    errors = list(state.get("errors", []))

    max_per_mentor: int = cfg["pipeline"]["max_students_per_mentor"]
    algorithm: str = cfg["pipeline"].get("algorithm", "optimal")
    thresholds = cfg.get("thresholds", {})

    score_matrix = state.get("score_matrix", {})
    feasible_pairs = state.get("feasible_pairs", {})
    feasible_slots = state.get("feasible_slots", {})
    gender_req = state.get("gender_requirements", {})

    student_map = {s["ID"]: s for s in state["students"]}
    mentor_map = {m["ID"]: m for m in state["mentors"]}

    existing_unassigned = list(state.get("unassigned", []))

    # ── Build list of assignable students (have feasible mentors) ─────────────
    assignable_sids = [sid for sid, mids in feasible_pairs.items() if mids]

    assignments: list[dict] = []
    mentor_load: dict[str, int] = {}     # mentor_id → assigned count
    mentor_slot_used: dict[str, set] = {}  # mentor_id → {(day, time)} used

    if not assignable_sids:
        msg = "[Assigner] No assignable students."
        logger.info(msg)
        messages.append(msg)
        return {**state, "assignments": assignments, "messages": messages}

    # ── Optimal: Hungarian algorithm with capacity constraint ─────────────────
    # We expand mentors into (mentor_id, seat_index) columns to handle capacity.
    if algorithm == "optimal":
        try:
            # Build expanded columns: each mentor gets max_per_mentor columns
            all_mentor_ids = list({mid for mids in feasible_pairs.values() for mid in mids})
            expanded_cols: list[tuple[str, int]] = [
                (mid, seat) for mid in all_mentor_ids for seat in range(max_per_mentor)
            ]
            n_students = len(assignable_sids)
            n_cols = len(expanded_cols)

            # Cost matrix (negate scores → minimize)
            cost = np.full((n_students, n_cols), fill_value=1e6)
            for i, sid in enumerate(assignable_sids):
                for j, (mid, _) in enumerate(expanded_cols):
                    if mid in score_matrix.get(sid, {}):
                        cost[i, j] = 1.0 - score_matrix[sid][mid]

            row_ind, col_ind = linear_sum_assignment(cost)

            for i, j in zip(row_ind, col_ind):
                if cost[i, j] >= 1e5:
                    continue  # No feasible match found
                sid = assignable_sids[i]
                mid, _ = expanded_cols[j]
                score = round(float(1.0 - cost[i, j]), 4)

                slots = feasible_slots.get(sid, {}).get(mid, [])
                slot = best_slot(slots) or {}
                student = student_map[sid]
                mentor = mentor_map[mid]

                assignments.append({
                    "student_id": sid,
                    "student_name": student.get("Name", ""),
                    "mentor_id": mid,
                    "mentor_name": mentor.get("Name", ""),
                    "score": score,
                    "fit_quality": _fit_quality(score, thresholds),
                    "assigned_day": slot.get("day", ""),
                    "assigned_time": slot.get("start_time", ""),
                    "gender_matched": (
                        mentor.get("gender") == gender_req.get(sid)
                        if gender_req.get(sid)
                        else None
                    ),
                    "match_reason": "",   # filled later by ExplainerAgent
                    "phase": "Q2/Q3",
                })
        except Exception as e:
            msg = f"[Assigner] Hungarian failed: {e}. Falling back to greedy."
            logger.error(msg)
            errors.append(msg)
            algorithm = "greedy"

    # ── Greedy: assign students sorted by "hardest to place" first ────────────
    if algorithm == "greedy" or not assignments:
        assigned_sids: set[str] = {a["student_id"] for a in assignments}
        mentor_load = {a["mentor_id"]: 0 for a in assignments}
        for a in assignments:
            mentor_load[a["mentor_id"]] = mentor_load.get(a["mentor_id"], 0) + 1

        # Sort students: fewest feasible mentors first (hardest to place)
        remaining = sorted(
            [s for s in assignable_sids if s not in assigned_sids],
            key=lambda sid: len(feasible_pairs.get(sid, [])),
        )

        for sid in remaining:
            candidates = [
                (score_matrix[sid][mid], mid)
                for mid in feasible_pairs.get(sid, [])
                if mentor_load.get(mid, 0) < max_per_mentor and mid in score_matrix.get(sid, {})
            ]
            if not candidates:
                existing_unassigned.append({
                    "student_id": sid,
                    "student_name": student_map[sid].get("Name", ""),
                    "reason": "mentor_full",
                    "phase": "Q1",
                })
                continue

            score, mid = max(candidates)
            mentor_load[mid] = mentor_load.get(mid, 0) + 1
            slots = feasible_slots.get(sid, {}).get(mid, [])
            slot = best_slot(slots) or {}
            student = student_map[sid]
            mentor = mentor_map[mid]

            assignments.append({
                "student_id": sid,
                "student_name": student.get("Name", ""),
                "mentor_id": mid,
                "mentor_name": mentor.get("Name", ""),
                "score": round(float(score), 4),
                "fit_quality": _fit_quality(float(score), thresholds),
                "assigned_day": slot.get("day", ""),
                "assigned_time": slot.get("start_time", ""),
                "gender_matched": (
                    mentor.get("gender") == gender_req.get(sid)
                    if gender_req.get(sid)
                    else None
                ),
                "match_reason": "",
                "phase": "Q1",
            })

    avg_score = float(round(
        sum(a["score"] for a in assignments) / len(assignments), 4
    )) if assignments else 0.0
    msg = (f"[Assigner] {len(assignments)} assigned | "
           f"avg score: {avg_score:.3f} | unassigned: {len(existing_unassigned)}")
    logger.info(msg)
    messages.append(msg)

    return {
        **state,
        "assignments": assignments,
        "unassigned": existing_unassigned,
        "phase": "Q3",
        "messages": messages,
        "errors": errors,
    }

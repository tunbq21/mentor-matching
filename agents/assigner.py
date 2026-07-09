"""
assigner.py — Agent: Find optimal student-mentor assignment.

Uses a greedy assignment algorithm sorted by "hardest to place" first.
Strictly respects mentor capacity and checks for non-overlapping time intervals.
"""
from __future__ import annotations

import logging

from state import MatchingState
from tools.time_tools import best_slot, is_slot_available, _time_to_minutes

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

    session_duration: int = cfg["pipeline"].get("session_duration_minutes", 60)
    thresholds = cfg.get("thresholds", {})

    score_matrix = state.get("score_matrix", {})
    feasible_pairs = state.get("feasible_pairs", {})
    feasible_slots = state.get("feasible_slots", {})
    gender_req = state.get("gender_requirements", {})

    student_map = {s["ID"]: s for s in state["students"]}
    mentor_map = {m["ID"]: m for m in state["mentors"]}

    existing_unassigned = list(state.get("unassigned", []))

    assignable_sids = [sid for sid, mids in feasible_pairs.items() if mids]

    assignments: list[dict] = []
    mentor_booked_slots: dict[str, list[dict]] = {mid: [] for mid in mentor_map}

    if not assignable_sids:
        msg = "[Assigner] No assignable students."
        logger.info(msg)
        messages.append(msg)
        return {**state, "assignments": assignments, "messages": messages}

    # Sort students: fewest feasible mentors first (hardest to place)
    remaining = sorted(
        assignable_sids,
        key=lambda sid: len(feasible_pairs.get(sid, [])),
    )

    for sid in remaining:
        candidates = []
        for mid in feasible_pairs.get(sid, []):
            if mid not in score_matrix.get(sid, {}):
                continue
            
            # Check if mentor has a valid slot that doesn't overlap
            slots = feasible_slots.get(sid, {}).get(mid, [])
            valid_slots = [
                slot for slot in slots
                if is_slot_available(
                    slot["day"], slot["start_time"], session_duration, mentor_booked_slots[mid]
                )
            ]
            if valid_slots:
                candidates.append((score_matrix[sid][mid], mid, valid_slots))

        if not candidates:
            existing_unassigned.append({
                "student_id": sid,
                "student_name": student_map[sid].get("Name", ""),
                "reason": "mentor_full_or_overlapping",
                "phase": "Q1/Q2/Q3",
            })
            continue

        score, mid, valid_slots = max(candidates, key=lambda x: x[0])
        slot = best_slot(valid_slots)
        if not slot:
            continue

        # Book the slot
        s_start = _time_to_minutes(slot["start_time"])
        mentor_booked_slots[mid].append({
            "day": slot["day"].lower(),
            "start_min": s_start,
            "end_min": s_start + session_duration
        })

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
            "phase": "Q1/Q2/Q3",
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
        "mentor_booked_slots": mentor_booked_slots, # Export this for rejection simulator
    }

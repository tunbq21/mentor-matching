"""
override_handler.py — Agent: Apply manual overrides (human-in-the-loop).

Reads overrides.yaml at runtime — no code changes needed.
  - force_pairs:   inject specific assignments regardless of score
  - block_pairs:   already handled in FeasibilityChecker; logged here
  - skip_*:        already handled in DataLoader; logged here
"""
from __future__ import annotations

import logging

from state import MatchingState
from tools.time_tools import best_slot

logger = logging.getLogger(__name__)


def override_agent(state: MatchingState) -> MatchingState:
    messages = list(state.get("messages", []))
    errors = list(state.get("errors", []))
    overrides = state.get("overrides", {})
    assignments = list(state.get("assignments", []))

    force_pairs: list[dict] = overrides.get("force_pairs", [])
    if not force_pairs:
        msg = "[OverrideAgent] No force_pairs. Skipping."
        logger.info(msg)
        messages.append(msg)
        return {**state, "messages": messages}

    student_map = {s["ID"]: s for s in state["students"]}
    mentor_map = {m["ID"]: m for m in state["mentors"]}
    score_matrix = state.get("score_matrix", {})
    feasible_slots = state.get("feasible_slots", {})
    thresholds = state["config"].get("thresholds", {})

    # Remove existing assignments that are overridden
    forced_student_ids = {fp["student_id"] for fp in force_pairs}
    assignments = [a for a in assignments if a["student_id"] not in forced_student_ids]

    for fp in force_pairs:
        sid = fp["student_id"]
        mid = fp["mentor_id"]

        if sid not in student_map or mid not in mentor_map:
            err = f"[OverrideAgent] Force pair not found: student={sid} mentor={mid}"
            logger.error(err)
            errors.append(err)
            continue

        student = student_map[sid]
        mentor = mentor_map[mid]
        score = score_matrix.get(sid, {}).get(mid, 0.0)
        slots = feasible_slots.get(sid, {}).get(mid, [])
        slot = best_slot(slots) or {}

        good_thr = thresholds.get("good_score_threshold", 0.60)
        poor_thr = thresholds.get("min_acceptable_score", 0.30)
        fit = "good" if score >= good_thr else ("acceptable" if score >= poor_thr else "poor")

        assignments.append({
            "student_id": sid,
            "student_name": student.get("Name", ""),
            "mentor_id": mid,
            "mentor_name": mentor.get("Name", ""),
            "score": round(float(score), 4),
            "fit_quality": fit,
            "assigned_day": slot.get("day", ""),
            "assigned_time": slot.get("start_time", ""),
            "gender_matched": None,
            "match_reason": f"[OVERRIDE] {fp.get('reason', '')}",
            "phase": "override",
        })
        msg = f"[OverrideAgent] Force assigned: {student.get('Name',sid)} → {mentor.get('Name',mid)}"
        logger.info(msg)
        messages.append(msg)

    return {**state, "assignments": assignments, "messages": messages, "errors": errors}

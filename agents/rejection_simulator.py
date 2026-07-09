"""
rejection_simulator.py — Agent: Simulate student rejection and re-match (Q4).

Rejection model:
  - Base rate: 20% (configurable)
  - Score-weighted (optional): low-score matches are more likely to be rejected
      p_reject = base_rate * (2 - normalised_score)
      → score=1.0 → ~10% reject, score=0.0 → ~40% reject

Re-matching:
  - Blacklist the rejected mentor for that student
  - Re-score remaining feasible mentors
  - Re-assign with greedy (no full re-optimisation to avoid cascading)
  - If no mentor available → permanently unassigned
"""
from __future__ import annotations

import logging
import random

from state import MatchingState
from tools.time_tools import best_slot, is_slot_available, _time_to_minutes

logger = logging.getLogger(__name__)


def _fit_quality(score: float, thresholds: dict) -> str:
    if score >= thresholds.get("good_score_threshold", 0.60):
        return "good"
    if score >= thresholds.get("min_acceptable_score", 0.30):
        return "acceptable"
    return "poor"


def rejection_simulator_agent(state: MatchingState) -> MatchingState:
    cfg = state["config"]
    messages = list(state.get("messages", []))
    errors = list(state.get("errors", []))

    rej_cfg = cfg.get("rejection", {})
    base_rate: float = rej_cfg.get("base_rate", 0.20)
    score_weighted: bool = rej_cfg.get("score_weighted", True)
    max_iterations: int = rej_cfg.get("max_rematch_iterations", 3)
    thresholds = cfg.get("thresholds", {})

    rng = random.Random(0xDEADBEEF)   # Reproducible seed

    assignments = list(state.get("assignments", []))
    score_matrix = state.get("score_matrix", {})
    feasible_pairs = state.get("feasible_pairs", {})
    feasible_slots = state.get("feasible_slots", {})
    mentor_map = {m["ID"]: m for m in state["mentors"]}
    student_map = {s["ID"]: s for s in state["students"]}

    mentor_booked_slots: dict[str, list[dict]] = state.get("mentor_booked_slots", {mid: [] for mid in mentor_map})
    session_duration: int = cfg["pipeline"].get("session_duration_minutes", 60)

    # ── Simulate rejections ───────────────────────────────────────────────────
    rejected: list[dict] = []
    kept: list[dict] = []

    for a in assignments:
        score = a["score"]
        if score_weighted:
            p = min(base_rate * (2.0 - score), 0.80)  # cap at 80%
        else:
            p = base_rate

        if rng.random() < p:
            rejected.append(a)
            # Free up the mentor's time slot
            s_start = _time_to_minutes(a["assigned_time"])
            mid = a["mentor_id"]
            mentor_booked_slots[mid] = [
                b for b in mentor_booked_slots[mid]
                if not (b["day"] == a["assigned_day"].lower() and b["start_min"] == s_start)
            ]
        else:
            kept.append(a)

    msg = f"[RejectionSim] {len(rejected)}/{len(assignments)} pairs rejected."
    logger.info(msg)
    messages.append(msg)

    # ── Re-match rejected students ─────────────────────────────────────────────
    final_unassigned: list[dict] = list(state.get("unassigned", []))
    reassigned_count = 0

    # blacklist: student_id → set of rejected mentor_ids
    blacklist: dict[str, set[str]] = {}
    for r in rejected:
        blacklist.setdefault(r["student_id"], set()).add(r["mentor_id"])

    pending = list(rejected)
    for iteration in range(max_iterations):
        if not pending:
            break
        still_pending = []
        for a in pending:
            sid = a["student_id"]
            bad_mentors = blacklist.get(sid, set())
            
            candidates = []
            for mid in feasible_pairs.get(sid, []):
                if mid in bad_mentors or mid not in score_matrix.get(sid, {}):
                    continue
                # Check for non-overlapping slot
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
                still_pending.append(a)
                continue
            
            score, mid, valid_slots = max(candidates, key=lambda x: x[0])
            slot = best_slot(valid_slots)
            if not slot:
                still_pending.append(a)
                continue
            
            # Book it!
            s_start = _time_to_minutes(slot["start_time"])
            mentor_booked_slots[mid].append({
                "day": slot["day"].lower(),
                "start_min": s_start,
                "end_min": s_start + session_duration
            })
            
            student = student_map[sid]
            mentor = mentor_map[mid]
            kept.append({
                "student_id": sid,
                "student_name": student.get("Name", ""),
                "mentor_id": mid,
                "mentor_name": mentor.get("Name", ""),
                "score": round(float(score), 4),
                "fit_quality": _fit_quality(float(score), thresholds),
                "assigned_day": slot.get("day", ""),
                "assigned_time": slot.get("start_time", ""),
                "gender_matched": a.get("gender_matched"),
                "match_reason": "[RE-MATCHED after rejection]",
                "phase": "Q4",
            })
            reassigned_count += 1
        pending = still_pending

    # Permanently unassigned
    for a in pending:
        final_unassigned.append({
            "student_id": a["student_id"],
            "student_name": a.get("student_name", ""),
            "reason": "no_available_mentor_after_rejection",
            "phase": "Q4",
        })

    # ── Score comparison ──────────────────────────────────────────────────────
    before_avg = round(
        sum(a["score"] for a in assignments) / len(assignments), 4
    ) if assignments else 0.0
    after_avg = round(
        sum(a["score"] for a in kept) / len(kept), 4
    ) if kept else 0.0
    drop_pct = round((before_avg - after_avg) / before_avg * 100, 1) if before_avg else 0.0

    msg = (f"[RejectionSim] Reassigned: {reassigned_count} | "
           f"Permanently unassigned: {len(pending)} | "
           f"Score: {before_avg:.3f} → {after_avg:.3f} ({drop_pct:+.1f}%)")
    logger.info(msg)
    messages.append(msg)

    return {
        **state,
        "rejected_pairs": rejected,
        "final_assignments": kept,
        "final_unassigned": final_unassigned,
        "phase": "Q4",
        "messages": messages,
        "errors": errors,
    }

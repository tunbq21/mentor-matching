"""
time_tools.py — Schedule overlap utilities.

Mentor capacity: [{day, slots:[{start_time, end_time}]}]
Student learning_slot: [{day, start_time}]

A student's slot is FEASIBLE for a mentor if:
  same day AND mentor_window_start <= student_start_time <= mentor_window_end - session_duration
"""
from __future__ import annotations

from datetime import datetime, timedelta


def _parse_time(t: str) -> datetime:
    return datetime.strptime(t.strip(), "%H:%M")


def _time_to_minutes(t: str) -> int:
    dt = _parse_time(t)
    return dt.hour * 60 + dt.minute


def is_slot_available(
    day: str,
    start_time: str,
    session_duration: int,
    booked_slots: list[dict]
) -> bool:
    """
    Check if a proposed slot overlaps with any booked slots.
    booked_slots is a list of {"day": str, "start_min": int, "end_min": int}
    """
    day = day.lower()
    s_start = _time_to_minutes(start_time)
    s_end = s_start + session_duration

    for booked in booked_slots:
        if booked["day"] == day:
            if max(s_start, booked["start_min"]) < min(s_end, booked["end_min"]):
                return False
    return True


def check_time_overlap(
    student: dict,
    mentor: dict,
    session_duration: int = 60,
) -> list[dict]:
    """
    Return list of matching {day, start_time} slots where the student can
    be scheduled within a mentor's availability window.
    An empty list means no feasible overlap.
    """
    matched: list[dict] = []
    student_slots: list[dict] = student.get("learning_slot", [])
    mentor_capacity: list[dict] = mentor.get("capacity", [])

    # Build a lookup: day → list of (window_start_min, window_end_min)
    mentor_windows: dict[str, list[tuple[int, int]]] = {}
    for cap in mentor_capacity:
        day = cap["day"].lower()
        for slot in cap["slots"]:
            start_min = _time_to_minutes(slot["start_time"])
            end_min = _time_to_minutes(slot["end_time"])
            mentor_windows.setdefault(day, []).append((start_min, end_min))

    for s_slot in student_slots:
        day = s_slot["day"].lower()
        s_start_min = _time_to_minutes(s_slot["start_time"])

        for (w_start, w_end) in mentor_windows.get(day, []):
            # Session must fit: student starts inside window and session ends before window closes
            if w_start <= s_start_min and s_start_min + session_duration <= w_end:
                buffer = w_end - (s_start_min + session_duration)
                matched.append(
                    {
                        "day": day,
                        "start_time": s_slot["start_time"],
                        "buffer_minutes": buffer,
                    }
                )
                break  # one match per student slot is enough

    return matched


def best_slot(matched_slots: list[dict]) -> dict | None:
    """Return the slot with the most buffer time (most flexible for mentor)."""
    if not matched_slots:
        return None
    return max(matched_slots, key=lambda s: s["buffer_minutes"])


def time_quality_score(matched_slots: list[dict], max_buffer: int = 120) -> float:
    """
    Normalised score [0, 1] based on best buffer time.
    More buffer → mentor has more flexibility → better quality.
    """
    if not matched_slots:
        return 0.0
    buf = best_slot(matched_slots)["buffer_minutes"]
    return min(buf / max_buffer, 1.0)

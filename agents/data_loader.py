"""
data_loader.py — Agent: Load and normalise CSV data.

Parses JSON fields (capacity, learning_slot) and normalises gender values.
Writes to state: mentors, students, messages.
"""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

from state import MatchingState

logger = logging.getLogger(__name__)

_GENDER_MAP = {
    "male": "Male",
    "female": "Female",
    "nam": "Male",
    "nữ": "Female",
    "nu": "Female",
}


def _load_csv(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def _parse_json_field(row: dict, field: str) -> None:
    """Parse a JSON string field in-place, replacing the string with a Python object."""
    raw = row.get(field, "")
    if isinstance(raw, str) and raw.strip():
        try:
            row[field] = json.loads(raw)
        except json.JSONDecodeError:
            row[field] = []
    else:
        row[field] = []


def _normalise_gender(value: str) -> str:
    return _GENDER_MAP.get(value.strip().lower(), value.strip())


def data_loader_agent(state: MatchingState) -> MatchingState:
    cfg = state["config"]
    messages = list(state.get("messages", []))
    errors = list(state.get("errors", []))

    mentor_path = cfg["data"]["mentors"]
    student_path = cfg["data"]["students"]

    # ── Load mentors ──────────────────────────────────────────────────────────
    raw_mentors = _load_csv(mentor_path)
    for m in raw_mentors:
        _parse_json_field(m, "capacity")
        m["gender"] = _normalise_gender(m.get("gender", ""))

    # ── Load students ─────────────────────────────────────────────────────────
    raw_students = _load_csv(student_path)
    for s in raw_students:
        _parse_json_field(s, "learning_slot")
        s["gender"] = _normalise_gender(s.get("gender", ""))

    # ── Apply skips from overrides ────────────────────────────────────────────
    overrides = state.get("overrides", {})
    skip_mentors = set(overrides.get("skip_mentors", []))
    skip_students = set(overrides.get("skip_students", []))

    mentors = [m for m in raw_mentors if m["ID"] not in skip_mentors]
    students = [s for s in raw_students if s["ID"] not in skip_students]

    skipped_m = len(raw_mentors) - len(mentors)
    skipped_s = len(raw_students) - len(students)

    msg = (f"[DataLoader] Loaded {len(mentors)} mentors ({skipped_m} skipped), "
           f"{len(students)} students ({skipped_s} skipped).")
    logger.info(msg)
    messages.append(msg)

    return {
        **state,
        "mentors": mentors,
        "students": students,
        "phase": "Q1",
        "messages": messages,
        "errors": errors,
    }

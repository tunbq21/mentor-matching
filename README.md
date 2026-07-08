# Mentor-Student Matching Agent

AI-powered multi-agent tool for matching 2,000 students with 200 mentors, built for the TeenCare AI Engineer test.

## Architecture

```
DataLoader → GenderParser (LLM) → FeasibilityChecker → Embedder → Scorer
  → Assigner (Hungarian) → OverrideHandler [HUMAN-IN-THE-LOOP]
      → RejectionSimulator (Q4) → Explainer (LLM) → Reporter
```

All agents communicate through a shared `MatchingState` (LangGraph TypedDict).

## Setup

```bash
# 1. Install uv (if not already installed)
winget install astral-sh.uv   # Windows
# curl -LsSf https://astral.sh/uv/install.sh | sh  # macOS/Linux

# 2. Install dependencies
uv sync

# 3. Configure API key (optional — tool works offline without LLM)
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY or GOOGLE_API_KEY
```

## Data

The 3 source files are in the `data/` directory:

| File | Description |
|------|-------------|
| `data/mentors_prod_200_enriched.csv` | 200 mentors with availability and profile |
| `data/students_prod_2000_enriched.csv` | 2,000 students with schedule and expectations |
| `data/mentor-student-matching-interview-brief.md` | Problem brief |

## Usage

### CLI

```bash
# Full pipeline (Q1 → Q2/Q3 + Q4 rejection)
uv run mentor-match run

# Offline mode (no LLM — uses regex + rule-based fallbacks)
uv run mentor-match run --no-llm

# Enable Q4 rejection simulation
uv run mentor-match run --simulate-rejection

# Pause for human override injection
uv run mentor-match run --pause-at-override

# Custom config
uv run mentor-match run --config custom.yaml --overrides my_overrides.yaml

# View last report
uv run mentor-match report
```

### Streamlit UI

```bash
uv run streamlit run app.py
```

Opens at `http://localhost:8501` with 5 tabs:
- **⚙️ Config** — tune weights, algorithm, LLM settings with live sliders
- **🚀 Run** — execute pipeline with real-time agent logs
- **📊 Results** — browse/filter assignments, score distribution chart
- **📋 Report** — rendered quality metrics report
- **🔧 Overrides** — add/remove force and block pairs interactively

## Configuration

All parameters in `config.yaml` — **no code changes needed**:

```yaml
pipeline:
  session_duration_minutes: 60    # Assumed session length
  max_students_per_mentor: 10     # Capacity per mentor
  algorithm: optimal              # greedy | optimal (Hungarian)
  simulate_rejection: true        # Enable Q4

weights:
  gender_match: 0.25
  time_quality: 0.15
  semantic_student_mentor: 0.25   # student.expectation ↔ mentor.personalites
  semantic_mentor_student: 0.20   # mentor.expectation ↔ student profile
  keyword_symptom: 0.15           # symptom ↔ mentor expertise

rejection:
  base_rate: 0.20
  score_weighted: true            # low score = higher rejection probability
```

## Manual Overrides

Edit `overrides.yaml` and re-run — no code changes:

```yaml
force_pairs:
  - student_id: "abc-123"
    mentor_id: "xyz-456"
    reason: "Parent special request"

block_pairs:
  - student_id: "abc-789"
    mentor_id: "xyz-000"

skip_students: ["id-1"]
skip_mentors:  ["id-2"]
```

## Output Files

| File | Description |
|------|-------------|
| `output/assignments.csv` | Full assignment table with scores and explanations |
| `output/unassigned.csv` | Students who couldn't be matched + reason |
| `output/report.md` | Quality metrics: coverage, avg score, baseline lift, fit distribution |

### `assignments.csv` columns

| Column | Description |
|--------|-------------|
| `student_id` / `mentor_id` | UUIDs |
| `score` | Combined AI score [0–1] |
| `fit_quality` | `good` / `acceptable` / `poor` |
| `assigned_day` / `assigned_time` | Scheduled session slot |
| `gender_matched` | Whether gender preference was satisfied |
| `match_reason` | LLM-generated explanation in Vietnamese |
| `phase` | Which Q phase this assignment came from |

## Algorithm Details

### Q1 — Hard Constraints
- **Time**: student `start_time` must fall within `[mentor_window_start, mentor_window_end - session_duration]`
- **Gender**: parsed via LLM (structured Pydantic output) from free-form Vietnamese/English text, with regex fallback

### Q2 — Soft Scoring
- Sentence embeddings (`paraphrase-multilingual-MiniLM-L12-v2`, local, no API)
- Cosine similarity: `student.expectation ↔ mentor.personalites`
- Baseline: random valid assignment → measure AI lift

### Q3 — Two-way Fit
- Adds `mentor.expectation ↔ student_profile` (mentor-side preference)
- Keyword overlap: `symptom ↔ mentor expertise` (domain keyword groups)
- LLM generates Vietnamese explanation per pair

### Q4 — Rejection & Re-matching
- Rejection probability: `p = base_rate × (2 - score)` (score-weighted)
- Re-matching: blacklist rejected mentor, greedy re-assign from remaining candidates
- Reports: score before/after, reassigned count, permanently unassigned

## Tests

```bash
uv run pytest
uv run pytest --cov=agents --cov-report=term-missing
```

## Design Decisions & Assumptions

1. **Session duration = 60 min** (configurable): student data only has `start_time`; mentor windows range 30–180 min.
2. **Gender as hard constraint** (configurable): ~61% of students express a gender preference in text.
3. **No LLM required**: tool runs fully offline with `--no-llm`. LLM enhances gender parsing and explanations only.
4. **Embedding cache**: embeddings are computed once and cached to `.cache/embeddings.npy`; reused on re-runs.
5. **Hungarian algorithm**: maximises total score across all pairs simultaneously; greedy as fallback.
6. **Score-weighted rejection**: low-quality matches are more likely to be rejected (more realistic than flat 20%).

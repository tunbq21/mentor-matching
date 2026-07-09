"""
app.py — Streamlit UI for the Mentor-Student Matching Agent.
Single-page layout with sidebar navigation.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Mentor Matching Agent",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Inter font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* Hide default streamlit header */
    #MainMenu, footer { visibility: hidden; }

    /* Section anchors */
    .section-header {
        font-size: 1.4rem;
        font-weight: 700;
        color: #1e293b;
        border-left: 4px solid #6366f1;
        padding: 0.35rem 0.75rem;
        margin: 2rem 0 1rem 0;
        background: linear-gradient(90deg, #eef2ff 0%, transparent 100%);
        border-radius: 0 8px 8px 0;
    }

    /* Metric cards */
    [data-testid="metric-container"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem;
    }

    /* Sidebar nav links */
    .nav-link {
        display: block;
        padding: 0.45rem 0.75rem;
        margin: 0.2rem 0;
        border-radius: 8px;
        color: #475569;
        text-decoration: none;
        font-size: 0.9rem;
        font-weight: 500;
        transition: all 0.15s;
    }
    .nav-link:hover { background: #eef2ff; color: #6366f1; }

    /* Run button glow */
    div[data-testid="stButton"] button[kind="primary"] {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        border: none;
        border-radius: 10px;
        font-weight: 600;
        letter-spacing: 0.02em;
        box-shadow: 0 4px 14px rgba(99,102,241,0.35);
        transition: transform 0.15s, box-shadow 0.15s;
    }
    div[data-testid="stButton"] button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(99,102,241,0.45);
    }

    /* Divider */
    .page-divider {
        border: none;
        border-top: 1px solid #e2e8f0;
        margin: 2.5rem 0;
    }

    /* Log area */
    .stTextArea textarea { font-family: 'Courier New', monospace; font-size: 0.8rem; }
</style>
""", unsafe_allow_html=True)

# ─── Helpers ─────────────────────────────────────────────────────────────────
CONFIG_PATH      = Path("config.yaml")
OVERRIDES_PATH   = Path("overrides.yaml")
ASSIGNMENTS_PATH = Path("output/assignments.csv")
UNASSIGNED_PATH  = Path("output/unassigned.csv")
REPORT_PATH      = Path("output/report.md")


def _load_yaml(p: Path) -> dict:
    if p.exists():
        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return {}


def _save_yaml(p: Path, data: dict) -> None:
    p.write_text(yaml.dump(data, allow_unicode=True, default_flow_style=False), encoding="utf-8")


def _section(title: str, icon: str) -> None:
    st.markdown(f'<div class="section-header">{icon} {title}</div>', unsafe_allow_html=True)


# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🤖 Mentor Matching")
    st.caption("AI-powered multi-agent pipeline")
    st.divider()

    # Navigation
    st.markdown("**Navigate**")
    st.markdown("""
    <a class="nav-link" href="#config">Config</a>
    <a class="nav-link" href="#run">Run Pipeline</a>
    <a class="nav-link" href="#results">Results</a>
    <a class="nav-link" href="#report">Quality Report</a>
    <a class="nav-link" href="#overrides">Overrides</a>
    """, unsafe_allow_html=True)

    st.divider()
    st.markdown("**Quick Settings**")
    no_llm       = st.toggle("Offline mode (no LLM)", value=False)
    simulate_rej = st.toggle("Simulate rejection (Q4)", value=True)

    st.divider()
    if st.button("Run Pipeline", type="primary", use_container_width=True):
        st.session_state["trigger_run"] = True

    st.divider()
    st.caption("Output files")
    if ASSIGNMENTS_PATH.exists():
        st.success("assignments.csv")
    else:
        st.warning("No results yet")
    if REPORT_PATH.exists():
        st.success("report.md")


# ══════════════════════════════════════════════════════════════════════════════
# Hero banner
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #a78bfa 100%);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    color: white;
    margin-bottom: 0.5rem;
">
    <h1 style="margin:0; font-size:2rem; font-weight:700; letter-spacing:-0.02em;">
        Mentor–Student Matching Agent
    </h1>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Config
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div id="config"></div>', unsafe_allow_html=True)
_section("Pipeline Configuration", "")

with st.expander("ℹ️ How matching works", expanded=False):
    st.markdown("""
    **1. Time Overlap & Mentor Capacity**
    - Sessions are strictly 1-on-1 and last for the configured duration (default: 60 mins).
    - Strict interval booking — no two students share overlapping time with the same mentor.

    **2. Scoring (0.0 → 1.0)**
    - Weighted sum of: Gender Match · Time Quality · Semantic similarities · Keyword overlap.
    - Weights are auto-normalized so the final score is always bounded [0, 1].

    **3. Rejection Simulation (Q4)**
    - Rejection probability: `p = base_rate × (2 − score)` (lower score = higher chance of rejection).
    - Rejected students are greedily re-matched, blacklisting the original mentor.
    """)

cfg = _load_yaml(CONFIG_PATH)
col1, col2 = st.columns(2)

with col1:
    st.markdown("##### Pipeline")
    session_dur = st.number_input(
        "Session duration (min)", min_value=30, max_value=180,
        value=cfg.get("pipeline", {}).get("session_duration_minutes", 60), step=15
    )
    max_students = st.number_input(
        "Max students per mentor", min_value=1, max_value=30,
        value=cfg.get("pipeline", {}).get("max_students_per_mentor", 10)
    )
    algorithm = st.selectbox(
        "Matching algorithm", ["optimal", "greedy"],
        index=0 if cfg.get("pipeline", {}).get("algorithm", "optimal") == "optimal" else 1,
        help="optimal = Hungarian (global max); greedy = faster but locally optimal"
    )
    gender_hard = st.toggle(
        "Gender as hard constraint",
        value=cfg.get("pipeline", {}).get("gender_as_hard_constraint", True)
    )

    st.markdown("##### LLM")
    llm_provider = st.selectbox(
        "Provider", ["gemini", "none"],
        index=["gemini", "none"].index(cfg.get("llm", {}).get("provider", "gemini"))
    )
    llm_model = st.text_input(
        "Model", value=cfg.get("llm", {}).get("model", "gemini-2.5-flash")
    )

with col2:
    st.markdown("##### Scoring Weights")
    w = cfg.get("weights", {})
    w_gender = st.slider("Gender match",          0.0, 1.0, w.get("gender_match", 0.25), 0.05)
    w_time   = st.slider("Time quality",          0.0, 1.0, w.get("time_quality", 0.15), 0.05)
    w_s2m    = st.slider("Semantic student→mentor",0.0, 1.0, w.get("semantic_student_mentor", 0.25), 0.05)
    w_m2s    = st.slider("Semantic mentor→student",0.0, 1.0, w.get("semantic_mentor_student", 0.20), 0.05)
    w_kw     = st.slider("Keyword overlap",       0.0, 1.0, w.get("keyword_symptom", 0.15), 0.05)

    total_w = round(w_gender + w_time + w_s2m + w_m2s + w_kw, 2)
    if abs(total_w - 1.0) > 0.05:
        st.warning(f"⚠ Weights sum to {total_w:.2f} — will be auto-normalized")
    else:
        st.success(f"✓ Weights sum to {total_w:.2f}")

    st.markdown("##### Rejection (Q4)")
    rej_rate = st.slider(
        "Base rejection rate", 0.0, 0.5,
        cfg.get("rejection", {}).get("base_rate", 0.20), 0.05
    )
    score_weighted = st.toggle(
        "Score-weighted rejection",
        value=cfg.get("rejection", {}).get("score_weighted", True)
    )

if st.button("Save Config", use_container_width=False):
    cfg.setdefault("pipeline", {})
    cfg.setdefault("llm", {})
    cfg.setdefault("rejection", {})
    cfg["pipeline"]["session_duration_minutes"]  = session_dur
    cfg["pipeline"]["max_students_per_mentor"]   = max_students
    cfg["pipeline"]["algorithm"]                 = algorithm
    cfg["pipeline"]["gender_as_hard_constraint"] = gender_hard
    cfg["llm"]["provider"]                       = llm_provider
    cfg["llm"]["model"]                          = llm_model
    cfg["weights"] = {
        "gender_match":          w_gender,
        "time_quality":          w_time,
        "semantic_student_mentor": w_s2m,
        "semantic_mentor_student": w_m2s,
        "keyword_symptom":       w_kw,
    }
    cfg["rejection"]["base_rate"]      = rej_rate
    cfg["rejection"]["score_weighted"] = score_weighted
    _save_yaml(CONFIG_PATH, cfg)
    st.success("Config saved — click Run Pipeline to recompute.")

st.markdown('<hr class="page-divider">', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Run
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div id="run"></div>', unsafe_allow_html=True)
_section("Run Pipeline", "")

col_run1, col_run2 = st.columns([3, 1])
with col_run1:
    st.markdown(
        "Executes all agents in sequence via **LangGraph**: "
        "DataLoader → GenderParser → FeasibilityChecker → Embedder → Scorer → Assigner → Overrides → Rejection → Explainer → Reporter"
    )
with col_run2:
    run_btn = st.button("Run Now", type="primary", use_container_width=True)

should_run = run_btn or st.session_state.pop("trigger_run", False)

if should_run:
    cmd = ["uv", "run", "mentor-match", "run"]
    if no_llm:
        cmd.append("--no-llm")
    if simulate_rej:
        cmd.append("--simulate-rejection")

    # ── Running banner ────────────────────────────────────────────────────────
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
        border: 1.5px solid #86efac;
        border-radius: 12px;
        padding: 1rem 1.5rem;
        margin-bottom: 1rem;
    ">
        <div style="font-weight:600; color:#166534; font-size:1rem; margin-bottom:0.4rem;">
            Pipeline is running — please wait...
        </div>
        <div style="color:#15803d; font-size:0.85rem;">
            The pipeline processes 2,000 students through 10 agents. This may take 1–3 minutes depending on LLM usage.
            Do not close or refresh this page.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Agent step tracker ────────────────────────────────────────────────────
    AGENTS = [
        "DataLoader", "GenderParser", "FeasibilityChecker",
        "Embedder", "Scorer", "Assigner",
        "OverrideAgent", "RejectionSim", "Explainer", "Reporter",
    ]
    step_placeholder = st.empty()
    log_area         = st.empty()
    full_log         = ""
    completed_agents = []

    def _render_steps(done: list[str]) -> None:
        cols = step_placeholder.columns(len(AGENTS))
        for i, agent in enumerate(AGENTS):
            if agent in done:
                cols[i].markdown(
                    f"<div style='text-align:center; font-size:0.72rem; color:#166534;"
                    f"background:#dcfce7; border-radius:8px; padding:4px 2px;'>"
                    f"Done<br><b>{agent}</b></div>", unsafe_allow_html=True
                )
            else:
                cols[i].markdown(
                    f"<div style='text-align:center; font-size:0.72rem; color:#94a3b8;"
                    f"background:#f8fafc; border-radius:8px; padding:4px 2px; border:1px solid #e2e8f0;'>"
                    f"Waiting<br><b>{agent}</b></div>", unsafe_allow_html=True
                )

    _render_steps([])

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    for line in proc.stdout:
        full_log += line
        # detect which agent just finished
        for agent in AGENTS:
            if f"[{agent}]" in line and agent not in completed_agents:
                completed_agents.append(agent)
                _render_steps(completed_agents)
        log_area.text_area("Live agent log", full_log, height=300)

    proc.wait()
    step_placeholder.empty()

    if proc.returncode == 0:
        st.success("Pipeline completed successfully! Results updated below.")
        st.rerun()
    else:
        st.error(f"Pipeline failed (exit code {proc.returncode}). Check the log above for details.")

st.markdown('<hr class="page-divider">', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Results
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div id="results"></div>', unsafe_allow_html=True)
_section("Assignment Results", "")

if ASSIGNMENTS_PATH.exists():
    df   = pd.read_csv(ASSIGNMENTS_PATH)
    undf = pd.read_csv(UNASSIGNED_PATH) if UNASSIGNED_PATH.exists() else pd.DataFrame()

    total     = len(df) + len(undf)
    avg_score = df["score"].mean() if "score" in df.columns else 0
    baseline  = 0.435  # from last report

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Assigned",    len(df))
    m2.metric("Unassigned",  len(undf))
    m3.metric("Coverage",    f"{len(df)/total*100:.1f}%" if total else "0%")
    m4.metric("Avg AI Score", f"{avg_score:.3f}")
    m5.metric("AI Lift vs Baseline", f"+{(avg_score - baseline)/baseline*100:.1f}%" if baseline else "N/A")

    # Fit quality chart
    if "fit_quality" in df.columns:
        st.markdown("**Fit Quality Distribution**")
        fq = df["fit_quality"].value_counts().reset_index()
        fq.columns = ["Quality", "Count"]
        st.bar_chart(fq.set_index("Quality"), height=200)

    st.markdown("**Filter Assignments**")
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        fq_filter = st.multiselect(
            "Fit quality", ["good", "acceptable", "poor"],
            default=["good", "acceptable", "poor"]
        )
    with col_f2:
        min_score = st.slider("Min score", 0.0, 1.0, 0.0, 0.05)
    with col_f3:
        search = st.text_input("Search student / mentor name")

    filtered = df[df["fit_quality"].isin(fq_filter)] if "fit_quality" in df.columns else df
    filtered = filtered[filtered["score"] >= min_score] if "score" in filtered.columns else filtered
    if search:
        mask = (
            filtered["student_name"].str.contains(search, case=False, na=False)
            | filtered["mentor_name"].str.contains(search, case=False, na=False)
        )
        filtered = filtered[mask]

    st.caption(f"Showing {len(filtered):,} of {len(df):,} assignments")
    st.dataframe(
        filtered,
        use_container_width=True,
        column_config={
            "score":        st.column_config.ProgressColumn("Score", min_value=0, max_value=1),
            "fit_quality":  st.column_config.TextColumn("Fit"),
            "match_reason": st.column_config.TextColumn("Why matched", width="large"),
        },
    )

    st.markdown("**Unassigned Students**")
    if not undf.empty:
        st.dataframe(undf, use_container_width=True)
    else:
        st.success("All students were successfully assigned!")

else:
    st.info("No results yet — run the pipeline first.")

st.markdown('<hr class="page-divider">', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — Report
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div id="report"></div>', unsafe_allow_html=True)
_section("Quality Report", "")

if REPORT_PATH.exists():
    st.markdown(REPORT_PATH.read_text(encoding="utf-8"))
else:
    st.info("No report yet — run the pipeline first.")

st.markdown('<hr class="page-divider">', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — Overrides
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div id="overrides"></div>', unsafe_allow_html=True)
_section("Manual Overrides", "")
st.caption("Saved to `overrides.yaml` · applied on next run · no code changes needed")

ovr = _load_yaml(OVERRIDES_PATH)

ov_col1, ov_col2 = st.columns(2)

# ── Force Pairs ────────────────────────────────────────────────────────────
with ov_col1:
    st.markdown("##### Force Pairs")
    force_pairs = ovr.get("force_pairs", [])
    if force_pairs:
        for i, fp in enumerate(force_pairs):
            cols = st.columns([3, 3, 3, 1])
            cols[0].text_input("Student ID", fp["student_id"],  key=f"fp_sid_{i}", disabled=True)
            cols[1].text_input("Mentor ID",  fp["mentor_id"],   key=f"fp_mid_{i}", disabled=True)
            cols[2].text_input("Reason",     fp.get("reason",""), key=f"fp_rsn_{i}", disabled=True)
            if cols[3].button("✕", key=f"fp_del_{i}"):
                force_pairs.pop(i)
                ovr["force_pairs"] = force_pairs
                _save_yaml(OVERRIDES_PATH, ovr)
                st.rerun()
    else:
        st.info("No force pairs configured.")

    with st.expander("＋ Add force pair"):
        new_sid = st.text_input("Student ID", key="new_fp_sid")
        new_mid = st.text_input("Mentor ID",  key="new_fp_mid")
        new_rsn = st.text_input("Reason (optional)", key="new_fp_rsn")
        if st.button("Add Force Pair") and new_sid and new_mid:
            force_pairs.append({"student_id": new_sid, "mentor_id": new_mid, "reason": new_rsn})
            ovr["force_pairs"] = force_pairs
            _save_yaml(OVERRIDES_PATH, ovr)
            st.success("Force pair added — re-run pipeline to apply.")
            st.rerun()

# ── Block Pairs ───────────────────────────────────────────────────────────
with ov_col2:
    st.markdown("##### Block Pairs")
    block_pairs = ovr.get("block_pairs", [])
    if block_pairs:
        st.dataframe(pd.DataFrame(block_pairs), use_container_width=True)
    else:
        st.info("No block pairs configured.")

    with st.expander("＋ Add block pair"):
        b_sid = st.text_input("Student ID", key="b_sid")
        b_mid = st.text_input("Mentor ID",  key="b_mid")
        if st.button("Add Block Pair") and b_sid and b_mid:
            block_pairs.append({"student_id": b_sid, "mentor_id": b_mid})
            ovr["block_pairs"] = block_pairs
            _save_yaml(OVERRIDES_PATH, ovr)
            st.success("Block pair added.")
            st.rerun()

st.markdown("<br><br>", unsafe_allow_html=True)

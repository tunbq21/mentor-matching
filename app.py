"""
app.py — Streamlit UI for the Mentor-Student Matching Agent.

Tabs:
  1. Config — tune weights and pipeline settings
  2. Run    — execute pipeline with live log
  3. Results — browse and filter assignments
  4. Report  — rendered metrics report
  5. Overrides — manage force/block pairs interactively
"""
from __future__ import annotations

import logging
import subprocess
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Mentor-Student Matching Agent",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Helpers ─────────────────────────────────────────────────────────────────
CONFIG_PATH = Path("config.yaml")
OVERRIDES_PATH = Path("overrides.yaml")
ASSIGNMENTS_PATH = Path("output/assignments.csv")
UNASSIGNED_PATH = Path("output/unassigned.csv")
REPORT_PATH = Path("output/report.md")


def _load_yaml(p: Path) -> dict:
    if p.exists():
        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return {}


def _save_yaml(p: Path, data: dict) -> None:
    p.write_text(yaml.dump(data, allow_unicode=True, default_flow_style=False), encoding="utf-8")


# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("Mentor Matching")
    st.caption("AI-powered multi-agent pipeline")
    st.divider()
    st.markdown("**Quick Run**")
    no_llm = st.toggle("Offline mode (no LLM)", value=False)
    simulate_rej = st.toggle("Simulate rejection (Q4)", value=True)
    if st.button("> Run Pipeline", type="primary"):
        st.session_state["trigger_run"] = True
    st.divider()
    st.caption("Files")
    st.markdown(f"- `{CONFIG_PATH}`")
    st.markdown(f"- `{OVERRIDES_PATH}`")
    st.markdown(f"- `{ASSIGNMENTS_PATH}`")

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab_config, tab_run, tab_results, tab_report, tab_overrides = st.tabs(
    ["Config", "Run", "Results", "Report", "Overrides"]
)

# ═══════════════════════════════════════════════════════════════
# Tab 1 — Config
# ═══════════════════════════════════════════════════════════════
with tab_config:
    st.header("Pipeline Configuration")

    with st.expander("ℹ️ Matching Rules & Context (Click to expand)", expanded=True):
        st.markdown("""
        **1. Time Overlap & Mentor Capacity:**
        - Sessions are strictly 1-on-1 and last for the configured duration (default: 60 mins).
        - A mentor's capacity is constrained by their *actual* available time blocks, not just `max_students_per_mentor`.
        - The system uses strict interval booking to ensure no two students are scheduled in overlapping times for the same mentor.
        
        **2. Scoring (0.0 to 1.0):**
        - The AI score is a weighted sum of Gender Match, Time Quality, Semantic similarities, and Keyword overlap.
        - The weights configured below are automatically normalized in the backend so the final score is bounded between `0.0` and `1.0`.

        **3. Rejection Simulation (Q4):**
        - The rejection probability is dynamically calculated based on the match score: `p = base_rate * (2 - normalized_score)`.
        - Rejected mentors are blacklisted for that student, and the student is greedily re-matched with the next best available mentor.
        """)

    cfg = _load_yaml(CONFIG_PATH)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Pipeline")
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
            index=0 if cfg.get("pipeline", {}).get("algorithm", "optimal") == "optimal" else 1
        )
        gender_hard = st.toggle(
            "Gender as hard constraint",
            value=cfg.get("pipeline", {}).get("gender_as_hard_constraint", True)
        )

        st.subheader("LLM")
        llm_provider = st.selectbox(
            "LLM Provider", ["gemini", "none"],
            index=["gemini", "none"].index(
                cfg.get("llm", {}).get("provider", "gemini")
            )
        )
        llm_model = st.text_input(
            "Model", value=cfg.get("llm", {}).get("model", "gemini-2.5-flash")
        )

    with col2:
        st.subheader("Scoring Weights")
        w = cfg.get("weights", {})
        w_gender = st.slider("Gender match", 0.0, 1.0, w.get("gender_match", 0.25), 0.05)
        w_time   = st.slider("Time quality", 0.0, 1.0, w.get("time_quality", 0.15), 0.05)
        w_s2m    = st.slider("Semantic (student-mentor)", 0.0, 1.0, w.get("semantic_student_mentor", 0.25), 0.05)
        w_m2s    = st.slider("Semantic (mentor-student)", 0.0, 1.0, w.get("semantic_mentor_student", 0.20), 0.05)
        w_kw     = st.slider("Keyword overlap", 0.0, 1.0, w.get("keyword_symptom", 0.15), 0.05)

        total_w = round(w_gender + w_time + w_s2m + w_m2s + w_kw, 2)
        if abs(total_w - 1.0) > 0.05:
            st.warning(f"Weights sum to {total_w:.2f} (should be 1.0)")
        else:
            st.success(f"Weights sum to {total_w:.2f}")

        st.subheader("Rejection (Q4)")
        rej_rate = st.slider("Base rejection rate", 0.0, 0.5,
                             cfg.get("rejection", {}).get("base_rate", 0.20), 0.05)
        score_weighted = st.toggle(
            "Score-weighted rejection",
            value=cfg.get("rejection", {}).get("score_weighted", True)
        )

    if st.button("Save Config"):
        cfg["pipeline"]["session_duration_minutes"] = session_dur
        cfg["pipeline"]["max_students_per_mentor"] = max_students
        cfg["pipeline"]["algorithm"] = algorithm
        cfg["pipeline"]["gender_as_hard_constraint"] = gender_hard
        cfg["llm"]["provider"] = llm_provider
        cfg["llm"]["model"] = llm_model
        cfg["weights"] = {
            "gender_match": w_gender,
            "time_quality": w_time,
            "semantic_student_mentor": w_s2m,
            "semantic_mentor_student": w_m2s,
            "keyword_symptom": w_kw,
        }
        cfg["rejection"]["base_rate"] = rej_rate
        cfg["rejection"]["score_weighted"] = score_weighted
        _save_yaml(CONFIG_PATH, cfg)
        st.success("Config saved! Click 'Run Pipeline' to re-compute.")

# ═══════════════════════════════════════════════════════════════
# Tab 2 — Run
# ═══════════════════════════════════════════════════════════════
with tab_run:
    st.header("Run Matching Pipeline")

    col_a, col_b = st.columns(2)
    with col_a:
        st.info("The pipeline will run all 10 agents in sequence via LangGraph.")
    with col_b:
        run_btn = st.button("> Run Now", type="primary")

    should_run = run_btn or st.session_state.pop("trigger_run", False)

    if should_run:
        cmd = ["uv", "run", "mentor-match", "run"]
        if no_llm:
            cmd.append("--no-llm")
        if simulate_rej:
            cmd.append("--simulate-rejection")

        st.code(" ".join(cmd), language="bash")

        log_area = st.empty()
        full_log = ""

        with st.spinner("Running agents..."):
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
                log_area.text_area("Agent logs", full_log, height=300)
            proc.wait()

        if proc.returncode == 0:
            st.success("Pipeline completed successfully!")
            st.rerun()
        else:
            st.error(f"Pipeline failed (exit code {proc.returncode})")

# ═══════════════════════════════════════════════════════════════
# Tab 3 — Results
# ═══════════════════════════════════════════════════════════════
with tab_results:
    st.header("Assignment Results")

    if ASSIGNMENTS_PATH.exists():
        df = pd.read_csv(ASSIGNMENTS_PATH)
        undf = pd.read_csv(UNASSIGNED_PATH) if UNASSIGNED_PATH.exists() else pd.DataFrame()

        # Metrics row
        total = len(df) + len(undf)
        avg_score = df["score"].mean() if "score" in df.columns else 0
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Assigned", len(df))
        m2.metric("Unassigned", len(undf))
        m3.metric("Coverage", f"{len(df)/total*100:.1f}%" if total else "0%")
        m4.metric("Avg Score", f"{avg_score:.3f}")

        # Fit quality distribution
        if "fit_quality" in df.columns:
            fq = df["fit_quality"].value_counts().reset_index()
            fq.columns = ["Quality", "Count"]
            st.bar_chart(fq.set_index("Quality"))

        st.divider()

        # Filters
        col_f1, col_f2, col_f3 = st.columns(3)
        with col_f1:
            fq_filter = st.multiselect("Filter by fit quality",
                                       ["good", "acceptable", "poor"],
                                       default=["good", "acceptable", "poor"])
        with col_f2:
            min_score = st.slider("Min score", 0.0, 1.0, 0.0, 0.05)
        with col_f3:
            search = st.text_input("Search student/mentor name")

        filtered = df[df["fit_quality"].isin(fq_filter)] if "fit_quality" in df.columns else df
        filtered = filtered[filtered["score"] >= min_score] if "score" in filtered.columns else filtered
        if search:
            mask = (
                filtered["student_name"].str.contains(search, case=False, na=False)
                | filtered["mentor_name"].str.contains(search, case=False, na=False)
            )
            filtered = filtered[mask]

        st.dataframe(
            filtered,
            column_config={
                "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=1),
                "fit_quality": st.column_config.TextColumn("Fit"),
                "match_reason": st.column_config.TextColumn("Why", width="large"),
            },
        )

        st.subheader("Unassigned Students")
        if not undf.empty:
            st.dataframe(undf)
        else:
            st.success("All students were assigned!")
    else:
        st.info("No results yet. Run the pipeline first.")

# ═══════════════════════════════════════════════════════════════
# Tab 4 — Report
# ═══════════════════════════════════════════════════════════════
with tab_report:
    st.header("Quality Report")
    if REPORT_PATH.exists():
        st.markdown(REPORT_PATH.read_text(encoding="utf-8"))
    else:
        st.info("No report yet. Run the pipeline first.")

# ═══════════════════════════════════════════════════════════════
# Tab 5 — Overrides
# ═══════════════════════════════════════════════════════════════
with tab_overrides:
    st.header("Manual Overrides")
    st.caption("Changes are saved to overrides.yaml and applied on next run.")

    ovr = _load_yaml(OVERRIDES_PATH)

    st.subheader("Force Pairs")
    force_pairs = ovr.get("force_pairs", [])
    if force_pairs:
        for i, fp in enumerate(force_pairs):
            cols = st.columns([3, 3, 3, 1])
            cols[0].text_input("Student ID", fp["student_id"], key=f"fp_sid_{i}", disabled=True)
            cols[1].text_input("Mentor ID",  fp["mentor_id"],  key=f"fp_mid_{i}", disabled=True)
            cols[2].text_input("Reason",     fp.get("reason",""), key=f"fp_rsn_{i}", disabled=True)
            if cols[3].button("Delete", key=f"fp_del_{i}"):
                force_pairs.pop(i)
                ovr["force_pairs"] = force_pairs
                _save_yaml(OVERRIDES_PATH, ovr)
                st.rerun()
    else:
        st.info("No force pairs configured.")

    with st.expander("+ Add force pair"):
        new_sid = st.text_input("Student ID")
        new_mid = st.text_input("Mentor ID")
        new_rsn = st.text_input("Reason (optional)")
        if st.button("Add") and new_sid and new_mid:
            force_pairs.append({"student_id": new_sid, "mentor_id": new_mid, "reason": new_rsn})
            ovr["force_pairs"] = force_pairs
            _save_yaml(OVERRIDES_PATH, ovr)
            st.success("Force pair added. Re-run pipeline to apply.")
            st.rerun()

    st.subheader("Block Pairs")
    block_pairs = ovr.get("block_pairs", [])
    if block_pairs:
        st.dataframe(pd.DataFrame(block_pairs))
    else:
        st.info("No block pairs configured.")

    with st.expander("+ Add block pair"):
        b_sid = st.text_input("Student ID ", key="b_sid")
        b_mid = st.text_input("Mentor ID ",  key="b_mid")
        if st.button("Block") and b_sid and b_mid:
            block_pairs.append({"student_id": b_sid, "mentor_id": b_mid})
            ovr["block_pairs"] = block_pairs
            _save_yaml(OVERRIDES_PATH, ovr)
            st.success("Block pair added.")
            st.rerun()

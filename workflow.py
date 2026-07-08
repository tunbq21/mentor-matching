"""
workflow.py — LangGraph StateGraph definition.

Orchestrates all agents as nodes with conditional edges:

  DataLoader → GenderParser → FeasibilityChecker → Embedder → Scorer
    → Assigner → OverrideHandler
        ↓ (if simulate_rejection)
      RejectionSimulator ──loop──┐
        ↓                        │ (if pending rejections remain)
      Explainer ←────────────────┘
        ↓
      Reporter → END
"""
from __future__ import annotations

from langgraph.graph import END, StateGraph
from langgraph.checkpoint.memory import MemorySaver

from agents import (
    assigner_agent,
    data_loader_agent,
    embedding_agent,
    explainer_agent,
    feasibility_checker_agent,
    gender_parser_agent,
    override_agent,
    rejection_simulator_agent,
    reporter_agent,
    scorer_agent,
)
from state import MatchingState


def _should_simulate_rejection(state: MatchingState) -> str:
    """Route to rejection node or directly to explainer."""
    if state["config"]["pipeline"].get("simulate_rejection", False):
        return "rejection"
    return "explainer"


def build_graph(pause_at_override: bool = False) -> StateGraph:
    """
    Build and compile the LangGraph matching pipeline.

    Args:
        pause_at_override: If True, graph will interrupt before the override
                           node (human-in-the-loop checkpoint).
    """
    graph = StateGraph(MatchingState)

    # ── Register nodes ────────────────────────────────────────────────────────
    graph.add_node("data_loader",   data_loader_agent)
    graph.add_node("gender_parser", gender_parser_agent)
    graph.add_node("feasibility",   feasibility_checker_agent)
    graph.add_node("embedder",      embedding_agent)
    graph.add_node("scorer",        scorer_agent)
    graph.add_node("assigner",      assigner_agent)
    graph.add_node("override",      override_agent)
    graph.add_node("rejection",     rejection_simulator_agent)
    graph.add_node("explainer",     explainer_agent)
    graph.add_node("reporter",      reporter_agent)

    # ── Linear edges ──────────────────────────────────────────────────────────
    graph.add_edge("data_loader",   "gender_parser")
    graph.add_edge("gender_parser", "feasibility")
    graph.add_edge("feasibility",   "embedder")
    graph.add_edge("embedder",      "scorer")
    graph.add_edge("scorer",        "assigner")
    graph.add_edge("assigner",      "override")

    # ── Conditional: rejection or skip ────────────────────────────────────────
    graph.add_conditional_edges(
        "override",
        _should_simulate_rejection,
        {"rejection": "rejection", "explainer": "explainer"},
    )

    # ── Rejection exits to explainer ─────────────────────────────────────────
    graph.add_edge("rejection", "explainer")
    graph.add_edge("explainer", "reporter")
    graph.add_edge("reporter",  END)

    graph.set_entry_point("data_loader")

    # ── Compile (with optional human-in-the-loop checkpoint) ─────────────────
    checkpointer = MemorySaver()
    interrupt_before = ["override"] if pause_at_override else []

    return graph.compile(
        checkpointer=checkpointer,
        interrupt_before=interrupt_before,
    )
